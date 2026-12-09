"""학습용 일봉 패널 — 설계서 5.3절(시점 규칙), 6절(특성), M1.

    python -m rl.data.panel            # data/panel/ 에 특성별 parquet + _report.json

하는 일
1. 일봉을 넓은 표(날짜 × 종목)로 모은다. 키움 2,500여 종목 + FDR 상장폐지 종목(생존편향 방지).
2. 수정주가 정제 (2026-11-05 검토에서 오류 568건 발견, docs/STRATEGY_REVIEW_2026-11.md):
   가격제한폭(2015-06-15 전 ±15%, 이후 ±30%)을 넘는 하루 변동, 또는 수정주가 100원 미만(정수 반올림 구간)이면
   원주가 변동으로 바꾸고, 원주가도 제한폭 밖이면 0(데이터 오류로 보고 버림). 바꾼 날은 목록으로 남긴다.
3. 상장폐지 종목(FDR)은 거래대금이 없어 종가 × 거래량으로 근사한다 → 후보 필터를 통과할 수 있다.
4. 특성: Tier 1(features.py) + G1 수급 강도·참여도 + G2 환율 + G3/G4 미국·VIX(한국 t일에 미국 t−1일까지만).
5. 후보 유니버스(그날 기준만 사용): 상장 250일 이상, 20일 평균 거래대금 20억 이상, 그날 거래됨.

모든 특성은 과거 방향 rolling/shift만 쓴다 → t일 값은 t일까지의 데이터로만 정해진다(E0-④, tests/test_panel.py).
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from rl.config import load_config
from rl.data.features import align_us_to_kr, market_features, tier1_features
from rl.paths import resolve_paths

LIMIT_CHANGE = pd.Timestamp("2015-06-15")      # 가격제한폭 ±15% → ±30%
MIN_LISTED = 250
MIN_TV20 = 2e9
FLOW_COLS = ("frgn", "orgn", "ind")
US_SERIES = ("SOX", "US500", "IXIC", "VIX", "US10YT")


# ── 1. 일봉 읽기 ─────────────────────────────────────────
def load_daily(daily_dir: Path, start: str = "2008-01-01") -> dict[str, pd.DataFrame]:
    raw, adj, vol, val, o_, h_, l_ = {}, {}, {}, {}, {}, {}, {}
    for f in sorted(daily_dir.glob("*.parquet")):
        code = f.stem
        if len(code) != 6:
            continue
        d = pd.read_parquet(f, columns=["open", "high", "low", "close", "adj_close", "volume", "value_mn"])
        d = d[d.index >= start]
        if d.empty:
            continue
        c = pd.to_numeric(d["close"], errors="coerce").where(lambda s: s > 0)
        v = pd.to_numeric(d["volume"], errors="coerce")
        a = pd.to_numeric(d["adj_close"], errors="coerce")
        a = a.where(a > 0, c)                                  # 상장폐지(FDR)는 수정주가 없음 → 원주가
        tv = pd.to_numeric(d["value_mn"], errors="coerce") * 1e6
        tv = tv.where(tv.notna(), c * v)                       # 거래대금 없으면 종가 × 거래량 근사
        # 거래량 0인 날(거래정지·정리매매 전 대기)은 가격이 멈춘 것 — 거래 없음으로 본다
        traded = v > 0
        raw[code], adj[code] = c.where(traded), a.where(traded)
        # 같은 날 시가·고가·저가 / 종가 비율 (수정 여부와 무관) — 체결 모델(7.1절)용. 0·결측은 1.0
        for dst, col in ((o_, "open"), (h_, "high"), (l_, "low")):
            x = pd.to_numeric(d[col], errors="coerce") / c
            dst[code] = x.where((x > 0.5) & (x < 2.0), 1.0).where(traded)
        vol[code], val[code] = v.where(traded), tv.where(traded)
    out = {k: pd.DataFrame(x).sort_index() for k, x in
           (("close", raw), ("adj", adj), ("volume", vol), ("tvalue", val),
            ("open_rel", o_), ("high_rel", h_), ("low_rel", l_))}
    idx = out["close"].index
    return {k: v.reindex(idx) for k, v in out.items()}


# ── 2. 수정주가 정제 ─────────────────────────────────────
def price_limit(index: pd.DatetimeIndex) -> pd.Series:
    """그날 가격제한폭 + 반올림 여유."""
    return pd.Series(np.where(index < LIMIT_CHANGE, 0.155, 0.305), index=index)


def clean_returns(adj: pd.DataFrame, close: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """정제한 일 수익률과 바꾼 날 표(bool). 거래가 없던 날을 건너뛴 변동은 직전 거래일 대비로 계산."""
    alive = adj.notna()
    r = adj.ffill().pct_change(fill_method=None).where(alive)
    rr = close.ffill().pct_change(fill_method=None).where(alive)
    lim = price_limit(adj.index)
    bad = (r.abs().gt(lim, axis=0) | (adj.ffill().shift(1) < 100)) & r.notna()
    rep = rr.where(rr.abs().le(lim, axis=0), 0.0)
    return r.where(~bad, rep), bad


def clean_price(r: pd.DataFrame, alive: pd.DataFrame) -> pd.DataFrame:
    """정제 수익률을 누적한 가격 지수 (각 종목 첫 거래일 = 1). 거래 없는 날은 NaN."""
    return (1 + r.fillna(0.0)).cumprod().where(alive)


# ── 3. 수급 ──────────────────────────────────────────────
def load_flows(flows_dir: Path, index: pd.DatetimeIndex, codes) -> dict[str, pd.DataFrame]:
    """투자주체별 순매수 금액(원). 키움 ka10059 단위는 백만 원."""
    cols = {c: {} for c in FLOW_COLS}
    for code in codes:
        f = flows_dir / f"{code}.parquet"
        if not f.exists():
            continue
        d = pd.read_parquet(f, columns=list(FLOW_COLS))
        for c in FLOW_COLS:
            cols[c][code] = pd.to_numeric(d[c], errors="coerce") * 1e6
    return {c: pd.DataFrame(v).reindex(index=index, columns=list(codes)) for c, v in cols.items()}


def flow_features(flows: dict[str, pd.DataFrame], tvalue: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """G1: 순매수 강도(순매수 / 거래대금, 1·5·20일) + 참여도(외국인·기관 순매수 절댓값 / 거래대금, 20일).
    참여도가 낮은 종목(큰손이 외면) = 2009~2026년 다음 달 수익 최하위 구간 (STRATEGY_REVIEW 8절)."""
    f: dict[str, pd.DataFrame] = {}
    tv = tvalue.where(tvalue > 0)
    for who in ("frgn", "orgn"):
        x = flows[who]
        for k in (1, 5, 20):
            f[f"{who}_int_{k}"] = x.rolling(k, min_periods=max(1, k - 2)).sum() / tv.rolling(k, min_periods=max(1, k - 2)).sum()
    big = flows["frgn"].abs() + flows["orgn"].abs()
    f["inst_part_20"] = big.rolling(20, min_periods=15).sum() / tv.rolling(20, min_periods=15).sum()
    return f


# ── 4. 매크로 ────────────────────────────────────────────
def macro_features(macro_dir: Path, kr_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """G2·G3·G4. 미국·VIX·미국채는 한국 t일에 미국 t−1일까지(align_us_to_kr).
    환율(FDR USD/KRW)은 종가 시각이 한국 장 마감 뒤일 수 있어 안전하게 t−1일 값을 쓴다."""
    cols = {}
    for n in US_SERIES + ("USDKRW",):
        f = macro_dir / f"{n}.parquet"
        if not f.exists():
            continue
        s = pd.read_parquet(f)
        s = pd.to_numeric(s["Close"] if "Close" in s else s.iloc[:, 0], errors="coerce").dropna()
        cols[n] = s
    if not cols:
        return pd.DataFrame(index=kr_dates)
    al = align_us_to_kr(pd.DataFrame(cols), kr_dates)          # 모두 t−1일까지
    out = pd.DataFrame(index=kr_dates)
    for n in ("SOX", "US500", "IXIC"):
        if n in al:
            out[f"{n.lower()}_ret_1"] = np.log(al[n]).diff()
            out[f"{n.lower()}_ret_20"] = np.log(al[n]) - np.log(al[n]).shift(20)
    if "VIX" in al:
        out["vix"] = al["VIX"]
        out["vix_chg_20"] = al["VIX"] - al["VIX"].shift(20)
    if "US10YT" in al:
        out["us10y_chg_20"] = al["US10YT"] - al["US10YT"].shift(20)
    if "USDKRW" in al:
        out["usdkrw_ret_1"] = np.log(al["USDKRW"]).diff()
        out["usdkrw_ret_20"] = np.log(al["USDKRW"]) - np.log(al["USDKRW"]).shift(20)
    return out


# ── 4b. 공시 (G7) ───────────────────────────────────────
def disclosure_features(disc: pd.DataFrame, index: pd.DatetimeIndex, codes) -> dict[str, pd.DataFrame]:
    """제출일 **다음 거래일**부터 반영(제출 시각을 몰라 보수적으로). 20·60거래일 창의 건수.
    disc_good_20 / disc_bad_20 (bad+severe) / disc_severe_60 / disc_any_20(재료성 공시 수)."""
    cols = list(codes)
    zero = pd.DataFrame(0.0, index=index, columns=cols)
    if disc is None or disc.empty:
        return {k: zero.copy() for k in ("disc_good_20", "disc_bad_20", "disc_severe_60", "disc_any_20")}
    d = disc[disc["stock_code"].isin(set(cols))].copy()
    d["dt"] = pd.to_datetime(d["rcept_dt"], format="%Y%m%d", errors="coerce")
    d = d.dropna(subset=["dt"])
    pos = index.searchsorted(d["dt"].values, side="right")          # 제출일보다 뒤의 첫 거래일
    d = d[pos < len(index)].assign(t=index[pos[pos < len(index)]])
    def daily(mask):
        x = d[mask].groupby(["t", "stock_code"]).size().unstack(fill_value=0)
        return x.reindex(index=index, columns=cols, fill_value=0).astype(float)
    good = daily(d["tone"] == "good")
    bad = daily(d["tone"].isin(["bad", "severe"]))
    sev = daily(d["tone"] == "severe")
    anyd = daily(d["tone"].notna())
    return {"disc_good_20": good.rolling(20, min_periods=1).sum(),
            "disc_bad_20": bad.rolling(20, min_periods=1).sum(),
            "disc_severe_60": sev.rolling(60, min_periods=1).sum(),
            "disc_any_20": anyd.rolling(20, min_periods=1).sum()}


# ── 4c. 재무 (G6) ───────────────────────────────────────
FIN_STALE_DAYS = 320          # 새 사업보고서 없이 약 15개월 지나면 오래된 값으로 보고 비운다


def fundamental_features(annual: pd.DataFrame, index: pd.DatetimeIndex, codes) -> dict[str, pd.DataFrame]:
    """사업보고서 **접수일 다음 거래일**부터: ROE, 영업이익률, 매출 성장률(전년 대비), 부채비율.
    가격이 필요한 PBR·PER은 과거 주식 수가 없어 제외(현재 주식 수를 쓰면 미래 증자가 섞임)."""
    cols = list(codes)
    names = ("fin_roe", "fin_opm", "fin_sales_yoy", "fin_debt")
    if annual is None or annual.empty:
        return {n: pd.DataFrame(np.nan, index=index, columns=cols) for n in names}
    a = annual[annual["stock_code"].isin(set(cols))].copy().sort_values(["stock_code", "bsns_year"])
    eq = a["equity"].where(a["equity"] > 0)
    a["fin_roe"] = a["net_income"] / eq
    a["fin_opm"] = a["op_income"] / a["sales"].where(a["sales"] > 0)
    prev = a.groupby("stock_code")["sales"].shift(1)
    prev_y = a.groupby("stock_code")["bsns_year"].shift(1)
    a["fin_sales_yoy"] = (a["sales"] / prev.where(prev > 0) - 1).where(prev_y == a["bsns_year"] - 1)
    a["fin_debt"] = a["liabilities"] / eq
    a["dt"] = pd.to_datetime(a["rcept_dt"], format="%Y%m%d", errors="coerce")
    a = a.dropna(subset=["dt"])
    pos = index.searchsorted(a["dt"].values, side="right")
    a = a[pos < len(index)].assign(t=index[pos[pos < len(index)]])
    out = {}
    for n in names:
        x = a.pivot_table(index="t", columns="stock_code", values=n, aggfunc="last")
        x = x.reindex(index=index, columns=cols).ffill(limit=FIN_STALE_DAYS)
        out[n] = x.clip(-5, 5)
    return out


# ── 4d. 애프터마켓 (2026-09-14~ KRX 16:00~20:00) ──────────────
def after_market_features(minute_dir: Path, index: pd.DatetimeIndex, codes) -> dict[str, pd.DataFrame]:
    """분봉이 있는 종목만: 전날 애프터마켓 수익률(20:00 마지막가 / 15:30 정규장 종가 − 1)과 거래량 비율.
    그날 애프터마켓은 20:00에 끝나 17:30 결정 때 모르므로 **하루 늦춰** 쓴다(t일 값 = t−1일 애프터마켓).
    아직 쌓인 기간이 짧아(2026-09~) 학습 특성 세트에는 넣지 않고 저장만 한다."""
    from rl.data.regular_session import after_market, bars_from_minute, minute_from_store
    cols = list(codes)
    ret, volr = {}, {}
    since = pd.Timestamp("2026-09-01")
    for code in cols:
        m = minute_from_store(minute_dir, code, since)
        if m is None or m.empty:
            continue
        reg, ah = bars_from_minute(m), after_market(m)
        j = reg[["close", "volume"]].join(ah, how="inner")
        if j.empty:
            continue
        ret[code] = (j["ah_close"] / j["close"] - 1).astype(float)
        volr[code] = (j["ah_volume"] / j["volume"].where(j["volume"] > 0)).astype(float)
    def wide(d):
        x = pd.DataFrame(d).reindex(index=index, columns=cols) if d else pd.DataFrame(np.nan, index=index, columns=cols)
        return x.shift(1)                                   # t−1일 애프터마켓 → t일 특성
    return {"ah_ret_1": wide(ret), "ah_volr_1": wide(volr)}


# ── 4e. 현금배당 → 총수익 가격 (재검증 4단계, 2026-11-10) ─────────
MAX_DIV_YIELD = 0.20          # 이보다 큰 배당수익률은 DART 값 오류로 보고 버린다


def dividend_returns(sd: pd.DataFrame, close: pd.DataFrame) -> pd.DataFrame:
    """사업연도 Y의 주당 현금배당(DART)을 Y년 12월 끝에서 두 번째 거래일(배당락 근사)에 배당수익률로 둔다.
    키움 종목 수정가는 현금배당을 빼므로(ETF 수정가는 포함) 종목·ETF를 같은 총수익 기준으로 맞추기 위함.
    근사: 2024년 배당절차 개선 뒤 기준일을 2~3월로 옮긴 회사·분기배당은 시점이 몇 달 어긋난다(연간 합계는 맞음).
    자료: 2015년 사업연도부터(DART). 그 전은 0."""
    out = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    if sd is None or sd.empty:
        return out
    idx = close.index
    for y, g in sd[sd["dps"].fillna(0) > 0].groupby("bsns_year"):
        dec = idx[(idx.year == int(y)) & (idx.month == 12)]
        if len(dec) < 2:
            continue
        ex, cum = dec[-2], dec[-3] if len(dec) >= 3 else dec[0]
        for code, dps in zip(g["stock_code"], g["dps"].astype(float)):
            if code not in close.columns:
                continue
            px = close.at[cum, code]
            if not (px and px > 0):
                continue
            y_ = dps / px
            if 0 < y_ <= MAX_DIV_YIELD:
                out.at[ex, code] = y_
    return out


# ── 5. 유니버스 ──────────────────────────────────────────
def is_common_code(code: str) -> bool:
    """보통주 코드는 끝자리가 0 (우선주 5·7·9 등 제외)."""
    return len(code) == 6 and code[-1] == "0"


def universe_mask(alive: pd.DataFrame, tvalue: pd.DataFrame,
                  min_listed: int = MIN_LISTED, min_tv20: float = MIN_TV20,
                  exclude: tuple = ()) -> pd.DataFrame:
    """그날 후보. ETF(exclude)·우선주 제외, 상장 min_listed 거래일 이상, 20일 평균 거래대금 ≥ min_tv20."""
    listed = alive.cumsum()
    tv20 = tvalue.rolling(20, min_periods=15).mean()
    ok_cols = pd.Series([is_common_code(c) and c not in exclude for c in alive.columns], index=alive.columns)
    return alive & (listed >= min_listed) & (tv20 >= min_tv20) & ok_cols


# ── 조립 ────────────────────────────────────────────────
MCAP_JUMP = 10.0      # 수정가 기준 주식 수가 그 종목 보고서들의 중앙값과 10배 넘게 다르면 자료 오류(단위 등)로 보고 건너뛴다


def market_cap(sd: pd.DataFrame, close_raw: pd.DataFrame, ret: pd.DataFrame) -> pd.DataFrame:
    """시점 기준 시가총액. 공시일 다음 날부터 쓰는 가장 최근 사업보고서의 보통주 수 × 그날 종가로 시작해,
    다음 보고서 전까지는 종가 변화(분할·병합 반영)로 이어 간다 (12-01: 주식 수 × 원 종가는 액면분할 뒤 다음
    보고서까지 틀림 — 삼성전자 2018-05 50:1 분할 뒤 10개월간 시총이 1/50). 이어 갈 때는 원 종가 × 분할 보정(분할 날만). 첫 공시 전 = NaN.
    주식 수 자료는 2015 사업연도(2016-03 공시)부터. 수정가 기준 주식 수가 그 종목 중앙값과 MCAP_JUMP배 넘게 다른 보고서는
    건너뜀(023960 2022 = 1000배, 082640·069080은 첫 보고서부터)."""
    dates = close_raw.index
    out = np.full(close_raw.shape, np.nan)
    sd = sd.dropna(subset=["shares", "rcept_dt"])
    sd = sd[sd["shares"] > 0]
    avail = pd.to_datetime(sd["rcept_dt"].astype(str), format="%Y%m%d", errors="coerce") + pd.Timedelta(days=1)
    if "bsns_year" in sd:
        # 공개일이 정정 보고서 날짜인 경우(현대차 2015~2020 = 2022-02-17) 원 보고서 기한(다음 해 3월 말) 다음 날로 당긴다.
        # 정정본의 주식 수를 몇 주~몇 년 앞당겨 쓰는 셈 — 주식 수는 정정으로 거의 안 바뀌어 작은 미래 정보로 본다 (12-01)
        due = pd.to_datetime((pd.to_numeric(sd["bsns_year"], errors="coerce") + 1).astype("Int64").astype(str) + "-04-01",
                             errors="coerce")
        avail = avail.where(due.isna() | (avail <= due), due)
    sd = sd.assign(avail=avail).dropna(subset=["avail"]).sort_values("avail")
    col = {c: j for j, c in enumerate(close_raw.columns)}
    cr = close_raw.to_numpy(dtype=float)
    # 원 종가를 따라가되, 분할·병합 날(원 종가 ±30% 넘게 + 수정 수익률과 20%p 넘게 다름)만 수정 비율을 곱한다.
    # 수정 수익률 전체를 쓰면 키움 수정가가 어긋난 종목(036220 2022-23: 원가 그대로인데 수정가 50배)에서 시총이 부푼다
    adj = ret.reindex(index=dates, columns=close_raw.columns).to_numpy(dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        prev = pd.DataFrame(np.where(cr > 0, cr, np.nan)).ffill().shift(1).to_numpy()   # 마지막으로 거래된 날 종가
        raw = cr / prev - 1                                     # 거래 정지 뒤 분할(삼성전자 2018-04-30~05-03 정지, 05-04 재개)
        event = (np.abs(raw) > 0.3) & (np.abs(adj - raw) > 0.2) & np.isfinite(adj) & (adj > -0.99)
        f = np.where(event, np.log1p(np.where(event, adj, 0.0)) - np.log1p(np.where(event, raw, 0.0)), 0.0)
    logfac = np.cumsum(np.nan_to_num(f), axis=0)
    with np.errstate(divide="ignore", invalid="ignore"):
        logp = np.log(np.where(cr > 0, cr, np.nan)) + logfac          # 분할 보정된 원 종가 (로그)
    logp = pd.DataFrame(logp).ffill().to_numpy()                       # 거래 없는 날 = 직전 값
    for code, g in sd.groupby("stock_code"):
        j = col.get(code)
        if j is None:
            continue
        cand = []                                               # (시작 행, 그 행 시총, 수정가 기준 주식 수)
        for a, sh in zip(g["avail"], g["shares"]):
            i = int(dates.searchsorted(a))
            while i < len(dates) and not (cr[i, j] > 0):
                i += 1
            if i < len(dates):
                v = float(sh) * cr[i, j]
                cand.append((i, v, v / np.exp(logp[i, j])))       # = 주식 수 × 원 종가 / 분할 보정 종가
        if not cand:
            continue
        med = float(np.median([u for _, _, u in cand]))          # 분할이 상쇄된 주식 수 — 보고서 대부분은 맞다
        starts = []
        for i, v, u in cand:
            if not (1 / MCAP_JUMP <= u / med <= MCAP_JUMP):       # 단위 오류 등 (첫 보고서가 틀려도 잡힘)
                continue
            if starts and starts[-1][0] == i:
                starts[-1] = (i, v)
            else:
                starts.append((i, v))
        for k, (i, v) in enumerate(starts):
            e = starts[k + 1][0] if k + 1 < len(starts) else len(dates)
            out[i:e, j] = v * np.exp(logp[i:e, j] - logp[i, j])
    return pd.DataFrame(out, index=dates, columns=close_raw.columns)


def build(data_dir: Path, start: str = "2008-01-01") -> tuple[dict[str, pd.DataFrame], pd.DataFrame, dict]:
    d = load_daily(data_dir / "daily", start)
    alive = d["adj"].notna()
    r, bad = clean_returns(d["adj"], d["close"])
    price = clean_price(r, alive)
    idx = price.index
    def idx_close(name):
        f = data_dir / "index" / f"{name}.parquet"
        return pd.to_numeric(pd.read_parquet(f)["Close"], errors="coerce").reindex(idx).ffill()
    kospi, kosdaq = idx_close("KS11"), idx_close("KQ11")
    feats = tier1_features(price, d["volume"], d["tvalue"], kospi)
    feats.update(flow_features(load_flows(data_dir / "flows", idx, price.columns), d["tvalue"]))
    from rl.data.dart_events import load_history
    disc = load_history(data_dir / "disclosures")
    feats.update(disclosure_features(disc, idx, price.columns))
    from rl.data.dart_fin import load_annual
    annual = load_annual(data_dir / "fundamentals")
    feats.update(fundamental_features(annual, idx, price.columns))
    feats.update(after_market_features(data_dir / "minute", idx, price.columns))
    feats = {k: v.where(alive) for k, v in feats.items()}
    feats["ret"] = r
    feats["close_raw"] = d["close"]
    assets = load_config()["assets"]
    feats["universe"] = universe_mask(alive, d["tvalue"], exclude=(assets["kospi200_etf"], assets["bond_etf"]))
    feats["px"] = price                                              # 정제 가격 지수 (환경 평가용)
    # 총수익 가격: 종목 현금배당을 더한 지수 (ETF는 키움 수정가가 이미 분배금 포함 → 배당 자료 없음 = 그대로)
    try:
        sd = pd.read_parquet(data_dir / "fundamentals" / "shares_div.parquet")
    except Exception:
        sd = None
    div = dividend_returns(sd, d["close"]).reindex_like(r).fillna(0.0)
    feats["px_tr"] = clean_price((r + div).where(alive), alive)
    feats["div_ret"] = div.where(div > 0)
    for k in ("open_rel", "high_rel", "low_rel"):
        feats[k] = d[k]
    feats["tv20_krw"] = d["tvalue"].rolling(20, min_periods=15).mean().where(alive)
    if sd is not None:                                               # r10 후보(시가총액 상위) — 2026-12-01
        feats["mcap"] = market_cap(sd, d["close"], r).where(alive)
    market = market_features(kospi, kosdaq, price).join(macro_features(data_dir / "macro", idx))
    market["kospi200"] = idx_close("KS200")
    report = {
        "built": datetime.now().isoformat(timespec="seconds"),
        "dates": [str(idx[0].date()), str(idx[-1].date())],
        "codes": int(price.shape[1]),
        "cleaned_days": int(bad.values.sum()),
        "cleaned_codes": int(bad.any().sum()),
        "disclosures": int(len(disc)),
        "fundamentals": int(len(annual)),
        "disclosure_range": [str(disc["rcept_dt"].min()), str(disc["rcept_dt"].max())] if len(disc) else None,
        "universe_mean": float(feats["universe"].sum(axis=1).loc["2009":].mean()),
        "features": sorted(k for k in feats if k not in ("universe", "close_raw", "px", "px_tr", "div_ret", "open_rel",
                                                          "high_rel", "low_rel", "tv20_krw", "mcap")),
        "market_features": list(market.columns),
    }
    report["cleaned_sample"] = [(c, str(t.date())) for t, c in bad.stack().loc[lambda s: s].index[:50]]
    return feats, market, report


def save(out_dir: Path, feats: dict[str, pd.DataFrame], market: pd.DataFrame, report: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    for k, v in feats.items():
        # 가격 지수는 누적곱이라 float64 유지 (float32는 긴 기간에 오차가 쌓임)
        dt = "bool" if k == "universe" else ("float64" if k in ("px", "px_tr") else "float32")
        v.astype(dt).to_parquet(out_dir / f"{k}.parquet")
    market.to_parquet(out_dir / "_market.parquet")
    (out_dir / "_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), "utf-8")


def load(out_dir: Path, names: list[str] | None = None) -> dict[str, pd.DataFrame]:
    names = names or [f.stem for f in out_dir.glob("*.parquet") if not f.stem.startswith("_")]
    return {n: pd.read_parquet(out_dir / f"{n}.parquet") for n in names}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description="학습용 일봉 패널 생성")
    ap.add_argument("--start", default="2008-01-01")
    a = ap.parse_args()
    paths = resolve_paths(load_config()).ensure()
    feats, market, rep = build(paths.data, a.start)
    save(paths.data / "panel", feats, market, rep)
    print(json.dumps({k: v for k, v in rep.items() if k != "cleaned_sample"}, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
