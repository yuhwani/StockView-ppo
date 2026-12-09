"""대형주 후보 특성 시험 (2026-11-29, 27번 5절 2번 — 병목은 '대형주 안에서 종목을 가를 정보').

    backend\\venv-train\\Scripts\\python.exe -m rl.research.largecap_feats --top-n 200
    → experiments/largecap_feats_mcap200_YYYYMMDD.json, largecap_feats_mcap200_latest.md

후보 = 그날 시가총액 상위 N (drivers_wf.mcap_frame, 공시일 다음 날부터). 학습 끝 2018~2023, 시험 ~2024 (2025~ 안 씀).
새 특성 (모두 t일까지 자료만. 미국은 한국 t일에 미국 t−1일까지 = panel.market 그대로):
  sox_xbeta_120  : 120일 회귀 기울기 (종목 일 수익 − KOSPI 일 수익) ~ 전날 SOX 일 수익.  '엔비디아가 오르면 같이 오르는 정도'(시장 몫 뺌)
  sox_tx_1/5/20  : sox_xbeta_120 × SOX 1·5·20일 수익.  1일은 다음 날 시가에 이미 반영됐을 가능성이 커서 20일 라벨에는 약할 것으로 예상
  frgn_mcap_20/60, orgn_mcap_20 : 외국인·기관 순매수 20·60일 합 / 시가총액 (기존 frgn_int_* 는 / 거래대금)
  ear_60         : 최근 잠정실적 공시 직후 이틀 (종목 − KOSPI) 수익, 60거래일 유지 (12-01 추가, 실적 서프라이즈 대용)
판정 (미리 고정): ① 단독 — 표본 밖 연도별 IC 평균과 부호 일치. ② 더하기 — drivers_wf 걷기식을 기존 특성만 vs 기존 + 새 특성으로 돌려
상위 10·상위 20% − KODEX 200(비용 뒤) 차이. 특성 선택 규칙은 drivers_wf.RULE 그대로(학습 끝 안에서만 고름).
통과(r9 관측에 넣을 후보) = 새 특성이 한 번 이상 선택되고, ② 차이가 상위 10·20% 모두 > 0.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from rl.research.drivers import ic_rows, tstat
from rl.research.drivers_wf import END, H, START, STEP, TRAIN_ENDS, mcap_frame, run_wf, summary

NEW = ["sox_xbeta_120", "sox_tx_1", "sox_tx_5", "sox_tx_20", "frgn_mcap_20", "frgn_mcap_60", "orgn_mcap_20", "ear_60"]
EAR_KEEP = 60          # 발표 반응을 며칠 동안 들고 있나 (거래일)


def earnings_reaction(disc: pd.DataFrame, r: pd.DataFrame, mkt: pd.Series, keep: int = EAR_KEEP) -> pd.DataFrame:
    """실적 발표 반응 (2026-12-01, 실적 서프라이즈 대용 — 잠정실적 공시에 숫자가 없어 시장 반응으로 잰다).
    공시일(장중일 수 있음) i = 그날 또는 다음 거래일. 반응 = i·i+1 이틀 (종목 − KOSPI) 로그 수익 합.
    i+1 종가에 알 수 있으므로 i+1행부터 keep 거래일 동안 그 값. 그 사이 새 발표가 있으면 새 값으로."""
    dates = r.index
    ex = r.sub(mkt.reindex(dates), axis=0)
    out = pd.DataFrame(np.nan, index=dates, columns=r.columns)
    d = disc[disc["report_nm"].astype(str).str.contains("잠정")]
    d = d[d["stock_code"].isin(set(r.columns))]
    dt = pd.to_datetime(d["rcept_dt"].astype(str), format="%Y%m%d", errors="coerce")
    for code, day in zip(d["stock_code"], dt):
        if pd.isna(day):
            continue
        i = int(dates.searchsorted(day))
        if i + 1 >= len(dates):
            continue
        v = ex[code].iloc[i] + ex[code].iloc[i + 1]
        if np.isfinite(v):
            out.iat[i + 1, out.columns.get_loc(code)] = v
    return out.ffill(limit=keep - 1)


def rolling_beta(y: pd.DataFrame, x: pd.Series, win: int = 120, minp: int = 80) -> pd.DataFrame:
    """열마다 y ~ x 기울기 (rolling cov / var). x는 공통 시계열."""
    x = x.reindex(y.index)
    ok = y.notna() & x.notna().to_numpy()[:, None]
    yy, xx = y.where(ok), pd.DataFrame(np.repeat(x.to_numpy()[:, None], y.shape[1], 1), index=y.index, columns=y.columns).where(ok)
    mx, my = xx.rolling(win, min_periods=minp).mean(), yy.rolling(win, min_periods=minp).mean()
    cov = (xx * yy).rolling(win, min_periods=minp).mean() - mx * my
    var = (xx * xx).rolling(win, min_periods=minp).mean() - mx * mx
    return cov / var.where(var > 0)


def build_new(panel, data_dir, mcap: pd.DataFrame) -> dict[str, pd.DataFrame]:
    from rl.data.panel import load_flows
    m = panel.market
    r = np.log(panel.f["px"]).diff()
    ex = r.sub(m["kospi_ret_1"].reindex(r.index), axis=0)
    beta = rolling_beta(ex, m["sox_ret_1"])
    sox = m["sox_ret_1"].reindex(r.index)
    out = {"sox_xbeta_120": beta,
           "sox_tx_1": beta.mul(sox, axis=0),
           "sox_tx_5": beta.mul(sox.rolling(5, min_periods=4).sum(), axis=0),
           "sox_tx_20": beta.mul(m["sox_ret_20"].reindex(r.index), axis=0)}
    fl = load_flows(data_dir / "flows", r.index, list(r.columns))
    cap = mcap.where(mcap > 0)
    for who, ks in (("frgn", (20, 60)), ("orgn", (20,))):
        for k in ks:
            out[f"{who}_mcap_{k}"] = fl[who].rolling(k, min_periods=k - 2).sum() / cap
    disc = pd.concat(pd.read_parquet(f) for f in sorted((data_dir / "disclosures").glob("*.parquet")))
    out["ear_60"] = earnings_reaction(disc, r, m["kospi_ret_1"])
    return out


def solo_ic(feats: dict[str, pd.DataFrame], U: pd.DataFrame, px: pd.DataFrame, years) -> dict:
    """표본 밖 기간(첫 시험 연도~2024) 연도별 순위 IC — 특성 하나씩."""
    dates = px.index
    fwd = (px.shift(-H) / px - 1).where(U)
    lo = int(dates.searchsorted(pd.Timestamp(START)))
    hi = int(dates.searchsorted(pd.Timestamp(END), side="right")) - H - 1
    rows = [i for i in range(lo, hi, STEP) if dates[i].year in years]
    out = {}
    for f, X in feats.items():
        s = ic_rows(X.where(U), fwd, rows)
        yr = s.groupby(s.index.year).mean()
        sign = np.sign(s.mean())
        out[f] = {"ic": float(s.mean()), "t": tstat(s), "same_sign_years": float((np.sign(yr) == sign).mean()),
                  "by_year": {int(k): round(float(v), 4) for k, v in yr.items()}}
    return out


def chosen(folds: dict) -> dict[str, int]:
    c: dict[str, int] = {}
    for f in folds.values():
        for k in f["weights"]:
            if k in NEW:
                c[k] = c.get(k, 0) + 1
    return c


def to_md(o: dict) -> str:
    L = [f"# 대형주 후보 특성 시험 ({o['at'][:10]}, 후보 시가총액 상위 {o['top_n']}, 학습 끝 {o['train_ends'][0]}~{o['train_ends'][-1]})", "",
         "## ① 단독 IC (표본 밖 연도, 20일 라벨)", "", "| 특성 | IC | t | 부호 일치 연도 | 연도별 |", "|---|---|---|---|---|"]
    for f, s in o["solo"].items():
        L.append(f"| {f} | {s['ic']:+.4f} | {s['t']:+.1f} | {s['same_sign_years']:.0%} | "
                 + " ".join(f"{y}:{v:+.3f}" for y, v in s["by_year"].items()) + " |")
    L += ["", "## ② 걷기식에 더하기 (비용 뒤 연, 표본 밖 평균)", "", "| 지표 | 기존 | 기존 + 새 특성 | 차이 |", "|---|---|---|---|"]
    for k in o["base"]["summary"]:
        b, n = o["base"]["summary"][k][0], o["plus"]["summary"][k][0]
        L.append(f"| {k} | {b:+.4f} | {n:+.4f} | {n - b:+.4f} |")
    for k, v in o.get("paired", {}).items():
        if v:
            L.append(f"| 짝 비교 {k} | 칸 {v['n']} | 개선 칸 {v['pos']} | t {v['t']:+.1f} |")
    L += ["", f"새 특성이 선택된 학습 끝 수: {o['chosen'] or '없음'}", "", f"**판정: {o['verdict']}** (짝 비교 |t| < 2면 크기는 잡음과 구분 안 됨)", ""]
    return "\n".join(L)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    import argparse
    from rl.agent.obs import FEATSETS
    from rl.agent.ppo import EXTRA
    from rl.config import load_config
    from rl.env.portfolio import Panel
    from rl.paths import resolve_paths
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=200)
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg)
    names = list(dict.fromkeys(FEATSETS["v1"] + FEATSETS["v2"] + FEATSETS["v3"]))
    panel = Panel.load(paths.data / "panel", extra=tuple(dict.fromkeys(EXTRA + tuple(names))), total_return=True)
    etf = cfg["assets"]["kospi200_etf"]
    U = panel.f["universe"].fillna(False).astype(bool)
    mcap = mcap_frame(paths.data, panel.f["close_raw"], panel.f["ret"])
    U = U & (mcap.where(U).rank(axis=1, ascending=False, method="first") <= a.top_n)
    train_ends = [y for y in TRAIN_ENDS if y >= 2018]
    px = panel.f["px"]
    base = {f: panel.f[f] for f in names if f in panel.f}
    new = build_new(panel, paths.data, mcap)
    solo = solo_ic(new, U, px, range(train_ends[0] + 1, int(END[:4]) + 1))
    rb = run_wf(base, U, px, px[etf], train_ends=train_ends)
    rp = run_wf({**base, **new}, U, px, px[etf], train_ends=train_ends)
    sb, sp = summary(rb["cells"]), summary(rp["cells"])
    ch = chosen(rp["folds"])
    d10 = sp["vs_kodex_top10_net"][0] - sb["vs_kodex_top10_net"][0]
    d20 = sp["vs_kodex_q20_net"][0] - sb["vs_kodex_q20_net"][0]
    paired = {}
    for k in ("vs_kodex_top10", "vs_kodex_q20"):             # 같은 (학습 끝, 시험 연도) 칸끼리 차이 — 11-29 추가: 평균 차이만으로는 잡음과 구분 안 됨
        b = {(c["train_end"], c["test_year"]): c[k].get("net_yr") for c in rb["cells"]}
        d = [c[k].get("net_yr") - b[key] for c in rp["cells"]
             if (key := (c["train_end"], c["test_year"])) in b and b[key] is not None and c[k].get("net_yr") is not None]
        d = np.array(d, dtype=float)
        paired[k] = {"n": len(d), "mean": float(d.mean()), "t": tstat(pd.Series(d)), "pos": int((d > 0).sum())} if len(d) > 1 else {}
    verdict = ("통과 — r9 관측 후보" if ch and d10 > 0 and d20 > 0 else
               "미통과 — 선택 안 됨" if not ch else "미통과 — 선택됐지만 KODEX 대비 개선 없음")
    o = {"at": datetime.now().isoformat(timespec="seconds"), "top_n": a.top_n, "train_ends": train_ends, "solo": solo,
         "base": {"folds": rb["folds"], "summary": sb, "cells": rb["cells"]},
         "plus": {"folds": rp["folds"], "summary": sp, "cells": rp["cells"]},
         "chosen": ch, "delta": {"top10": d10, "q20": d20}, "paired": paired, "verdict": verdict}
    tag = f"mcap{a.top_n}"
    f = paths.experiments / f"largecap_feats_{tag}_{datetime.now():%Y%m%d}.json"
    f.write_text(json.dumps(o, ensure_ascii=False, indent=1, default=float), "utf-8")
    (paths.experiments / f"largecap_feats_{tag}_latest.md").write_text(to_md(o), "utf-8")
    print(to_md(o))
    print("저장:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
