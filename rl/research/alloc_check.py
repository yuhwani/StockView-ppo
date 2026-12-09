"""자산 배분 구조 확인 (2026-11-18, 방향 재검토 10번 문서): 30/30/40의 ① 미국 주식 환헤지 vs 환노출 ② 낙폭 사다리 끔 vs 켬.

    python -m rl.research.alloc_check          # → experiments/alloc_check_YYYYMMDD.json

미리 정한 4개만 비교한다(구조 선택이지 숫자 맞추기가 아님 — 그래도 시도 횟수에 기록):
  A. 30/30/40 환헤지(143850)            — 지금 후보 (rl.research.alloc과 같은 결과여야 함)
  B. 30/30/40 환노출(합성)              — 위기 때 원화 약세가 미국 주식 손실을 줄이는 '자연 보험'
  C. A + 낙폭 사다리                     D. B + 낙폭 사다리

환노출 합성: 환노출 S&P500(360750)은 2020-08 상장이라 2013년부터 없다.
  환헤지 선물 ETF 수익 ≈ S&P500 − 미국 금리 + 한국 금리,  달러선물 ETF 수익 ≈ 환율 변화 + 미국 금리
  → 환노출 ≈ 환헤지(143850) + 달러선물(138230) − 단기채(153130, 한국 금리)
  2020-09 이후 실제 360750과 비교해 합성 오차를 같이 출력한다.
사다리: rl.shield.ladder(학습 환경·trader와 같은 단계·회복 규칙)를 일별로 돌리고, 주식(국내+미국) 비중을 단계 상한으로
  줄여 초과분은 단기채로. 단계가 바뀐 날과 월초에 재조정. 세금·비용은 rl.research.alloc과 같은 근사.
최종 시험 구간(2025-01~)은 쓰지 않는다.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from rl.research.alloc import COST, END, TAX, TAX_FREE, WINDOWS, load_px, stats

KR, US_H, BOND10, CASH_ETF, USD_FUT, US_UNH_REAL = "069500", "143850", "148070", "153130", "138230", "360750"
UNH = "UNH_SYN"
EQUITY = {KR, US_H, UNH}


def add_synthetic_unhedged(px: pd.DataFrame) -> pd.DataFrame:
    """환노출 S&P500 합성 가격(첫날 = 환헤지와 같은 값)."""
    need = px[[US_H, USD_FUT, CASH_ETF]].dropna()
    r = need.pct_change().fillna(0.0)
    syn = (1 + r[US_H] + r[USD_FUT] - r[CASH_ETF]).cumprod() * need[US_H].iloc[0]
    out = px.copy()
    out[UNH] = syn.reindex(out.index)
    return out


def synthetic_check(px: pd.DataFrame) -> dict | None:
    """합성 환노출 vs 실제 360750 (겹치는 기간): 연 수익 차이와 일별 상관."""
    if US_UNH_REAL not in px or UNH not in px:
        return None
    both = px[[UNH, US_UNH_REAL]].dropna()
    if len(both) < 250:
        return None
    r = both.pct_change().dropna()
    y = len(r) / 252
    ann = {c: float((both[c].iloc[-1] / both[c].iloc[0]) ** (1 / y) - 1) for c in both}
    return {"from": str(both.index[0].date()), "to": str(both.index[-1].date()),
            "cagr_synthetic": round(ann[UNH], 4), "cagr_real": round(ann[US_UNH_REAL], 4),
            "cagr_gap": round(ann[UNH] - ann[US_UNH_REAL], 4), "daily_corr": round(float(r.corr().iloc[0, 1]), 4)}


def backtest(px: pd.DataFrame, w_base: dict[str, float], start, end, cfg: dict | None = None,
             seed: float = 3_000_000) -> tuple[pd.Series, dict]:
    """월초 재조정(+사다리 단계가 바뀐 날). cfg가 있으면 낙폭 사다리를 건다. 반환: (일별 자산, 사다리 요약)."""
    from rl.shield.ladder import LadderState, exposure_cap, update_stage
    need = sorted(set(w_base) | ({CASH_ETF} if cfg else set()) | ({KR} if cfg else set()))
    p = px[need].dropna()
    t0 = int(p.index.searchsorted(pd.Timestamp(start)))
    t1 = int(p.index.searchsorted(pd.Timestamp(end), side="right")) - 1
    if t0 < 21:
        raise ValueError("이력 부족")
    cash, units, basis = float(seed), {}, {}
    eq: list[float] = []
    lad, hwm, stage_days = LadderState(), float(seed), {}

    def target(stage: int) -> dict[str, float]:
        w = dict(w_base)
        if cfg is None:
            return w
        cap = exposure_cap(stage, cfg)
        e = sum(v for k, v in w.items() if k in EQUITY)
        if e > cap + 1e-12:
            k = cap / e
            moved = 0.0
            for c in [c for c in w if c in EQUITY]:
                moved += w[c] * (1 - k)
                w[c] *= k
            w[CASH_ETF] = w.get(CASH_ETF, 0.0) + moved
        return w

    last_stage = 0
    for t in range(t0, t1 + 1):
        d = p.index[t]
        if t == t0 or d.month != p.index[t - 1].month or lad.stage != last_stage:
            last_stage = lad.stage
            w = target(lad.stage)
            val = {c: units.get(c, 0) * p[c].iloc[t] for c in units}
            e = cash + sum(val.values())
            tgt = {c: w.get(c, 0.0) * e for c in set(w) | set(units)}
            for c in list(units):                               # 매도 먼저
                sell = val[c] - tgt.get(c, 0.0)
                if sell > e * 1e-4:
                    frac = sell / val[c]
                    gain = sell - basis[c] * frac
                    tax = TAX * max(gain, 0.0) if c not in TAX_FREE else 0.0
                    cash += sell * (1 - COST) - tax
                    units[c] *= 1 - frac
                    basis[c] *= 1 - frac
            for c, v in tgt.items():                            # 매수
                buy = v - units.get(c, 0) * p[c].iloc[t]
                if buy > e * 1e-4:
                    buy = min(buy, cash / (1 + COST))
                    cash -= buy * (1 + COST)
                    units[c] = units.get(c, 0) + buy / p[c].iloc[t]
                    basis[c] = basis.get(c, 0) + buy
        e_t = cash + sum(units[c] * p[c].iloc[t] for c in units)
        eq.append(e_t)
        if cfg is not None:                                     # 장 마감 뒤 단계 갱신 → 다음 날 재조정
            hwm = max(hwm, e_t)
            expo = sum(units[c] * p[c].iloc[t] for c in units if c in EQUITY) / e_t if e_t > 0 else 0.0
            if len(eq) > 20:
                k20 = p[KR].iloc[t] / p[KR].iloc[t - 20] - 1
                ex20 = (e_t / eq[-21] - 1) - expo * k20
            else:
                ex20 = 0.0
            lad = update_stage(lad, e_t / hwm - 1, ex20, e_t, seed, cfg)
            stage_days[lad.stage] = stage_days.get(lad.stage, 0) + 1
    return pd.Series(eq, index=p.index[t0:t1 + 1]), {"stage_days": stage_days}


VARIANTS = {
    "A 30/30/40 환헤지": ({KR: .3, US_H: .3, BOND10: .4}, False),
    "B 30/30/40 환노출(합성)": ({KR: .3, UNH: .3, BOND10: .4}, False),
    "C 환헤지 + 사다리": ({KR: .3, US_H: .3, BOND10: .4}, True),
    "D 환노출 + 사다리": ({KR: .3, UNH: .3, BOND10: .4}, True),
    "참고 KODEX 200 보유": ({KR: 1.0}, False),
}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from rl.config import load_config
    from rl.paths import resolve_paths
    cfg = load_config()
    paths = resolve_paths(cfg)
    px = add_synthetic_unhedged(load_px(paths.data, end=END))
    chk = synthetic_check(load_px_with_real(paths.data, px))
    print("합성 환노출 점검(실제 360750과 겹치는 기간):", chk, flush=True)
    rows = []
    for name, (w, lad) in VARIANTS.items():
        for wn, (s, e) in WINDOWS.items():
            try:
                eq, info = backtest(px, w, s, e, cfg if lad else None)
            except (ValueError, KeyError):
                continue
            st = stats(eq)
            worst = eq.resample("YE").last().pct_change().min() if len(eq) > 500 else np.nan
            rows.append({"전략": name, "구간": wn, **{k: round(v * 100, 1) for k, v in st.items()},
                         "최악 연도": round(float(worst) * 100, 1) if np.isfinite(worst) else None,
                         "사다리 단계 일수": info["stage_days"] if lad else None})
    df = pd.DataFrame(rows)
    base = df[df["전략"] == "참고 KODEX 200 보유"].set_index("구간")["cagr"]
    df["KODEX200 대비"] = (df["cagr"] - df["구간"].map(base)).round(1)
    print(df.drop(columns=["사다리 단계 일수"]).to_string(index=False))
    out = paths.experiments / f"alloc_check_{datetime.now():%Y%m%d}.json"
    out.write_text(json.dumps({"synthetic_check": chk, "rows": rows}, ensure_ascii=False, indent=1, default=str), "utf-8")
    print("저장:", out)
    return 0


def load_px_with_real(data_dir, px: pd.DataFrame) -> pd.DataFrame:
    """합성 점검용: 실제 360750(2020-08~)을 붙인다. 연구 구간 끝(END)까지만."""
    real = load_px(data_dir, end=END, codes=[US_UNH_REAL])
    return px.join(real, how="left", rsuffix="_r") if US_UNH_REAL not in px else px


if __name__ == "__main__":
    sys.exit(main())
