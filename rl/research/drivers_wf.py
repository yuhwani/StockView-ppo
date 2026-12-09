"""걷기식 수익 요인 장부 (2026-11-19, 노트북 검토 — 목표 1순위 '수익 요인'과 '데이터가 쌓일수록 성장'을 잡음이 작은 신호 단계에서 잰다).

    backend\\venv-train\\Scripts\\python.exe -m rl.research.drivers_wf    # → experiments/drivers_wf_YYYYMMDD.json, drivers_wf_latest.md

rl.research.drivers(전체 2010-24로 IC)와 다른 점:
1) **학습 끝까지의 데이터만으로** 특성을 고르고 가중치를 정한다 (학습 끝 2012~2023 매년, 라벨 20일도 학습 끝 안에서 끝나야 함).
   → 검증 구간(2019-20·2023-24)·성장 곡선 시험 구간을 특성 선택에 쓰지 않는다 (drivers의 '최근 3년'은 2022-24 = 검증 구간과 겹침).
   고르는 규칙은 미리 고정: |IC t| ≥ 3, 같은 부호 연도 ≥ 70%, 비용 뺀 상위 20% 연 순수익 > 0 (그 학습 구간 안에서). 가중치 = 평균 IC.
2) 그 점수를 **다음 해부터 2024년까지 매년** 표본 밖에서 잰다: 순위 IC, 상위 20% − 후보 평균, 그리고 **상위 20%·상위 10종목 − KODEX 200**
   (목표의 기준. 후보 동일가중은 2019-20·2023-24 모두 KODEX 200보다 연 약 15%p 뒤져, '후보 평균 대비' 요인 수익이 KODEX 대비로 안 보였다).
3) 성장 판정 (rl.research.growth_stats): 같은 시험 연도에서 학습 끝이 늦을수록 좋아지나 — 연도 고정효과 기울기, 순열 p, 최소 검출 기울기.

가격: 종목 배당 포함(total_return, 2015년 이후만 — 그 전은 종목에 불리) vs KODEX 200 분배금 포함. 비용: 왕복 0.30% × 회전율.
최종 시험(2025~)은 쓰지 않는다. 판정은 2019-20·2023-24를 포함한 표본 밖 연도들이지만, 특성 선택은 각 학습 끝 안에서만 일어난다.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from rl.research.drivers import ROUND_TRIP, ic_rows, top_spread, tstat
from rl.research.growth_stats import judge

START, END = "2010-01-04", "2024-12-30"
H, STEP, Q, K = 20, 5, 0.2, 10
TRAIN_ENDS = list(range(2012, 2024))          # 학습 끝 = 그해 12-31
RULE = {"min_t": 3.0, "min_same_sign": 0.7, "min_net": 0.0}


def fold_weights(ic: dict[str, pd.Series], money: dict[str, dict], cutoff: pd.Timestamp) -> dict[str, float]:
    """cutoff(라벨이 끝나는 마지막 날)까지의 IC로 특성 고르기·가중치. ic: 특성 → 날짜별 IC(전체), money: 그 구간 top_spread 결과."""
    w = {}
    for f, s in ic.items():
        s = s[s.index <= cutoff]
        if len(s) < 100:
            continue
        t = tstat(s)
        yr = s.groupby(s.index.year).mean()
        sign = np.sign(s.mean())
        same = float((np.sign(yr) == sign).mean()) if len(yr) else 0.0
        net = money.get(f, {}).get("net_yr", float("nan"))
        if abs(t) >= RULE["min_t"] and same >= RULE["min_same_sign"] and np.isfinite(net) and net > RULE["min_net"]:
            w[f] = float(s.mean())
    return w


def composite(feats: dict[str, pd.DataFrame], w: dict[str, float], U: pd.DataFrame) -> pd.DataFrame:
    """그날 후보 안 순위(0~1) − 0.5에 가중치를 곱해 더한 점수. 결측은 중립(0)."""
    S = None
    for f, wt in w.items():
        r = feats[f].where(U).rank(axis=1, pct=True) - 0.5
        S = r.fillna(0.0) * wt if S is None else S + r.fillna(0.0) * wt
    return S.where(U) if S is not None else None


def top_vs_bench(X: pd.DataFrame, Y: pd.DataFrame, B: pd.Series, rows, q: float | None = None,
                 k: int | None = None) -> dict:
    """상위 q(또는 k종목) 동일가중 20일 수익 − KODEX 200 20일 수익, 20일마다 다시 뽑을 때 회전 비용 뺀 연 순수익과 t."""
    sp, turns, prev = [], [], None
    for t in rows[:: H // STEP]:
        x, y, b = X.iloc[t], Y.iloc[t], B.iloc[t]
        ok = x.notna() & y.notna()
        if ok.sum() < 50 or not np.isfinite(b):
            continue
        n = k if k else max(int(ok.sum() * q), 5)
        top = set(x[ok].nlargest(n).index)
        sp.append(float(y[list(top)].mean() - b))
        if prev is not None:
            turns.append(1 - len(top & prev) / len(top))
        prev = top
    if not sp:
        return {}
    per = 252 / H
    turn = float(np.mean(turns)) if turns else 1.0
    gross = float(np.mean(sp)) * per
    se = float(np.std(sp, ddof=1) / np.sqrt(len(sp))) * per if len(sp) > 1 else float("nan")
    return {"gross_yr": gross, "net_yr": gross - turn * ROUND_TRIP * per, "se_yr": se, "t": tstat(pd.Series(sp)),
            "turnover_per_rebal": turn, "n": len(sp)}


def run_wf(feats: dict[str, pd.DataFrame], U: pd.DataFrame, px: pd.DataFrame, bench_px: pd.Series,
           train_ends=TRAIN_ENDS, start=START, end=END) -> dict:
    """걷기식 전체. feats: 특성 → (날짜 × 종목) 값, U: 후보 여부, px: 종목 가격(총수익), bench_px: KODEX 200 가격(분배금 포함)."""
    dates = px.index
    fwd = (px.shift(-H) / px - 1).where(U)
    bfwd = bench_px.reindex(dates).shift(-H) / bench_px.reindex(dates) - 1
    lo = int(dates.searchsorted(pd.Timestamp(start)))
    hi = int(dates.searchsorted(pd.Timestamp(end), side="right")) - H - 1     # 라벨이 END 안에서 끝나게
    rows = list(range(lo, hi, STEP))
    # 특성별 IC(전체 행) 한 번만 — 학습 끝마다 잘라 쓴다
    ic = {f: ic_rows(X.where(U), fwd, rows) for f, X in feats.items()}
    folds, cells = {}, []
    for y in train_ends:
        cut_day = pd.Timestamp(f"{y}-12-31")
        cut_i = int(dates.searchsorted(cut_day, side="right")) - 1 - H                # 라벨 끝 ≤ 학습 끝
        if cut_i <= lo:
            continue
        cutoff = dates[cut_i]
        est_rows = [r for r in rows if r <= cut_i]
        money = {f: top_spread(X.where(U), fwd, est_rows, 1.0 if ic[f][ic[f].index <= cutoff].mean() >= 0 else -1.0)
                 for f, X in feats.items() if len(ic[f][ic[f].index <= cutoff]) >= 100}
        w = fold_weights(ic, money, cutoff)
        folds[y] = {"weights": {f: round(v, 4) for f, v in sorted(w.items(), key=lambda kv: -abs(kv[1]))},
                    "label_cutoff": str(cutoff.date())}
        S = composite(feats, w, U)
        if S is None:
            continue
        for ty in range(y + 1, int(end[:4]) + 1):
            tr_rows = [r for r in rows if dates[r].year == ty]
            if len(tr_rows) < 20:
                continue
            s_ic = ic_rows(S, fwd, tr_rows)
            res = {"ic": float(s_ic.mean()) if len(s_ic) else float("nan"), "ic_t": tstat(s_ic),
                   "vs_universe": top_spread(S, fwd, tr_rows, 1.0),
                   "vs_kodex_q20": top_vs_bench(S, fwd, bfwd, tr_rows, q=Q),
                   "vs_kodex_top10": top_vs_bench(S, fwd, bfwd, tr_rows, k=K)}
            cells.append({"train_end": y, "test_year": ty, **res})
    return {"folds": folds, "cells": cells}


def growth_tables(cells: list[dict]) -> dict:
    """지표별 성장 판정. 기대 크기(2년당): IC 0.01, 연 순수익 1%p."""
    out = {}
    def se_from_t(v, t):                                  # 칸 안 표준오차 = 값 / t (시험 연도 사이 수준 차이는 섞지 않는다)
        return abs(v / t) if v is not None and t is not None and np.isfinite(v) and np.isfinite(t) and t != 0 else None

    specs = {"ic": (lambda c: c["ic"], 0.01, lambda c: se_from_t(c["ic"], c["ic_t"])),
             "vs_universe_net": (lambda c: c["vs_universe"].get("net_yr"), 0.01,
                                 lambda c: se_from_t(c["vs_universe"].get("gross_yr"), c["vs_universe"].get("t"))),
             "vs_kodex_q20_net": (lambda c: c["vs_kodex_q20"].get("net_yr"), 0.01, lambda c: c["vs_kodex_q20"].get("se_yr")),
             "vs_kodex_top10_net": (lambda c: c["vs_kodex_top10"].get("net_yr"), 0.01,
                                    lambda c: c["vs_kodex_top10"].get("se_yr"))}
    for name, (get, plausible, se_get) in specs.items():
        cs = [(str(c["train_end"]), float(c["train_end"]), str(c["test_year"]), float(get(c)))
              for c in cells if get(c) is not None and np.isfinite(get(c))]
        if len(cs) < 3:
            continue
        ses = [s for s in (se_get(c) for c in cells) if s is not None and np.isfinite(s)]
        sd_cell = float(np.median(ses)) if ses else float(np.std([c[3] for c in cs]))
        # 모델(가중치 추정) 효과의 크기는 따로 모른다 → 0으로 둔 최소 검출 기울기는 '낙관적 하한'. 순열 p는 이 가정과 무관
        out[name] = judge(cs, sd_model=0.0, sd_cell=sd_cell, plausible=plausible)
    return out


def summary(cells: list[dict]) -> dict:
    """표본 밖 전체 평균 (모든 학습 끝·시험 연도)."""
    def avg(get):
        v = [get(c) for c in cells if get(c) is not None and np.isfinite(get(c))]
        return (float(np.mean(v)), len(v)) if v else (float("nan"), 0)
    return {"ic": avg(lambda c: c["ic"]), "vs_universe_net": avg(lambda c: c["vs_universe"].get("net_yr")),
            "vs_kodex_q20_net": avg(lambda c: c["vs_kodex_q20"].get("net_yr")),
            "vs_kodex_top10_net": avg(lambda c: c["vs_kodex_top10"].get("net_yr"))}


def to_md(out: dict) -> str:
    L = [f"# 걷기식 수익 요인 장부 ({out['at'][:10]}, 신호 {START}~{END}, 학습 끝 {out['train_ends'][0]}~{out['train_ends'][-1]}, 후보 {out.get('rank_by', 'tv20')} 상위 {out.get('top_n') or '전체'})", "",
         "특성 선택·가중치는 각 학습 끝까지의 데이터만. 시험은 다음 해부터 2024년까지 매년(표본 밖).", "",
         "## 표본 밖 평균", "", "| 지표 | 평균 | 칸 수 |", "|---|---|---|"]
    for k, (v, n) in out["summary"].items():
        L.append(f"| {k} | {v:+.4f} | {n} |")
    L += ["", "## 성장 판정 (같은 시험 연도에서 학습 끝이 늦을수록 좋아지나, 2년당)", "",
          "| 지표 | 기울기 | 순열 p | 최소 검출 | 판정 |", "|---|---|---|---|---|"]
    for k, g in out["growth"].items():
        sl = "—" if g["slope"] is None else f"{g['slope']:+.4f}"
        pp = "—" if g["perm_p"] is None else f"{g['perm_p']:.3f}"
        L.append(f"| {k} | {sl} | {pp} | {g['mde80']:.4f} | {g['verdict']} |")
    L += ["", "## 학습 끝별 고른 특성 (가중치 = 평균 IC)", ""]
    for y, f in out["folds"].items():
        L.append(f"- {y}: " + (", ".join(f"{k} {v:+.3f}" for k, v in f["weights"].items()) or "(없음)"))
    return "\n".join(L) + "\n"


def mcap_frame(data_dir, close_raw: pd.DataFrame, ret: pd.DataFrame) -> pd.DataFrame:
    """시점 기준 시가총액 (rl.data.panel.market_cap — 패널의 mcap과 같은 정의, 분할 반영)."""
    from rl.data.panel import market_cap
    return market_cap(pd.read_parquet(data_dir / "fundamentals" / "shares_div.parquet"), close_raw, ret)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    from rl.agent.obs import FEATSETS
    from rl.agent.ppo import EXTRA
    from rl.config import load_config
    from rl.env.portfolio import Panel
    from rl.paths import resolve_paths
    cfg = load_config()
    paths = resolve_paths(cfg)
    names = list(dict.fromkeys(FEATSETS["v1"] + FEATSETS["v2"] + FEATSETS["v3"]))
    panel = Panel.load(paths.data / "panel", extra=tuple(dict.fromkeys(EXTRA + tuple(names))), total_return=True)
    etf = cfg["assets"]["kospi200_etf"]
    U = panel.f["universe"].fillna(False).astype(bool)
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--top-n", type=int, default=0, help="후보를 그날 상위 N으로 (0 = 전체 유니버스)")
    ap.add_argument("--rank-by", default="tv20", choices=["tv20", "mcap"],
                    help="상위 N 기준: tv20 = 20일 거래대금, mcap = 시가총액(DART 보통주 수 × 종가, 공시일 다음 날부터, 2016~)")
    a = ap.parse_args()
    tag, train_ends = "", TRAIN_ENDS
    if a.top_n:                                        # 시점 기준 순위 — 미래 정보 없음
        base = panel.f["tv20_krw"] if a.rank_by == "tv20" else mcap_frame(paths.data, panel.f["close_raw"], panel.f["ret"])
        rk = base.where(U).rank(axis=1, ascending=False, method="first")
        U = U & (rk <= a.top_n)
        tag = f"_top{a.top_n}" if a.rank_by == "tv20" else f"_mcap{a.top_n}"
        if a.rank_by == "mcap":                        # 주식 수 자료 2015 사업연도(2016-03 공시)부터 → 학습 끝 2018~
            train_ends = [y for y in TRAIN_ENDS if y >= 2018]
    px = panel.f["px"]
    feats = {f: panel.f[f] for f in names if f in panel.f}
    res = run_wf(feats, U, px, px[etf], train_ends=train_ends)
    out = {"at": datetime.now().isoformat(timespec="seconds"), "top_n": a.top_n, "rank_by": a.rank_by, "rule": RULE,
           "train_ends": train_ends, **res,
           "summary": summary(res["cells"]), "growth": growth_tables(res["cells"])}
    f = paths.experiments / f"drivers_wf{tag}_{datetime.now():%Y%m%d}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    (paths.experiments / f"drivers_wf{tag}_latest.md").write_text(to_md(out), "utf-8")
    print(to_md(out))
    print("저장:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
