"""r6 메커니즘 확인 (docs/verify/16 4절, 17 2-1의 사전 기록 지표) — 성과가 아니라 '보상이 목표와 맞게 바뀌었나'.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.r6_check     # → experiments/r6_check_YYYYMMDD.json

같은 구간·시드 금액에서 r5_l0 가족(바탕)과 r6 가족의 best.pt를 재생해 비교한다(재학습 없음, 2025~ 잠금).
- κ 벌점(연): 예전 방식(all) / r6 방식(safety) — 사전 기록: r6는 safety 연 1% 이하
- 못 사서 뺀 비중: 결정일마다 정책이 고른 미보유 종목 중 환경이 ETF로 돌린 몫
- 보상 ↔ 초과 상관: 결정 구간(5일)마다 보상 합과 KODEX 대비 초과 로그수익의 순위 상관 — 사전 기록: r6 > r5
- 고가 종목 비중: 종목 몫 중 1주 가격이 그날 후보 상위 20%인 종목 — 사전 기록: r6 > r5 (비싼 종목 회피가 줄었나)
- 베타: 일별 수익을 KODEX 200에 회귀 (profit_decomp.decomp)
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from rl.common import CASH, SPECIAL
from rl.config import load_config
from rl.env.portfolio import PortfolioEnv
from rl.paths import resolve_paths
from rl.research.profit_decomp import decomp, load_rl

FAMILIES = {"r5_l0": ["r5_l0", "r5_l0_s1", "r5_l0_s2"], "r6": ["r6", "r6_s1", "r6_s2", "r6_s3", "r6_s4"],
            "r7": ["r7", "r7_s1", "r7_s2", "r7_s3", "r7_s4"],   # r7: 최소 1주(B)는 정책(build_net)이 적용
            "r8": ["r8", "r8_s1", "r8_s2", "r8_s3"],   # r8: KODEX 200 코어 + 기울이기
            "r9": ["r9", "r9_s1", "r9_s2", "r9_s3", "r9_s4"],   # r9: + 단기채·현금 ≤ 5%, down-rel
            "r10": ["r10", "r10_s1", "r10_s2", "r10_s3", "r10_s4"],   # r10: + 후보 시총 상위 200
            "r11": ["r11", "r11_s1", "r11_s2", "r11_s3", "r11_s4"]}   # r11: r9 + 트레일링 손절 끔
WINDOWS = {"2015-16(학습)": ("2015-01-02", "2016-12-29"), "2021-22(학습)": ("2021-01-04", "2022-12-29"),
           "2023-24(검증)": ("2023-01-02", "2024-12-30")}
SEEDS = (1_000_000, 3_000_000, 5_000_000)


def rollout(panel, pol, args, cfg, seed, s, e) -> dict:
    env = PortfolioEnv(panel, cfg, seed_krw=seed, lambda_down=0.0, etf_max=args.get("etf_max"),
                       reward_bench="kodex200", kappa_mode="all")
    env.reset(s, e)
    every = int(args.get("decide_every", 5))
    i = 0
    l1_all = l1_safe = 0.0
    dropped = picked = hi_w = st_w = 0.0
    seg_r, seg_x, cur_r, cur_x = [], [], 0.0, 0.0
    rows = []
    while not env.done:
        due = i % every == 0
        i += 1
        if due:
            if i > 1:
                seg_r.append(cur_r); seg_x.append(cur_x); cur_r = cur_x = 0.0
            w = pol(env.view, env)
            tot = sum(max(float(v), 0.0) for v in w.values()) or 1.0
            env.state.dec_cash = float(w.get(CASH, 0.0)) / tot
            held = set(env.state.hold)
            t = env.state.t
            uni = list(env.view.universe())
            px_all = np.array([env.p.at("close_raw", t, c) for c in uni], float)
            hi_cut = np.nanpercentile(px_all, 80) if len(px_all) else np.inf
            info = env.step(w, hold=False)
            for k, v in w.items():
                if k in SPECIAL or v <= 0:
                    continue
                wk = float(v) / tot
                st_w += wk
                if env.p.at("close_raw", t, k) >= hi_cut:
                    hi_w += wk
                if k not in held:
                    picked += wk
                    if info.weights.get(k, 0.0) <= 1e-9:
                        dropped += wk
            l1_safe += env._l1_safe
        else:
            info = env.step(env.hold_target(), hold=True)
            l1_safe += env._l1_safe
        l1_all += info.shield_l1
        x = math.log(1 + info.ret) - math.log(1 + info.bench_ret)
        cur_x += x
        cur_r += x - 0.01 * info.shield_l1                       # 예전 보상(λ 0)의 결정 구간 합
        rows.append({"ret": info.ret, "bench_ret": info.bench_ret})
    yrs = len(rows) / 252
    kappa = float(cfg["upper"]["reward"]["kappa_shield"])
    rc = pd.Series(seg_r).rank().corr(pd.Series(seg_x).rank()) if len(seg_r) > 3 else float("nan")
    d = decomp(pd.DataFrame(rows))
    return {"kappa_all_yr": kappa * l1_all / yrs, "kappa_safe_yr": kappa * l1_safe / yrs,
            "dropped_share": dropped / picked if picked else 0.0, "hi_price_share": hi_w / st_w if st_w else 0.0,
            "reward_excess_rankcorr_old": float(rc), "excess_log_yr": float(sum(seg_x) + cur_x) / yrs, "beta": d["beta"]}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    cache: dict = {}
    out = []
    for fam, runs in FAMILIES.items():
        for run in runs:
            try:
                panel, pol, args = load_rl(paths, cache, run)
            except FileNotFoundError:
                continue
            for wn, (s, e) in WINDOWS.items():
                ms = [rollout(panel, pol, args, cfg, seed, s, e) for seed in SEEDS]
                row = {"가족": fam, "run": run, "구간": wn, **{k: float(np.mean([m[k] for m in ms])) for k in ms[0]}}
                out.append(row)
                print(f"{fam:<6} {run:<9} {wn:<14} κ(예전) {row['kappa_all_yr']:.3f} κ(r6) {row['kappa_safe_yr']:.3f} "
                      f"못 사서 뺌 {row['dropped_share']:.0%} 고가 비중 {row['hi_price_share']:.0%} "
                      f"초과 {row['excess_log_yr']:+.3f} 베타 {row['beta']:.2f}", flush=True)
    df = pd.DataFrame(out)
    if len(df):
        print("\n가족 평균:\n" + df.groupby(["가족", "구간"]).mean(numeric_only=True).round(3).to_string())
    f = paths.experiments / f"r6_check_{datetime.now():%Y%m%d}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("저장:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
