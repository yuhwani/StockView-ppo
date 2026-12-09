"""수익성 분해 (2026-11-18): 왜 KODEX 200을 못 이기나 — 노출(베타)·종목 선택(알파)·비용·사다리로 나눈다.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.profit_decomp   # → experiments/profit_decomp_YYYYMMDD.json

방법 (검증 2구간, 시드 3백만, 고친 환경(B1) 그대로, 2025~ 잠금)
- 일별 수익 r = a + b·r_KODEX + e 로 회귀 (KODEX 200 총수익 = metrics bench).
  연 수익 ≈ 노출 몫(b × 기준) + 현금 몫 + 알파(a×252) — 알파가 '종목 선택이 더한 것(비용 후)'.
- 비용 전 알파 = 알파 + 연 비용(cost_yr). 비용 전에도 알파가 0 근처면 신호 자체가 약한 것, 비용 전엔 +인데 비용 후 0이면 회전율 문제.
- 사다리 몫 = 같은 정책을 사다리만 끈 환경에서 돌린 연 수익 차이 (재학습 없음 — RL은 사다리 전제로 학습돼 참고만).
"""
from __future__ import annotations

import copy
import json
import sys
from datetime import datetime

import numpy as np
import torch

from rl.agent.obs import ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, VAL, AgentPolicy
from rl.agent.prior import PriorPolicy, build_net
from rl.config import load_config
from rl.env import policies as pol
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths
from rl.research.ladder_check import ladder_off

WINDOWS = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
SEED = 3_000_000
RL_RUNS = ("r2_l0", "r4_l0", "r4_l03", "r4_l0_s1", "r5_l0", "r5_l01", "r5_l03", "r5v3_l01", "r6", "r6_s1", "r6_s2", "r6_s3", "r6_s4", "r7", "r7_s1", "r7_s2", "r7_s3", "r7_s4", "r8", "r8_s1", "r8_s2", "r8_s3", "r9", "r9_s1", "r9_s2", "r9_s3", "r9_s4", "r10", "r10_s1", "r10_s2", "r10_s3", "r10_s4", "r11", "r11_s1", "r11_s2", "r11_s3", "r11_s4")   # 운용 + r4 상위 + r5(best.pt 생기면)


def decomp(df) -> dict:
    r = df["ret"].to_numpy()
    k = df["bench_ret"].to_numpy()
    ok = np.isfinite(r) & np.isfinite(k)
    r, k = r[ok], k[ok]
    b, a = np.polyfit(k, r, 1)
    resid = r - (a + b * k)
    te = resid.std() * 252 ** .5
    return {"beta": float(b), "alpha_yr": float(a * 252), "resid_vol": float(te),
            "alpha_t": float(a * 252 / te * (len(r) / 252) ** .5) if te > 0 else 0.0,
            "corr": float(np.corrcoef(r, k)[0, 1])}


def load_rl(paths, panel_cache, name):
    ck = torch.load(paths.models / "upper_ppo" / name / "best.pt", map_location="cpu")
    args = ck["args"]
    tr = bool(args.get("total_return", 0))
    if tr not in panel_cache:
        panel_cache[tr] = Panel.load(paths.data / "panel", extra=EXTRA, total_return=tr)
    panel = panel_cache[tr]
    b = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
    net = build_net(b, args)
    net.load_state_dict(ck["net"])
    net.eval()
    return panel, AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu"), args


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    cache: dict = {}
    base_panel = Panel.load(paths.data / "panel", extra=EXTRA)
    cache[False] = base_panel
    b3 = ObsBuilder(base_panel, n_max=200, feats="v3")
    b1 = ObsBuilder(base_panel, n_max=200, feats="v1")
    rules = {"KODEX200(환경·사다리)": (base_panel, lambda: pol.etf_only, 5, None),
             "팩터 10종목 v1 (20일)": (base_panel, lambda: PriorPolicy(b1, K=10, stock_w=0.99), 20, None),
             "팩터 10종목 v3 (20일)": (base_panel, lambda: PriorPolicy(b3, K=10, stock_w=0.99), 20, None)}
    for name in RL_RUNS:
        try:
            panel, p, args = load_rl(paths, cache, name)
        except FileNotFoundError:
            continue
        rules[f"RL {name}"] = (panel, (lambda p=p: p), args.get("decide_every", 5), args.get("etf_max"))
    rows = []
    for wn, (s, e) in WINDOWS.items():
        for name, (panel, mk, every, emax) in rules.items():
            df = run(PortfolioEnv(panel, cfg, seed_krw=SEED, etf_max=emax), mk(), s, e, rebalance=every)
            m = metrics(df)
            d = decomp(df)
            m2 = metrics(run(PortfolioEnv(panel, ladder_off(cfg), seed_krw=SEED, etf_max=emax), mk(), s, e, rebalance=every))
            row = {"구간": wn, "전략": name, "cagr": float(m["cagr"]), "bench": float(m["bench_cagr"]),
                   "excess": float(m["excess"]), "cost_yr": float(m["cost_yr"]), "turnover_yr": float(m["turnover_yr"]),
                   "stops_yr": float(m["stops_yr"]), **d, "alpha_pre_cost": d["alpha_yr"] + float(m["cost_yr"]),
                   "ladder_effect": float(m["cagr"]) - float(m2["cagr"])}
            rows.append(row)
            print(f"{wn} {name:<22} 연 {row['cagr']:+.1%} (기준 {row['bench']:+.1%}) 베타 {d['beta']:.2f} "
                  f"알파 {d['alpha_yr']:+.1%} (t {d['alpha_t']:+.1f}) 비용 전 알파 {row['alpha_pre_cost']:+.1%} "
                  f"비용 {row['cost_yr']:.1%} 회전 {row['turnover_yr']:.0f} 사다리 {row['ladder_effect']:+.1%}", flush=True)
    out = paths.experiments / f"profit_decomp_{datetime.now():%Y%m%d}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")
    print("저장:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
