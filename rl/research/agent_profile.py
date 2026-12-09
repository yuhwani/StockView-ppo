"""RL 정책 행동 분석 — 무엇을, 얼마짜리를, 몇 주, 얼마나 몰아서 사는지 + 무엇을 보고 고르는지.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.agent_profile --run v1 --ckpt best --seed 3000000

검증 구간(2023-24)만 본다(2025~ 잠금). 결과는 표준 출력 + experiments/profile_{run}_{ckpt}_{seed}.json
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

import numpy as np
import pandas as pd
import torch

from rl.agent.net import UpperNet

from rl.agent.prior import build_net
from rl.agent.obs import N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, VAL, AgentPolicy
from rl.config import load_config
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths


class Recorder(AgentPolicy):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.rec = []

    def __call__(self, view, env):
        o = self.b.build(env)
        w = super().__call__(view, env)
        idx = {c: i for i, c in enumerate(o.codes)}
        picks = [c for c in w if c in idx and w[c] > 1e-4]
        self.rec.append({"date": str(view.date.date()), "w": w, "picks": picks,
                         "ranks": {c: o.X[idx[c], :-1].tolist() for c in picks},
                         "cand_px": [env.p.at("close_raw", env.state.t, c) for c in o.codes]})
        return w


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="v1")
    ap.add_argument("--ckpt", default="best", choices=["best", "last"])
    ap.add_argument("--seed", type=float, default=3_000_000)
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg)
    ck = torch.load(paths.models / "upper_ppo" / a.run / f"{a.ckpt}.pt", map_location="cpu")
    args = ck["args"]
    panel = Panel.load(paths.data / "panel", extra=EXTRA)
    b = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
    net = build_net(b, args)
    net.load_state_dict(ck["net"])
    net.eval()
    pol = Recorder(net, b, args["K"], args["n_max"] + 16, "cpu")
    env = PortfolioEnv(panel, cfg, seed_krw=a.seed)
    holds = []

    def tracking_policy(view, e):
        return pol(view, e)
    df = run(env, tracking_policy, VAL[0], VAL[1], rebalance=args.get("decide_every", 5))
    m = metrics(df)
    # 보유 상태는 매 결정 직후가 아니라 결정 다음 날 기준으로 다시 돌려 재구성 (간단히: 결정 기록 비중 사용)
    lst = pd.read_parquet(paths.data / "meta" / "listing.parquet").set_index("Code")
    sector = lst["Sector"].to_dict()
    name = lst["Name"].to_dict()
    from rl.agent.obs import FEATSETS
    feats = FEATSETS[args.get("feats", "v1")]
    stock_w, top_w, n_picks, prices, cand_px, sectors, all_picks, rank_rows = [], [], [], [], [], Counter(), Counter(), []
    for r in pol.rec:
        sw = {c: v for c, v in r["w"].items() if c in r["ranks"]}
        stock_w.append(sum(sw.values()))
        top_w.append(max(sw.values()) if sw else 0.0)
        n_picks.append(len(sw))
        t = panel.dates.searchsorted(pd.Timestamp(r["date"]))
        for c in sw:
            prices.append(panel.at("close_raw", t, c))
            sectors[sector.get(c, "?")] += 1
            all_picks[c] += 1
            rank_rows.append(r["ranks"][c])
        cand_px += [p for p in r["cand_px"] if np.isfinite(p)]
    eq = a.seed * 1.0
    prices = np.array(prices)
    shares = (eq * np.array([w for r in pol.rec for c, w in r["w"].items() if c in r["ranks"]]) / prices) if len(prices) else []
    prof = np.nanmean(np.array(rank_rows), axis=0) if rank_rows else []
    out = {
        "model": f"{a.run}@{a.ckpt} u{ck.get('update')}", "seed": a.seed, "period": VAL,
        "perf": {k: round(float(m[k]), 4) for k in ("cagr", "excess", "vol", "mdd", "bench_cagr", "bench_vol", "bench_mdd",
                                                    "turnover_yr", "cost_yr", "stops_yr", "avg_stocks")},
        "decisions": len(pol.rec),
        "target_stock_weight_mean": round(float(np.mean(stock_w)), 4),
        "target_n_stocks_mean": round(float(np.mean(n_picks)), 2),
        "target_max_single_weight": round(float(np.max(top_w)), 4),
        "target_max_single_weight_mean": round(float(np.mean(top_w)), 4),
        "pick_price_median": float(np.median(prices)) if len(prices) else None,
        "candidate_price_median": float(np.median(cand_px)) if cand_px else None,
        "pick_price_quartiles": [float(x) for x in np.percentile(prices, [25, 75])] if len(prices) else None,
        "candidate_price_quartiles": [float(x) for x in np.percentile(cand_px, [25, 75])] if cand_px else None,
        "pick_under_5000_share": float(np.mean(prices < 5000)) if len(prices) else None,
        "candidate_under_5000_share": float(np.mean(np.array(cand_px) < 5000)) if cand_px else None,
        "target_shares_median": float(np.median(shares)) if len(shares) else None,
        "distinct_stocks": len(all_picks),
        "most_picked": [(c, name.get(c, "?"), n) for c, n in all_picks.most_common(10)],
        "sectors_top": sectors.most_common(6),
        "feature_rank_of_picks": {f: round(float(v), 3) for f, v in zip(feats, prof)},
    }
    f = paths.experiments / f"profile_{a.run}_{a.ckpt}_{int(a.seed)}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
