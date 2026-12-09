"""1단계 검증: 목표·성공 기준 (VERIFICATION_PLAN 1단계). 검증 구간(~2024)만, 2025~ 잠금.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.verify.s1_objectives

출력: experiments/verify_s1.json + 표준 출력(문서 docs/verify/01_objectives.md에 옮김)
1) 비교 기준별 연수익 (KS200 가격지수 / KODEX200 원주가 / KODEX200 수정가=총수익 / 환경 'ETF만')
2) 확장 지표(정보비율·Sortino·최장 회복·월 승률·CVaR5) — 운용 모델 vs ETF만, 기준 = KODEX200 총수익
3) 검정력: t = IR × √년수, t=2에 필요한 연수
4) 소액 계좌: 시드별 종목당 목표 금액과 1주로 살 수 있는 후보 비율
"""
from __future__ import annotations

import json
import math
import sys

import numpy as np
import pandas as pd
import torch

from rl.agent.net import UpperNet

from rl.agent.prior import build_net
from rl.agent.obs import N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, VAL, AgentPolicy
from rl.agent.select import load_live
from rl.config import load_config
from rl.env import policies as pol
from rl.env.portfolio import Panel, PortfolioEnv, run
from rl.paths import resolve_paths

WINDOWS = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
SEEDS = (1_000_000, 3_000_000, 5_000_000)


def ext_metrics(r: pd.Series, b: pd.Series) -> dict:
    """r: 일 수익, b: 같은 날 기준(KODEX200 총수익) 일 수익."""
    yrs = len(r) / 252
    eq, be = (1 + r).cumprod(), (1 + b).cumprod()
    cagr = eq.iloc[-1] ** (1 / yrs) - 1
    bc = be.iloc[-1] ** (1 / yrs) - 1
    ex = r - b
    te = ex.std() * math.sqrt(252)
    ir = (ex.mean() * 252) / te if te > 0 else float("nan")
    dd = eq / eq.cummax() - 1
    under = (dd < 0).astype(int)
    runs = under.groupby((under == 0).cumsum()).sum()
    down = r[r < 0].std() * math.sqrt(252)
    m = (1 + r).resample("ME").prod() - 1
    mb = (1 + b).resample("ME").prod() - 1
    q = r.quantile(0.05)
    return {"cagr": cagr, "bench_cagr": bc, "excess": cagr - bc, "te": te, "ir": ir,
            "vol": r.std() * math.sqrt(252), "bench_vol": b.std() * math.sqrt(252),
            "mdd": dd.min(), "bench_mdd": (be / be.cummax() - 1).min(),
            "longest_underwater_days": int(runs.max()) if len(runs) else 0,
            "sortino": (r.mean() * 252) / down if down > 0 else float("nan"),
            "monthly_win_vs_bench": float((m > mb).mean()), "cvar5": float(r[r <= q].mean())}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    panel = Panel.load(paths.data / "panel", extra=EXTRA)
    out: dict = {}

    # 1) 비교 기준
    d = pd.read_parquet(paths.data / "daily" / "069500.parquet")
    kodex_tr = pd.to_numeric(d["adj_close"]).astype(float)
    kodex_px = pd.to_numeric(d["close"]).astype(float)
    ks200 = panel.market["kospi200"].astype(float)
    bench = {}
    for name, (a, z) in WINDOWS.items():
        n = len(ks200.loc[a:z]) / 252
        f = lambda s: (s.loc[a:z].dropna().iloc[-1] / s.loc[a:z].dropna().iloc[0]) ** (1 / n) - 1
        env = PortfolioEnv(panel, cfg, seed_krw=3_000_000)
        etf = run(env, pol.etf_only, a, z, rebalance=5)
        eq = (1 + etf["ret"]).cumprod()
        bench[name] = {"ks200_price": f(ks200), "kodex_raw": f(kodex_px), "kodex_tr": f(kodex_tr),
                       "env_etf_only": eq.iloc[-1] ** (1 / (len(etf) / 252)) - 1}
    out["benchmarks"] = bench

    # 2) 확장 지표 — 운용 모델 vs ETF만 (기준 KODEX200 총수익)
    live = load_live(paths.models)
    ck, meta = live
    args = ck["args"]
    b = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
    net = build_net(b, args)
    net.load_state_dict(ck["net"])
    net.eval()
    agent = AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu")
    tr_ret = kodex_tr.pct_change()
    res = {}
    for name, (a, z) in WINDOWS.items():
        for seed in SEEDS:
            for tag, p, emax in (("rl", agent, args.get("etf_max")), ("etf_only", pol.etf_only, None)):
                env = PortfolioEnv(panel, cfg, seed_krw=seed, etf_max=emax)
                df = run(env, p, a, z, rebalance=args.get("decide_every", 5))
                bb = tr_ret.reindex(df.index).fillna(0.0)
                res[f"{name}|{seed // 10000}만|{tag}"] = {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                                                       for k, v in ext_metrics(df["ret"], bb).items()}
    out["model"] = meta["model"]
    out["ext"] = res

    # 3) 검정력
    irs = [v["ir"] for k, v in res.items() if k.endswith("|rl") and np.isfinite(v["ir"])]
    tes = [v["te"] for k, v in res.items() if k.endswith("|rl")]
    ir_m, te_m = float(np.mean(irs)), float(np.mean(tes))
    out["power"] = {"ir_mean": ir_m, "te_mean": te_m,
                    "t_2y": ir_m * math.sqrt(2), "years_for_t2": (2 / ir_m) ** 2 if ir_m > 0 else None,
                    "design_example": {"excess": 0.03, "te": 0.08, "t_2y": 0.03 / 0.08 * math.sqrt(2),
                                       "years_for_t2": (2 / (0.03 / 0.08)) ** 2}}

    # 4) 소액 계좌
    t = panel.dates.searchsorted(pd.Timestamp("2024-12-30"))
    uni = panel.f["universe"].iloc[t]
    px = panel.f["close_raw"].iloc[t][uni.fillna(False).astype(bool)].dropna()
    acct = {}
    for seed in SEEDS:
        per = seed * 0.70 / args["K"]                    # ETF 상한 30% → 종목 몫 70%를 K개로
        acct[f"{seed // 10000}만"] = {"per_stock_target": per, "candidates": int(len(px)),
                                     "buyable_1share": float((px <= per).mean()),
                                     "buyable_min_order": float(((per // px) * px >= 50_000).mean())}
    out["small_account"] = acct
    f = paths.experiments / "verify_s1.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
