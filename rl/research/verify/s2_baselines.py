"""2단계 검증: RL이 단순한 방법보다 나은가 (VERIFICATION_PLAN 2단계). 검증 2구간만, 2025~ 잠금.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.verify.s2_baselines [--draws 100]

모든 전략을 **같은 환경·비용·1주 단위·방패**로, 같은 구조(종목 5개 × 14% + KODEX 200 29% + 현금 1%, 5거래일마다 결정)로 돌린다.
기준 = KODEX 200 총수익 그냥 보유(metrics의 bench). 보조 = 후보 동일비중(마찰 없는 참고 지수)·무작위 5종목 분포.

전략
- etf_only: 같은 환경의 KODEX 200만 (사다리 포함)
- random5: 후보(거래대금 상위 200) 중 무작위 5종목, 20거래일마다 다시 뽑음 — draws회 분포
- lowvol5 / mom_lowvol5 (+큰손 참여 하위 30% 제외): 단순 요인 규칙
- lgbm5: 지도학습 — 같은 특성 23개(순위) → 다음 20거래일 수익의 후보 내 순위. 학습 = RL과 같은 구간(2010~2022, 2019-20 제외,
         검증 구간 앞 20거래일도 제외해 라벨 겹침 방지). 매 결정마다 예측 상위 5종목
- prior5_v1 / prior5_v3: 팩터 기본 점수(rl.agent.prior, 2010-18 IC 가중) 상위 5종목 — 방법 B의 'RL 보정 없음'.
  v3는 재무·공시 포함. RL(기본 점수 + 보정)이 이것보다 나은지가 RL이 더한 가치 (2026-11-12)
- rl: 운용 고정 모델
출력: experiments/verify_s2.json
"""
from __future__ import annotations

import argparse
import json
import random
import sys

import numpy as np
import pandas as pd
import torch

from rl.agent.net import UpperNet

from rl.agent.prior import PriorPolicy, build_net
from rl.agent.obs import N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, TRAIN, VAL, AgentPolicy
from rl.agent.select import load_live
from rl.common import CASH, ETF
from rl.config import load_config
from rl.env import policies as pol
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths

WINDOWS = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
SEEDS = (1_000_000, 3_000_000, 5_000_000)
K, STOCK_W, EVERY = 5, 0.70, 5


def sleeve(codes) -> dict:
    w = {c: STOCK_W / len(codes) for c in codes} if len(codes) else {}
    w[CASH] = 0.01
    w[ETF] = 1.0 - 0.01 - sum(v for k, v in w.items() if k != CASH)
    return w


class RandomPolicy:
    def __init__(self, builder: ObsBuilder, seed: int, hold: int = 20):
        self.b, self.rng, self.hold, self.last, self.picks = builder, random.Random(seed), hold, -10**9, []
        self.__name__ = "random5"

    def __call__(self, view, env):
        if view.t - self.last >= self.hold or not self.picks:
            cands = [env.p.codes[i] for i in self.b.order[view.t]]
            self.picks = self.rng.sample(cands, min(K, len(cands)))
            self.last = view.t
        return sleeve(self.picks)


class RankModelPolicy:
    """지도학습 순위 모델 (LightGBM)."""

    def __init__(self, builder: ObsBuilder, model):
        self.b, self.m = builder, model
        self.__name__ = "lgbm5"

    def __call__(self, view, env):
        idx = list(self.b.order[view.t])
        if not idx:
            return sleeve([])
        X = np.nan_to_num(self.b.R[view.t, idx, :], nan=0.5)
        top = np.argsort(-self.m.predict(X))[:K]
        return sleeve([env.p.codes[idx[i]] for i in top])


def train_rank_model(panel: Panel, b: ObsBuilder, horizon: int = 20, step: int = 5):
    import lightgbm as lgb
    px = panel.a["px"]
    dates = panel.dates
    lo = dates.searchsorted(np.datetime64(TRAIN[0]))
    hi = dates.searchsorted(np.datetime64(TRAIN[1]), side="right") - horizon - 1
    blocked = [(dates.searchsorted(np.datetime64(w[0])) - horizon, dates.searchsorted(np.datetime64(w[1]), side="right"))
               for w in WINDOWS.values()]
    Xs, ys = [], []
    for t in range(lo, hi, step):
        if any(b0 <= t < b1 for b0, b1 in blocked):
            continue
        idx = list(b.order[t])
        if len(idx) < 20:
            continue
        fwd = px[t + horizon, idx] / px[t, idx] - 1
        ok = np.isfinite(fwd)
        if ok.sum() < 20:
            continue
        r = pd.Series(fwd[ok]).rank(pct=True).to_numpy()            # 후보 내 순위 (시장 전체 등락 제거)
        Xs.append(np.nan_to_num(b.R[t, np.array(idx)[ok], :], nan=0.5))
        ys.append(r)
    X, y = np.vstack(Xs), np.concatenate(ys)
    params = {"objective": "regression", "learning_rate": 0.03, "num_leaves": 15, "min_data_in_leaf": 200,
              "bagging_fraction": 0.8, "bagging_freq": 1, "feature_fraction": 0.8, "verbose": -1, "seed": 0}
    model = lgb.train(params, lgb.Dataset(X, y), num_boost_round=300)       # Booster.predict(X)
    return model, {"rows": int(len(y)), "days": len(ys)}


def universe_ew(panel: Panel, a: str, z: str) -> float:
    """후보 동일비중(매일 재조정, 비용·1주 단위 없음) 연수익 — 참고 지수."""
    r = panel.f["ret"].loc[a:z]
    u = panel.f["universe"].shift(1).loc[a:z].fillna(False).astype(bool)
    d = r.where(u).mean(axis=1).fillna(0.0)
    return float((1 + d).prod() ** (252 / len(d)) - 1)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--draws", type=int, default=100)
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg)
    ck, meta = load_live(paths.models)
    args = ck["args"]
    # 운용 모델이 학습한 가격 기준(종목 배당 포함 여부)으로 모든 전략을 같은 패널에서 비교 (2026-11-18 B4)
    tr = bool(args.get("total_return", 0))
    panel = Panel.load(paths.data / "panel", extra=EXTRA, total_return=tr)
    b = ObsBuilder(panel, n_max=200, feats="v1")
    model, info = train_rank_model(panel, b)
    print("지도학습 학습 표본", info, "· 종목 배당 포함" if tr else "· 종목 배당 없음", flush=True)

    rb = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
    net = build_net(rb, args)
    net.load_state_dict(ck["net"])
    net.eval()
    rl = AgentPolicy(net, rb, args["K"], args["n_max"] + 16, "cpu")

    fixed = {"etf_only": (pol.etf_only, None), "lowvol5": (pol.make("lowvol", n=K, stock_w=STOCK_W), None),
             "lowvol5_part30": (pol.make("lowvol", n=K, stock_w=STOCK_W, part_floor=0.3), None),
             "mom_lowvol5_part30": (pol.make("mom_lowvol", n=K, stock_w=STOCK_W, part_floor=0.3), None),
             "lgbm5": (RankModelPolicy(b, model), None),
             "prior5_v1": (PriorPolicy(ObsBuilder(panel, n_max=200, feats="v1"), K=K, stock_w=STOCK_W), None),
             "prior5_v3": (PriorPolicy(ObsBuilder(panel, n_max=200, feats="v3"), K=K, stock_w=STOCK_W), None),
             "rl": (rl, args.get("etf_max"))}
    keep = ("cagr", "excess", "bench_cagr", "vol", "bench_vol", "mdd", "bench_mdd", "risk_ok", "turnover_yr",
            "cost_yr", "stops_yr", "avg_stocks")
    out = {"model": meta["model"], "total_return": tr, "lgbm": info, "windows": {}}
    for wname, (s, e) in WINDOWS.items():
        wout = {"universe_ew_cagr": universe_ew(panel, s, e)}
        for seed in SEEDS:
            row = {}
            for name, (p, emax) in fixed.items():
                env = PortfolioEnv(panel, cfg, seed_krw=seed, etf_max=emax)
                m = metrics(run(env, p, s, e, rebalance=EVERY))
                row[name] = {k: (bool(m[k]) if k == "risk_ok" else round(float(m[k]), 4)) for k in keep}
            rnd = []
            for d in range(a.draws):
                env = PortfolioEnv(panel, cfg, seed_krw=seed)
                m = metrics(run(env, RandomPolicy(b, 1000 + d), s, e, rebalance=EVERY))
                rnd.append((float(m["cagr"]), float(m["vol"]), float(m["mdd"])))
            arr = np.array(rnd)
            row["random5"] = {"cagr_p10": float(np.percentile(arr[:, 0], 10)), "cagr_p50": float(np.median(arr[:, 0])),
                              "cagr_p90": float(np.percentile(arr[:, 0], 90)), "vol_p50": float(np.median(arr[:, 1])),
                              "mdd_p50": float(np.median(arr[:, 2]))}
            for name in fixed:
                row[name]["random_pct"] = float((arr[:, 0] < row[name]["cagr"]).mean())   # 무작위 분포에서 위치
            wout[f"{seed // 10000}만"] = row
            print(wname, seed, {k: v.get("cagr", v.get("cagr_p50")) for k, v in row.items()}, flush=True)
        out["windows"][wname] = wout
    f = paths.experiments / "verify_s2.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("저장:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
