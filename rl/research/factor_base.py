"""RL 아닌 기준선 (2026-11-17, 방향 검토 ④): 팩터 기본 점수(rl.agent.prior, 2010-18 IC 가중) 상위 종목을 단순 규칙으로.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.factor_base      # → experiments/factor_base_YYYYMMDD.json

질문 두 개
1. 결정 주기를 5일 → 20일로 늘리면(회전율↓) 비용 뺀 초과수익이 나아지는가
2. 방패(손절·사다리)가 2019-20 같은 급락·반등에서 얼마를 깎는가 — 같은 환경 'KODEX 200만'이 2019-20에
   KODEX 200 총수익보다 연 −12%p였다(verify_s2). 방패를 끈 같은 전략과 비교

- 검증 2구간(2019-20, 2023-24)만. 최종 시험(2025~) 잠금. 가중치(PRIOR_IC)는 2010-18로만 정함 → 두 구간 모두 표본 밖.
- 같은 환경·비용·1주 단위. 기준 = KODEX 200 총수익 보유(metrics bench).
- 참고: 자산 배분 정적 30/30/40(rl.research.alloc, 정수 주 무시)
"""
from __future__ import annotations

import copy
import json
import sys
from datetime import datetime

from rl.agent.obs import ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, VAL
from rl.agent.prior import PriorPolicy
from rl.config import load_config
from rl.env import policies as pol
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths
from rl.research import alloc

WINDOWS = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
SEEDS = (1_000_000, 3_000_000, 5_000_000)
KEEP = ("cagr", "excess", "bench_cagr", "vol", "mdd", "bench_mdd", "turnover_yr", "cost_yr", "stops_yr", "avg_stocks")


def shield_off(cfg: dict) -> dict:
    """손절(절대·트레일링·시간)과 낙폭 사다리를 사실상 끔. 종목·섹터 상한, 회전율 예산은 그대로(실제 제약)."""
    c = copy.deepcopy(cfg)
    sh = c["shield"]
    sh["abs_stop"] = -1.0
    sh["trailing_atr"].update(base=1e9, gain10=1e9, gain30=1e9)
    sh["time_stop"]["days"] = 10 ** 9
    for r in sh["ladder"]:
        r["dd"] = -9.0
        r.pop("dd_abs", None)
        r.pop("seed_floor", None)
    return c


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    panel = Panel.load(paths.data / "panel", extra=EXTRA)
    b1 = ObsBuilder(panel, n_max=200, feats="v1")
    b3 = ObsBuilder(panel, n_max=200, feats="v3")
    pols = {
        "KODEX200(환경)": lambda: pol.etf_only,
        "팩터 10종목 v3": lambda: PriorPolicy(b3, K=10, stock_w=0.99),
        "팩터 10종목 v1": lambda: PriorPolicy(b1, K=10, stock_w=0.99),
        "팩터 5종목 v3 + KODEX 29%": lambda: PriorPolicy(b3, K=5, stock_w=0.70),
    }
    cfgs = {"방패 켬": cfg, "방패 끔": shield_off(cfg)}
    px = alloc.load_px(paths.data)
    rows = []
    for wn, (s, e) in WINDOWS.items():
        ref = alloc.stats(alloc.backtest(px, *alloc.STRATS["정적 국내·미국·채권 30/30/40"], s, e))
        rows.append({"구간": wn, "전략": "참고: 배분 30/30/40", "시드": "-", "주기": 20, "방패": "-",
                     "cagr": ref["cagr"], "mdd": ref["mdd"]})
        for seed in SEEDS:
            for pn, mk in pols.items():
                for every in (5, 20):
                    for cn, c in cfgs.items():
                        if pn.startswith("KODEX") and every == 20:
                            continue                          # 보유만 하는 전략은 주기 무관
                        m = metrics(run(PortfolioEnv(panel, c, seed_krw=seed), mk(), s, e, rebalance=every))
                        row = {"구간": wn, "전략": pn, "시드": seed // 10000, "주기": every, "방패": cn,
                               **{k: float(m[k]) for k in KEEP}}
                        rows.append(row)
                        print(wn, seed // 10000, pn, every, cn,
                              f"연 {row['cagr']:+.1%} 초과 {row['excess']:+.1%} 낙폭 {row['mdd']:.1%} "
                              f"회전 {row['turnover_yr']:.1f} 비용 {row['cost_yr']:.1%}", flush=True)
    out = paths.experiments / f"factor_base_{datetime.now():%Y%m%d}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")
    print("저장:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
