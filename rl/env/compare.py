"""후보 정책 비교 — 같은 환경에서 나란히 (모의 기간 "여러 방식을 시도해 가장 기대치 높은 것 찾기").

    python -m rl.env.compare --seed 5000000

**2025-01-01 이후는 최종 테스트 구간이라 잠겨 있다**(설계서 2.3, 13장). 열려면 --unlock-test (한 번만).
결과: experiments/compare_{날짜}.json + 표 출력.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime

from rl.config import load_config
from rl.env import policies as pol
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths

TEST_START = "2025-01-01"
PERIODS = {"학습 2010-2022": ("2010-01-04", "2022-12-31"), "검증 2023-2024": ("2023-01-02", "2024-12-31")}


def candidates():
    return [pol.etf_only,
            pol.make("mom"), pol.make("mom", part_floor=0.3),
            pol.make("lowvol"), pol.make("lowvol", part_floor=0.3),
            pol.make("mom_lowvol"), pol.make("mom_lowvol", part_floor=0.3),
            pol.make("lowvol", n=5, stock_w=0.5)]


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=float, default=3_000_000)   # 실계좌 시작 100~500만 원 (P11)
    ap.add_argument("--unlock-test", action="store_true")
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg).ensure()
    panel = Panel.load(paths.data / "panel", extra=("mom_12_1", "ivol_60", "inst_part_20"))
    env = PortfolioEnv(panel, cfg, seed_krw=a.seed)
    periods = dict(PERIODS)
    if a.unlock_test:
        periods["테스트 2025-"] = (TEST_START, None)
    out = {}
    print(f"| 정책 | 구간 | 연수익 | 변동성 | 최대낙폭 | KOSPI200 대비 | 위험 조건 | 회전율/년 | 비용/년 | 손절/년 | 평균 종목 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for f in candidates():
        for name, (s, e) in periods.items():
            t0 = time.time()
            m = metrics(run(env, f, s, e))
            out.setdefault(f.__name__, {})[name] = m
            print(f"| {f.__name__} | {name} | {m['cagr']:+.1%} | {m['vol']:.1%} | {m['mdd']:.1%} | {m['excess']:+.1%}p | "
                  f"{'✅' if m['risk_ok'] else '❌'} | {m['turnover_yr']:.1f} | {m['cost_yr']:.2%} | {m['stops_yr']:.1f} | "
                  f"{m['avg_stocks']:.1f} |", flush=True)
    bm = next(iter(out.values()))
    for name in periods:
        x = bm[name]
        print(f"KOSPI200 {name}: 연 {x['bench_cagr']:+.1%} · 변동성 {x['bench_vol']:.1%} · 최대낙폭 {x['bench_mdd']:.1%}")
    f = paths.root / "experiments" / f"compare_{datetime.now():%Y%m%d_%H%M}_seed{int(a.seed)}.json"
    f.parent.mkdir(parents=True, exist_ok=True)
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("저장:", f)


if __name__ == "__main__":
    main()
