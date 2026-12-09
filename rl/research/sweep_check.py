"""현금 쓸어 담기 진단 (2026-12-04, verify/32): 같은 체크포인트를 cash_sweep만 바꿔 재평가 (재학습 없음).

    backend\venv-train\Scripts\python.exe -m rl.research.sweep_check [--runs ...] [--modes off decision stops all]

r9·r10은 'KODEX 코어 + 종목 기울이기, 단기채+현금 ≤ 5%'로 설계했지만 결정이 월 1회라 ① 1주 내림 잔여 ② 손절 대금이
다음 결정까지 현금으로 남아 매일 평균 여유가 11~19%였다(tilt_check). 남은 현금을 KODEX 200으로 쓸어 담으면 얼마나 바뀌나.
검증 두 구간 × 시드 1·3·5백만, 체크포인트의 사다리 그대로. 2025~ 쓰지 않음.
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime

import numpy as np
import torch

from rl.agent.obs import ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, SEEDS, VAL, AgentPolicy
from rl.agent.prior import build_net
from rl.config import load_config
from rl.env import policies as pol
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths
from rl.research.growth import model_cfg

WINDOWS = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
RUNS = [f"r9{s}:best" for s in ("", "_s1", "_s2", "_s3", "_s4")] + [f"r10{s}:best" for s in ("", "_s1", "_s2", "_s3", "_s4")] \
    + ["r9_s3:last", "r9_s4:last"] + [f"r10{s}:last" for s in ("", "_s1", "_s2", "_s3", "_s4")]


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=RUNS)
    ap.add_argument("--modes", nargs="*", default=["off", "decision", "stops", "all"])
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg)
    panel = Panel.load(paths.data / "panel", extra=EXTRA)
    rows = []
    pols = [("KODEX", None, None)] + [(r, *r.split(":")) for r in a.runs]
    for label, name, ck in pols:
        if name is None:
            p, args = pol.etf_only, {}
        else:
            try:
                d = torch.load(paths.models / "upper_ppo" / name / f"{ck}.pt", map_location="cpu")
            except FileNotFoundError:
                continue
            args = d["args"]
            b = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
            net = build_net(b, args)
            net.load_state_dict(d["net"])
            net.eval()
            p = AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu")
        base = model_cfg(cfg, args) if args else cfg
        for mode in a.modes:
            c = copy.deepcopy(base)
            c["shield"]["cash_sweep"] = False if mode == "off" else mode
            ex = {}
            for wn, (s, e) in WINDOWS.items():
                for seed in SEEDS:
                    m = metrics(run(PortfolioEnv(panel, c, seed_krw=seed, etf_max=args.get("etf_max")), p, s, e,
                                    rebalance=int(args.get("decide_every", 5))))
                    ex[(wn, int(seed))] = m
            win = {wn: float(np.mean([m["excess"] for (w, _), m in ex.items() if w == wn])) for wn in WINDOWS}
            sw = float(np.mean([m["stock_w"] for m in ex.values()]))
            row = {"policy": label, "mode": mode, **{f"ex_{k}": v for k, v in win.items()}, "min": min(win.values()),
                   "stock_w": sw, "cost_yr": float(np.mean([m["cost_yr"] for m in ex.values()]))}
            rows.append(row)
            print(f"{label:12s} {mode:8s} 2019-20 {win['2019-20']*100:+5.1f}%  2023-24 {win['2023-24']*100:+5.1f}%  "
                  f"낮은 쪽 {row['min']*100:+5.1f}  종목 {sw*100:4.1f}%  비용 {row['cost_yr']*100:.2f}%", flush=True)
    out = paths.experiments / f"sweep_check_{datetime.now():%Y%m%d}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
