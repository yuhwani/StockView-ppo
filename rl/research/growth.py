"""성장 곡선 (2026-11-18, 목표: 데이터가 쌓일 때마다 수익이 오르는 RL 모델).

    backend\\venv-train\\Scripts\\python.exe -m rl.research.growth [--prefix wf]   # → experiments/growth_YYYYMMDD.json

질문: **더 늦게까지(= 더 많은 데이터로) 학습한 모델이, 같은 시험 구간에서 더 버는가?**

걷기식 run(wf_YYYY): 학습 ≤ YYYY-12-31, best.pt 선택 = 다음 2년(wf_val) → 그 2년은 선택에 썼으므로 시험에서 뺀다.
그 뒤 구간만 '깨끗한 시험'(학습·선택 모두 안 씀). 시험 구간은 2년 단위, 최종 시험(2025~)은 잠금.

  wf_2014 → 시험 2017-18, 2019-20, 2021-22, 2023-24
  wf_2016 → 시험 2019-20, 2021-22, 2023-24
  wf_2018 → 시험 2021-22, 2023-24
  wf_2020 → 시험 2023-24
  wf_2022 → (2025~ 잠금 — 최종 시험 뒤에 연다)

같은 시험 구간 열에서 학습 끝이 늦을수록 초과수익이 오르면 = 데이터가 늘수록 성장. 기울기(연 %p / 학습 2년 추가)를 낸다.
비교: 같은 환경 규칙(팩터 10종목 v1, 20일)·KODEX 200 총수익. 시드 1·3·5백만 평균(경로 잡음 줄이기).
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from datetime import datetime

import numpy as np
import torch

from rl.agent.obs import ObsBuilder
from rl.agent.ppo import EXTRA, LADDERS, AgentPolicy
from rl.agent.prior import PriorPolicy, build_net
from rl.config import load_config
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths

LOCK = "2025-01-01"                     # 최종 시험 구간 시작 — 이 날 이후는 쓰지 않는다
TESTS = {"2017-18": ("2017-01-02", "2018-12-28"), "2019-20": ("2019-01-02", "2020-12-30"),
         "2021-22": ("2021-01-04", "2022-12-29"), "2023-24": ("2023-01-02", "2024-12-30")}
SEEDS = (1_000_000, 3_000_000, 5_000_000)


def clean_tests(args: dict) -> list[str]:
    """학습(train_end)·선택(wf_val) 어디에도 안 쓴 시험 구간."""
    sel_end = (args.get("wf_val") or "").split(":")[-1] or args.get("train_end")
    return [k for k, (a, z) in TESTS.items() if a > sel_end and z < LOCK]


def slope(xs: list[float], ys: list[float]) -> float | None:
    return float(np.polyfit(xs, ys, 1)[0]) if len(xs) >= 2 else None


def model_cfg(cfg: dict, args: dict) -> dict:
    """학습 때의 사다리·트레일링 손절로 평가 (2026-12-01: r8·r9 = --ladder none. 켠 채 재면 KODEX 보유도 2019-20 연 −11%p, verify/22 5절.
    2026-12-04: r11 = --trail-k 99,99,99 (트레일링 손절 끔, verify/32 4절)."""
    lad = args.get("ladder") or "current"
    tk = args.get("trail_k")
    if lad == "current" and not tk:
        return cfg
    import copy
    c = copy.deepcopy(cfg)
    if lad != "current":
        c["shield"]["ladder"] = LADDERS[lad]
    if tk:
        kb, k10, k30 = (float(x) for x in str(tk).split(","))
        c["shield"]["trailing_atr"].update(base=kb, gain10=k10, gain30=k30)
    return c


def finished(log) -> bool:
    """학습이 끝났나 (조기 종료 포함) — 진행 중인 run의 best.pt는 아직 바뀔 수 있다."""
    try:
        lines = log.read_text("utf-8", errors="ignore").strip().splitlines()
        return bool(lines) and lines[-1].startswith("종료")
    except OSError:
        return False


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="wf", help="걷기식 run 이름 앞부분 (wf → wf_2016…, wf5 → wf5_2016…)")
    ap.add_argument("--seed-sd", type=float, default=0.072,
                    help="학습 시드 잡음(연 초과수익 표준편차) — 최소 검출 기울기 계산용. 기본 0.072(시드 두 쌍에서 추정, 범위 0.04~0.10)")
    ap.add_argument("--seeds", action="store_true",
                    help="추가 시드(wf_r7_2016_s1 …)도 넣는다 — 학습이 끝난 것만(train_<이름>.log 마지막 줄 '종료'). 2026-12-01")
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg)
    root = paths.models / "upper_ppo"
    pat = re.compile(rf"^{re.escape(a.prefix)}_\d{{4}}$")           # wf → wf_2016 (wf_v5_2016은 --prefix wf_v5)
    if a.seeds:
        pat = re.compile(rf"^{re.escape(a.prefix)}_\d{{4}}(_s\d+)?$")
    models = sorted(d for d in root.iterdir() if pat.match(d.name) and (d / "best.pt").exists()
                    and (not a.seeds or finished(paths.experiments / f"train_{d.name}.log")))
    cache: dict = {}
    cells: dict = {}
    for d in models:
        ck = torch.load(d / "best.pt", map_location="cpu", weights_only=False)
        args = ck["args"]
        tr = bool(args.get("total_return", 0))
        if tr not in cache:
            cache[tr] = Panel.load(paths.data / "panel", extra=EXTRA, total_return=tr)
        panel = cache[tr]
        b = ObsBuilder(panel, n_max=args["n_max"], train_end=args["train_end"], feats=args.get("feats", "v1"))
        net = build_net(b, args)
        net.load_state_dict(ck["net"])
        net.eval()
        pol = AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu")
        cfg_m = model_cfg(cfg, args)
        for tn in clean_tests(args):
            s, e = TESTS[tn]
            ms = [metrics(run(PortfolioEnv(panel, cfg_m, seed_krw=sd, etf_max=args.get("etf_max")), pol, s, e,
                              rebalance=args.get("decide_every", 5))) for sd in SEEDS]
            cell = {k: float(np.mean([m[k] for m in ms])) for k in ("cagr", "excess", "vol", "mdd", "cost_yr", "turnover_yr")}
            cell["excess_by_seed"] = [round(float(m["excess"]), 4) for m in ms]
            cell["train_end"] = args["train_end"]
            cells[(d.name, tn)] = cell
            print(f"{d.name} (학습 ≤{args['train_end'][:4]}) 시험 {tn}: 초과 {cell['excess']:+.1%} "
                  f"(시드별 {', '.join(f'{x:+.1%}' for x in cell['excess_by_seed'])}) 비용 {cell['cost_yr']:.1%}", flush=True)
    # 규칙 기준선 (학습 없음 — 같은 구간 비교용)
    base = cache.get(False) or Panel.load(paths.data / "panel", extra=EXTRA)
    rule = {}
    for tn, (s, e) in TESTS.items():
        b1 = ObsBuilder(base, n_max=200, feats="v1")
        ms = [metrics(run(PortfolioEnv(base, cfg, seed_krw=sd), PriorPolicy(b1, K=10, stock_w=0.99), s, e, rebalance=20))
              for sd in SEEDS]
        rule[tn] = {"excess": float(np.mean([m["excess"] for m in ms])), "bench_cagr": float(ms[0]["bench_cagr"])}
        print(f"규칙 팩터10 v1 시험 {tn}: 초과 {rule[tn]['excess']:+.1%} (KODEX200 {rule[tn]['bench_cagr']:+.1%})", flush=True)
    # 성장 기울기: 같은 시험 구간에서 학습 끝 연도 vs 초과
    growth = {}
    for tn in TESTS:
        pts = sorted((int(c["train_end"][:4]), c["excess"]) for (m, t), c in cells.items() if t == tn)
        if pts:
            sl = slope([p[0] for p in pts], [p[1] for p in pts])
            growth[tn] = {"points": pts, "slope_per_2y": None if sl is None else sl * 2}
            print(f"성장 {tn}: " + ", ".join(f"≤{y} {x:+.1%}" for y, x in pts) +
                  (f" → 학습 2년 더할 때 {sl * 2:+.1%}p" if sl is not None else ""), flush=True)
    # 2026-11-19 판정 (rl.research.growth_stats): 열(시험 구간) 고정효과 기울기 + 순열 p + 최소 검출 기울기.
    # 예전 '열마다 기울기 부호'는 유의성 기준이 없어 성장 0이어도 약 51% 통과. 학습 시드 잡음(sd_model)은 같은 설정의
    # 시드 두 개 차이(r4_l0 vs r4_l0_s1: 13.8·11.0%p)에서 추정한 7.2%p가 기본 — 칸 잡음은 시드 금액 3개의 흩어짐/√3
    from rl.research.growth_stats import judge
    gcells = [(m, float(c["train_end"][:4]), t, c["excess"]) for (m, t), c in cells.items()]
    sd_cell = float(np.median([np.std(c["excess_by_seed"], ddof=1) / np.sqrt(len(c["excess_by_seed"]))
                               for c in cells.values()])) if cells else 0.0
    verdict = judge(gcells, sd_model=a.seed_sd, sd_cell=sd_cell, plausible=0.02) if len(gcells) >= 3 else None
    if verdict:
        print(f"성장 판정: 기울기 {verdict['slope'] if verdict['slope'] is None else round(verdict['slope'], 4)} / 2년, "
              f"순열 p {verdict['perm_p']}, 최소 검출 {verdict['mde80']:.3f} → {verdict['verdict']}", flush=True)
    out = {"prefix": a.prefix, "cells": {f"{m}|{t}": c for (m, t), c in cells.items()}, "rule_factor10_v1": rule,
           "growth": growth, "verdict": verdict, "note": "B1 수정 환경으로 평가. 학습은 각 run 당시 환경"}
    f = paths.experiments / f"growth_{a.prefix}{'_seeds' if a.seeds else ''}_{datetime.now():%Y%m%d}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print("저장:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
