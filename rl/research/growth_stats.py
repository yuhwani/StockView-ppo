"""성장 판정 통계 (2026-11-18, 노트북 검토): "더 늦게까지(더 많은 데이터로) 학습한 모델이 같은 시험 구간에서 더 버는가"를
잡음과 구별해서 판정한다. rl.research.growth(RL)·rl.research.drivers_wf(신호 단계)가 같이 쓴다.

왜 필요한가 (docs/verify/13_growth_method_2026-11-19.md):
- 예전 판정 "같은 열에서 오르는 열이 과반"은 유의성 기준이 없어, 실제 성장이 0이어도 통과 확률 약 51%(모의실험).
- 한 모델(학습 끝 연도)의 잡음(학습 시드·추정 잡음)은 그 모델의 모든 시험 칸에 같이 들어간다 → 칸 수가 아니라 모델 수가 표본.

칸(cell) = (모델 이름, 학습 끝 x[년], 시험 구간 이름, 값 y).
1) fe_slope: y ~ 기울기·x + 시험 구간 고정효과 (구간마다 시장이 달라서 열끼리 수준을 빼고 '같은 열 안' 차이만 본다)
2) perm_p: 모델 ↔ 학습 끝 이름표를 섞어(모델 수 ≤ 7이면 모든 순열) 기울기가 우연히 이만큼 나올 확률 (양쪽)
3) mde: 이 설계·잡음 크기로 검정력 80%·유의 5%에서 잡을 수 있는 최소 기울기 (모의실험, 모델 효과 + 칸 잡음)
"""
from __future__ import annotations

import itertools
import math

import numpy as np

Cell = tuple[str, float, str, float]          # (모델, 학습 끝 연도, 시험 구간, 값)


def _design(cells: list[Cell]) -> tuple[np.ndarray, list[str]]:
    cols = sorted({c[2] for c in cells})
    X = np.zeros((len(cells), 1 + len(cols)))
    for i, (_, x, col, _) in enumerate(cells):
        X[i, 0] = x
        X[i, 1 + cols.index(col)] = 1.0
    return X, cols


def fe_slope(cells: list[Cell]) -> float | None:
    """시험 구간 고정효과를 둔 학습 끝 연도의 기울기 (값 단위 / 1년). 같은 열 안에 학습 끝이 다른 점이 없으면 None."""
    if len(cells) < 3:
        return None
    by_col: dict[str, set] = {}
    for _, x, col, _ in cells:
        by_col.setdefault(col, set()).add(x)
    if not any(len(v) >= 2 for v in by_col.values()):
        return None
    X, _ = _design(cells)
    y = np.array([c[3] for c in cells], float)
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return float(b[0])


def perm_p(cells: list[Cell], max_perm: int = 5000, seed: int = 0) -> float | None:
    """모델별 학습 끝 이름표를 섞은 순열 검정 (양쪽). 모델 수가 적으면 가능한 순열 전부."""
    b0 = fe_slope(cells)
    if b0 is None:
        return None
    models = sorted({c[0] for c in cells})
    xs = {m: next(c[1] for c in cells if c[0] == m) for m in models}
    vals = [xs[m] for m in models]
    if math.factorial(len(models)) <= max_perm:
        perms = list(itertools.permutations(vals))
    else:
        rng = np.random.default_rng(seed)
        perms = [tuple(rng.permutation(vals)) for _ in range(max_perm)]
    hits, n = 0, 0
    for p in perms:
        mp = dict(zip(models, p))
        cs = [(m, mp[m], col, y) for m, _, col, y in cells]
        b = fe_slope(cs)
        if b is None:
            continue
        n += 1
        hits += abs(b) >= abs(b0) - 1e-12
    return hits / n if n else None


def mde(cells: list[Cell], sd_model: float, sd_cell: float, sims: int = 2000, seed: int = 0) -> dict:
    """기울기 표준오차(모의실험)와 검정력 80%·유의 5% 최소 검출 기울기(≈ 2.8 × 표준오차). 단위는 값 단위 / 1년."""
    rng = np.random.default_rng(seed)
    models = sorted({c[0] for c in cells})
    est = []
    for _ in range(sims):
        u = {m: rng.normal(0, sd_model) for m in models}
        cs = [(m, x, col, u[m] + rng.normal(0, sd_cell)) for m, x, col, _ in cells]
        b = fe_slope(cs)
        if b is not None:
            est.append(b)
    se = float(np.std(est)) if est else float("nan")
    return {"se": se, "mde80": 2.8 * se, "sd_model": sd_model, "sd_cell": sd_cell, "n_models": len(models),
            "n_cells": len(cells)}


def judge(cells: list[Cell], sd_model: float, sd_cell: float, plausible: float, per: float = 2.0) -> dict:
    """판정 묶음. plausible = 현실적으로 기대하는 기울기(값 단위 / per년). 결과 기울기·최소 검출도 per년 단위로 낸다."""
    b = fe_slope(cells)
    p = perm_p(cells)
    m = mde(cells, sd_model, sd_cell)
    out = {"slope": None if b is None else b * per, "perm_p": p, "se": m["se"] * per, "mde80": m["mde80"] * per,
           "per_years": per, "plausible": plausible, "n_models": m["n_models"], "n_cells": m["n_cells"],
           "sd_model": sd_model, "sd_cell": sd_cell}
    # 순열 검정으로 낼 수 있는 가장 작은 p: 원래 순서와 뒤집은 순서가 같은 |기울기| → 2 / n! (모델 4개면 0.083)
    out["p_min"] = min(1.0, 2 / math.factorial(m["n_models"])) if m["n_models"] else 1.0
    if b is None or p is None:
        out["verdict"] = "판정 불가 — 같은 시험 구간에 학습 끝이 다른 점이 없음"
    elif out["p_min"] >= 0.05:
        out["verdict"] = (f"판정 불가 — 모델 {m['n_models']}개로는 순열 검정의 가장 작은 p가 {out['p_min']:.3f}라 "
                          "유의 판정이 원리적으로 불가능 (학습 끝 연도를 5개 이상으로)")
    elif p < 0.05 and b > 0:
        out["verdict"] = "성장 확인 (순열 p < 0.05)"
    elif p < 0.05 and b < 0:
        out["verdict"] = "역성장 확인 (순열 p < 0.05)"
    elif out["mde80"] > plausible:
        out["verdict"] = (f"판정 불가 — 이 설계로 잡을 수 있는 최소 기울기 {out['mde80']:.3g}가 기대 크기 {plausible:.3g}보다 큼 "
                          "(시드·구간·모델을 늘리거나 잡음이 작은 단계에서 잴 것)")
    else:
        out["verdict"] = "성장 증거 없음 (검출력은 충분)"
    return out
