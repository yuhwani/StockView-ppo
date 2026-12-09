"""계좌 낙폭 사다리 — 설계서 10.4절, 10.6절 (v1.1, V17).

단계 조건(균형 프리셋):
  4: 운용 평가액 < 시드 × 70% (무조건), 또는 −20% & 시장 대비 20일 초과수익 < −3%p
  3: −25% (무조건), 또는 −15% & 시장 대비 부진
  2: −10% & 시장 대비 부진
  1: −7%
조건은 configs의 shield.ladder 리스트에서 읽는다. rel_excess20이 없는 단계는 낙폭만 본다.
"""
from __future__ import annotations

from dataclasses import dataclass

from rl.common import BOND, ETF, stock_keys


@dataclass(frozen=True)
class LadderState:
    stage: int = 0
    days_in_stage: int = 0
    rel_ok_days: int = 0      # 시장 대비 20일 초과수익 ≥ 0 연속 일수 (회복 경로 B)
    halt_equity: float = 0.0  # 4단계 진입 시점 평가액 (재가동 조건 "추가 하락 없음")


def _rungs(cfg: dict) -> list[dict]:
    return sorted(cfg["shield"]["ladder"], key=lambda r: r["stage"], reverse=True)


def stage_from(dd: float, excess20: float, equity: float, seed: float, cfg: dict) -> int:
    """현재 지표만으로 정한 목표 단계 (히스테리시스 없음)."""
    for r in _rungs(cfg):
        if "seed_floor" in r and seed > 0 and equity < seed * r["seed_floor"]:
            return r["stage"]
        if "dd_abs" in r and dd <= r["dd_abs"]:
            return r["stage"]
        if dd <= r["dd"] and ("rel_excess20" not in r or excess20 < r["rel_excess20"]):
            return r["stage"]
    return 0


def entry_dd(stage: int, cfg: dict) -> float:
    for r in cfg["shield"]["ladder"]:
        if r["stage"] == stage:
            return r["dd"]
    return 0.0


def update_stage(state: LadderState, dd: float, excess20: float, equity: float,
                 seed: float, cfg: dict, shadow: tuple[float, float] | None = None) -> LadderState:
    """하루 1회 호출. 악화는 즉시, 개선은 한 단계씩.

    excess20: 계좌 20일 수익 − **노출 비율 ×** KOSPI 20일 수익 (V21: 방어로 비중을 줄인 것 자체가
              '시장 대비 부진'으로 잡혀 단계가 계속 올라가는 악순환을 막는다 — 2026-11-05 환경 실측,
              ETF만 보유해도 2011-08 이후 4단계에 11년 고정).
    shadow:   (그림자 20일 수익, KOSPI 20일 수익). 4단계 재가동(10.6절)에 쓴다. None이면 재가동 없음.
    """
    rec = cfg["shield"]["recovery"]
    rel_ok = state.rel_ok_days + 1 if excess20 >= 0 else 0
    target = stage_from(dd, excess20, equity, seed, cfg)
    if target > state.stage:
        return LadderState(target, 0, rel_ok, equity if target == 4 else state.halt_equity)
    days = state.days_in_stage + 1                                       # 오늘 포함
    if state.stage == 4:
        if (shadow is not None and target < 4
                and stage4_restart_ok(shadow[0], shadow[1], equity, state.halt_equity, days, cfg)):
            return LadderState(3, 0, rel_ok, 0.0)                        # 3단계(50%)로 재가동
        return LadderState(4, days, rel_ok, state.halt_equity)
    if target < state.stage and days >= rec["min_days"]:
        if dd >= entry_dd(state.stage, cfg) + rec["buffer"]:           # 경로 A
            return LadderState(state.stage - 1, 0, rel_ok, state.halt_equity)
        if rel_ok >= rec["rel_ok_days"]:                                # 경로 B (V17)
            return LadderState(state.stage - 1, 0, rel_ok, state.halt_equity)
    return LadderState(state.stage, days, rel_ok, state.halt_equity)


def stage4_restart_ok(shadow_ret_20d: float, kospi_ret_20d: float,
                      equity_now: float, equity_at_halt: float, days_halted: int,
                      cfg: dict) -> bool:
    """4단계 → 3단계 재가동 (10.6절): 그림자 성과 ≥ KOSPI 이고 정지 시점 대비 추가 하락 없음."""
    return (days_halted >= cfg["shield"]["stage4_restart"]["shadow_days"]
            and shadow_ret_20d >= kospi_ret_20d
            and equity_now >= equity_at_halt)


def exposure_cap(stage: int, cfg: dict) -> float:
    for r in cfg["shield"]["ladder"]:
        if r["stage"] == stage:
            return float(r["cap"])
    return 1.0


def no_new_buys(stage: int, cfg: dict) -> bool:
    for r in cfg["shield"]["ladder"]:
        if r["stage"] == stage:
            return bool(r.get("no_new", False))
    return False


def apply_exposure_cap(w: dict[str, float], stage: int, cfg: dict) -> tuple[dict[str, float], float]:
    """주식(개별 + KOSPI200 ETF) 비중을 단계 상한으로 줄이고 초과분은 단기채 ETF로."""
    w = dict(w)
    w.setdefault(BOND, 0.0)
    cap = exposure_cap(stage, cfg)
    eq_keys = stock_keys(w) + ([ETF] if ETF in w else [])
    eq = sum(w[k] for k in eq_keys)
    if eq <= cap + 1e-12:
        return w, 0.0
    k = cap / eq
    for key in eq_keys:
        w[key] *= k
    moved = eq - cap
    w[BOND] += moved
    return w, moved
