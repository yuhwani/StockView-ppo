import pytest

from rl.common import BOND, CASH, ETF
from rl.config import load_config
from rl.shield.ladder import (LadderState, apply_exposure_cap, no_new_buys, stage4_restart_ok,
                              stage_from, update_stage)

SEED = 10_000_000


@pytest.mark.parametrize("dd, rel, equity, expected", [
    (-0.03, -0.10, SEED, 0),
    (-0.08, 0.00, SEED, 1),
    (-0.12, -0.05, SEED, 2),
    (-0.12, 0.00, SEED, 1),        # 시장과 같이 빠짐 → 경고만
    (-0.17, -0.05, SEED, 3),
    (-0.22, 0.02, SEED, 1),        # V17: 폭락장에서 시장을 이기는 중이면 노출 유지
    (-0.26, 0.02, SEED, 3),        # 절대 방어선 −25%
    (-0.21, -0.05, SEED, 4),
    (-0.05, 0.05, SEED * 0.69, 4),  # 최종 안전선은 무조건
])
def test_stage_from_balanced(cfg, dd, rel, equity, expected):
    assert stage_from(dd, rel, equity, SEED, cfg) == expected


def test_conservative_ignores_market(cfg):
    con = load_config("conservative")
    assert stage_from(-0.09, 0.05, SEED, SEED, con) == 2


def test_worsen_immediately_recover_slowly(cfg):
    s = LadderState()
    s = update_stage(s, -0.12, -0.05, SEED, SEED, cfg)
    assert s.stage == 2
    # 낙폭이 −6%로 회복해도 10일 전에는 그대로
    for _ in range(9):
        s = update_stage(s, -0.06, -0.01, SEED, SEED, cfg)
        assert s.stage == 2
    s = update_stage(s, -0.06, -0.01, SEED, SEED, cfg)   # 경로 A: −10% + 3%p 여유
    assert s.stage == 1


def test_recovery_path_b_relative(cfg):
    s = LadderState(stage=3)
    # 낙폭은 −18%로 그대로지만 시장 대비 초과수익 ≥ 0 이 10일 연속 → 한 단계 내려감
    for _ in range(10):
        s = update_stage(s, -0.18, 0.01, SEED, SEED, cfg)
    assert s.stage == 2


def test_stage4_not_recovered_by_update(cfg):
    s = LadderState(stage=4)
    for _ in range(30):
        s = update_stage(s, -0.01, 0.05, SEED, SEED, cfg)
    assert s.stage == 4
    assert stage4_restart_ok(0.03, 0.02, 8e6, 7.9e6, 20, cfg)
    assert not stage4_restart_ok(0.03, 0.02, 7.8e6, 7.9e6, 20, cfg)
    assert not stage4_restart_ok(0.03, 0.02, 8e6, 7.9e6, 19, cfg)


def test_exposure_cap_moves_to_bond(cfg):
    w = {"A": 0.3, "B": 0.3, ETF: 0.3, CASH: 0.1}
    w2, moved = apply_exposure_cap(w, 3, cfg)
    assert w2["A"] + w2["B"] + w2[ETF] == pytest.approx(0.5)
    assert w2[BOND] == pytest.approx(0.4)
    assert moved == pytest.approx(0.4)
    assert sum(w2.values()) == pytest.approx(1.0)
    assert no_new_buys(3, cfg) and not no_new_buys(1, cfg)


def test_stage4_restarts_when_shadow_beats_market_and_no_further_loss(cfg):
    s = update_stage(LadderState(), -0.22, -0.05, SEED * 0.8, SEED, cfg)   # 4단계 진입
    assert s.stage == 4 and s.halt_equity == SEED * 0.8
    for _ in range(19):                                                   # 20거래일 전에는 그대로
        s = update_stage(s, -0.21, 0.0, SEED * 0.81, SEED, cfg, shadow=(0.05, 0.02))
    assert s.stage == 4
    s = update_stage(s, -0.21, 0.0, SEED * 0.81, SEED, cfg, shadow=(0.05, 0.02))
    assert s.stage == 3


def test_stage4_stays_if_equity_fell_further_or_shadow_lags(cfg):
    s = update_stage(LadderState(), -0.22, -0.05, SEED * 0.8, SEED, cfg)
    for _ in range(25):
        s = update_stage(s, -0.21, 0.0, SEED * 0.79, SEED, cfg, shadow=(0.05, 0.02))   # 추가 하락
    assert s.stage == 4
    s2 = update_stage(LadderState(), -0.22, -0.05, SEED * 0.8, SEED, cfg)
    for _ in range(25):
        s2 = update_stage(s2, -0.21, 0.0, SEED * 0.85, SEED, cfg, shadow=(0.00, 0.02))  # 그림자 부진
    assert s2.stage == 4


def test_stage4_seed_floor_has_no_restart(cfg):
    s = update_stage(LadderState(), -0.35, 0.0, SEED * 0.65, SEED, cfg)
    for _ in range(30):
        s = update_stage(s, -0.30, 0.0, SEED * 0.66, SEED, cfg, shadow=(0.10, 0.0))
    assert s.stage == 4                                                   # 시드 70% 미만은 무조건 4단계
