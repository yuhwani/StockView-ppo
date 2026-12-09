"""r6 (docs/verify/16·17): 행동 마스킹 + κ를 안전 상한에만."""
import dataclasses
import math

import numpy as np
import pytest
import torch

from rl.agent.net import pl_logprob, sample_action
from rl.agent.obs import ObsBuilder
from rl.agent.ppo import apply_mask, nosel_batch
from rl.common import CASH, ETF
from rl.config import load_config
from rl.env.portfolio import PortfolioEnv
from rl.tests.test_env import make_panel


@pytest.fixture
def cfg():
    return load_config()


def _codes(env):
    return ["000010", "000020"]


def test_infeasible_masks_unaffordable_new_stock_only(cfg):
    p = make_panel()                                     # 000020 = 1주 약 40만 원
    small = PortfolioEnv(p, cfg, seed_krw=1_000_000)     # 종목 상한 15% = 15만 원 → 1주도 못 삼
    small.reset(p.dates[0])
    assert ObsBuilder.infeasible(small, _codes(small)).tolist() == [False, True]
    big = PortfolioEnv(p, cfg, seed_krw=5_000_000)       # 상한 75만 원 → 살 수 있음
    big.reset(p.dates[0])
    assert ObsBuilder.infeasible(big, _codes(big)).tolist() == [False, False]


def test_infeasible_keeps_held_and_blocks_new_when_ladder_bans(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=5_000_000)
    env.reset(p.dates[0])
    env.step({"000010": 0.2, ETF: 0.79, CASH: 0.01})
    assert "000010" in env.state.hold
    env.state.ladder = dataclasses.replace(env.state.ladder, stage=3)   # 신규 매수 금지 단계
    assert ObsBuilder.infeasible(env, _codes(env)).tolist() == [False, True]   # 보유는 유지 가능, 신규는 불가


def test_cooldown_stock_is_masked(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=5_000_000)
    env.reset(p.dates[0])
    env.state.cooldown["000010"] = env.state.t + 5
    assert ObsBuilder.infeasible(env, _codes(env)).tolist() == [True, False]


def test_masked_stock_is_never_sampled_and_logprob_stays_finite():
    torch.manual_seed(0)
    s = torch.zeros(64, 6)
    s[:, 2] = 10.0                                       # 가장 매력적인 종목을 막는다
    ns = torch.zeros(64, 6, dtype=torch.bool)
    ns[:, 2] = True
    sm = apply_mask(s, ns)
    sel, w, _ = sample_action(sm, torch.ones(64, 6), torch.ones(64, 3), K=3)
    assert not (sel == 2).any()
    assert torch.isfinite(pl_logprob(sm, sel)).all()
    assert apply_mask(s, None) is s                      # 마스킹 끔 = 그대로


def test_nosel_batch_none_when_mask_off(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=1_000_000)
    env.reset(p.dates[0])

    class O:                                             # Obs 흉내
        def __init__(self, nosel):
            self.codes, self.nosel = ["000010", "000020"], nosel

    assert nosel_batch([O(None)], 4, "cpu") is None
    m = nosel_batch([O(np.array([False, True]))], 4, "cpu")
    assert m.tolist() == [[False, True, False, False]]


def _reward(cfg, mode):
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=1_000_000, lambda_down=0.0, kappa_mode=mode)
    env.reset(p.dates[0])
    # 1백만 원으로 40만 원 종목 20% (= 20만 원, 1주 불가) → 환경이 ETF로 옮김 = 집행 제약
    info = env.step({"000010": 0.15, "000020": 0.2, ETF: 0.64, CASH: 0.01})   # 000010은 상한(15%) 안
    pure = math.log(1 + info.ret) - math.log(1 + env.rbench[env.state.t] / env.rbench[env.state.t - 1] - 1)
    return info, pure


def test_kappa_safety_does_not_charge_execution_constraints(cfg):
    a, pure_a = _reward(cfg, "all")
    s, pure_s = _reward(cfg, "safety")
    assert a.shield_l1 > 0.3                             # 기록은 둘 다 전체 개입량
    assert abs(a.shield_l1 - s.shield_l1) < 1e-12
    assert a.reward < pure_a - 1e-4                      # 예전: 못 사는 종목 몫도 벌점
    assert abs(s.reward - pure_s) < 1e-9                 # safety: 상한 초과가 없으면 벌점 0


def test_kappa_safety_still_charges_stock_cap_breach(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=5_000_000, lambda_down=0.0, kappa_mode="safety")
    env.reset(p.dates[0])
    env.step({"000010": 0.60, ETF: 0.39, CASH: 0.01})    # 종목 상한 15% 초과 → 안전 개입
    assert env._l1_safe > 0.5


def test_bad_kappa_mode_rejected(cfg):
    with pytest.raises(ValueError):
        PortfolioEnv(make_panel(), cfg, seed_krw=1_000_000, kappa_mode="x")
