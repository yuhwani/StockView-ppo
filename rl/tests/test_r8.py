"""r8 (docs/verify/22, 사용자 11-24 "ETF 상한 30%를 풀고 B로"): KODEX 200 코어 + RL 기울이기."""
import pytest
import torch

from rl.agent.net import sample_action
from rl.agent.obs import ObsBuilder
from rl.agent.prior import build_net
from rl.common import BOND, CASH, ETF
from rl.config import load_config
from rl.env.portfolio import PortfolioEnv
from rl.tests.test_env import make_panel

R8 = {"afford": 1, "min_lot": 3, "active_max": 0.5, "etf_bias": 4.5, "stock_bias": -3.0, "etf_max": None}


@pytest.fixture
def cfg():
    return load_config()


def _env(cfg, seed, etf_max=None):
    p = make_panel()                                     # 000020 = 1주 약 40만 원
    env = PortfolioEnv(p, cfg, seed_krw=seed, etf_max=etf_max)
    env.reset(p.dates[0])
    return env


def test_tilt_budget_scales_stocks_into_kodex():
    w = {"000010": 0.4, "000020": 0.4, ETF: 0.1, BOND: 0.05, CASH: 0.05}
    out = ObsBuilder.tilt_budget(w, 0.5)
    assert out["000010"] + out["000020"] == pytest.approx(0.5)
    assert out["000010"] == pytest.approx(out["000020"])          # 같은 비율로
    assert out[ETF] == pytest.approx(0.4) and out[BOND] == pytest.approx(0.05)
    assert sum(out.values()) == pytest.approx(1.0)
    small = {"000010": 0.2, ETF: 0.8}
    assert ObsBuilder.tilt_budget(small, 0.5) == pytest.approx(small)


def test_round_mode_drops_tiny_pick_to_kodex_and_lifts_near_one(cfg):
    env = _env(cfg, 5_000_000)                           # 1주 40만 원 = 평가액 8%
    tiny = ObsBuilder.lift_min_lot(env, {"000020": 0.01, ETF: 0.98, CASH: 0.01}, 3)
    assert "000020" not in tiny and tiny[ETF] == pytest.approx(0.99)   # 절반 미만 → KODEX 200
    near = ObsBuilder.lift_min_lot(env, {"000020": 0.05, ETF: 0.94, CASH: 0.01}, 3)
    assert near["000020"] * env.equity() >= env.p.at("close_raw", env.state.t, "000020")
    assert sum(near.values()) == pytest.approx(1.0)


def test_round_mode_respects_active_budget(cfg):
    env = _env(cfg, 5_000_000)
    w = {"000010": 0.45, "000020": 0.05, ETF: 0.49, CASH: 0.01}
    out = ObsBuilder.lift_min_lot(env, w, 3, active_max=0.5)     # 올리면 종목 합 > 50% → 올리지 않고 KODEX 200으로
    assert "000020" not in out and out[ETF] == pytest.approx(0.54)


def test_no_etf_cap_lets_kodex_core_through(cfg):
    env = _env(cfg, 5_000_000, etf_max=None)
    info = env.step({ETF: 0.95, CASH: 0.05})
    assert info.weights.get(ETF, 0.0) > 0.85                     # r7까지는 30%로 깎였다
    assert env._l1_safe == pytest.approx(0.0)                    # κ 벌점 없음


def test_r8_start_is_kodex_core_and_post_keeps_it(cfg):
    from rl.tests.test_agent import synthetic_panel
    from rl.agent.ppo import to_batch
    p = synthetic_panel()
    env = PortfolioEnv(p, cfg, seed_krw=3_000_000, etf_max=None)
    env.reset(p.dates[30])
    b = ObsBuilder(p, n_max=20, train_end="2021-06-30")
    torch.manual_seed(0)
    net = build_net(b, R8)
    assert b.active_max == 0.5 and b.min_lot == 3
    o = b.build(env)
    s, a_st, a_sp, _ = net(*to_batch([o], 36, torch.device("cpu")))
    _, w, _ = sample_action(s, a_st, a_sp, 5, deterministic=True)
    assert float(w[0, 5].detach()) > 0.85                                 # 시작점 = KODEX 200 약 90% ('아무것도 안 함')
    from rl.agent.ppo import AgentPolicy
    out = AgentPolicy(net, b, 5, 36, torch.device("cpu"))(None, env)
    assert out.get(ETF, 0.0) > 0.85
    assert sum(v for k, v in out.items() if k not in (ETF, BOND, CASH)) <= 0.5 + 1e-9
    build_net(b, {})                                             # 옛 체크포인트 = 예산 없음
    assert b.active_max is None


def test_nightly_r8_is_kodex_core_without_ladder():
    from rl.agent import nightly as nt
    ex = nt.RUN_EXTRA["r8"]
    opt = {ex[i]: ex[i + 1] for i in range(0, len(ex) - 1, 2)}
    assert opt["--etf-max"] == "-1" and opt["--active-max"] == "0.5" and opt["--min-lot"] == "3"
    assert opt["--ladder"] == "none"           # 사다리가 코어를 깎으면 '아무것도 안 함' ≠ KODEX (2019-20 연 −11%p, 22번 5절)
    assert "r8" in nt.CHALLENGERS


def test_cap_reserve_moves_bond_cash_excess_to_kodex():
    w = {"000010": 0.05, ETF: 0.15, BOND: 0.5, CASH: 0.3}
    out = ObsBuilder.cap_reserve(w, 0.05)
    assert out[BOND] + out[CASH] == pytest.approx(0.05)
    assert out[BOND] / out[CASH] == pytest.approx(0.5 / 0.3)
    assert out[ETF] == pytest.approx(0.90) and out["000010"] == pytest.approx(0.05)
    assert ObsBuilder.cap_reserve({ETF: 0.97, CASH: 0.03}, 0.05) == pytest.approx({ETF: 0.97, CASH: 0.03})


def test_nightly_r9_is_r8_plus_reserve_cap_and_relative_downside():
    from rl.agent import nightly as nt
    ex = nt.RUN_EXTRA["r9"]
    opt = {ex[i]: ex[i + 1] for i in range(0, len(ex) - 1, 2)}
    assert ex[:len(nt.R8_EXTRA)] == nt.R8_EXTRA
    assert opt["--reserve-max"] == "0.05" and opt["--down-rel"] == "1"
    assert "r9" in nt.CHALLENGERS


def test_build_net_reads_reserve_max():
    from rl.tests.test_agent import synthetic_panel
    b = ObsBuilder(synthetic_panel(), n_max=5, train_end="2021-06-30")
    build_net(b, {**R8, "reserve_max": 0.05})
    assert b.reserve_max == 0.05
    build_net(b, R8)
    assert b.reserve_max is None


def test_nightly_wf_r9_is_r9_recipe_walk_forward_after_wf_r7():
    from rl.agent import nightly as nt
    names = list(nt.EXPERIMENTS)
    wf9 = [n for n in names if n.startswith("wf_r9_")]
    assert len(wf9) == 20 and names.index(wf9[0]) > max(names.index(n) for n in names if n.startswith("wf_r7_"))
    assert wf9[:10] == [f"wf_r9_{y}" for y in range(2013, 2023)]        # 시드 0 먼저
    ex = nt.EXPERIMENTS["wf_r9_2022_s1"]
    assert ex[2:2 + len(nt.RUN_EXTRA["r9"])] == nt.RUN_EXTRA["r9"]
    opt = {ex[i]: ex[i + 1] for i in range(len(ex) - 1) if ex[i].startswith("--")}
    assert opt["--wf-val"] == "2023-01-02:2024-12-30" and opt["--seed"] == "1"       # 2025~ 안 씀


def test_growth_evaluates_with_training_ladder(cfg):
    from rl.agent.ppo import LADDERS
    from rl.research.growth import model_cfg
    assert model_cfg(cfg, {}) is cfg and model_cfg(cfg, {"ladder": "current"}) is cfg
    off = model_cfg(cfg, {"ladder": "none"})
    assert off["shield"]["ladder"] == LADDERS["none"] and cfg["shield"]["ladder"] != LADDERS["none"]
