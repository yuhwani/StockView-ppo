"""r7 (docs/verify/18): A = 관측에 '살 수 있나' 특성, B = 새 종목 비중을 최소 주문(1주 이상)까지 올림."""
import numpy as np
import pytest

from rl.agent.obs import N_AFFORD, ObsBuilder
from rl.agent.prior import build_net
from rl.common import CASH, ETF
from rl.config import load_config
from rl.env.portfolio import PortfolioEnv
from rl.tests.test_env import make_panel


@pytest.fixture
def cfg():
    return load_config()


def _env(cfg, seed):
    p = make_panel()                                     # 000020 = 1주 약 40만 원
    env = PortfolioEnv(p, cfg, seed_krw=seed)
    env.reset(p.dates[0])
    return env


def test_lift_raises_small_new_pick_to_one_share_and_env_keeps_it(cfg):
    env = _env(cfg, 5_000_000)                           # 5% = 25만 원 < 1주 40만 원, 상한 15% = 75만 원
    w = {"000020": 0.05, ETF: 0.94, CASH: 0.01}
    out = ObsBuilder.lift_min_lot(env, w)
    px = env.p.at("close_raw", env.state.t, "000020")
    assert out["000020"] * env.equity() >= px
    assert abs(sum(out.values()) - 1.0) < 1e-9          # 올린 만큼 ETF에서
    assert out[ETF] < 0.94
    info_drop = _env(cfg, 5_000_000).step(w)             # 안 올리면 방패가 ETF로 돌린다 (r6 문제)
    assert info_drop.weights.get("000020", 0.0) <= 1e-9
    info = env.step(out)
    assert info.weights.get("000020", 0.0) > 0.05        # 올리면 실제로 산다


def test_lift_leaves_unaffordable_and_held_and_large_alone(cfg):
    small = _env(cfg, 1_000_000)                         # 1주 40만 원 > 상한 15만 원 → 올릴 수 없음
    w = {"000020": 0.05, ETF: 0.94, CASH: 0.01}
    assert ObsBuilder.lift_min_lot(small, w) == pytest.approx(w)
    big = _env(cfg, 5_000_000)
    w2 = {"000020": 0.12, ETF: 0.87, CASH: 0.01}         # 이미 1주 이상
    assert ObsBuilder.lift_min_lot(big, w2) == pytest.approx(w2)
    big.step({"000010": 0.10, ETF: 0.89, CASH: 0.01})
    w3 = {"000010": 0.001, ETF: 0.989, CASH: 0.01}       # 보유 종목 축소는 건드리지 않음
    assert ObsBuilder.lift_min_lot(big, w3)["000010"] == pytest.approx(0.001)


def test_lift_needs_etf_room(cfg):
    env = _env(cfg, 5_000_000)
    w = {"000020": 0.05, ETF: 0.0, CASH: 0.95}           # ETF 몫이 없으면 그대로 (방패에 맡김)
    assert ObsBuilder.lift_min_lot(env, w)["000020"] == pytest.approx(0.05)


def test_afford_feats_range_and_order(cfg):
    small, big = _env(cfg, 1_000_000), _env(cfg, 5_000_000)
    codes = ["000010", "000020"]
    fs, fb = ObsBuilder.afford_feats(small, codes), ObsBuilder.afford_feats(big, codes)
    assert fs.shape == (2, N_AFFORD) and ((fs >= 0) & (fs <= 1)).all()
    assert fs[1, 0] > fs[0, 0]                           # 비싼 종목이 더 큼
    assert fs[1, 0] > fb[1, 0]                           # 같은 종목도 작은 계좌에서 더 비쌈


def test_afford_changes_obs_width_and_net_builds(cfg):
    from rl.tests.test_agent import synthetic_panel
    p = synthetic_panel()
    env = PortfolioEnv(p, cfg, seed_krw=3_000_000)
    env.reset(p.dates[30])
    b = ObsBuilder(p, n_max=5, train_end="2021-06-30")
    n0 = b.n_feat
    net = build_net(b, {"afford": 1, "min_lot": 1})
    assert b.n_feat == n0 + N_AFFORD and b.min_lot
    o = b.build(env)
    assert o.X.shape[1] == b.n_feat
    assert np.isfinite(o.X).all()
    assert net is not None
    build_net(b, {})                                     # 옛 체크포인트 = 끔
    assert b.n_feat == n0 and not b.min_lot


def test_lift_mode2_takes_from_bond_and_cash_when_no_etf(cfg):
    from rl.common import BOND
    env = _env(cfg, 5_000_000)
    w = {"000020": 0.05, ETF: 0.0, BOND: 0.5, CASH: 0.45}
    assert ObsBuilder.lift_min_lot(env, w, 1)["000020"] == pytest.approx(0.05)    # 1 = ETF에서만 → 그대로
    out = ObsBuilder.lift_min_lot(env, w, 2)
    assert out["000020"] * env.equity() >= env.p.at("close_raw", env.state.t, "000020")
    assert out[BOND] < 0.5 and out[CASH] == pytest.approx(0.45)                 # 단기채에서 먼저
    assert abs(sum(out.values()) - 1.0) < 1e-9
