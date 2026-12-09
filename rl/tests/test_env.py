"""상위 환경 E0 검사 — ① ETF 100% = 보유 수익 ② 비용·정수 주·최소 주문 ⑤ 손절·상장폐지·시점 규칙."""
import math

import numpy as np
import pandas as pd
import pytest

from rl.common import CASH, ETF
from rl.config import load_config
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.env import policies as pol

ETF_CODE = "069500"


def make_panel(n=80, prices=None, low=None, open_=None, ret_override=None):
    idx = pd.bdate_range("2024-01-02", periods=n)
    codes = [ETF_CODE, "000010", "000020"]
    base = {ETF_CODE: 30000.0, "000010": 10000.0, "000020": 400000.0}
    rng = np.random.default_rng(1)
    close = pd.DataFrame({c: base[c] * np.exp(np.cumsum(0.01 * rng.standard_normal(n))) for c in codes}, idx)
    if prices is not None:
        for c, v in prices.items():
            close[c] = v
    ret = close.pct_change()
    px = close / close.iloc[0]
    one = pd.DataFrame(1.0, idx, codes)
    f = {"px": px, "ret": ret, "close_raw": close, "open_rel": one.copy(), "high_rel": one.copy() * 1.01,
         "low_rel": one.copy() * 0.99, "tv20_krw": pd.DataFrame(1e11, idx, codes),
         "vol_20": pd.DataFrame(0.01, idx, codes),
         "universe": pd.DataFrame({ETF_CODE: False, "000010": True, "000020": True}, idx),
         "mom_12_1": pd.DataFrame({ETF_CODE: 0.0, "000010": 0.5, "000020": 0.1}, idx),
         "ivol_60": pd.DataFrame(0.01, idx, codes), "inst_part_20": pd.DataFrame(0.2, idx, codes)}
    if low is not None:
        for (c, i), v in low.items():
            f["low_rel"].iloc[i, codes.index(c)] = v
    if open_ is not None:
        for (c, i), v in open_.items():
            f["open_rel"].iloc[i, codes.index(c)] = v
    market = pd.DataFrame({"kospi200": close[ETF_CODE] / 100}, idx)
    return Panel(f, market)


@pytest.fixture
def cfg():
    return load_config()


def test_etf_only_tracks_etf_buy_and_hold(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=10_000_000)
    df = run(env, pol.etf_only, p.dates[0], rebalance="daily")
    etf = p.f["close_raw"][ETF_CODE]
    bh = etf.iloc[-1] / etf.iloc[1]                         # 둘째 날 매수
    got = df["equity"].iloc[-1] / df["equity"].iloc[0]
    # 99% 투자 + 정수 주 + 매수 비용 → 보유 수익과 1% 안쪽으로 일치
    assert abs(got - (0.99 * bh + 0.01)) < 0.01


def test_integer_shares_and_min_order(cfg):
    """시드 500만에서 1주 40만 원 종목의 1% 목표(5만 원)는 생략, 1만 원 종목은 정수 주로."""
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=5_000_000)
    env.reset(p.dates[0])
    env.step({"000010": 0.2, "000020": 0.01, ETF: 0.78, CASH: 0.01})
    h = env.state.hold
    assert "000020" not in h and "000010" in h
    val = h["000010"].units * env._px("000010", env.state.t)
    raw = p.f["close_raw"]["000010"].iloc[1]
    q = val / raw
    assert abs(q - round(q)) < 1e-6                         # 정수 주
    assert env.state.cash > 0 and env.equity() < 5_000_000  # 비용 차감


def test_gap_down_stop_fills_at_open(cfg):
    n = 30
    p = make_panel(n=n, prices={"000010": [10000.0] * 10 + [8000.0] * (n - 10)},
                   open_={("000010", 10): 1.0})
    env = PortfolioEnv(p, cfg, seed_krw=10_000_000)
    env.reset(p.dates[0])
    env.step({"000010": 0.15, ETF: 0.84, CASH: 0.01})
    for _ in range(12):
        info = env.step(env.weights_now())
        if info.stops:
            break
    assert info.stops == ["000010"] and "000010" not in env.state.hold
    assert env.state.cooldown["000010"] > env.state.t


def test_delisted_holding_is_cashed_out_with_haircut(cfg):
    n = 30
    prices = {"000020": [400000.0] * 15 + [np.nan] * (n - 15)}
    p = make_panel(n=n, prices=prices)
    p.f["px"]["000020"] = p.f["close_raw"]["000020"] / 400000.0
    p.a["px"] = p.f["px"].to_numpy()
    env = PortfolioEnv(p, cfg, seed_krw=100_000_000)
    env.reset(p.dates[0])
    env.step({"000020": 0.1, ETF: 0.89, CASH: 0.01})
    v_before = env.state.hold["000020"].units * env._px("000020", env.state.t)
    for _ in range(16):
        env.step(env.weights_now())
    assert "000020" not in env.state.hold
    assert v_before * 0.69 < env.state.cash < v_before * 0.71 + 2_000_000   # 30% 헤어컷 (남은 현금 포함 대략)


def test_view_hides_future(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg)
    env.reset(p.dates[5])
    h = env.view.hist("px", 1000)
    assert h.index[-1] == p.dates[5] and len(h) == 6


def test_reward_matches_formula(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg, lambda_down=2.0, kappa=0.0)
    env.reset(p.dates[0])
    info = env.step(pol.etf_only(env.view, env))
    exp = math.log(1 + info.ret) - math.log(1 + info.bench_ret) - 2.0 * max(0.0, -info.ret)
    assert abs(info.reward - exp) < 1e-12


def test_policies_and_metrics_run(cfg):
    p = make_panel(n=120)
    env = PortfolioEnv(p, cfg, seed_krw=50_000_000)
    for f in (pol.etf_only, pol.make("mom", n=2), pol.make("lowvol", n=2), pol.make("mom", n=2, part_floor=0.3)):
        m = metrics(run(env, f, p.dates[0]))
        assert set(m) >= {"cagr", "vol", "mdd", "excess", "risk_ok"}


def test_unbuyable_new_stock_goes_to_etf_like_trader(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=5_000_000)
    env.reset(p.dates[0])
    w = env.shield({"000020": 0.01, ETF: 0.98, CASH: 0.01})      # 40만 원짜리 1% = 5만 원 → 0주
    assert "000020" not in w and w[ETF] > 0.985


def test_rl_etf_cap_applies_only_when_set(cfg):
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=10_000_000, etf_max=0.30)
    env.reset(p.dates[0])
    w = env.shield({"000010": 0.05, ETF: 0.90, CASH: 0.05})
    assert w[ETF] <= 0.30 + 1e-9 and w["000010"] == pytest.approx(0.15)   # 넘친 ETF 몫이 고른 종목으로
    plain = PortfolioEnv(p, cfg, seed_krw=10_000_000)
    plain.reset(p.dates[0])
    assert plain.shield({ETF: 0.99, CASH: 0.01})[ETF] > 0.98                # 비교용 ETF 100%는 그대로


def test_hold_day_keeps_unbuyable_etf_exemption(cfg):
    """2026-11-18 B1: 결정일에 못 사는 종목 몫으로 ETF가 30%를 넘으면(집행 제약 예외), 결정 사이 날
    hold_target()을 다시 방패에 넣어도 ETF를 30%로 깎지 않는다(실운용 trader와 같게) — 정책이 고르지 않은 매매 없음."""
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=1_000_000, etf_max=0.30)
    env.reset(p.dates[0])
    env.step({"000010": 0.15, "000020": 0.15, ETF: 0.30, CASH: 0.40})   # 40만 원짜리 15% = 15만 원 → 0주 → ETF로
    assert env.weights_now()[ETF] > 0.40
    info = env.step(env.hold_target(), hold=True)
    assert info.turnover == pytest.approx(0.0, abs=1e-9)
    assert env.weights_now()[ETF] > 0.40
    # 옛 동작(hold 표시 없이 다시 방패): ETF를 30%로 깎아 매도가 생긴다 — 결함이 무엇이었는지 기록
    old = PortfolioEnv(p, cfg, seed_krw=1_000_000, etf_max=0.30)
    old.reset(p.dates[0])
    old.step({"000010": 0.15, "000020": 0.15, ETF: 0.30, CASH: 0.40})
    assert old.step(old.hold_target()).turnover > 0.05


def test_time_stop_sells_half_once(cfg):
    """60거래일 이상 보유 + 손실 + 같은 기간 KOSPI200보다 10%p 이상 부진 → 절반 매도, 종목당 한 번."""
    from rl.env.portfolio import Holding
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=10_000_000)
    env.reset(p.dates[10])
    s, t = env.state, env.state.t
    px = env._px("000010", t)
    s.hold["000010"] = Holding(units=200.0, cost=px * 1.05, peak=px * 1.001, days=60,
                               k_entry=float(env.bench[t]) / 1.12)   # 지수는 매수 후 +12%
    s.cash -= 200.0 * px
    w = env.weights_now()
    env.step(w)
    h = env.state.hold.get("000010")
    assert h is not None and h.units == pytest.approx(100.0) and h.tstop_done
    env.step(env.weights_now())
    assert env.state.hold["000010"].units == pytest.approx(100.0)        # 다음 날 또 팔지 않음


def test_env_daily_buy_cap_carries_unbought_target_to_next_day(cfg):
    """2026-11-11: 실운용은 하루 정책 매수 ≤ 평가액 60%. env_daily_buy_cap을 켜면 env도 같게, 못 산 몫은 다음 날."""
    p = make_panel()
    env = PortfolioEnv(p, cfg, seed_krw=10_000_000)
    env.reset(p.dates[0])
    env.step({ETF: 0.99, CASH: 0.01})
    assert env.state.carry is None and env.weights_now()[ETF] > 0.95       # 기본(끔): 한 번에 다 산다
    cfg["shield"]["env_daily_buy_cap"] = True
    env = PortfolioEnv(p, cfg, seed_krw=10_000_000)
    env.reset(p.dates[0])
    env.step({ETF: 0.99, CASH: 0.01})
    assert 0.5 < env.weights_now()[ETF] <= 0.61 and env.state.carry
    env.step(env.hold_target())                                            # 결정 사이 날: 남은 몫을 산다
    assert env.weights_now()[ETF] > 0.95 and env.state.carry is None
    assert env.hold_target() == env.weights_now()


def test_lot_rounding_and_cash_sweep_options(cfg):
    """2026-11-13 비교용 옵션 (기본 끔). 1주 가격 때문에 남는 현금을 줄이는 두 방법.
    000020은 40만 원 — 목표 15%(75만 원)인데 1주만 살 수 있어 35만 원이 남는다."""
    p = make_panel()
    res = {}
    for lot, sw in (("floor", False), ("nearest", False), ("floor", True)):
        cfg["shield"]["lot_rounding"], cfg["shield"]["cash_sweep"] = lot, sw
        env = PortfolioEnv(p, cfg, seed_krw=5_000_000, etf_max=0.3)
        env.reset(p.dates[0])
        env.step({ETF: 0.3, "000010": 0.15, "000020": 0.15, CASH: 0.4})
        res[(lot, sw)] = env.weights_now()
    floor, near, sweep = res[("floor", False)], res[("nearest", False)], res[("floor", True)]
    assert near["000020"] <= 0.15 + 1e-6                                     # 2주(80만)는 종목 상한 15% 초과 → 안 삼
    assert floor[CASH] > 0.45 and sweep[CASH] < floor[CASH] - 0.04             # 목표 현금을 넘는 몫은 KODEX 200으로
    assert sweep[ETF] > 0.33
    env.step(env.hold_target())                                               # 유지하는 날: 상한 넘은 ETF를 팔지 않음
    assert env.weights_now()[ETF] > 0.33


def test_cash_sweep_all_and_stops_modes(cfg):
    """cash_sweep=all: cash_min 넘는 현금은 전부 KODEX 200, 결정일에도 팔았다 다시 사지 않음. stops: 결정 목표 현금은 남김."""
    p = make_panel()
    w = {ETF: 0.3, "000010": 0.15, "000020": 0.15, CASH: 0.4}
    for mode in ("all", "stops"):
        cfg["shield"]["cash_sweep"] = mode
        env = PortfolioEnv(p, cfg, seed_krw=5_000_000, etf_max=0.3)
        env.reset(p.dates[0])
        env.state.dec_cash = 0.4
        env.step(w)
        c1, e1 = env.weights_now()[CASH], env.weights_now()[ETF]
        if mode == "all":
            assert c1 < 0.05 and e1 > 0.6
            env.step(w)                                                  # 다음 결정: ETF를 팔지 않는다
            assert env.weights_now()[ETF] > 0.6 and env.weights_now()[CASH] < 0.05
        else:
            assert 0.38 < c1 < 0.45
