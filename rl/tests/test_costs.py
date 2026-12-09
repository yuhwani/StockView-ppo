import pytest

from rl.env.costs import round_to_tick, sell_tax_rate, slippage_rate, tick_size, trade_cost


def test_sell_tax_by_date(cfg):
    c = cfg["costs"]
    assert sell_tax_rate("KOSPI", "2026-01-02", c) == 0.0020
    assert sell_tax_rate("KOSDAQ", "2026-11-03", c) == 0.0020
    assert sell_tax_rate("KOSPI", "2025-12-30", c) == 0.0015
    assert sell_tax_rate("KOSPI", "2019-06-03", c) == 0.0025
    assert sell_tax_rate("KOSPI", "2026-11-03", c, is_etf=True) == 0.0


def test_tick_size_unified_and_old(cfg):
    c = cfg["costs"]
    d = "2026-11-03"
    assert tick_size(1_999, "KOSPI", d, c) == 1
    assert tick_size(2_000, "KOSDAQ", d, c) == 5
    assert tick_size(49_950, "KOSPI", d, c) == 50
    assert tick_size(199_900, "KOSPI", d, c) == 100
    assert tick_size(600_000, "KOSPI", d, c) == 1_000
    assert tick_size(60_000, "KOSDAQ", "2022-06-01", c) == 100
    assert tick_size(60_000, "KOSPI", "2022-06-01", c) == 100
    assert tick_size(150_000, "KOSPI", "2022-06-01", c) == 500
    assert tick_size(30_000, "KOSPI", d, c, is_etf=True) == 5


def test_round_to_tick_is_conservative():
    assert round_to_tick(10_003, 10, "BUY") == 10_010
    assert round_to_tick(10_003, 10, "SELL") == 10_000
    assert round_to_tick(10_000, 10, "BUY") == 10_000


def test_slippage_sqrt_impact_units(cfg):
    s = cfg["costs"]["slippage"]["daily"]
    # 주문 0 → 반스프레드만 (호가 10원 / 50,000원 × 0.5 = 1bp → 최소 2bp)
    assert slippage_rate(0, 1e10, 0.02, 50_000, 10, s) == pytest.approx(0.0002)
    # 주문 = ADV의 1% → 0.5 × 0.02 × 0.1 = 10bp 충격 (v1.0 공식은 사실상 0이었다, V2)
    assert slippage_rate(1e8, 1e10, 0.02, 50_000, 10, s) == pytest.approx(0.0002 + 0.001)
    # 상한
    assert slippage_rate(1e12, 1e10, 0.05, 50_000, 10, s) == s["cap"]


def test_round_trip_cost_about_point_four_percent(cfg):
    c = cfg["costs"]
    slip = 0.0007
    buy = trade_cost("BUY", 1_000_000, "KOSPI", "2026-11-03", c, slip)
    sell = trade_cost("SELL", 1_000_000, "KOSPI", "2026-11-03", c, slip)
    assert buy.tax == 0
    assert sell.tax == pytest.approx(2_000)
    rt = (buy.total + sell.total) / 1_000_000
    assert 0.0030 < rt < 0.0045          # 설계서 10.3절 "한 바퀴 약 0.4%"
