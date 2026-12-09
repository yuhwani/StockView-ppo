import pytest

from rl.shield.stops import CooldownBook, Position, check_position, daily_stop_fill, trailing_k


def test_abs_stop(cfg):
    p = Position("A", avg_cost=10_000, peak=10_000, holding_days=3)
    d = check_position(p, 8_500, atr=300, cfg=cfg)
    assert (d.action, d.reason, d.cooldown_days) == ("sell_all", "stop_abs", 10)
    assert check_position(p, 8_600, atr=1_000, cfg=cfg).action == "hold"


def test_trailing_requires_confirmation_and_widens(cfg):
    assert trailing_k(0.05, cfg) == 2.5
    assert trailing_k(0.15, cfg) == 3.0
    assert trailing_k(0.35, cfg) == 3.5
    p = Position("A", avg_cost=10_000, peak=12_000, holding_days=10, minutes_below_trailing=4)
    # 최고 수익 +20% → k=3.0, 선 = 12,000 − 3×300 = 11,100
    assert check_position(p, 11_000, atr=300, cfg=cfg).action == "hold"   # 4분 하회
    p.minutes_below_trailing = 5
    assert check_position(p, 11_000, atr=300, cfg=cfg).reason == "stop_trailing"
    assert check_position(p, 11_200, atr=300, cfg=cfg).action == "hold"


def test_time_stop_half(cfg):
    p = Position("A", avg_cost=10_000, peak=10_100, holding_days=60, rel_kospi=-0.12)
    d = check_position(p, 9_500, atr=1_000, cfg=cfg)
    assert (d.action, d.reason, d.cooldown_days) == ("sell_half", "stop_time", 2)


def test_bad_disclosure_has_priority(cfg):
    p = Position("A", avg_cost=10_000, peak=10_000, holding_days=1)
    d = check_position(p, 8_000, atr=100, cfg=cfg, bad_disclosure=True)
    assert (d.reason, d.cooldown_days) == ("bad_disclosure", 20)


@pytest.mark.parametrize("open_, low, stop, expected", [
    (9_000, 8_800, 9_500, 9_000 * 0.999),     # 갭 하락 → 시가
    (10_000, 9_400, 9_500, 9_500 * 0.999),    # 장중 하회 → 손절선
    (10_000, 9_600, 9_500, None),
])
def test_daily_stop_fill(open_, low, stop, expected):
    got = daily_stop_fill(open_, low, stop, slip=0.001)
    assert got == (pytest.approx(expected) if expected else None)


def test_cooldown_book():
    cd = CooldownBook()
    cd.on_sell("A", day=5, cooldown_days=0)       # 리밸런싱 매도
    assert not cd.can_buy("A", 5)                  # 같은 날 재매수 금지
    cd.new_day()
    assert cd.can_buy("A", 6)
    cd.on_sell("B", day=5, cooldown_days=10)
    cd.new_day()
    assert not cd.can_buy("B", 15)
    assert cd.can_buy("B", 16)
