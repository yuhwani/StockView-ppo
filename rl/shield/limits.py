"""일·주 한도, 주문 분할기, 회전율 예산 — 설계서 10.3절, 10.5절, 12.2절 (V1, V15, V16).

- 1회 주문: 분할기가 자식 주문 ≤ max_order_frac × 평가액으로 쪼갠다. 그래도 넘으면 거부.
- 일 주문 금액: 정책 주문만 집계. 방패·킬 스위치·분할 진입·잠금 재원 주문은 면제.
- 일 주문 건수: 자식 주문 포함, 면제 없음.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field

# 일 주문 금액 한도에서 면제되는 주문 사유 (V16)
EXEMPT_REASONS = frozenset({
    "shield_ladder", "shield_cap", "stop_abs", "stop_trailing", "stop_time",
    "bad_disclosure", "kill_switch", "ramp_in", "lock_funding",
})


def split_qty(qty: int, price: float, equity: float, max_frac: float) -> list[int]:
    """qty주를 자식 주문(각 금액 ≤ max_frac × equity)으로 나눈다. 가능한 한 균등하게."""
    if qty <= 0:
        return []
    max_qty = int(max_frac * equity // price)
    if max_qty <= 0:
        return [qty]               # 1주도 한도를 넘음 → check_orders에서 거부
    n = math.ceil(qty / max_qty)
    base, extra = divmod(qty, n)
    return [base + 1] * extra + [base] * (n - extra)


@dataclass
class DayOrderState:
    policy_value: float = 0.0     # 오늘 제출한 정책(비면제) **매수** 금액 (2026-11-11: 매도는 세지 않음)
    count: int = 0


@dataclass
class LimitCheck:
    accepted: list = field(default_factory=list)
    rejected: list = field(default_factory=list)   # (order, 사유)


def check_orders(orders: list, equity: float, day: DayOrderState, cfg: dict) -> LimitCheck:
    """orders: .value, .reason 속성을 가진 자식 주문들. day 상태를 갱신한다."""
    lim = cfg["shield"]["limits"]
    out = LimitCheck()
    for o in orders:
        if o.value > lim["max_order_frac"] * equity + 1e-6:
            out.rejected.append((o, "max_order_frac"))
            continue
        if day.count + 1 > lim["max_orders"]:
            out.rejected.append((o, "max_orders"))
            continue
        # 일 주문 금액 한도는 오작동으로 한꺼번에 사는 것을 막는 퓨즈 — **매수만** 센다.
        # 매도는 위험을 늘리지 않는다. 2026-11-11: 모델 교체로 전량 매도(54%) 후 판 돈으로 사는 주문이 막혀 하루 현금 77%
        counts = o.side == "BUY" and o.reason not in EXEMPT_REASONS
        if counts and day.policy_value + o.value > lim["max_daily_turnover"] * equity + 1e-6:
            out.rejected.append((o, "max_daily_turnover"))
            continue
        day.count += 1
        if counts:
            day.policy_value += o.value
        out.accepted.append(o)
    return out


def loss_limits(day_ret: float, week_ret: float, cfg: dict) -> dict:
    """일·주간 손실 한도 (10.5절). 다음 결정에 적용할 플래그."""
    lim = cfg["shield"]["limits"]
    return {
        "no_new_stocks": day_ret <= lim["daily_loss"],
        "buy_scale": lim["weekly_buy_scale"] if week_ret <= lim["weekly_loss"] else 1.0,
    }


class TurnoverBudget:
    """롤링 window일 편도 회전율 예산 (V1). 하루 회전율 = (매수 금액 + 매도 금액) / 2 / 평가액."""

    def __init__(self, cfg: dict):
        tb = cfg["shield"]["turnover_budget"]
        self.annual = float(tb["annual"])
        self.window = int(tb["window"])
        self.widen_at = float(tb["widen_at"])
        self.band = float(cfg["upper"]["no_trade_band"])
        self.band_wide = float(cfg["upper"]["no_trade_band_wide"])
        self.days: deque[float] = deque(maxlen=self.window)

    def record(self, buy_value: float, sell_value: float, equity: float) -> None:
        self.days.append((buy_value + sell_value) / 2 / equity if equity > 0 else 0.0)

    @property
    def budget(self) -> float:
        return self.annual * self.window / 252

    @property
    def usage(self) -> float:
        return sum(self.days) / self.budget if self.budget > 0 else 0.0

    def no_trade_band(self) -> float:
        return self.band_wide if self.usage > self.widen_at else self.band

    def allow_rebalance(self) -> bool:
        return self.usage < 1.0
