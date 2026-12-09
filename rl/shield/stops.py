"""종목 단위 규칙 — 설계서 10.2절, 7.1절(일봉 손절 체결, V14).

우선순위: 악재 공시 > 절대 손절 > 트레일링 > 시간 손절.
가격·최고가·ATR은 배당 조정 가격 기준으로 넘긴다(V3, 배당락 하락을 손실로 보지 않게).
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Position:
    code: str
    avg_cost: float
    peak: float               # 보유 중 최고가
    holding_days: int
    rel_kospi: float = 0.0    # 보유 기간 KOSPI 대비 수익률 차
    minutes_below_trailing: int = 0
    halted: bool = False


@dataclass(frozen=True)
class StopDecision:
    action: str               # hold / sell_all / sell_half
    reason: str = ""          # bad_disclosure / stop_abs / stop_trailing / stop_time
    cooldown_days: int = 0


HOLD = StopDecision("hold")


def trailing_k(gain: float, cfg: dict) -> float:
    t = cfg["shield"]["trailing_atr"]
    if gain >= 0.30:
        return float(t["gain30"])
    if gain >= 0.10:
        return float(t["gain10"])
    return float(t["base"])


def trailing_level(peak: float, atr: float, gain: float, cfg: dict) -> float:
    return peak - trailing_k(gain, cfg) * atr


def check_position(pos: Position, price: float, atr: float, cfg: dict,
                   bad_disclosure: bool = False) -> StopDecision:
    sh = cfg["shield"]
    cd = sh["cooldown"]
    gain = price / pos.avg_cost - 1
    if bad_disclosure:
        return StopDecision("sell_all", "bad_disclosure", cd["bad_disclosure"])
    if gain <= sh["abs_stop"]:
        return StopDecision("sell_all", "stop_abs", cd["stop"])
    max_gain = pos.peak / pos.avg_cost - 1
    if (price < trailing_level(pos.peak, atr, max_gain, cfg)
            and pos.minutes_below_trailing >= sh["trailing_atr"]["confirm_min"]):
        return StopDecision("sell_all", "stop_trailing", cd["stop"])
    ts = sh["time_stop"]
    if pos.holding_days >= ts["days"] and gain < 0 and pos.rel_kospi <= ts["rel_kospi"]:
        action = "sell_half" if ts["action"] == "half" else "sell_all"
        return StopDecision(action, "stop_time", cd["non_rebalance_sell"])
    return HOLD


def daily_stop_fill(open_: float, low: float, stop: float, slip: float) -> float | None:
    """일봉 환경의 손절 체결가 (V14, 보수적). 손절 미발동이면 None.

    시가 ≤ 손절선 → 시가에 체결(갭 하락). 저가 ≤ 손절선 < 시가 → 손절선에 체결.
    트레일링의 '5분 연속 하회'는 일봉에서 '저가 하회'로 근사한다.
    """
    if open_ <= stop:
        return open_ * (1 - slip)
    if low <= stop:
        return stop * (1 - slip)
    return None


def halted_value(last_price: float, qty: int, cfg: dict) -> float:
    """거래정지 종목 평가 (V20): 직전가 × (1 − 헤어컷)."""
    return last_price * qty * (1 - cfg["shield"]["halted_haircut"])


class CooldownBook:
    """재진입 쿨다운. day는 거래일 인덱스(정수)."""

    def __init__(self):
        self._until: dict[str, int] = {}
        self._sold_today: set[str] = set()

    def on_sell(self, code: str, day: int, cooldown_days: int) -> None:
        self._sold_today.add(code)
        if cooldown_days > 0:
            self._until[code] = max(self._until.get(code, -1), day + cooldown_days)

    def new_day(self) -> None:
        self._sold_today.clear()

    def can_buy(self, code: str, day: int) -> bool:
        return code not in self._sold_today and day > self._until.get(code, -1)
