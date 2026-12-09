"""거래 비용 모델 — 설계서 18장.

학습 환경과 실전 주문 검증이 같은 코드를 쓴다(P7).
- 수수료: 매수·매도 공통
- 거래세: 매도만, 날짜별 세율 테이블(configs/costs.yaml), ETF 면제
- 슬리피지: 반스프레드 + η·σ·√(주문금액/ADV)  (V2, 제곱근 충격 모형)
- 호가 단위: 2023-01-25 통일 전후 테이블
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from datetime import date as Date

# (상한 미만 가격, 호가 단위). 마지막 항목은 상한 없음.
_TICK_UNIFIED = [(2_000, 1), (5_000, 5), (20_000, 10), (50_000, 50),
                 (200_000, 100), (500_000, 500), (math.inf, 1_000)]
_TICK_KOSPI_OLD = [(1_000, 1), (5_000, 5), (10_000, 10), (50_000, 50),
                   (100_000, 100), (500_000, 500), (math.inf, 1_000)]
_TICK_KOSDAQ_OLD = [(1_000, 1), (5_000, 5), (10_000, 10), (50_000, 50),
                    (math.inf, 100)]


def _as_date(d) -> Date:
    if isinstance(d, Date):
        return d
    return Date.fromisoformat(str(d)[:10])


def tick_size(price: float, market: str, on, costs_cfg: dict, is_etf: bool = False) -> int:
    if is_etf:
        return int(costs_cfg["tick"]["etf"])
    if _as_date(on) >= _as_date(costs_cfg["tick"]["unified_from"]):
        table = _TICK_UNIFIED
    else:
        table = _TICK_KOSDAQ_OLD if market == "KOSDAQ" else _TICK_KOSPI_OLD
    for upper, tick in table:
        if price < upper:
            return tick
    return table[-1][1]


def round_to_tick(price: float, tick: int, side: str) -> float:
    """매수는 올림, 매도는 내림 (체결가를 불리하게 = 보수적)."""
    n = price / tick
    n = math.ceil(n - 1e-9) if side == "BUY" else math.floor(n + 1e-9)
    return float(n * tick)


def sell_tax_rate(market: str, on, costs_cfg: dict, is_etf: bool = False) -> float:
    if is_etf:
        return float(costs_cfg["etf_sell_tax"])
    d = _as_date(on)
    rate = None
    for row in costs_cfg["sell_tax"]:
        if d >= _as_date(row["from"]):
            rate = row[market]
    if rate is None:
        raise ValueError(f"{d} 이전 세율이 costs.yaml에 없습니다")
    return float(rate)


def slippage_rate(order_value: float, adv: float, sigma: float, price: float,
                  tick: int, slip_cfg: dict) -> float:
    """반스프레드 + η·σ·√(주문금액/ADV), 상한 cap.

    sigma: 일(또는 분) 수익률 표준편차, adv: 같은 주기의 평균 거래대금.
    """
    half_spread = max(float(slip_cfg["min_half_spread"]), 0.5 * tick / price)
    if adv <= 0:
        return float(slip_cfg["cap"])
    impact = float(slip_cfg["eta"]) * sigma * math.sqrt(max(order_value, 0.0) / adv)
    return min(half_spread + impact, float(slip_cfg["cap"]))


@dataclass(frozen=True)
class TradeCost:
    fee: float
    tax: float
    slippage: float

    @property
    def total(self) -> float:
        return self.fee + self.tax + self.slippage


def trade_cost(side: str, value: float, market: str, on, costs_cfg: dict,
               slip_rate: float, is_etf: bool = False) -> TradeCost:
    """체결 금액 value(원)에 대한 비용(원)."""
    fee = value * float(costs_cfg["fee_rate"])
    tax = value * sell_tax_rate(market, on, costs_cfg, is_etf) if side == "SELL" else 0.0
    return TradeCost(fee=fee, tax=tax, slippage=value * slip_rate)
