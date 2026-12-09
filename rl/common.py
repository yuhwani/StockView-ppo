"""패키지 공통 상수.

비중(weights)은 dict[str, float]로 다룬다. 종목은 6자리 코드, 예외 자산은 아래 키.
"""
from __future__ import annotations

ETF = "KOSPI200_ETF"     # KOSPI200 ETF (잔차 정책의 기본값, 사다리 축소 대상)
BOND = "BOND_ETF"        # 단기채권 ETF (피난처)
CASH = "CASH"
SPECIAL = (ETF, BOND, CASH)


def stock_keys(w: dict[str, float]) -> list[str]:
    return [k for k in w if k not in SPECIAL]


def normalize(w: dict[str, float]) -> dict[str, float]:
    s = sum(w.values())
    if s <= 0:
        return {CASH: 1.0}
    return {k: v / s for k, v in w.items()}
