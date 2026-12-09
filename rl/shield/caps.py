"""포트폴리오 상한 사영 — 설계서 7.3절 ③, 10.3절.

정책 내부(행동의 마지막 단계)와 방패가 같은 함수를 쓴다(P7).
초과분은 전부 KOSPI200 ETF로 옮긴다. 옮기는 양이 상한 위반량의 합과 같으므로
L1 거리 기준으로 가장 가까운 실현 가능 비중 중 하나다.

순서: 종목 수 → 종목·ADV 상한(자르기) → 업종(비례 축소) → 중형주(비례 축소) → 현금 최소.
뒤 단계는 비중을 줄이기만 하므로 앞 단계의 상한을 깨지 않는다.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from rl.common import BOND, CASH, ETF, stock_keys


@dataclass
class AssetMeta:
    sector: str = ""
    midcap: bool = False
    adv_cap: float = 1.0      # ADV 상한을 비중으로 환산한 값 (adv_frac × ADV20 / 운용 평가액)


@dataclass
class CapResult:
    weights: dict[str, float]
    moved: dict[str, float] = field(default_factory=dict)   # 사유별 ETF로 옮긴 비중

    @property
    def total_moved(self) -> float:
        return sum(self.moved.values())


def project_caps(w: dict[str, float], meta: dict[str, AssetMeta], caps: dict) -> CapResult:
    w = {k: max(float(v), 0.0) for k, v in w.items()}
    for k in (ETF, BOND, CASH):
        w.setdefault(k, 0.0)
    moved: dict[str, float] = {}

    def to_etf(reason: str, amount: float) -> None:
        if amount > 1e-12:
            w[ETF] += amount
            moved[reason] = moved.get(reason, 0.0) + amount

    # 1) 종목 수: 비중 상위 n개만 남김
    stocks = sorted(stock_keys(w), key=lambda c: w[c], reverse=True)
    for c in stocks[int(caps["n_stocks"]):]:
        to_etf("n_stocks", w.pop(c))

    # 2) 종목 상한 = min(종목 상한, ADV 상한)
    for c in stock_keys(w):
        cap = min(float(caps["stock"]), meta.get(c, AssetMeta()).adv_cap)
        if w[c] > cap:
            to_etf("stock_cap", w[c] - cap)
            w[c] = cap

    # 3) 업종 상한
    by_sector: dict[str, list[str]] = {}
    for c in stock_keys(w):
        by_sector.setdefault(meta.get(c, AssetMeta()).sector, []).append(c)
    for sector, codes in by_sector.items():
        total = sum(w[c] for c in codes)
        if total > caps["sector"]:
            k = caps["sector"] / total
            for c in codes:
                to_etf("sector_cap", w[c] * (1 - k))
                w[c] *= k

    # 4) 중형주 합계 상한
    mids = [c for c in stock_keys(w) if meta.get(c, AssetMeta()).midcap]
    total = sum(w[c] for c in mids)
    if total > caps["midcap"]:
        k = caps["midcap"] / total
        for c in mids:
            to_etf("midcap_cap", w[c] * (1 - k))
            w[c] *= k

    # 5) 현금 최소: ETF → 채권 ETF → 종목 비례 순으로 마련
    need = float(caps["cash_min"]) - w[CASH]
    for src in (ETF, BOND):
        if need <= 1e-12:
            break
        take = min(need, w[src])
        w[src] -= take
        w[CASH] += take
        need -= take
    if need > 1e-12:
        total = sum(w[c] for c in stock_keys(w))
        if total > 0:
            k = max(total - need, 0.0) / total
            for c in stock_keys(w):
                w[CASH] += w[c] * (1 - k)
                w[c] *= k

    return CapResult(weights={k: v for k, v in w.items() if v > 1e-12 or k in (ETF, BOND, CASH)},
                     moved=moved)


def cap_etf_share(w: dict[str, float], etf_max: float | None, stock_cap: float,
                  to_stocks: bool = True) -> tuple[dict[str, float], float]:
    """정책 출력의 KOSPI200 ETF 비중을 etf_max 이하로 (2026-11-06 사용자 결정: RL이 종목을 직접 고른다).

    넘친 몫은 정책이 고른 종목에 비중 비례로 종목 상한(stock_cap)까지 나누고, 그래도 남으면 단기채 ETF로.
    살 수 없는 종목(1주 가격·쿨다운 등) 몫을 ETF로 옮기는 뒤 단계는 집행 제약이라 이 상한을 넘을 수 있다.
    to_stocks=False면 종목에 나누지 않고 바로 단기채로 (상한 사영 뒤에 다시 부를 때 — 업종 상한을 깨지 않게).
    반환: (새 비중, 옮긴 양)
    """
    w = {k: max(float(v), 0.0) for k, v in w.items()}
    if etf_max is None or w.get(ETF, 0.0) <= etf_max + 1e-12:
        return w, 0.0
    excess = w[ETF] - etf_max
    w[ETF] = float(etf_max)
    moved = excess
    for _ in range(10 if to_stocks else 0):              # 상한에 걸린 종목을 빼고 다시 나눈다
        room = {c: stock_cap - w[c] for c in stock_keys(w) if w[c] > 0 and w[c] < stock_cap - 1e-12}
        tot = sum(w[c] for c in room)
        if excess <= 1e-12 or tot <= 0:
            break
        given = 0.0
        for c in room:
            add = min(excess * w[c] / tot, room[c])
            w[c] += add
            given += add
        excess -= given
    if excess > 1e-12:
        w[BOND] = w.get(BOND, 0.0) + excess
    return w, moved
