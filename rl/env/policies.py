"""비교용 규칙 정책 — 같은 환경·비용·정수 주·방패로 나란히 평가한다 (설계서 16장 베이스라인, 모의 기간 후보 비교).

정책: policy(view, env) → {코드 또는 ETF/BOND/CASH: 비중}. view는 t일까지만 보인다.
RL 정책도 같은 형태로 꽂는다.
"""
from __future__ import annotations

import pandas as pd

from rl.common import CASH, ETF


def etf_only(view, env) -> dict:
    return {ETF: 0.99, CASH: 0.01}


def _stock_sleeve(picks: list[str], stock_w: float) -> dict:
    w = {c: stock_w / len(picks) for c in picks} if picks else {}
    w[CASH] = 0.01
    w[ETF] = 1.0 - 0.01 - sum(v for k, v in w.items() if k != CASH)
    return w


def _cands(view) -> pd.DataFrame:
    u = view.universe()
    cols = {n: view.row(n).reindex(u) for n in ("mom_12_1", "vol_20", "ivol_60", "inst_part_20", "tv20_krw")}
    return pd.DataFrame(cols).dropna(subset=["mom_12_1", "vol_20"])


def make(kind: str, n: int = 10, stock_w: float = 0.5, part_floor: float | None = None):
    """kind
    - mom: 12-1 모멘텀 상위 n (현재 실운용 규칙 v0)
    - lowvol: 60일 고유변동성 하위 n
    - mom_lowvol: 20일 변동성 하위 절반 안 모멘텀 상위 n
    part_floor: 외국인·기관 참여도(inst_part_20) 하위 이 비율을 먼저 제외 (예: 0.3)
    """
    def policy(view, env) -> dict:
        c = _cands(view)
        if part_floor is not None and len(c):
            c = c[c["inst_part_20"] >= c["inst_part_20"].quantile(part_floor)]
        if kind == "mom":
            picks = c["mom_12_1"].nlargest(n).index
        elif kind == "lowvol":
            picks = c["ivol_60"].dropna().nsmallest(n).index
        elif kind == "mom_lowvol":
            c = c[c["vol_20"] <= c["vol_20"].median()]
            picks = c["mom_12_1"].nlargest(n).index
        else:
            raise ValueError(kind)
        return _stock_sleeve(list(picks), stock_w)
    policy.__name__ = f"{kind}{n}" + (f"_part{int(part_floor * 100)}" if part_floor else "")
    return policy
