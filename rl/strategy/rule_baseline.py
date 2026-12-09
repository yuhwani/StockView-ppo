"""규칙 베이스라인 — KOSPI200 ETF 코어 + 12-1 모멘텀 상위 n (설계서 16.2, 20.1).

실계좌 첫 정책이자 RL의 비교 대상. RL 상위 정책과 같은 출력(목표 비중 dict)을 내고
같은 방패(상한 사영 → 사다리 → 분할 진입)를 거친다.

목표 비중 키: 6자리 종목코드, common.ETF(KOSPI200 ETF), common.BOND(단기채 ETF), common.CASH.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from rl.common import BOND, CASH, ETF
from rl.data.listing import common_stocks, read_listing, tradable
from rl.shield.caps import AssetMeta, project_caps

MODEL_VERSION = "upper_rule_mom12_1_v0"


@dataclass
class Candidate:
    code: str
    name: str
    mom: float
    tv20: float          # 20일 평균 거래대금 (원)
    sector: str
    size: str


@dataclass
class TargetResult:
    weights: dict[str, float]
    raw: dict[str, float]
    picks: list[Candidate] = field(default_factory=list)
    cap_moved: dict[str, float] = field(default_factory=dict)
    n_candidates: int = 0
    skipped: dict[str, int] = field(default_factory=dict)
    meta: dict[str, AssetMeta] = field(default_factory=dict)
    ranking: list[Candidate] = field(default_factory=list)   # 모멘텀 상위 후보 (웹 '전략 보기'용 기록)


def momentum(adj_close: pd.Series, skip: int, lookback: int) -> float | None:
    """12-1: P[t−skip] / P[t−lookback] − 1. 행 수가 모자라면 None."""
    s = adj_close.dropna()
    if len(s) < lookback + 1:
        return None
    p_recent, p_old = float(s.iloc[-1 - skip]), float(s.iloc[-1 - lookback])
    return p_recent / p_old - 1 if p_old > 0 else None


def scan(data_dir: Path, asof: pd.Timestamp, cfg: dict) -> tuple[list[Candidate], dict[str, int], pd.DataFrame]:
    """후보 스크리닝 + 모멘텀. asof까지의 데이터만 쓴다(시점 규칙 5.3)."""
    u, b = cfg["universe"], cfg["baseline"]
    lst = read_listing(data_dir / "meta")
    if lst is None:
        raise RuntimeError("meta/listing.parquet 없음 — 일봉 수집 meta 단계를 먼저 실행하세요")
    base = tradable(common_stocks(lst))
    base = base[base["Marcap"] >= u["min_mcap_krw"]]
    skipped = {"no_data": 0, "stale": 0, "short": 0, "illiquid": 0}
    out: list[Candidate] = []
    for r in base.itertuples():
        f = data_dir / "daily" / f"{r.Code}.parquet"
        if not f.exists():
            skipped["no_data"] += 1
            continue
        d = pd.read_parquet(f, columns=["adj_close", "value_mn"])
        d = d[d.index <= asof]
        if d.empty or d.index[-1] != asof:
            skipped["stale"] += 1
            continue
        if len(d) < max(u["min_listed_days"], b["mom_lookback"]) + 1:
            skipped["short"] += 1
            continue
        tv20 = float(d["value_mn"].tail(20).mean()) * 1e6
        if tv20 < u["min_tv20_krw"]:
            skipped["illiquid"] += 1
            continue
        m = momentum(d["adj_close"], b["mom_skip"], b["mom_lookback"])
        if m is None:
            skipped["short"] += 1
            continue
        out.append(Candidate(r.Code, r.Name, m, tv20, r.Sector or "기타", r.Size))
    out.sort(key=lambda c: c.mom, reverse=True)
    return out[: u["max_candidates"]], skipped, base


def targets(data_dir: Path, asof: pd.Timestamp, equity: float, cfg: dict) -> TargetResult:
    b, caps = cfg["baseline"], cfg["shield"]["caps"]
    cands, skipped, _ = scan(data_dir, asof, cfg)
    pool = [c for c in cands if c.mom > 0] if b.get("require_positive_mom") else cands
    picks = pool[: int(b["n"])]
    each = float(b["stock_weight"]) / max(int(b["n"]), 1)
    raw = {c.code: each for c in picks}
    raw[CASH] = float(caps["cash_min"])
    raw[ETF] = max(1.0 - sum(v for k, v in raw.items()), 0.0)
    raw[BOND] = 0.0
    meta = {c.code: AssetMeta(sector=c.sector, midcap=c.size != "대형주",
                              adv_cap=(caps["adv_frac"] * c.tv20 / equity) if equity > 0 else 1.0)
            for c in picks}
    res = project_caps(dict(raw), meta, caps)
    return TargetResult(res.weights, raw, picks, res.moved, len(cands), skipped, meta, cands[:30])


def is_rebalance_day(asof: pd.Timestamp, last_decision_date: str | None, cfg: dict) -> bool:
    """월간: 지난 결정과 달이 바뀌었으면 리밸런싱 (= 그달 첫 거래일 장 마감 후 결정)."""
    if not last_decision_date:
        return True
    last = pd.Timestamp(last_decision_date)
    if cfg["baseline"]["rebalance"] == "daily":
        return True
    return (asof.year, asof.month) != (last.year, last.month)
