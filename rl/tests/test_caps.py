import numpy as np
import pytest

from rl.common import CASH, ETF, stock_keys
from rl.shield.caps import AssetMeta, project_caps


def _check_feasible(w, meta, caps):
    assert sum(w.values()) == pytest.approx(1.0)
    assert all(v >= -1e-12 for v in w.values())
    stocks = stock_keys(w)
    assert len([c for c in stocks if w[c] > 1e-12]) <= caps["n_stocks"]
    for c in stocks:
        assert w[c] <= min(caps["stock"], meta[c].adv_cap) + 1e-9
    sectors = {}
    for c in stocks:
        sectors[meta[c].sector] = sectors.get(meta[c].sector, 0) + w[c]
    assert all(v <= caps["sector"] + 1e-9 for v in sectors.values())
    assert sum(w[c] for c in stocks if meta[c].midcap) <= caps["midcap"] + 1e-9
    assert w[CASH] >= caps["cash_min"] - 1e-9


def test_n_stocks_and_stock_cap(cfg):
    caps = cfg["shield"]["caps"]
    w = {f"{i:06d}": 0.08 for i in range(12)}
    w[CASH] = 0.04
    meta = {c: AssetMeta(sector=f"s{i % 6}") for i, c in enumerate(stock_keys(w))}
    r = project_caps(w, meta, caps)
    assert len(stock_keys(r.weights)) == 10
    assert r.moved["n_stocks"] == pytest.approx(0.16)
    _check_feasible(r.weights, meta, caps)


def test_sector_and_adv_caps(cfg):
    caps = cfg["shield"]["caps"]
    w = {"A": 0.15, "B": 0.15, "C": 0.15, "D": 0.15, CASH: 0.40}
    meta = {"A": AssetMeta("반도체"), "B": AssetMeta("반도체"), "C": AssetMeta("반도체"),
            "D": AssetMeta("은행", adv_cap=0.05)}
    r = project_caps(w, meta, caps)
    semi = r.weights["A"] + r.weights["B"] + r.weights["C"]
    assert semi == pytest.approx(0.35)
    assert r.weights["D"] == pytest.approx(0.05)
    assert r.weights[ETF] == pytest.approx(0.10 + 0.10)
    _check_feasible(r.weights, meta, caps)


def test_cash_min_taken_from_etf_first(cfg):
    caps = cfg["shield"]["caps"]
    r = project_caps({ETF: 0.9, "A": 0.1}, {"A": AssetMeta("x")}, caps)
    assert r.weights[CASH] == pytest.approx(0.01)
    assert r.weights["A"] == pytest.approx(0.1)


def test_random_weights_always_feasible(cfg):
    caps = cfg["shield"]["caps"]
    rng = np.random.default_rng(0)
    codes = [f"{i:06d}" for i in range(40)]
    meta = {c: AssetMeta(sector=f"s{rng.integers(5)}", midcap=bool(rng.integers(2)),
                         adv_cap=float(rng.uniform(0.02, 0.3))) for c in codes}
    for _ in range(200):
        raw = rng.dirichlet(np.full(len(codes) + 3, 0.3))
        w = dict(zip(codes + [ETF, "BOND_ETF", CASH], raw))
        r = project_caps(w, meta, caps)
        _check_feasible(r.weights, meta, caps)
        # 옮긴 양만큼만 바뀐다 (L1 최소): 종목 감소분 합 = moved 합
        dec = sum(max(w[c] - r.weights.get(c, 0.0), 0) for c in codes)
        assert dec <= r.total_moved + 1e-9 + max(caps["cash_min"] - w[CASH], 0)


def test_cap_etf_share_moves_excess_to_stocks_then_bond():
    from rl.common import BOND
    from rl.shield.caps import cap_etf_share
    w, moved = cap_etf_share({ETF: 0.80, "000010": 0.10, "000020": 0.05, CASH: 0.05}, 0.30, 0.15)
    assert w[ETF] == pytest.approx(0.30) and moved == pytest.approx(0.50)
    assert w["000010"] == pytest.approx(0.15) and w["000020"] == pytest.approx(0.15)   # 종목 상한까지
    assert w[BOND] == pytest.approx(0.35)                                               # 남은 몫은 단기채
    assert sum(w.values()) == pytest.approx(1.0)


def test_cap_etf_share_noop_under_cap_or_disabled():
    from rl.shield.caps import cap_etf_share
    w0 = {ETF: 0.25, "000010": 0.70, CASH: 0.05}
    assert cap_etf_share(w0, 0.30, 0.15) == (w0, 0.0)
    w1 = {ETF: 0.99, CASH: 0.01}
    assert cap_etf_share(w1, None, 0.15) == (w1, 0.0)                  # 비교용 ETF 100% 정책은 상한 없음
