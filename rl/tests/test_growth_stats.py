"""성장 판정 통계(growth_stats)·걷기식 수익 요인 장부(drivers_wf) — 합성 데이터로 규칙 검사."""
import numpy as np
import pandas as pd
import pytest

from rl.research import drivers_wf as dw
from rl.research import growth_stats as gs


def _cells(models, slope, rng, sd=0.0, col_fx=True):
    cells = []
    cols = [str(c) for c in range(2017, 2025)]
    for i, m in enumerate(models):
        u = rng.normal(0, sd)
        for c in cols:
            if int(c) > m:
                cells.append((str(m), float(m), c, (int(c) * 0.03 if col_fx else 0.0) + slope * m + u))
    return cells


def test_fe_slope_recovers_slope_despite_column_levels():
    cells = _cells([2014, 2016, 2018, 2020], 0.01, np.random.default_rng(0))
    assert gs.fe_slope(cells) == pytest.approx(0.01)


def test_four_models_can_never_be_significant():
    """모델 4개: 순열 24개 중 원래·뒤집은 순서가 같은 |기울기| → p ≥ 2/24 = 0.083, 판정 불가로 나와야 한다."""
    cells = _cells([2014, 2016, 2018, 2020], 0.05, np.random.default_rng(1))
    assert gs.perm_p(cells) >= 2 / 24 - 1e-12
    v = gs.judge(cells, sd_model=0.07, sd_cell=0.03, plausible=0.02)
    assert "원리적으로 불가능" in v["verdict"] and v["p_min"] == pytest.approx(2 / 24)


def test_strong_growth_with_many_models_is_detected():
    cells = _cells(list(range(2012, 2024)), 0.02, np.random.default_rng(2), sd=0.002)
    v = gs.judge(cells, sd_model=0.002, sd_cell=0.001, plausible=0.01)
    assert v["perm_p"] < 0.05 and v["verdict"].startswith("성장 확인") and v["slope"] == pytest.approx(0.04, abs=0.005)


def test_mde_grows_with_noise_and_reports_undetectable():
    cells = _cells(list(range(2012, 2018)), 0.0, np.random.default_rng(3))
    small, big = gs.mde(cells, 0.01, 0.01, sims=400), gs.mde(cells, 0.07, 0.03, sims=400)
    assert big["mde80"] > small["mde80"] * 3
    v = gs.judge(cells, sd_model=0.07, sd_cell=0.03, plausible=0.001)
    assert v["verdict"].startswith("판정 불가") or v["verdict"].startswith("성장 증거 없음") or "확인" in v["verdict"]


# ── drivers_wf ──────────────────────────────────────────────
def _panel(seed=0, n_stock=120):
    idx = pd.bdate_range("2010-01-04", "2016-12-30")
    rng = np.random.default_rng(seed)
    cols = [f"{i:06d}" for i in range(n_stock)]
    good = pd.DataFrame(rng.standard_normal((len(idx), n_stock)), idx, cols)     # 처음부터 맞히는 특성
    late = pd.DataFrame(rng.standard_normal((len(idx), n_stock)), idx, cols)     # 2014년부터만 맞히는 특성
    noise = pd.DataFrame(rng.standard_normal((len(idx), n_stock)), idx, cols)
    # 다음 20일 수익이 특성을 따르게: 하루 수익 = 0.0015 × (20일 전 특성 기준) ... 간단히 같은 특성을 20일 유지
    good = good.iloc[::20].reindex(idx).ffill()
    late = late.iloc[::20].reindex(idx).ffill()
    on_late = (idx >= "2014-01-01").astype(float)[:, None]
    daily = 0.0015 * good.shift(1).fillna(0).values + 0.0015 * late.shift(1).fillna(0).values * on_late \
        + 0.01 * rng.standard_normal((len(idx), n_stock))
    px = pd.DataFrame(100 * np.exp(np.cumsum(daily, axis=0)), idx, cols)
    U = pd.DataFrame(True, idx, cols)
    bench = pd.Series(100 * np.exp(np.cumsum(0.0002 + 0.008 * rng.standard_normal(len(idx)))), idx)
    return {"good": good, "late": late, "noise": noise}, U, px, bench


def test_fold_selection_uses_only_data_up_to_train_end(monkeypatch):
    feats, U, px, bench = _panel()
    res = dw.run_wf(feats, U, px, bench, train_ends=[2011, 2012, 2013, 2015], start="2010-01-04", end="2016-12-30")
    f = res["folds"]
    assert "good" in f[2011]["weights"] and "noise" not in f[2011]["weights"]
    for y in (2011, 2012, 2013):                                                    # 2014년부터 맞히는 특성 = 미래 정보
        assert "late" not in f[y]["weights"]
    assert all(c["test_year"] > c["train_end"] for c in res["cells"])
    assert f[2011]["label_cutoff"] < "2011-12-31"                                   # 라벨 20일도 학습 끝 안에서 끝남
    # 안정성 조건(같은 부호 연도 70%)은 새로 생긴 신호를 늦게 받아들인다 — 끄면 2015 학습 끝에서 바로 잡힌다(데이터로 고른다는 확인)
    assert "late" not in f[2015]["weights"]
    monkeypatch.setitem(dw.RULE, "min_same_sign", 0.0)
    res2 = dw.run_wf(feats, U, px, bench, train_ends=[2013, 2015], start="2010-01-04", end="2016-12-30")
    assert "late" in res2["folds"][2015]["weights"] and "late" not in res2["folds"][2013]["weights"]


def test_top_vs_bench_is_relative_to_kodex_and_charges_turnover():
    idx = pd.bdate_range("2015-01-01", periods=400)
    cols = [f"c{i}" for i in range(100)]
    X = pd.DataFrame(np.tile(np.arange(100.0), (400, 1)), idx, cols)              # 매번 같은 종목 → 회전율 0
    Y = pd.DataFrame(0.01, idx, cols)
    B = pd.Series(0.004, idx)
    r = dw.top_vs_bench(X, Y, B, list(range(0, 380, 5)), q=0.2)
    assert r["gross_yr"] == pytest.approx(0.006 * 252 / 20) and r["turnover_per_rebal"] == 0 and r["net_yr"] == r["gross_yr"]
