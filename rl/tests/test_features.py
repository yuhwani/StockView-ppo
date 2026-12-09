import numpy as np
import pandas as pd
import pytest

from rl.data.features import (TIER1, align_us_to_kr, cross_sectional_rank, market_features,
                              tier1_features, total_return_close)


def _panel(n_days=420, n_codes=6, seed=1):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n_days)
    codes = [f"{i:06d}" for i in range(n_codes)]
    close = pd.DataFrame(10_000 * np.exp(np.cumsum(rng.normal(0, 0.02, (n_days, n_codes)), 0)),
                         idx, codes)
    close.iloc[:100, -1] = np.nan                     # 늦게 상장한 종목
    volume = pd.DataFrame(rng.integers(1e4, 1e6, (n_days, n_codes)).astype(float), idx, codes)
    tvalue = volume * close
    kospi = pd.Series(2_500 * np.exp(np.cumsum(rng.normal(0, 0.01, n_days))), idx)
    return close, volume, tvalue, kospi


def test_e0_4_future_change_does_not_alter_past():
    """E0-④: t 이후 데이터를 바꾸거나 잘라도 t까지의 특성·순위는 그대로."""
    close, volume, tvalue, kospi = _panel()
    t = 300
    full = tier1_features(close, volume, tvalue, kospi)
    c2 = close.copy()
    c2.iloc[t + 1:] *= 3.0                             # 미래를 크게 바꿈
    v2 = volume.copy()
    v2.iloc[t + 1:] = 1.0
    changed = tier1_features(c2, v2, v2 * c2, kospi * 0 + kospi.iloc[0])
    cut = tier1_features(close.iloc[:t + 1], volume.iloc[:t + 1], tvalue.iloc[:t + 1],
                         kospi.iloc[:t + 1])
    for name in TIER1:
        pd.testing.assert_frame_equal(full[name].iloc[:t + 1], cut[name], check_freq=False)
        if name not in ("ivol_60", "rs_20"):           # 이 둘은 KOSPI를 같이 바꿨으므로 제외
            pd.testing.assert_frame_equal(full[name].iloc[:t + 1], changed[name].iloc[:t + 1],
                                          check_freq=False)
        r_full, _ = cross_sectional_rank(full[name])
        r_cut, _ = cross_sectional_rank(cut[name])
        pd.testing.assert_frame_equal(r_full.iloc[:t + 1], r_cut, check_freq=False)


def test_rank_range_and_missing_flag():
    close, volume, tvalue, kospi = _panel()
    f = tier1_features(close, volume, tvalue, kospi)
    rank, missing = cross_sectional_rank(f["mom_12_1"])
    assert rank.min().min() >= 0 and rank.max().max() <= 1
    assert missing.iloc[260, -1] == 1.0                # 상장 160일차 → 12-1 모멘텀 계산 불가
    assert rank.iloc[260, -1] == 0.5
    assert missing.iloc[400].sum() == 0


def test_universe_mask_ranks_within_candidates():
    df = pd.DataFrame([[1.0, 2.0, 3.0, 4.0]], columns=list("ABCD"))
    uni = pd.DataFrame([[True, True, False, True]], columns=list("ABCD"))
    rank, _ = cross_sectional_rank(df, uni)
    assert rank.iloc[0].tolist()[:2] == [0.0, 0.5]
    assert np.isnan(rank.iloc[0, 2]) and rank.iloc[0, 3] == 1.0


def test_us_data_shifted_one_day():
    """5.3절: 한국 t일에는 미국 t−1일 이전 값만 (같은 날짜 값 사용 금지)."""
    kr = pd.DatetimeIndex(["2026-11-02", "2026-11-03", "2026-11-04"]).tz_localize("Asia/Seoul")
    us = pd.Series([1.0, 2.0, 3.0], pd.DatetimeIndex(["2026-10-30", "2026-11-02", "2026-11-03"]),
                   name="nasdaq")
    out = align_us_to_kr(us, kr)
    assert out["nasdaq"].tolist() == [1.0, 2.0, 3.0]


def test_total_return_neutralizes_ex_dividend_drop():
    idx = pd.bdate_range("2026-12-28", periods=3)
    close = pd.DataFrame({"A": [10_000.0, 9_700.0, 9_700.0]}, idx)   # 배당락 −300원
    div = pd.DataFrame({"A": [0.0, 300.0, 0.0]}, idx)
    tr = total_return_close(close, div)
    assert tr["A"].iloc[1] == pytest.approx(10_000.0)
    assert total_return_close(close, None) is close


def test_market_features_shape():
    close, volume, tvalue, kospi = _panel()
    m = market_features(kospi, kospi * 0.3, close)
    assert list(m.columns) == ["kospi_ret_1", "kospi_ret_20", "kosdaq_ret_1", "kosdaq_ret_20",
                               "kospi_vol_20", "breadth"]
    assert m["breadth"].dropna().between(0, 1).all()
