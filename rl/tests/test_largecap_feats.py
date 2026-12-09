"""대형주 후보 특성 (rl.research.largecap_feats)."""
import numpy as np
import pandas as pd
import pytest

from rl.research.largecap_feats import rolling_beta


def test_rolling_beta_recovers_slope_and_uses_only_past():
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2020-01-01", periods=300)
    x = pd.Series(rng.normal(0, 0.02, 300), index=idx)
    y = pd.DataFrame({"a": 1.5 * x + rng.normal(0, 0.002, 300), "b": -0.5 * x + rng.normal(0, 0.002, 300)}, index=idx)
    b = rolling_beta(y, x)
    assert b["a"].iloc[-1] == pytest.approx(1.5, abs=0.05)
    assert b["b"].iloc[-1] == pytest.approx(-0.5, abs=0.05)
    assert b.iloc[:79].isna().all().all()                       # min_periods 80
    y2 = y.copy()
    y2.iloc[200:] = 0.0                                          # 미래를 바꿔도 과거 값은 그대로
    pd.testing.assert_series_equal(rolling_beta(y2, x)["a"].iloc[:200], b["a"].iloc[:200])


def test_rolling_beta_ignores_missing_rows():
    idx = pd.bdate_range("2020-01-01", periods=200)
    x = pd.Series(np.random.default_rng(2).normal(0, 0.02, 200), index=idx)
    y = pd.DataFrame({"a": 2.0 * x}, index=idx)
    y.iloc[::3] = np.nan
    assert rolling_beta(y, x)["a"].iloc[-1] == pytest.approx(2.0, abs=1e-6)


def test_earnings_reaction_available_after_second_day_and_kept():
    from rl.research.largecap_feats import earnings_reaction
    idx = pd.bdate_range("2021-01-04", periods=100)
    r = pd.DataFrame({"000010": 0.0, "000020": 0.0}, index=idx)
    r.iloc[10, 0], r.iloc[11, 0] = 0.05, 0.02                  # 발표일·다음 날 반응
    mkt = pd.Series(0.0, index=idx)
    mkt.iloc[10] = 0.01
    disc = pd.DataFrame({"stock_code": ["000010", "000020"], "report_nm": ["영업(잠정)실적(공정공시)", "주요사항보고서"],
                         "rcept_dt": [idx[10].strftime("%Y%m%d")] * 2})
    out = earnings_reaction(disc, r, mkt, keep=5)
    assert np.isnan(out.iloc[10, 0])                           # 발표일 종가엔 아직 이틀치가 없다
    assert out.iloc[11, 0] == pytest.approx(0.06)               # (0.05−0.01) + 0.02
    assert out.iloc[15, 0] == pytest.approx(0.06) and np.isnan(out.iloc[16, 0])
    assert out["000020"].isna().all()                          # 잠정실적이 아닌 공시는 무시
