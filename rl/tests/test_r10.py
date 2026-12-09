"""r10 (docs/verify/30): r9 + 후보 = 시가총액 상위 (자료 없는 날은 거래대금 순)."""
import numpy as np
import pandas as pd
import pytest

from rl.agent.obs import ObsBuilder
from rl.agent.prior import build_net
from rl.data.panel import market_cap
from rl.env.portfolio import Panel
from rl.tests.test_agent import synthetic_panel


def _with_mcap(start_known: int = 100):
    p = synthetic_panel()
    codes = list(p.f["close_raw"].columns)
    mc = pd.DataFrame(np.nan, index=p.dates, columns=codes)
    rank = {c: i for i, c in enumerate(codes)}                  # 뒤 종목일수록 시총 큼 (거래대금 순과 무관)
    for c in codes:
        mc.loc[p.dates[start_known]:, c] = 1e12 * (1 + rank[c])
    f = dict(p.f)
    f["mcap"] = mc
    return Panel(f, p.market)


def test_set_cand_orders_by_mcap_and_falls_back_before_data():
    p = _with_mcap(100)
    b = ObsBuilder(p, n_max=3, train_end="2021-06-30")
    tv_early, tv_late = list(b.order[50]), list(b.order[200])
    b.set_cand("mcap")
    assert list(b.order[50]) == tv_early                         # 시총 모르는 날 = 거래대금 순 그대로
    late = [p.f["close_raw"].columns[i] for i in b.order[200]]
    assert late == ["000070", "000060", "000050"]               # 시총 큰 순
    b.set_cand("tv20")
    assert list(b.order[200]) == tv_late


def test_build_net_reads_cand_and_old_checkpoints_keep_tv20():
    p = _with_mcap(100)
    b = ObsBuilder(p, n_max=3, train_end="2021-06-30")
    build_net(b, {"cand": "mcap"})
    assert b.cand == "mcap"
    build_net(b, {})
    assert b.cand == "tv20"


def test_set_cand_mcap_needs_panel_column():
    b = ObsBuilder(synthetic_panel(), n_max=3, train_end="2021-06-30")
    with pytest.raises(ValueError):
        b.set_cand("mcap")


def test_market_cap_uses_shares_from_day_after_filing():
    idx = pd.bdate_range("2016-03-28", periods=6)
    close = pd.DataFrame({"000010": 1000.0}, index=idx)
    sd = pd.DataFrame({"stock_code": ["000010"], "bsns_year": [2015], "rcept_dt": ["20160329"], "shares": [5.0]})
    mc = market_cap(sd, close, close.pct_change())["000010"]
    assert np.isnan(mc.iloc[0]) and np.isnan(mc.iloc[1])          # 3-28, 공시일 3-29 당일도 아직
    assert mc.iloc[2] == pytest.approx(5000.0)                   # 3-30부터


def test_nightly_r10_is_r9_plus_mcap_candidates():
    from rl.agent import nightly as nt
    assert "r10" in nt.CHALLENGERS and nt.RUN_SEEDS["r10"] == 5
    ex = nt.RUN_EXTRA["r10"]
    assert ex[:len(nt.RUN_EXTRA["r9"])] == nt.RUN_EXTRA["r9"] and ex[-2:] == ["--cand", "mcap"]


def test_market_cap_follows_split_until_next_report():
    idx = pd.bdate_range("2018-03-01", periods=10)
    close = pd.DataFrame({"000010": [100.0] * 5 + [2.0] * 5}, index=idx)      # 50:1 분할
    ret = pd.DataFrame({"000010": [np.nan, 0, 0, 0, 0, 0.0, 0, 0, 0, 0]}, index=idx)   # 수정 수익률 = 0
    sd = pd.DataFrame({"stock_code": ["000010"], "rcept_dt": ["20180228"], "shares": [10.0]})
    mc = market_cap(sd, close, ret)["000010"]
    assert mc.iloc[-1] == pytest.approx(1000.0)                  # 주식 수 × 원 종가면 20


def test_market_cap_skips_report_with_unit_error():
    idx = pd.bdate_range("2022-03-01", periods=12)
    close = pd.DataFrame({"000010": 100.0}, index=idx)
    r = close.pct_change()
    days = ["20220228", "20220304", "20220310"]
    mid = pd.DataFrame({"stock_code": ["000010"] * 3, "rcept_dt": days, "shares": [10.0, 10000.0, 11.0]})
    mc = market_cap(mid, close, r)["000010"]
    assert mc.iloc[4] == pytest.approx(1000.0) and mc.iloc[-1] == pytest.approx(1100.0)   # 가운데 1000배는 건너뜀
    first = mid.assign(shares=[10000.0, 10.0, 11.0])
    mc = market_cap(first, close, r)["000010"]
    assert np.isnan(mc.iloc[2]) and mc.iloc[-1] == pytest.approx(1100.0)                  # 첫 보고서가 틀려도
    ok = mid.assign(shares=[10.0, 12.0, 13.0])
    assert market_cap(ok, close, r)["000010"].iloc[5] == pytest.approx(1200.0)            # 정상 증자는 반영


def test_market_cap_detects_split_after_trading_halt():
    idx = pd.bdate_range("2018-04-25", periods=8)
    close = pd.DataFrame({"000010": [100.0, 100.0, np.nan, np.nan, np.nan, 2.0, 2.0, 2.0]}, index=idx)
    ret = pd.DataFrame({"000010": [np.nan, 0.0, np.nan, np.nan, np.nan, 0.0, 0.0, 0.0]}, index=idx)
    sd = pd.DataFrame({"stock_code": ["000010"] * 2, "rcept_dt": ["20180424", "20180503"], "shares": [10.0, 500.0]})
    mc = market_cap(sd, close, ret)["000010"]
    assert mc.iloc[-1] == pytest.approx(1000.0) and mc.iloc[1] == pytest.approx(1000.0)   # 분할 전후 보고서 모두 살아남음


def test_market_cap_pulls_amended_report_to_original_deadline():
    idx = pd.bdate_range("2016-03-28", periods=10)
    close = pd.DataFrame({"000010": 1000.0}, index=idx)
    sd = pd.DataFrame({"stock_code": ["000010"], "bsns_year": [2015], "rcept_dt": ["20220217"], "shares": [5.0]})
    mc = market_cap(sd, close, close.pct_change())["000010"]
    assert np.isnan(mc.loc["2016-03-31"]) and mc.loc["2016-04-01"] == pytest.approx(5000.0)


def test_set_cand_fills_missing_mcap_from_trading_value():
    p = _with_mcap(100)
    f = dict(p.f)
    mc = f["mcap"].copy()
    tv = f["tv20_krw"]
    big = tv.iloc[200].drop("069500").idxmax()                    # 거래대금 1위인데 시총 자료 없음
    for c in mc.columns:
        mc[c] = mc[c].where(mc[c].isna(), tv[c] * 100)           # 시총 = 거래대금 × 100 (순서 같음)
    mc[big] = np.nan
    f["mcap"] = mc
    b = ObsBuilder(Panel(f, p.market), n_max=3, train_end="2021-06-30")
    b.set_cand("mcap")
    assert p.f["close_raw"].columns[b.order[200][0]] == big       # 빠지지 않고 1위로 채워짐
