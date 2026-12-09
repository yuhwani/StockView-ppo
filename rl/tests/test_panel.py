"""패널 — 수정주가 정제, 상장폐지 근사, 시점 규칙(E0-④). 네트워크 없음."""
import numpy as np
import pytest
import pandas as pd

from rl.data import panel as pn


def frame(vals, start="2026-01-05"):
    idx = pd.bdate_range(start, periods=len(vals))
    return pd.DataFrame({"A": vals}, index=idx, dtype=float)


def test_adjusted_jump_with_flat_raw_is_dropped():
    adj = frame([100, 101, 909, 910])              # 수정주가만 9배 (원주가는 그대로)
    raw = frame([1000, 1010, 1010, 1011])
    r, bad = pn.clean_returns(adj, raw)
    assert bad["A"].iloc[2] and r["A"].iloc[2] == 0.0
    assert abs(r["A"].iloc[3] - (910 / 909 - 1)) < 1e-12


def test_quantized_tiny_adjusted_price_uses_raw():
    adj = frame([1, 2, 2])                          # 오래된 감자 이력 → 1·2원으로 반올림
    raw = frame([4010, 4100, 4120])
    r, bad = pn.clean_returns(adj, raw)
    assert bad["A"].iloc[1] and abs(r["A"].iloc[1] - (4100 / 4010 - 1)) < 1e-12


def test_old_limit_is_15pct():
    adj = frame([100, 120], start="2014-01-06")     # 2015-06 전 +20%는 불가능
    r, bad = pn.clean_returns(adj, frame([100, 100], start="2014-01-06"))
    assert bad["A"].iloc[1]
    adj2 = frame([100, 125])                        # 2026년 +25%는 정상
    r2, bad2 = pn.clean_returns(adj2, adj2)
    assert not bad2["A"].iloc[1] and abs(r2["A"].iloc[1] - 0.25) < 1e-12


def test_load_daily_delisted_and_halt(tmp_path):
    idx = pd.bdate_range("2026-01-05", periods=4)
    d = tmp_path / "daily"
    d.mkdir()
    c = [1000, 1000, 1100, 1200]
    pd.DataFrame({"open": c, "high": c, "low": [0, 0, 1050, 1150], "close": c, "adj_close": [None] * 4,
                  "volume": [10, 0, 20, 30], "value_mn": [None] * 4}, index=idx).to_parquet(d / "001047.parquet")
    pd.DataFrame({"open": [5], "high": [5], "low": [5], "close": [5], "adj_close": [5], "volume": [1],
                  "value_mn": [1]}, index=idx[:1]).to_parquet(d / "5930.parquet")   # 6자리 아닌 찌꺼기 파일
    out = pn.load_daily(d)
    assert list(out["close"].columns) == ["001047"]
    tv = out["tvalue"]["001047"]
    assert tv.iloc[0] == 1000 * 10 and np.isnan(tv.iloc[1])             # 근사 + 거래 없는 날 제외
    assert np.isnan(out["adj"]["001047"].iloc[1]) and out["adj"]["001047"].iloc[2] == 1100
    assert out["low_rel"]["001047"].iloc[0] == 1.0                      # 저가 0(FDR 결측) → 1.0
    assert abs(out["low_rel"]["001047"].iloc[2] - 1050 / 1100) < 1e-12


def _synthetic(n=320, k=4, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2024-01-02", periods=n)
    cols = [f"{i:05d}0" for i in range(k)]   # 보통주 형식 (끝자리 0)
    p = pd.DataFrame(1000 * np.exp(np.cumsum(0.02 * rng.standard_normal((n, k)), axis=0)), idx, cols)
    tv = pd.DataFrame(rng.uniform(1e9, 5e9, (n, k)), idx, cols)
    fl = {c: pd.DataFrame(rng.normal(0, 1e8, (n, k)), idx, cols) for c in pn.FLOW_COLS}
    return p, tv, fl


def test_point_in_time_features_do_not_change_when_future_changes():
    """E0-④: t일 이후 값을 바꿔도 t일까지의 특성은 같아야 한다."""
    p, tv, fl = _synthetic()
    cut = 250
    p2, tv2 = p.copy(), tv.copy()
    p2.iloc[cut + 1:] *= 3.0
    tv2.iloc[cut + 1:] *= 0.1
    fl2 = {k: v.copy() for k, v in fl.items()}
    for v in fl2.values():
        v.iloc[cut + 1:] = -v.iloc[cut + 1:] * 5
    alive = p.notna()
    for a, b in ((pn.flow_features(fl, tv), pn.flow_features(fl2, tv2)),
                 ({"u": pn.universe_mask(alive, tv)}, {"u": pn.universe_mask(alive, tv2)})):
        for name in a:
            pd.testing.assert_frame_equal(a[name].iloc[:cut + 1], b[name].iloc[:cut + 1], check_dtype=False)
    r1, _ = pn.clean_returns(p, p)
    r2, _ = pn.clean_returns(p2, p2)
    pd.testing.assert_frame_equal(r1.iloc[:cut + 1], r2.iloc[:cut + 1])


def test_low_participation_feature():
    p, tv, fl = _synthetic()
    fl["frgn"]["000000"] = 0.0
    fl["orgn"]["000000"] = 0.0
    f = pn.flow_features(fl, tv)
    last = f["inst_part_20"].iloc[-1]
    assert last["000000"] == 0.0 and (last.drop("000000") > 0).all()


def test_universe_requires_history_and_liquidity():
    p, tv, _ = _synthetic(n=300)
    tv.iloc[:, 0] = 1e8                                                 # 거래대금 1억 → 제외
    u = pn.universe_mask(p.notna(), tv)
    assert not u.iloc[100].any()                                        # 250일 전에는 아무도 없음
    assert not u.iloc[-1, 0] and u.iloc[-1, 1:].all()


def test_universe_excludes_preferred_and_etf():
    idx = pd.bdate_range("2024-01-02", periods=300)
    cols = ["005930", "005935", "069500"]
    alive = pd.DataFrame(True, idx, cols)
    tv = pd.DataFrame(5e9, idx, cols)
    u = pn.universe_mask(alive, tv, exclude=("069500",))
    assert list(u.iloc[-1][u.iloc[-1]].index) == ["005930"]


def test_disclosure_features_start_next_trading_day():
    idx = pd.bdate_range("2026-01-05", periods=30)
    disc = pd.DataFrame({"rcept_dt": ["20260107", "20260110", "20260107"],     # 01-10은 토요일
                         "stock_code": ["000010", "000010", "000020"],
                         "tone": ["severe", "good", None]})
    f = pn.disclosure_features(disc, idx, ["000010", "000020"])
    sev = f["disc_severe_60"]["000010"]
    assert sev.loc["2026-01-07"] == 0 and sev.loc["2026-01-08"] == 1        # 제출일 당일은 안 보임
    assert f["disc_bad_20"]["000010"].loc["2026-01-08"] == 1
    assert f["disc_good_20"]["000010"].loc["2026-01-12"] == 1               # 토요일 제출 → 월요일
    assert f["disc_any_20"]["000020"].sum() == 0                            # 재료 아님
    assert f["disc_bad_20"]["000010"].iloc[-1] == 0                         # 20거래일 지나면 빠짐


def test_fundamentals_start_after_filing_and_compute_ratios():
    idx = pd.bdate_range("2024-03-01", periods=300)
    annual = pd.DataFrame({"stock_code": ["000010", "000010"], "bsns_year": [2023, 2024],
                           "rcept_dt": ["20240315", "20250314"], "fs_div": ["CFS", "CFS"],
                           "assets": [200.0, 220.0], "liabilities": [100.0, 100.0], "equity": [100.0, 120.0],
                           "sales": [50.0, 60.0], "op_income": [5.0, 9.0], "net_income": [10.0, 12.0]})
    f = pn.fundamental_features(annual, idx, ["000010"])
    roe = f["fin_roe"]["000010"]
    assert np.isnan(roe.loc["2024-03-15"]) and roe.loc["2024-03-18"] == 0.1    # 접수일(금) 다음 거래일(월)부터
    assert abs(f["fin_sales_yoy"]["000010"].iloc[-1] - 0.2) < 1e-12
    assert np.isnan(f["fin_sales_yoy"]["000010"].loc["2024-06-03"])          # 전년 자료 없음
    assert f["fin_debt"]["000010"].loc["2024-06-03"] == 1.0


def test_dividend_return_on_december_ex_date_and_bad_values_dropped():
    idx = pd.bdate_range("2023-12-20", "2024-01-05")
    close = pd.DataFrame({"000010": 10000.0, "000020": 1000.0}, index=idx)
    sd = pd.DataFrame({"stock_code": ["000010", "000020"], "bsns_year": [2023, 2023],
                       "dps": [500.0, 1_000_000.0]})                     # 000020은 오류값(배당수익률 1000배)
    d = pn.dividend_returns(sd, close)
    dec = idx[(idx.year == 2023) & (idx.month == 12)]
    assert abs(d.at[dec[-2], "000010"] - 0.05) < 1e-12 and d["000010"].sum() == pytest.approx(0.05)
    assert d["000020"].sum() == 0
