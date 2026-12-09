"""Tier 1 특성과 시점 규칙 — 설계서 5.3절, 6.1절, 6.2절.

입력은 넓은(wide) DataFrame: index = 거래일(KST), columns = 종목 코드.
모든 계산은 과거 방향 rolling만 쓴다 → t일 값은 t일까지의 데이터로만 결정된다(E0-④).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

TIER1 = ["ret_1", "ret_5", "ret_10", "ret_20", "mom_12_1", "mom_6_1",
         "ma20_gap", "ma60_gap", "ma120_gap", "vol_10", "vol_20", "ivol_60",
         "illiq_20", "vratio_20", "tv_20", "rs_20"]


def total_return_close(close: pd.DataFrame, dividends: pd.DataFrame | None) -> pd.DataFrame:
    """배당 재투자 가정 총수익 가격 (V3). dividends: 배당락일 행에 주당 배당금, 나머지 0/NaN.

    r_t = (P_t + D_t) / P_{t−1} − 1 을 누적해 첫날 가격에서 시작하는 지수로 만든다.
    """
    if dividends is None:
        return close
    d = dividends.reindex_like(close).fillna(0.0)
    r = (close + d) / close.shift(1) - 1
    idx = (1 + r.fillna(0.0)).cumprod()
    first = close.apply(lambda s: s.loc[s.first_valid_index()] if s.notna().any() else np.nan)
    return (idx * first).where(close.notna())


def tier1_features(close: pd.DataFrame, volume: pd.DataFrame, tvalue: pd.DataFrame,
                   kospi: pd.Series) -> dict[str, pd.DataFrame]:
    """close: (총수익) 수정종가, volume: 거래량, tvalue: 거래대금(원), kospi: KOSPI 종가."""
    logp = np.log(close)
    r = logp.diff()
    rm = np.log(kospi).diff()
    f: dict[str, pd.DataFrame] = {}
    for k in (1, 5, 10, 20):
        f[f"ret_{k}"] = logp - logp.shift(k)
    f["mom_12_1"] = logp.shift(21) - logp.shift(252)
    f["mom_6_1"] = logp.shift(21) - logp.shift(126)
    for k in (20, 60, 120):
        f[f"ma{k}_gap"] = close / close.rolling(k).mean() - 1
    f["vol_10"] = r.rolling(10).std()
    f["vol_20"] = r.rolling(20).std()
    # 60일 시장 회귀 잔차 표준편차: var_i − cov(i, m)² / var_m
    var_i = r.rolling(60).var()
    var_m = rm.rolling(60).var()
    cov = r.rolling(60).cov(rm)
    f["ivol_60"] = np.sqrt((var_i - cov.pow(2).div(var_m, axis=0)).clip(lower=0))
    f["illiq_20"] = (r.abs() / tvalue.replace(0, np.nan)).rolling(20).mean() * 1e9
    f["vratio_20"] = volume / volume.rolling(20).mean()
    f["tv_20"] = np.log(tvalue.rolling(20).mean())
    kospi_ret20 = np.log(kospi) - np.log(kospi).shift(20)
    f["rs_20"] = f["ret_20"].sub(kospi_ret20, axis=0)
    return f


def cross_sectional_rank(df: pd.DataFrame, universe: pd.DataFrame | None = None
                         ) -> tuple[pd.DataFrame, pd.DataFrame]:
    """같은 날 후보 유니버스 안 횡단면 순위(0~1). 결측은 0.5 + 결측 플래그(6.1절).

    universe: 같은 모양의 bool DataFrame (그날 후보 여부). None이면 전체.
    """
    x = df.where(universe) if universe is not None else df
    n = x.notna().sum(axis=1)
    rank = x.rank(axis=1, method="average").sub(1).div((n - 1).where(n > 1), axis=0)
    missing = rank.isna()
    rank = rank.fillna(0.5)
    if universe is not None:
        rank = rank.where(universe)
        missing = missing & universe
    return rank, missing.astype(float)


def market_features(kospi: pd.Series, kosdaq: pd.Series, close: pd.DataFrame) -> pd.DataFrame:
    """시장 특성 M_t (6.2절): KOSPI·KOSDAQ 1·20일 수익, KOSPI 20일 변동성, 상승 종목 비율."""
    lk, lq = np.log(kospi), np.log(kosdaq)
    up = (close.diff() > 0).sum(axis=1) / close.diff().notna().sum(axis=1).replace(0, np.nan)
    return pd.DataFrame({
        "kospi_ret_1": lk.diff(),
        "kospi_ret_20": lk - lk.shift(20),
        "kosdaq_ret_1": lq.diff(),
        "kosdaq_ret_20": lq - lq.shift(20),
        "kospi_vol_20": lk.diff().rolling(20).std(),
        "breadth": up,
    })


def align_us_to_kr(us: pd.Series | pd.DataFrame, kr_dates: pd.DatetimeIndex) -> pd.DataFrame:
    """미국 지표를 한국 거래일에 붙인다 — **한국 t일에는 미국 t−1일 이전 값만** (5.3절).

    날짜만 비교하므로(시각 무시) 같은 날짜의 미국 값은 쓰지 않는다(allow_exact_matches=False).
    StockView features.py:88 의 같은 날짜 ffill 병합이 이 규칙을 어긴다.
    """
    us_df = us.to_frame() if isinstance(us, pd.Series) else us
    left = pd.DataFrame({"date": pd.DatetimeIndex(kr_dates).normalize().tz_localize(None)})
    right = us_df.copy()
    right.index = pd.DatetimeIndex(right.index).normalize().tz_localize(None)
    right = right.sort_index().rename_axis("date").reset_index()
    out = pd.merge_asof(left, right, on="date", allow_exact_matches=False)
    out.index = kr_dates
    return out.drop(columns="date")
