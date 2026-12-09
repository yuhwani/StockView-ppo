"""규칙 베이스라인 검토용 백테스트 (2009~2026, 상장폐지 포함, 월 1회).
신호: 매월 첫 거래일 종가 / 집행: 다음 거래일 종가 / 보유: 다음 리밸런싱까지 그대로(비중 표류).
"""
import os, sys, numpy as np, pandas as pd

HERE = os.path.dirname(__file__)
P, C, V = pd.read_pickle(os.path.join(HERE, "panel.pkl"))
ix = pd.read_parquet("C:/StockViewData/data/index/KS200.parquet")["Close"].reindex(P.index).ffill()
alive = P.notna()
R = P.ffill().pct_change(fill_method=None).where(alive)
CLEAN = os.environ.get("CLEAN", "1") == "1"
if CLEAN:
    # 가격제한폭(2015-06-15 전 ±15%, 이후 ±30%)을 넘는 수정주가 변동 = 데이터 오류로 본다.
    # 원주가 변동이 제한폭 안이면 그것을, 아니면 0. 수정주가 100원 미만(정수 반올림 구간)도 원주가로.
    lim = pd.Series(np.where(P.index < "2015-06-15", 0.155, 0.305), index=P.index)
    Rraw = C.ffill().pct_change(fill_method=None).where(alive)
    bad = R.abs().gt(lim, axis=0) | (P.shift(1) < 100)
    rep = Rraw.where(Rraw.abs().le(lim, axis=0), 0.0)
    R = R.where(~bad, rep)
    P = (1 + R.fillna(0)).cumprod().where(alive)
last_valid = alive.apply(lambda s: s[s].index[-1] if s.any() else None)
END = P.index[-1]
dates = P.index
first_of_month = [i for i in range(1, len(dates)) if dates[i].month != dates[i - 1].month]
TV = V.rolling(20, min_periods=15).mean() * 1e6
COUNT = P.notna().rolling(253, min_periods=1).sum()

FEE_STK, FEE_ETF, TAX = 0.0025, 0.0005, 0.002          # 편도 비용(수수료+슬리피지), 매도세
DELIST_LOSS = float(os.environ.get("DELIST_LOSS", "0"))  # 상장폐지 시 마지막 가격 대비 추가 손실


def signal(t, skip=21, look=252, min_tv=2e9, crash=None, score="mom", big=None):
    p = P.iloc[t]
    ok = p.notna() & (TV.iloc[t] >= min_tv) & (COUNT.iloc[t] >= 250)
    if big:                                        # 거래대금 상위 big개 (대형주 근사)
        tv = TV.iloc[t][ok]
        ok &= TV.iloc[t] >= tv.nlargest(big).min()
    vol = R.iloc[t - 60:t].std()
    if score == "lowvol":
        m = -vol[ok & vol.notna()]
        return m.sort_values(ascending=False)
    if score == "mom_lowvol":                      # 변동성 하위 절반 안에서 모멘텀
        ok &= vol <= vol[ok].median()
    if crash is not None:                          # 최근 1개월 급락 종목 제외
        ok &= (P.iloc[t] / P.iloc[t - 21] - 1) > crash
    m = P.iloc[t - skip] / P.iloc[t - look] - 1
    m = m[ok & m.notna()]
    return m.sort_values(ascending=False)


def run(n=10, stock_w=0.5, seed=None, min_order=50_000, skip=21, look=252, weight="equal",
        price_cap=None, min_tv=2e9, sleeve_only=False, log=None, crash=None, score="mom", big=None):
    """seed=None → 소수 주(이상적). seed=원 → 정수 주 + 못 사면 ETF로."""
    E, w_stk, w_etf, cash = 1.0, {}, 0.0, 1.0
    curve, held_n, picks_log = [], [], []
    reb = set(first_of_month)
    pending = None
    for t in range(253, len(dates)):
        # 1) 오늘 수익 반영
        if t > 253:
            new_stk = {}
            for c, v in w_stk.items():
                r = R.iat[t, R.columns.get_loc(c)]
                if np.isnan(r):
                    if last_valid[c] < dates[t] and last_valid[c] < END:   # 상장폐지
                        cash += v * (1 - DELIST_LOSS)
                        continue
                    r = 0.0
                new_stk[c] = v * (1 + r)
            w_stk = new_stk
            w_etf *= ix.iat[t] / ix.iat[t - 1]
        E = sum(w_stk.values()) + w_etf + cash
        # 2) 어제 신호 집행 (오늘 종가)
        if pending is not None:
            tgt = pending
            pending = None
            cost = 0.0
            new = {}
            for c in set(w_stk) | set(tgt):
                if c == "ETF":
                    continue
                a, b = w_stk.get(c, 0.0), tgt.get(c, 0.0) * E
                cost += abs(b - a) * FEE_STK + max(a - b, 0) * TAX
                if b > 0:
                    new[c] = b
            b_etf = tgt.get("ETF", 0.0) * E
            cost += abs(b_etf - w_etf) * FEE_ETF
            w_stk, w_etf = new, b_etf
            cash = E - sum(new.values()) - b_etf - cost
            held_n.append(len(new))
        E = sum(w_stk.values()) + w_etf + cash
        curve.append(E)
        # 3) 리밸런싱 신호
        if t in reb:
            m = signal(t, skip, look, min_tv, crash, score, big)
            if price_cap:
                m = m[C.iloc[t][m.index] <= price_cap]
            top = list(m.index[:n])
            if weight == "invvol":
                vol = R.iloc[t - 60:t][top].std()
                iv = (1 / vol).fillna(0)
                ws = (iv / iv.sum() * stock_w).to_dict()
            else:
                ws = {c: stock_w / n for c in top}
            if sleeve_only:
                ws = {c: 1.0 / n for c in top}
            tgt = dict(ws)
            etf = 0.0 if sleeve_only else 1.0 - stock_w - 0.01
            if seed is not None:
                eq = seed * E
                for c in list(tgt):
                    px = C.iat[t, C.columns.get_loc(c)]
                    q = int(tgt[c] * eq // px)
                    v = q * px
                    if v < min_order:
                        etf += tgt.pop(c)
                    else:
                        etf += tgt[c] - v / eq
                        tgt[c] = v / eq
            tgt["ETF"] = etf
            pending = tgt
            if log is not None:
                log.append((dates[t], top, [C.iat[t, C.columns.get_loc(c)] for c in top]))
    s = pd.Series(curve, index=dates[253:])
    return s, (np.mean(held_n) if held_n else 0)


def stats(s):
    r = s.pct_change().dropna()
    yrs = len(r) / 252
    cagr = s.iloc[-1] ** (1 / yrs) - 1
    vol = r.std() * np.sqrt(252)
    mdd = (s / s.cummax() - 1).min()
    return cagr, vol, (r.mean() * 252) / vol, mdd


def bench():
    b = ix.iloc[253:] / ix.iloc[253]
    return b
