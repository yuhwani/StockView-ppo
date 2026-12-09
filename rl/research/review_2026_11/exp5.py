"""수급·매크로가 주가에 미치는 영향 (2009~2026).
1) 종목: 외국인·기관·개인 순매수 강도(20일 순매수 / 20일 거래대금) 10분위 → 다음 달 수익
2) 시장: 외국인 전체 순매수 vs KOSPI200 — 같은 기간(동행) / 다음 기간(예측)
3) 매크로: 미국 전일(SOX·S&P500)·환율 → 한국 다음 날
"""
import glob, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from bt import *

F = {}
for col in ("frgn", "orgn", "ind"):
    F[col] = {}
for f in glob.glob("C:/StockViewData/data/flows/*.parquet"):
    c = os.path.basename(f)[:6]
    if len(os.path.basename(f)) != 14 or c not in P.columns:
        continue
    d = pd.read_parquet(f, columns=list(F))
    for col in F:
        F[col][c] = pd.to_numeric(d[col], errors="coerce")
F = {k: pd.DataFrame(v).reindex(P.index) for k, v in F.items()}
VAL = V.reindex(columns=F["frgn"].columns)
val20 = VAL.rolling(20, min_periods=15).sum()

reb = [t for t in first_of_month if t >= 253]
print("## 1) 종목: 순매수 강도 10분위 → 다음 달 수익 (연환산, 비용 없음, 1=순매도 많음 … 10=순매수 많음)")
for col, lab in (("frgn", "외국인"), ("orgn", "기관"), ("ind", "개인")):
    for win in (5, 20):
        inten = F[col].rolling(win, min_periods=win - 2).sum() / VAL.rolling(win, min_periods=win - 2).sum()
        res = []
        for i in range(len(reb) - 1):
            t, t2 = reb[i], reb[i + 1]
            ok = P.iloc[t].notna() & (TV.iloc[t] >= 2e9) & (COUNT.iloc[t] >= 250)
            s = inten.iloc[t].reindex(P.columns)[ok].dropna()
            if len(s) < 100:
                continue
            fwd = (1 + R.iloc[t + 2:t2 + 2].fillna(0)).prod() - 1
            q = pd.qcut(s.rank(method="first"), 10, labels=False)
            res.append((dates[t], fwd[s.index].groupby(q.values).mean()))
        df = pd.DataFrame({d: v for d, v in res}).T
        ann = (1 + df).prod() ** (12 / len(df)) - 1
        sub = []
        for a, z in (("2009", "2014"), ("2015", "2020"), ("2021", "2026")):
            x = df.loc[a:z]; an = (1 + x).prod() ** (12 / len(x)) - 1
            sub.append(f"{a[2:]}-{z[2:]} 10−1 {an.iloc[-1] - an.iloc[0]:+.0%}")
        print(f"{lab} {win}일: " + " ".join(f"{i+1}:{a:+.0%}" for i, a in enumerate(ann)) + "  | " + " · ".join(sub))

print("\n## 2) 시장: 외국인 전체 순매수(조 원) vs KOSPI200")
mk = F["frgn"].sum(axis=1) / 1e6          # 백만 원 → 조 원
k = ix.pct_change()
for win in (5, 20):
    f_ = mk.rolling(win).sum()
    same = k.rolling(win).sum()
    nxt = k.rolling(win).sum().shift(-win)
    m = pd.DataFrame({"f": f_, "same": same, "nxt": nxt}).iloc[260::win].dropna()
    print(f"{win}일: 같은 기간 상관 {m.f.corr(m.same):+.2f} · 다음 {win}일 상관 {m.f.corr(m.nxt):+.2f}  (표본 {len(m)})")

print("\n## 3) 매크로 → 한국 다음 날 (KOSPI200 일 수익과 상관, 미국 t−1일)")
mac = {}
for n in ("SOX", "US500", "IXIC", "USDKRW", "VIX"):
    s = pd.read_parquet(f"C:/StockViewData/data/macro/{n}.parquet")
    s = s["Close"] if "Close" in s else s.iloc[:, 0]
    mac[n] = pd.to_numeric(s, errors="coerce")
kr = ix.pct_change()
for n, s in mac.items():
    r = s.pct_change()
    if n == "USDKRW":
        a = pd.concat([r, kr], axis=1, keys=["x", "k"]).dropna()        # 환율은 같은 날
        b = pd.concat([r.shift(1), kr], axis=1, keys=["x", "k"]).dropna()
        print(f"USDKRW 같은 날 {a.x.corr(a.k):+.2f} · 전날 환율 → 오늘 {b.x.corr(b.k):+.2f}")
        continue
    us = r.copy(); us.index = us.index + pd.Timedelta(days=1)          # 미국 t일 → 한국 t+1일
    a = pd.concat([us.reindex(kr.index, method="ffill", limit=3), kr], axis=1, keys=["x", "k"]).dropna()
    print(f"{n} 전날(미국) → 오늘 한국 {a.x.corr(a.k):+.2f}  · 한국 시가 갭과의 관계가 대부분 (장중 정보 아님)")
