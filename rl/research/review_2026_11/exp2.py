"""신호별 10분위: 매월 첫 거래일 신호 → 다음 거래일 종가부터 다음 달 같은 날까지 동일비중 수익 (비용 없음)."""
import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from bt import *

reb = [t for t in first_of_month if t >= 253]
logP = np.log(P.ffill())
sig_fns = {
    "12-1 모멘텀": lambda t: P.iloc[t - 21] / P.iloc[t - 252] - 1,
    "1개월 수익(단기)": lambda t: P.iloc[t] / P.iloc[t - 21] - 1,
    "60일 변동성": lambda t: R.iloc[t - 60:t].std(),
    "20일 거래대금": lambda t: TV.iloc[t],
}
out = {k: [] for k in sig_fns}
for i in range(len(reb) - 1):
    t, t2 = reb[i], reb[i + 1]
    ok = P.iloc[t].notna() & (TV.iloc[t] >= 2e9) & (COUNT.iloc[t] >= 250)
    # 다음 달 수익 (상장폐지는 마지막 가격으로 끝남)
    fwd = (1 + R.iloc[t + 2:t2 + 2].fillna(0)).prod() - 1
    for k, f in sig_fns.items():
        s = f(t)[ok].dropna()
        if len(s) < 50:
            continue
        q = pd.qcut(s.rank(method="first"), 10, labels=False)
        out[k].append((dates[t], fwd[s.index].groupby(q.values).mean()))
for k, lst in out.items():
    df = pd.DataFrame({d: v for d, v in lst}).T
    ann = (1 + df).prod() ** (12 / len(df)) - 1
    print(f"\n## {k}  (1분위=낮음 … 10분위=높음, 연환산, {len(df)}개월)")
    print(" ".join(f"{i+1}:{a:+.0%}" for i, a in enumerate(ann)))
    for a, b in (("2009", "2014"), ("2015", "2020"), ("2021", "2026")):
        sub = df.loc[a:b]
        an = (1 + sub).prod() ** (12 / len(sub)) - 1
        print(f"  {a}-{b}: 10분위 {an.iloc[-1]:+.0%} · 1분위 {an.iloc[0]:+.0%} · 중간(5-6) {an.iloc[4:6].mean():+.0%}")
