import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from bt import *
b = bench()
def row(name, s, n=None):
    cg, vol, sh, mdd = stats(s); bc = stats(b.loc[s.index])[0]
    sub = []
    for a, z in (("2009", "2014"), ("2015", "2020"), ("2021", "2026")):
        x = s.loc[a:z]; bx = b.loc[x.index]
        sub.append(f"{(x.iloc[-1]/x.iloc[0])**(252/len(x)) - (bx.iloc[-1]/bx.iloc[0])**(252/len(bx)):+.1%}")
    print(f"| {name} | {cg:+.1%} | {vol:.1%} | {sh:.2f} | {mdd:.1%} | {cg-bc:+.1%} | " + " | ".join(sub) + " |")
print("| 전략 | 연수익 | 변동성 | 샤프 | 최대낙폭 | KOSPI200 대비 | 09-14 | 15-20 | 21-26 |")
print("|---|---|---|---|---|---|---|---|---|")
row("KOSPI200", b)
row("현재 규칙 (49% ETF + 모멘텀 10 × 5%)", run()[0])
row("ETF 99% (종목 없음)", run(stock_w=0.0, n=1)[0])
row("규칙 틀 + 대형주(거래대금 상위 100) 모멘텀 10", run(big=100)[0])
row("규칙 틀 + 변동성 하위 절반 안 모멘텀 10", run(score="mom_lowvol")[0])
row("규칙 틀 + 저변동성 10", run(score="lowvol")[0])
row("규칙 틀 + 대형주 100 중 저변동성 10", run(score="lowvol", big=100)[0])
row("규칙 틀 + 대형주 100 중 저변동성 20", run(score="lowvol", big=100, n=20)[0])
