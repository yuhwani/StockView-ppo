import sys, os
sys.path.insert(0, os.path.dirname(__file__))
from bt import *

b = bench()
rows = []
def add(name, s, n=None):
    cg, vol, sh, mdd = stats(s)
    bc = stats(b.loc[s.index])[0]
    rows.append((name, f"{cg:+.1%}", f"{vol:.1%}", f"{sh:.2f}", f"{mdd:.1%}", f"{cg - bc:+.1%}", "" if n is None else f"{n:.1f}"))

add("KOSPI200 (가격지수)", b)
log = []
s, n = run(log=log); add("현재 규칙 (소수 주, 이상적)", s, n)
for seed in (5e6, 2e7, 5e7, 1e8):
    s, n = run(seed=seed); add(f"현재 규칙 · 정수 주 · 시드 {seed/1e4:,.0f}만", s, n)
s, n = run(sleeve_only=True); add("모멘텀 10종목만 (100%)", s, n)
s, n = run(sleeve_only=True, n=30); add("모멘텀 30종목만 (100%)", s, n)
s, n = run(n=500, sleeve_only=True); add("유동성 통과 전 종목 동일비중(비교용, 상위 500)", s, n)
s, n = run(n=20); add("규칙 · 20종목 × 2.5%", s, n)
s, n = run(weight="invvol"); add("규칙 · 변동성 역가중", s, n)
s, n = run(skip=21, look=126); add("규칙 · 6-1 모멘텀", s, n)
s, n = run(min_tv=1e10); add("규칙 · 거래대금 100억 이상만", s, n)

print("| 전략 | 연수익 | 변동성 | 샤프 | 최대낙폭 | KOSPI200 대비 | 평균 보유 종목 |")
print("|---|---|---|---|---|---|---|")
for r in rows:
    print("| " + " | ".join(r) + " |")

# 가격 편향: 선정 종목 중 1주 가격 > 25만(시드 500만의 5%) 비율
import numpy as np
hi = [np.mean([p > 250_000 for p in ps]) for _, _, ps in log]
print("\n선정 종목 중 1주 > 25만 원 비율(월 평균):", f"{np.mean(hi):.1%}",
      " 최근 24개월:", f"{np.mean(hi[-24:]):.1%}")
hi2 = [np.mean([p > 1_000_000 for p in ps]) for _, _, ps in log]
print("선정 종목 중 1주 > 100만 원 비율(시드 2천만의 5%):", f"{np.mean(hi2):.1%}", " 최근 24개월:", f"{np.mean(hi2[-24:]):.1%}")

rows.clear()
s, n = run(crash=-0.2); add("규칙 · 최근 1개월 −20% 넘게 빠진 종목 제외", s, n)
s, n = run(skip=0, look=252); add("규칙 · 12개월 모멘텀(최근 1개월 포함)", s, n)
print()
for r in rows:
    print("| " + " | ".join(r) + " |")
