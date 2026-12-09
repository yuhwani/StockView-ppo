"""일봉 패널을 한 번 만들어 pickle로 저장 (백테스트 반복용)."""
import glob, os, pandas as pd, numpy as np

D = "C:/StockViewData/data/daily"
closes, adj, val = {}, {}, {}
for f in glob.glob(D + "/*.parquet"):
    c = os.path.basename(f)[:6]
    if len(os.path.basename(f)) != 14:
        continue
    d = pd.read_parquet(f, columns=["close", "adj_close", "value_mn"])
    a = pd.to_numeric(d["adj_close"], errors="coerce")
    raw = pd.to_numeric(d["close"], errors="coerce")
    a = a.where(a.notna(), raw)              # 상장폐지 종목은 원주가
    a = a.where(a > 0)
    closes[c], adj[c], val[c] = raw.where(raw > 0), a, pd.to_numeric(d["value_mn"], errors="coerce")
P = pd.DataFrame(adj).sort_index()
C = pd.DataFrame(closes).reindex(P.index)
V = pd.DataFrame(val).reindex(P.index)
P = P[P.index >= "2008-01-01"]
C, V = C.loc[P.index], V.loc[P.index]
pd.to_pickle((P, C, V), os.path.join(os.path.dirname(__file__), "panel.pkl"))
print(P.shape, P.index.min(), P.index.max())
