"""매수 시각 비교 (1분봉, 최근 12개월): 그 시각 1분봉 종가로 샀을 때 당일 VWAP 대비 얼마나 비싼가,
그리고 1분봉 고저폭(체결 불확실성 근사)."""
import glob, os, numpy as np, pandas as pd

root = "C:/StockViewData/data/minute"
codes = sorted({os.path.basename(f)[:6] for f in glob.glob(root + "/202610/*.parquet")})
rng = np.random.default_rng(0)
sample = list(rng.choice(codes, 250, replace=False)) + ["069500"]
TIMES = ["09:01", "09:05", "09:30", "10:00", "10:30", "13:30", "14:30", "15:15"]
rows = []
for c in sample:
    fs = sorted(glob.glob(f"{root}/*/{c}.parquet"))
    if not fs:
        continue
    d = pd.concat(pd.read_parquet(f) for f in fs)
    d = d[d.index.tz_convert("Asia/Seoul").time <= pd.Timestamp("15:20").time()]
    d["v"] = d["close"] * d["volume"]
    day = d.index.date
    g = d.groupby(day)
    vwap = g["v"].sum() / g["volume"].sum()
    hhmm = d.index.strftime("%H:%M")
    for t in TIMES:
        x = d[hhmm == t]
        if x.empty:
            continue
        dd = pd.Series(x.index.date, index=x.index)
        px = x["close"].values
        vw = vwap.reindex(dd.values).values
        rng_ = ((x["high"] - x["low"]) / x["close"]).values
        for a, b, r in zip(px, vw, rng_):
            if b and b > 0:
                rows.append((c == "069500", t, a / b - 1, r))
df = pd.DataFrame(rows, columns=["etf", "t", "vs_vwap", "range"])
for etf, lab in ((True, "KODEX 200"), (False, "종목 표본 250")):
    s = df[df.etf == etf].groupby("t").agg(vs_vwap_mean=("vs_vwap", "mean"), abs_dev=("vs_vwap", lambda v: v.abs().mean()),
                                         bar_range=("range", "median"), n=("range", "size"))
    print(f"\n## {lab}")
    print((s[["vs_vwap_mean", "abs_dev", "bar_range"]] * 100).round(3).assign(n=s.n).to_string())
