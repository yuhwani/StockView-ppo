"""4단계 검증: 환경(시뮬레이터)이 실제 매매와 같은가 (VERIFICATION_PLAN 4단계). ~2024 + 모의 계좌 기록.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.verify.s4_env

출력: experiments/verify_s4.json
1) 종목 현금배당: 후보 평균 배당수익률, 총수익 가격으로 평가했을 때 차이(운용 모델·ETF만)
2) 비용: 모의 체결의 실제 수수료·세금·지정가 체결가 vs 설정
3) 체결 시각 차이: 환경 매수가(정규장 OHLC4) vs 실운용 매수 시각(10:30·13:30·14:30) 평균가 — 1분봉 1년
4) 1주 단위·계좌 크기 영향 (2단계 결과에서)
5) 상장폐지 헤어컷 민감도 0 / 30 / 100%
"""
from __future__ import annotations

import copy
import json
import sqlite3
import sys

import numpy as np
import pandas as pd

from rl.agent.net import UpperNet

from rl.agent.prior import build_net
from rl.agent.obs import N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, VAL, AgentPolicy
from rl.agent.select import load_live
from rl.config import load_config
from rl.env import policies as pol
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths

WIN = {"2019-20": HOLDOUT_2019, "2023-24": VAL}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    out: dict = {}
    ck, meta = load_live(paths.models)
    args = ck["args"]

    def agent_for(panel):
        b = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
        net = build_net(b, args)
        net.load_state_dict(ck["net"])
        net.eval()
        return AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu")

    # 1) 현금배당
    res = {}
    for tr in (False, True):
        panel = Panel.load(paths.data / "panel", extra=EXTRA, total_return=tr)
        ag = agent_for(panel)
        for wn, (a, z) in WIN.items():
            for tag, p, emax in (("rl", ag, args.get("etf_max")), ("etf_only", pol.etf_only, None)):
                env = PortfolioEnv(panel, cfg, seed_krw=3_000_000, etf_max=emax)
                m = metrics(run(env, p, a, z, rebalance=args.get("decide_every", 5)))
                res[f"{wn}|{tag}|{'TR' if tr else 'price'}"] = {k: round(float(m[k]), 4) for k in ("cagr", "excess", "vol", "mdd")}
        if tr:
            dv = pd.read_parquet(paths.data / "panel" / "div_ret.parquet")
            u = pd.read_parquet(paths.data / "panel" / "universe.parquet").reindex_like(dv).fillna(False).astype(bool)
            yearly = dv.where(u).fillna(0).groupby(dv.index.year).sum()
            cnt = u.groupby(u.index.year).any()
            out["universe_div_yield_by_year"] = {int(y): round(float(yearly.loc[y][cnt.loc[y]].mean()), 4)
                                                 for y in yearly.index if 2015 <= y <= 2024}
    out["dividends"] = res
    base_panel = panel

    # 2) 비용 — 모의 체결
    con = sqlite3.connect(f"file:{paths.root / 'trading.db'}?mode=ro", uri=True)
    f = pd.read_sql("SELECT f.*, o.price_type, o.ref_price FROM fills f LEFT JOIN orders o ON o.client_id=f.client_id", con)
    if len(f):
        f["val"] = f["qty"] * f["price"]
        buy, sell = f[f.side == "BUY"], f[f.side == "SELL"]
        out["mock_costs"] = {"fills": int(len(f)),
                             "fee_rate_buy": float(buy["fee"].sum() / buy["val"].sum()) if len(buy) else None,
                             "fee_rate_sell": float(sell["fee"].sum() / sell["val"].sum()) if len(sell) else None,
                             "tax_rate_sell": float(sell["tax"].sum() / sell["val"].sum()) if len(sell) else None,
                             "limit_vs_ref_mean": float((buy[buy.price_type == "limit"]["price"] /
                                                         buy[buy.price_type == "limit"]["ref_price"] - 1).mean())
                             if (buy.price_type == "limit").any() else None,
                             "config": {"fee_rate": cfg["costs"]["fee_rate"],
                                        "sell_tax_2026": [r for r in cfg["costs"]["sell_tax"]][-1]}}

    # 3) 체결 시각 차이 — 1분봉
    from rl.data.regular_session import minute_from_store
    mdir = paths.data / "minute"
    u_last = base_panel.f["universe"].iloc[-1].fillna(False).astype(bool)
    codes = [c for c in u_last.index[u_last] if any(mdir.glob(f"*/{c}.parquet"))][:300]
    diffs, opens = [], []
    for c in codes:
        m = minute_from_store(mdir, c, pd.Timestamp("2025-11-01"))
        if m is None or m.empty:
            continue
        hm = m.index.strftime("%H:%M")
        reg = m[(hm >= "09:00") & (hm <= "15:30")]
        day = pd.Index(reg.index.date)
        g = reg.groupby(day)
        ohlc4 = (g["open"].first() + g["high"].max() + g["low"].min() + g["close"].last()) / 4
        at = reg[reg.index.strftime("%H:%M").isin(["10:30", "13:30", "14:30"])]
        real = at.groupby(pd.Index(at.index.date))["close"].mean()
        j = pd.concat([ohlc4, real], axis=1, keys=["env", "real"]).dropna()
        diffs.append((j["real"] / j["env"] - 1).values)
    d = np.concatenate(diffs) if diffs else np.array([])
    out["exec_timing"] = {"code_days": int(len(d)), "codes": len(codes),
                          "real_vs_env_buy_mean": float(d.mean()) if len(d) else None,
                          "real_vs_env_buy_median": float(np.median(d)) if len(d) else None,
                          "abs_mean": float(np.abs(d).mean()) if len(d) else None}

    # 4) 계좌 크기 (2단계 결과)
    try:
        s2 = json.loads((paths.experiments / "verify_s2.json").read_text("utf-8"))
        out["account_size_rl_cagr"] = {w: {s: s2["windows"][w][s]["rl"]["cagr"] for s in ("100만", "300만", "500만")}
                                       for w in s2["windows"]}
    except Exception:
        pass

    # 5) 상장폐지 헤어컷
    hc = {}
    ag = agent_for(base_panel)
    for h in (0.0, 0.3, 1.0):
        c2 = copy.deepcopy(cfg)
        c2["shield"]["halted_haircut"] = h
        for wn, (a, z) in WIN.items():
            env = PortfolioEnv(base_panel, c2, seed_krw=3_000_000, etf_max=args.get("etf_max"))
            m = metrics(run(env, ag, a, z, rebalance=args.get("decide_every", 5)))
            hc[f"{wn}|{h}"] = round(float(m["cagr"]), 4)
    out["delist_haircut"] = hc
    out["model"] = meta["model"]
    fo = paths.experiments / "verify_s4.json"
    fo.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
