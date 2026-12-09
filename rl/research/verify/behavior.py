"""공통 점검 — 매매 행동 (VERIFICATION_PLAN '공통 점검', docs/verify/08_behavior.md). 회차마다 다시 돌린다.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.verify.behavior

출력: experiments/verify_behavior.json, 그림 docs/presentation/figures/b_holding.png
A. 백테스트(운용 모델, 검증 2구간, 시드 100만·300만): 환경 한 걸음마다 보유 전후를 비교해 매수·매도 기록을 만든다
   - 매수: 산 종목의 특성 순위(후보 안 백분위) — 3단계에서 IC가 좋은 방향과 맞나, 가격대(1주 가격)·유동성
   - 매도: 사유(손절 / 정책), 보유 수익, 판 뒤 20거래일 그 종목 초과수익(너무 일찍 팔았나)
   - 보유: 보유 기간 분포, 수익·손실 종목 보유 기간, 처분 효과(PGR − PLR)
   - 분산: 보유 종목 수, 최대 종목 비중, 업종 HHI, ETF·현금 비중
   - 위험: 기준 하락일 평균 수익, 하락 베타
B. 모의 계좌 실제 기록(trading.db): 체결·보유 요약
**2025-01 이후 구간은 쓰지 않는다**(모의 계좌는 실운용 기록이라 예외 — 성과 판단이 아니라 행동 확인용).
"""
from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from rl.agent.net import UpperNet

from rl.agent.prior import build_net
from rl.agent.obs import N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, VAL, AgentPolicy
from rl.agent.select import load_live
from rl.common import BOND, CASH, ETF
from rl.config import load_config
from rl.env.portfolio import Panel, PortfolioEnv
from rl.paths import resolve_paths

WIN = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
FIG = Path(__file__).resolve().parents[4] / "docs" / "presentation" / "figures"
PROFILE = {"ivol_60": "−", "vol_20": "−", "inst_part_20": "+", "fin_opm": "+", "fin_roe": "+",
           "ret_5": "−", "disc_bad_20": "−", "mom_12_1": "?", "close_raw": "가격대", "tv20_krw": "유동성"}


def trace(env: PortfolioEnv, policy, start, end, every: int) -> tuple[list[dict], list[dict], list[dict]]:
    """run()과 같은 순서로 돌리면서 매수·매도 기록, 하루 보유 상태, 처분 효과용 관측을 모은다."""
    env.reset(start, end)
    trades, days, disp = [], [], []
    openpos: dict[str, dict] = {}
    w, i = {CASH: 1.0}, 0
    etf_codes = set(env.key_of)
    while not env.done:
        t = env.state.t
        due = i % every == 0
        i += 1
        before = {c: (h.units, h.cost) for c, h in env.state.hold.items() if c not in etf_codes}
        if due:
            w = policy(env.view, env)
        info = env.step(w if due else env.hold_target(), hold=not due)
        t1 = env.state.t
        after = {c: h for c, h in env.state.hold.items() if c not in etf_codes}
        # 처분 효과: 결정일에 들고 있던 종목이 이익/손실 상태였고 이번에 정책이 팔았나(손절 제외)
        if due:
            for c, (u, cost) in before.items():
                px = env._px(c, t)
                sold = c not in after and c not in info.stops
                disp.append({"gain": px > cost, "sold": sold})
        for c in after:
            if c not in openpos:
                openpos[c] = {"code": c, "t_in": t1, "date_in": str(env.p.dates[t1].date()), "px_in": env._px(c, t1)}
        for c in list(openpos):
            if c not in after:
                o = openpos.pop(c)
                px_out = env._px(c, t1)
                o.update(t_out=t1, date_out=str(env.p.dates[t1].date()), px_out=px_out,
                         reason="손절" if c in info.stops else "정책", ret=px_out / o["px_in"] - 1)
                trades.append(o)
        e = env.equity()
        sw = {c: h.units * env._px(c, t1) / e for c, h in after.items()}
        sec: dict[str, float] = {}
        for c, x in sw.items():
            sec[env.p.sector.get(c, c)] = sec.get(env.p.sector.get(c, c), 0) + x
        tot = sum(sw.values())
        wn = env.weights_now()
        days.append({"date": env.p.dates[t1], "ret": info.ret, "bench": info.bench_ret, "n": len(sw),
                     "max_w": max(sw.values()) if sw else 0.0,
                     "hhi_sector": sum((x / tot) ** 2 for x in sec.values()) if tot > 0 else np.nan,
                     "stock": tot, "etf": wn.get(ETF, 0.0), "bond": wn.get(BOND, 0.0), "cash": wn.get(CASH, 0.0)})
    for c, o in openpos.items():                                     # 끝까지 들고 있던 것
        o.update(t_out=env.state.t, date_out=None, px_out=env._px(c, env.state.t), reason="끝까지 보유",
                 ret=env._px(c, env.state.t) / o["px_in"] - 1)
        trades.append(o)
    return trades, days, disp


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    ck, meta = load_live(paths.models)
    args = ck["args"]
    panel = Panel.load(paths.data / "panel", extra=EXTRA)
    b = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
    net = build_net(b, args)
    net.load_state_dict(ck["net"])
    net.eval()
    ag = AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu")
    every = int(args.get("decide_every", 5))
    pdir = paths.data / "panel"
    prof = {k: pd.read_parquet(pdir / f"{k}.parquet") for k in PROFILE if (pdir / f"{k}.parquet").exists()}
    univ = pd.read_parquet(pdir / "universe.parquet").fillna(False).astype(bool)
    px = panel.f["px"]

    out: dict = {"model": meta["model"], "backtest": {}}
    all_trades = []
    for seed in (1_000_000, 3_000_000):
        for wn, (a, z) in WIN.items():
            env = PortfolioEnv(panel, cfg, seed_krw=seed, etf_max=args.get("etf_max"))
            bser = pd.Series(env.bench, index=panel.dates)            # 기준 지수 (KODEX 200 총수익)
            trades, days, disp = trace(env, ag, a, z, every)
            T = pd.DataFrame(trades)
            D = pd.DataFrame(days).set_index("date")
            Q = pd.DataFrame(disp)
            T["hold_days"] = T["t_out"] - T["t_in"]
            # 판 뒤 20거래일 그 종목의 기준 대비 초과 (정책·손절 매도만)
            post = []
            for _, r in T[T.reason != "끝까지 보유"].iterrows():
                t2 = min(r.t_out + 20, len(panel.dates) - 1)
                p0, p1 = px.iat[r.t_out, panel.col[r.code]], px.iat[t2, panel.col[r.code]]
                post.append((p1 / p0 - 1) - (bser.iat[t2] / bser.iat[r.t_out] - 1)
                            if np.isfinite(p0) and np.isfinite(p1) and p0 > 0 else np.nan)
            T.loc[T.reason != "끝까지 보유", "post20_excess"] = post
            # 매수 프로필: 산 날 후보 안 백분위
            for k, f in prof.items():
                pr = []
                for _, r in T.iterrows():
                    d = panel.dates[r.t_in]
                    row = f.loc[d][univ.loc[d]] if d in univ.index else f.loc[d]
                    v = f.at[d, r.code] if r.code in f.columns else np.nan
                    pr.append(float((row < v).mean()) if np.isfinite(v) and row.notna().any() else np.nan)
                T[f"pct_{k}"] = pr
            T["price_krw"] = [prof["close_raw"].at[panel.dates[r.t_in], r.code] if "close_raw" in prof else np.nan
                              for _, r in T.iterrows()]
            yrs = len(D) / 252
            down = D[D.bench < 0]
            beta_dn = float(np.polyfit(down.bench, down.ret, 1)[0]) if len(down) > 10 else None
            wins, loss = T[T.ret > 0], T[T.ret <= 0]
            pgr = Q[Q.gain].sold.mean() if Q.gain.any() else np.nan
            plr = Q[~Q.gain].sold.mean() if (~Q.gain).any() else np.nan
            sold = T[T.reason != "끝까지 보유"]
            key = f"{wn}|{seed // 10000}만"
            out["backtest"][key] = {
                "trades": int(len(T)), "trades_per_yr": round(len(T) / yrs, 1),
                "hold_days": {"mean": round(float(T.hold_days.mean()), 1), "median": float(T.hold_days.median()),
                              "p90": float(T.hold_days.quantile(0.9)), "max": int(T.hold_days.max()),
                              "share_le5": round(float((T.hold_days <= 5).mean()), 3)},
                "hold_days_win_vs_loss": [round(float(wins.hold_days.mean()), 1), round(float(loss.hold_days.mean()), 1)],
                "win_rate": round(float((T.ret > 0).mean()), 3),
                "avg_ret_win_loss": [round(float(wins.ret.mean()), 4), round(float(loss.ret.mean()), 4)],
                "exit_reason": T.reason.value_counts().to_dict(),
                "ret_by_reason": T.groupby("reason").ret.mean().round(4).to_dict(),
                "post20_excess_by_reason": sold.groupby("reason").post20_excess.mean().round(4).to_dict(),
                "disposition_pgr_plr": [round(float(pgr), 3), round(float(plr), 3)],
                "buy_pct_profile": {k: round(float(T[f"pct_{k}"].mean()), 3) for k in prof},
                "buy_price_krw": {"median": float(T.price_krw.median()), "p10": float(T.price_krw.quantile(0.1)),
                                  "p90": float(T.price_krw.quantile(0.9)),
                                  "share_over_seed_10pct": round(float((T.price_krw > seed * 0.10).mean()), 3)},
                "diversification": {"n_stocks_mean": round(float(D.n.mean()), 2), "max_w_mean": round(float(D.max_w.mean()), 3),
                                    "max_w_p95": round(float(D.max_w.quantile(0.95)), 3),
                                    "hhi_sector_mean": round(float(D.hhi_sector.mean()), 3),
                                    "w_stock_etf_bond_cash": [round(float(D[c].mean()), 3) for c in ("stock", "etf", "bond", "cash")]},
                "risk": {"down_day_mean_ret": round(float(down.ret.mean()), 5), "down_day_bench_mean": round(float(down.bench.mean()), 5),
                         "beta_down": round(beta_dn, 3) if beta_dn is not None else None,
                         "beta_all": round(float(np.polyfit(D.bench, D.ret, 1)[0]), 3)},
            }
            if seed == 3_000_000:
                all_trades.append(T.assign(win=wn))
            print(key, "ok", flush=True)

    # 그림: 보유 기간 분포 · 매도 사유별 판 뒤 20일
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    FIG.mkdir(parents=True, exist_ok=True)
    TT = pd.concat(all_trades)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    axes[0].hist(TT.hold_days.clip(upper=120), bins=40, color="#4C78A8")
    axes[0].axvline(every, color="#E45756", lw=1, ls="--", label=f"결정 주기 {every}일")
    axes[0].set_xlabel("보유 거래일 (120 이상은 120)")
    axes[0].set_ylabel("매매 수")
    axes[0].legend(fontsize=8)
    axes[0].set_title("종목별 보유 기간 (시드 300만, 2구간)", fontsize=10)
    s = TT[TT.reason != "끝까지 보유"]
    grp = [g.post20_excess.dropna() * 100 for _, g in s.groupby("reason")]
    axes[1].boxplot(grp, showfliers=False)
    axes[1].set_xticks(range(1, len(grp) + 1), [n for n, _ in s.groupby("reason")])
    axes[1].axhline(0, color="#444", lw=0.8)
    axes[1].set_ylabel("판 뒤 20거래일 초과수익 %")
    axes[1].set_title("매도 사유별 — 판 뒤 오르면 너무 일찍 판 것", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "b_holding.png", dpi=130)
    plt.close(fig)

    # B. 모의 계좌 기록
    try:
        con = sqlite3.connect(f"file:{paths.root / 'trading.db'}?mode=ro", uri=True)
        f = pd.read_sql("SELECT date, code, side, qty, price, fee, tax, reason FROM fills", con)
        pos = pd.read_sql("SELECT * FROM positions_daily", con)
        acc = pd.read_sql("SELECT date, E, cash, stock_value, drawdown, stage, turnover, cost FROM account_daily", con)
        f["value"] = f.qty * f.price
        last = pos[pos.date == pos.date.max()] if len(pos) else pos
        out["mock"] = {"fills": int(len(f)), "by_side": f.groupby("side").value.agg(["count", "sum"]).round(0).to_dict(),
                       "reasons": f.reason.value_counts().to_dict(),
                       "buy_price_krw": {"median": float(f[f.side == "BUY"].price.median()) if (f.side == "BUY").any() else None,
                                         "max": float(f[f.side == "BUY"].price.max()) if (f.side == "BUY").any() else None},
                       "last_positions": last[["code", "qty", "avg_cost", "value"]].to_dict("records"),
                       "account": acc.to_dict("records")}
    except Exception as e:
        out["mock"] = {"error": str(e)}

    fo = paths.experiments / "verify_behavior.json"
    fo.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
