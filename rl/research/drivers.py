"""수익 요인 장부 (2026-11-18, 목표 1순위: 데이터를 모으고 시험하면서 수익에 영향을 주는 요소를 찾는다).

    backend\\venv-train\\Scripts\\python.exe -m rl.research.drivers     # → experiments/drivers_YYYYMMDD.json, drivers_latest.md

야간(토요일)마다 다시 계산해 **데이터가 늘 때 각 요인이 강해지는지·약해지는지**를 기록한다. 이전 장부와 비교한 변화도 낸다.

1) 신호: 특성별 다음 20일 순위 IC — 전체·연도별·최근 3년·추세(연당 IC 변화)·국면별(시장 상승기/하락기, 고변동/저변동)
   + **돈으로 환산**: 상위 20% − 후보 평균의 20일 초과수익, 그 상위 20%를 20일마다 바꿀 때 회전 비용을 뺀 연 순수익
2) 집행: 모의 계좌 실제 체결(trading.db) — 주문 시 기준가 대비 체결가 차이(슬리피지)·수수료율, 환경 가정과 비교
3) 포트폴리오 분해·성장 곡선은 rl.research.profit_decomp·growth (야간 토요일 같이 실행)

잠금: 신호 통계는 END(2024-12-30)까지만 — 최종 시험(2025~, 01-04 예정) 전에 그 구간 신호를 보면 특성 선택이 오염된다.
최종 시험 뒤 END를 그날로 옮기면 그때부터는 매주 새 데이터까지 들어간다. 집행 통계(2)는 전략 선택이 아니라 비용 측정이라 잠금 대상 아님.
"""
from __future__ import annotations

import json
import sqlite3
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from rl.agent.obs import FEATSETS
from rl.agent.ppo import EXTRA
from rl.config import load_config
from rl.env.portfolio import Panel
from rl.paths import resolve_paths

START, END = "2010-01-04", "2024-12-30"   # END: 최종 시험(2025~) 뒤에 옮긴다
H, STEP = 20, 5
ROUND_TRIP = 0.0030                        # 왕복 비용 근사(수수료 0.015%×2 + 매도세 0.18~0.20% + 슬리피지) — 집행 통계로 고친다


def ic_rows(X: pd.DataFrame, Y: pd.DataFrame, rows) -> pd.Series:
    out = {}
    for t in rows:
        x, y = X.iloc[t], Y.iloc[t]
        ok = x.notna() & y.notna()
        if ok.sum() < 30:
            continue
        out[X.index[t]] = float(np.corrcoef(x[ok].rank(), y[ok].rank())[0, 1])
    return pd.Series(out)


def tstat(s: pd.Series) -> float:
    return float(s.mean() / (s.std() / np.sqrt(len(s)))) if len(s) > 2 and s.std() > 0 else float("nan")


def top_spread(X: pd.DataFrame, Y: pd.DataFrame, rows, sign: float, q: float = 0.2) -> dict:
    """신호 방향(sign) 상위 q의 20일 수익 − 후보 평균, 20일마다 다시 뽑을 때 회전율·비용 뺀 연 순수익."""
    spreads, turns, prev = [], [], None
    for t in rows[:: H // STEP]:                         # 20일 간격 (겹치지 않게)
        x, y = X.iloc[t] * sign, Y.iloc[t]
        ok = x.notna() & y.notna()
        if ok.sum() < 50:
            continue
        n = max(int(ok.sum() * q), 5)
        top = set(x[ok].nlargest(n).index)
        spreads.append(float(y[list(top)].mean() - y[ok].mean()))
        if prev is not None:
            turns.append(1 - len(top & prev) / len(top))
        prev = top
    if not spreads:
        return {}
    per = 252 / H
    gross = float(np.mean(spreads)) * per
    turn = float(np.mean(turns)) if turns else 1.0
    return {"gross_yr": gross, "turnover_per_rebal": turn, "cost_yr": turn * ROUND_TRIP * per,
            "net_yr": gross - turn * ROUND_TRIP * per, "t": tstat(pd.Series(spreads))}


def signals(panel: Panel, feats: list[str]) -> dict:
    dates = panel.dates
    lo = int(dates.searchsorted(np.datetime64(START)))
    hi = int(dates.searchsorted(np.datetime64(END), side="right")) - H - 1
    rows = list(range(lo, hi, STEP))
    U = panel.f["universe"].fillna(False).astype(bool)
    px = panel.f["px"]
    fwd = (px.shift(-H) / px - 1).where(U)
    # 국면(그날까지 정보만): 후보 평균 60일 수익 > 0 = 상승기, 후보 평균 20일 변동성 상위 절반 = 고변동
    mret = panel.f["ret"].where(U).mean(axis=1)
    up = mret.rolling(60).sum() > 0
    mvol = mret.rolling(20).std()
    hivol = mvol > mvol.expanding(252).median()
    out = {}
    for f in feats:
        if f not in panel.f:
            continue
        X = panel.f[f].where(U)
        s = ic_rows(X, fwd, rows)
        if len(s) < 50:
            continue
        yr = s.groupby(s.index.year).mean()
        tr = np.polyfit(yr.index.values.astype(float), yr.values, 1)[0] if len(yr) >= 4 else float("nan")
        last3 = s[s.index >= pd.Timestamp(END) - pd.DateOffset(years=3)]
        idx = s.index
        reg = {"상승기": s[up.reindex(idx).fillna(False).values], "하락기": s[~up.reindex(idx).fillna(False).values],
               "고변동": s[hivol.reindex(idx).fillna(False).values], "저변동": s[~hivol.reindex(idx).fillna(False).values]}
        sign = 1.0 if s.mean() >= 0 else -1.0
        out[f] = {"ic": float(s.mean()), "t": tstat(s), "ic_last3y": float(last3.mean()), "t_last3y": tstat(last3),
                  "trend_per_yr": float(tr), "by_year": {int(k): round(float(v), 4) for k, v in yr.items()},
                  "pos_years": f"{int((np.sign(yr) == sign).sum())}/{len(yr)}",
                  "regime": {k: round(float(v.mean()), 4) for k, v in reg.items() if len(v) > 5},
                  "money": top_spread(X, fwd, rows, sign)}
        print(f"  {f:<14} IC {s.mean():+.3f} (t {tstat(s):+.1f}) 최근3년 {last3.mean():+.3f} 추세 {tr:+.4f}/년 "
              f"같은 부호 {out[f]['pos_years']} 순수익 {out[f]['money'].get('net_yr', float('nan')):+.1%}/년", flush=True)
    return out


def execution(db_path, cfg) -> dict:
    """모의 계좌 실제 체결: 기준가(주문 시 시세) 대비 체결가, 수수료율. 매수는 비싸게 = 손해(+), 매도는 싸게 = 손해(+)."""
    if not db_path.exists():
        return {}
    con = sqlite3.connect(str(db_path))
    o = pd.read_sql_query("SELECT date, code, side, qty, ref_price, fill_price, filled_qty, status, phase, reason FROM orders", con)
    fl = pd.read_sql_query("SELECT side, qty, price, fee, tax FROM fills", con)
    con.close()
    o = o[(o["filled_qty"] > 0) & (o["ref_price"] > 0) & (o["fill_price"] > 0)].copy()
    if o.empty:
        return {}
    sg = np.where(o["side"] == "BUY", 1.0, -1.0)
    o["slip_bps"] = sg * (o["fill_price"] / o["ref_price"] - 1) * 1e4
    o["value"] = o["filled_qty"] * o["fill_price"]
    w = o["value"] / o["value"].sum()
    val = (fl["qty"] * fl["price"]).sum()
    res = {"n_orders": int(len(o)), "days": int(o["date"].nunique()), "value": float(o["value"].sum()),
           "slip_bps_mean": float((o["slip_bps"] * w).sum()), "slip_bps_median": float(o["slip_bps"].median()),
           "slip_bps_by_side": {k: float(v) for k, v in o.groupby("side")["slip_bps"].mean().items()},
           "slip_bps_by_phase": {k: round(float(v), 2) for k, v in o.groupby("phase")["slip_bps"].mean().items()},
           "fee_bps": float(fl["fee"].sum() / val * 1e4) if val else None,
           "tax_bps_on_sells": float(fl.loc[fl["side"] == "SELL", "tax"].sum() /
                                     max((fl.loc[fl["side"] == "SELL", "qty"] * fl.loc[fl["side"] == "SELL", "price"]).sum(), 1) * 1e4),
           "env_assumption": {"fee_rate_bps": cfg["costs"]["fee_rate"] * 1e4,
                              "min_half_spread_bps": cfg["costs"]["slippage"]["daily"]["min_half_spread"] * 1e4,
                              "eta": cfg["costs"]["slippage"]["daily"]["eta"]}}
    print(f"  체결 {res['n_orders']}건 {res['days']}일: 슬리피지 평균 {res['slip_bps_mean']:+.1f}bp(중앙 {res['slip_bps_median']:+.1f}) "
          f"수수료 {res['fee_bps']:.1f}bp 매도세 {res['tax_bps_on_sells']:.1f}bp", flush=True)
    return res


def diff_prev(paths, cur: dict) -> dict:
    """직전 장부와 비교: IC가 크게 바뀐 요인."""
    prev = sorted(paths.experiments.glob("drivers_2*.json"))
    prev = [p for p in prev if p.stem != f"drivers_{datetime.now():%Y%m%d}"]
    if not prev:
        return {}
    old = json.loads(prev[-1].read_text("utf-8")).get("signals", {})
    ch = {f: round(cur[f]["ic"] - old[f]["ic"], 4) for f in cur if f in old}
    return {"vs": prev[-1].name, "ic_change": dict(sorted(ch.items(), key=lambda x: -abs(x[1]))[:10])}


def to_md(out: dict) -> str:
    L = [f"# 수익 요인 장부 ({out['at'][:10]}, 신호 {START}~{END})", "",
         "> 목표: 데이터가 쌓일 때마다 수익이 오르는 RL 모델. 이 장부는 '무엇이 수익을 움직이나'를 매주 다시 잰다.", "",
         "| 요인 | IC(20일) | t | 최근 3년 | 추세/년 | 같은 부호 연도 | 상승기 | 하락기 | 고변동 | 상위20% 연 순수익 | 회전/회 |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for f, v in sorted(out["signals"].items(), key=lambda x: -abs(x[1]["t"] if np.isfinite(x[1]["t"]) else 0)):
        r, m = v["regime"], v["money"]
        L.append(f"| {f} | {v['ic']:+.3f} | {v['t']:+.1f} | {v['ic_last3y']:+.3f} | {v['trend_per_yr']:+.4f} | {v['pos_years']} | "
                 f"{r.get('상승기', float('nan')):+.3f} | {r.get('하락기', float('nan')):+.3f} | {r.get('고변동', float('nan')):+.3f} | "
                 f"{m.get('net_yr', float('nan')):+.1%} | {m.get('turnover_per_rebal', float('nan')):.0%} |")
    ex = out.get("execution") or {}
    if ex:
        L += ["", f"**집행(모의 실제 체결)** {ex['n_orders']}건·{ex['days']}일: 슬리피지 평균 {ex['slip_bps_mean']:+.1f}bp "
              f"(매수 {ex['slip_bps_by_side'].get('BUY', float('nan')):+.1f} / 매도 {ex['slip_bps_by_side'].get('SELL', float('nan')):+.1f}), "
              f"수수료 {ex['fee_bps']:.1f}bp, 매도세 {ex['tax_bps_on_sells']:.1f}bp. 환경 가정: {ex['env_assumption']}"]
    if out.get("change"):
        L += ["", f"**직전 장부({out['change']['vs']}) 대비 IC 변화 상위**: " +
              ", ".join(f"{k} {v:+.3f}" for k, v in out["change"]["ic_change"].items())]
    return "\n".join(L) + "\n"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    feats = list(dict.fromkeys(FEATSETS["v1"] + FEATSETS["v2"] + FEATSETS["v3"]))
    panel = Panel.load(paths.data / "panel", extra=tuple(dict.fromkeys(EXTRA + tuple(feats))))
    print("1) 신호", flush=True)
    sig = signals(panel, feats)
    print("2) 집행", flush=True)
    ex = execution(paths.db, cfg)
    out = {"at": datetime.now().isoformat(timespec="seconds"), "window": [START, END], "signals": sig, "execution": ex}
    out["change"] = diff_prev(paths, sig)
    f = paths.experiments / f"drivers_{datetime.now():%Y%m%d}.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), "utf-8")
    (paths.experiments / "drivers_latest.md").write_text(to_md(out), "utf-8")
    print("저장:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
