"""기울이기 진단 (2026-12-04, verify/32): RL이 종목을 담으면 왜 KODEX에 지나.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.tilt_check [--runs r10 r10_s1 ...] [--ckpt last]

r10은 종목 비중이 늘수록 검증 초과가 나빠졌다(학습 구간 초과는 늘었다). 종목 몫(sleeve)의 KODEX 대비 초과를 셋으로 나눈다.
  ① 후보 풀  = 그날 후보(관측의 앞 n_max개) 동일가중 − KODEX         : 어디서 고르나
  ② 선택     = 실제 고른 종목 동일가중 − 후보 풀                       : 무엇을 고르나 (IC가 말하는 몫)
  ③ 배분     = 실제 비중 − 고른 종목 동일가중                          : 얼마씩 담나
각 몫은 종목 비중을 곱한 포트폴리오 기여(%p)다. 여기에 여유(현금·채권) 몫, 비용, 나머지(체결가 등)를 더하면 env의 실제 초과(산술 연)와 같다.
비중은 env가 보고한 장 마감 뒤 비중 → 다음 날 수익 (env 수익과 일별 상관 0.99 확인).
검증 두 구간(2019-20, 2023-24), 시드 3백만, 체크포인트의 사다리 설정 그대로. 2025~ 쓰지 않음.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime

import numpy as np
import pandas as pd
import torch

from rl.agent.obs import ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, VAL, AgentPolicy
from rl.agent.prior import build_net
from rl.config import load_config
from rl.common import BOND, CASH, SPECIAL
from rl.env.portfolio import Panel, PortfolioEnv
from rl.paths import resolve_paths
from rl.research.growth import model_cfg

WINDOWS = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
SEED = 3_000_000
RUNS = ("r9_s3", "r9_s4", "r10", "r10_s1", "r10_s2", "r10_s3", "r10_s4")


def load(paths, panel, name, ckpt):
    ck = torch.load(paths.models / "upper_ppo" / name / f"{ckpt}.pt", map_location="cpu")
    args = ck["args"]
    b = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
    net = build_net(b, args)
    net.load_state_dict(ck["net"])
    net.eval()
    return b, AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu"), args


def trace(env, policy, start, end, every):
    """portfolio.run과 같은 결정 주기로 돌리며 날마다 (날짜 인덱스, 장 마감 뒤 비중, 그날 수익, 그날 비용/평가액)을 남긴다."""
    env.reset(start, end)
    out, i, w = [], 0, {CASH: 1.0}
    while not env.done:
        due = i % every == 0
        i += 1
        if due:
            w = policy(env.view, env)
            env.state.dec_cash = float(w.get(CASH, 0.0)) / (sum(max(float(v), 0.0) for v in w.values()) or 1.0)
            info = env.step(w)
        else:
            info = env.step(env.hold_target(), hold=True)
        out.append((int(env.p.dates.get_loc(pd.Timestamp(info.date))), {k: v for k, v in info.weights.items() if v > 0},
                    float(info.ret), float(info.cost) / max(float(info.equity), 1.0)))
    return out


def split(env, builder, rows) -> dict:
    """전날 장 마감 비중 × 오늘 수익으로 KODEX 대비 초과를 몫별로 더한다(연 = 일별 평균 × 252, 산술).
    종목 몫 = 풀 + 선택 + 배분, 여유(현금·채권) 몫, 비용, 나머지(체결가·소수점 등)."""
    panel = env.p
    px = panel.a["px"]
    ret = np.full_like(px, np.nan)
    ret[1:] = px[1:] / px[:-1] - 1
    kodex = env.ebench
    kret = np.full(len(kodex), np.nan)
    kret[1:] = kodex[1:] / kodex[:-1] - 1
    bcol = panel.col.get(env.code_of.get(BOND, ""), None)
    acc = {k: [] for k in ("pool", "selection", "sizing", "reserve", "cost", "actual", "stock_w", "reserve_w", "names")}
    for (t, w, _, _), (t1, _, r_act, c_act) in zip(rows[:-1], rows[1:]):
        r1, k = ret[t1], kret[t1]
        st = {c: v for c, v in w.items() if c not in SPECIAL}
        sw = sum(st.values())
        cw, bw = w.get(CASH, 0.0), w.get(BOND, 0.0)
        rb = float(np.nan_to_num(r1[bcol])) if bcol is not None else 0.0
        pool = builder.order[t]
        rp = float(np.nanmean(r1[pool])) if len(pool) else k
        if sw > 0:
            rr = np.nan_to_num(r1[[panel.col[c] for c in st]])
            ew, wt = float(rr.mean()), float(np.array(list(st.values())) @ rr / sw)
        else:
            ew = wt = rp
        acc["pool"].append(sw * (rp - k))
        acc["selection"].append(sw * (ew - rp))
        acc["sizing"].append(sw * (wt - ew))
        acc["reserve"].append(cw * (0.0 - k) + bw * (rb - k))
        acc["cost"].append(-c_act)
        acc["actual"].append(r_act - k)
        acc["stock_w"].append(sw)
        acc["reserve_w"].append(cw + bw)
        acc["names"].append(len(st))
    m = {k: float(np.nanmean(v)) for k, v in acc.items()}
    out = {k: m[k] * 252 for k in ("pool", "selection", "sizing", "reserve", "cost", "actual")}
    out["stock"] = out["pool"] + out["selection"] + out["sizing"]
    out["other"] = out["actual"] - out["stock"] - out["reserve"] - out["cost"]
    out.update(stock_w=m["stock_w"], reserve_w=m["reserve_w"], avg_names=m["names"])
    return out


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=list(RUNS))
    ap.add_argument("--ckpt", default="last", choices=["last", "best"])
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg)
    panel = Panel.load(paths.data / "panel", extra=EXTRA)
    res = []
    for name in a.runs:
        try:
            b, pol, args = load(paths, panel, name, a.ckpt)
        except FileNotFoundError:
            print(f"{name}: {a.ckpt}.pt 없음")
            continue
        c = model_cfg(cfg, args)
        for wn, (s, e) in WINDOWS.items():
            env = PortfolioEnv(panel, c, seed_krw=SEED, etf_max=args.get("etf_max"))
            rows = trace(env, pol, s, e, int(args.get("decide_every", 5)))
            d = {"run": name, "ckpt": a.ckpt, "cand": args.get("cand") or "tv20", "window": wn, **split(env, b, rows)}
            res.append(d)
            print(f"{name:8s} {wn} {d['cand']:4s} 종목 {d['stock_w']*100:4.1f}% ({d['avg_names']:.1f}개) 여유 {d['reserve_w']*100:4.1f}% | "
                  f"초과 {d['actual']*100:+5.1f} = 풀 {d['pool']*100:+5.1f} 선택 {d['selection']*100:+5.1f} 배분 {d['sizing']*100:+5.1f} "
                  f"여유 {d['reserve']*100:+5.1f} 비용 {d['cost']*100:+5.1f} 나머지 {d['other']*100:+5.1f}", flush=True)
    df = pd.DataFrame(res)
    if len(df):
        print("\n## 평균 (연, 비용 전)\n")
        g = df.groupby(["cand", "window"])[["stock_w", "reserve_w", "actual", "pool", "selection", "sizing", "reserve", "cost", "other"]].mean()
        print((g * 100).round(1).to_string())
    out = paths.experiments / f"tilt_check_{a.ckpt}_{datetime.now():%Y%m%d}.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
