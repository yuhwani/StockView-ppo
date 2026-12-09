"""5단계 검증(학습 없이 할 수 있는 것): 학습 진단 + 운용 모델 설정 민감도 (VERIFICATION_PLAN 5단계).

    backend\\venv-train\\Scripts\\python.exe -m rl.research.verify.s5_design

출력: experiments/verify_s5.json, 그림 docs/presentation/figures/s5_learning_*.png
1) 학습-검증 격차: run별 학습 구간 에피소드 초과수익 vs 검증 점수 곡선 (s30·r2·r3·r4)
2) 운용 모델 고정, 환경 설정만 바꿔 평가: 사다리(현재/완화/없음) · 결정 주기(5/10/20) · 무거래 밴드(3%/6%/10%)
   · 보유 종목 유지 구간(hold_rank 10/15/20, 2026-11-11) · 트레일링 손절 폭(ATR 4/4.5/5배, 끔)
   · 부분 이동(partial_rebalance 0.5/0.33, Gârleanu–Pedersen)
   · 트레일링 끔 + 유지 구간 15/20 · 트레일링 끔 + 부분 이동 0.5/0.33 · 셋 조합 (2026-11-12)
3) 계좌 상태(G) 민감도: 고점 대비 낙폭·사다리 단계를 바꿨을 때 정책의 주식 비중 변화
(재학습이 필요한 실험은 nightly EXPERIMENTS 대기열 — 결과는 2차 검토)
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rl.agent.net import UpperNet

from rl.agent.prior import build_net
from rl.agent.obs import N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, LADDERS, VAL, AgentPolicy, to_batch
from rl.agent.select import load_live
from rl.common import CASH, ETF, BOND
from rl.config import load_config
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths
from rl.shield.ladder import LadderState

WIN = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
FIG = Path(__file__).resolve().parents[4] / "docs" / "presentation" / "figures"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    out: dict = {}

    # 1) 학습 진단
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    FIG.mkdir(parents=True, exist_ok=True)
    diag = {}
    gens = {"s30 (세대 2, 1구간 검증)": ["s30_l0", "s30_l01", "s30_l03"], "r2 (증강·2구간)": ["r2_l0", "r2_l01", "r2_l03"],
            "r3 (종목 점수에서 시장 정보 제거)": ["r3_l0", "r3_l01", "r3_l03"], "r4 (기준 = KODEX 200 총수익)": ["r4_l0", "r4_l01", "r4_l03"]}
    fig, axes = plt.subplots(1, len(gens), figsize=(5 * len(gens), 4), sharey=True)
    for ax, (gname, runs) in zip(axes, gens.items()):
        for r in runs:
            f = paths.models / "upper_ppo" / r / "log.jsonl"
            if not f.exists():
                continue
            rows = [json.loads(x) for x in f.read_text("utf-8").splitlines() if x.strip()]
            tr = pd.Series({x["update"]: x["ep_excess_log"] for x in rows if x.get("ep_excess_log") is not None})
            va = pd.Series({x["update"]: x.get("val_vs_etf_mean", x.get("val_excess_mean")) for x in rows
                            if x.get("val_vs_etf_mean", x.get("val_excess_mean")) is not None})
            if tr.empty or va.empty:
                continue
            trs = tr.rolling(50, min_periods=5).mean()
            best = [x for x in rows if x.get("best")]
            diag[r] = {"updates": int(rows[-1]["update"]), "train_last": round(float(trs.iloc[-1]), 4),
                       "val_best": round(float(va.max()), 4), "val_best_update": int(va.idxmax()),
                       "val_last": round(float(va.iloc[-1]), 4),
                       "gap_last": round(float(trs.iloc[-1] - va.iloc[-1]), 4),
                       "early_stop": any("early_stop" in x for x in rows[-5:])}
            ax.plot(trs.index, trs.values * 100, lw=1, label=f"{r} 학습")
            ax.plot(va.index, va.values * 100, lw=1, ls="--", label=f"{r} 검증")
        ax.axhline(0, color="gray", lw=0.5)
        ax.set_title(gname, fontsize=10)
        ax.set_xlabel("업데이트")
        ax.legend(fontsize=6)
    axes[0].set_ylabel("연 초과수익 % (학습: 에피소드 로그 초과 / 검증: 기준 대비)")
    fig.suptitle("학습 구간 vs 검증 구간 — 과적합 격차")
    fig.tight_layout()
    fig.savefig(FIG / "s5_learning_gap.png", dpi=130)
    plt.close(fig)
    out["learning"] = diag

    # 2) 운용 모델 설정 민감도
    ck, meta = load_live(paths.models)
    args = ck["args"]
    # 운용 모델이 학습한 가격 기준(종목 배당 포함 여부) 그대로 (2026-11-18 B4)
    panel = Panel.load(paths.data / "panel", extra=EXTRA, total_return=bool(args.get("total_return", 0)))
    b = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
    net = build_net(b, args)
    net.load_state_dict(ck["net"])
    net.eval()
    ag = AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu")
    sens = {}

    def ev(c2, every=5, label="", pol_rl=None):
        for wn, (a, z) in WIN.items():
            for tag, p, emax in (("rl", pol_rl or ag, args.get("etf_max")), ("etf", None, None)):
                if tag == "etf":
                    from rl.env import policies as pol
                    p = pol.etf_only
                env = PortfolioEnv(panel, c2, seed_krw=3_000_000, etf_max=emax)
                m = metrics(run(env, p, a, z, rebalance=every))
                sens[f"{label}|{wn}|{tag}"] = {k: round(float(m[k]), 4) for k in
                                                ("cagr", "excess", "vol", "mdd", "turnover_yr", "cost_yr", "stops_yr")}
    for lad in ("current", "relaxed", "none"):
        c2 = copy.deepcopy(cfg)
        if lad != "current":
            c2["shield"]["ladder"] = LADDERS[lad]
        ev(c2, label=f"사다리 {lad}")
    for every in (10, 20):
        ev(cfg, every=every, label=f"결정 {every}일")
    for band in (0.06, 0.10):
        c2 = copy.deepcopy(cfg)
        c2["upper"]["no_trade_band"] = band
        ev(c2, label=f"밴드 {int(band * 100)}%")
    # 회전율 대책 후보 (2026-11-11): 종목 교체가 회전율의 원인(밴드 10%에도 회전율 거의 그대로)
    for hr in (10, 15, 20):
        ev(cfg, label=f"유지 구간 {hr}위",
           pol_rl=AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu", hold_rank=hr))
    for name, kk in (("ATR 4/4.5/5", (4.0, 4.5, 5.0)), ("트레일링 끔", (1e9, 1e9, 1e9))):
        c2 = copy.deepcopy(cfg)
        c2["shield"]["trailing_atr"].update(base=kk[0], gain10=kk[1], gain30=kk[2])
        ev(c2, label=f"손절 {name}")
    for tau in (0.5, 0.33):
        c2 = copy.deepcopy(cfg)
        c2["upper"]["partial_rebalance"] = tau
        ev(c2, label=f"부분 이동 {tau}")
    c2 = copy.deepcopy(cfg)
    c2["upper"]["partial_rebalance"] = 0.5
    ev(c2, label="유지 15위 + 부분 이동 0.5",
       pol_rl=AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu", hold_rank=15))
    c2 = copy.deepcopy(cfg)
    c2["shield"]["trailing_atr"].update(base=4.0, gain10=4.5, gain30=5.0)
    ev(c2, label="유지 15위 + ATR 4/4.5/5",
       pol_rl=AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu", hold_rank=15))
    # 2026-11-12: 트레일링 손절이 다른 회전율 대책을 망친다(유지 구간 → 손절 증가, 부분 이동 → 잔여 손절).
    # 트레일링을 끈 상태에서 유지 구간·부분 이동(잔여 정리 수정 뒤)을 다시 잰다
    def no_trail():
        c = copy.deepcopy(cfg)
        c["shield"]["trailing_atr"].update(base=1e9, gain10=1e9, gain30=1e9)
        return c
    for hr in (15, 20):
        ev(no_trail(), label=f"트레일링 끔 + 유지 {hr}위",
           pol_rl=AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu", hold_rank=hr))
    for tau in (0.5, 0.33):
        c2 = no_trail()
        c2["upper"]["partial_rebalance"] = tau
        ev(c2, label=f"트레일링 끔 + 부분 이동 {tau}")
    c2 = no_trail()
    c2["upper"]["partial_rebalance"] = 0.5
    ev(c2, label="트레일링 끔 + 유지 15위 + 부분 이동 0.5",
       pol_rl=AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu", hold_rank=15))
    out["sensitivity"] = sens

    # 3) 계좌 상태(G) 민감도 — 같은 날·같은 후보에서 낙폭·단계만 바꿨을 때 정책의 주식+ETF 비중
    t_dates = pd.date_range("2023-03-02", "2024-11-01", freq="40B")
    gs = {}
    for dd, stage in ((0.0, 0), (-0.08, 1), (-0.12, 2), (-0.18, 3), (-0.25, 4)):
        exp = []
        for d in t_dates:
            env = PortfolioEnv(panel, cfg, seed_krw=3_000_000, etf_max=args.get("etf_max"))
            env.reset(d)
            env.state.hwm = env.equity() / (1 + dd) if dd < 0 else env.equity()
            env.state.ladder = LadderState(stage=stage)
            w = ag(env.view, env)
            exp.append(sum(v for k, v in w.items() if k not in (CASH, BOND)))
        gs[f"낙폭 {int(dd * 100)}% · 단계 {stage}"] = round(float(np.mean(exp)), 4)
    out["g_sensitivity_risky_weight"] = gs
    out["model"] = meta["model"]
    fo = paths.experiments / "verify_s5.json"
    fo.write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
