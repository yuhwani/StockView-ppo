"""6단계 검증(1차): 결과가 운이 아닌가 — 이미 학습된 후보들로 (VERIFICATION_PLAN 6단계).

    backend\\venv-train\\Scripts\\python.exe -m rl.research.verify.s6_validation

출력: experiments/verify_s6.json, 그림 docs/presentation/figures/s6_bootstrap.png
1) 후보 = 2구간 검증 세대(r2 이후) run의 best.pt + 운용 모델(_live). v1·s30은 2019-20을 학습에 써서 제외. 검증 2구간(2019-20, 2023-24)에서 하루 수익·기준(KODEX 200 총수익) 수익
2) 운용 모델: 블록 부트스트랩(20거래일 블록, 2000회) 95% 신뢰구간 — 연 초과수익, 변동성 비율, 최대 낙폭 차
3) 선택 과최적화: CSCV-PBO (Bailey et al. 2017) — 일별 초과수익을 10블록으로 나눠 252가지 IS/OOS 조합
4) Deflated Sharpe (Bailey & López de Prado 2014) — 시도 횟수 = 서로 다른 run 수(후보 ∪ registry의 run 이름).
   registry.jsonl은 ppo 실행이 끝날 때마다(야간 이어 학습마다) 한 줄씩 쌓여 줄 수 ≠ 시도 수 (2026-11-18 B3)
**2025-01 이후 최종 시험 구간은 쓰지 않는다.**
"""
from __future__ import annotations

import itertools
import json
import math
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rl.agent.net import UpperNet

from rl.agent.prior import build_net
from rl.agent.obs import N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, VAL, AgentPolicy
from rl.config import load_config
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths

WIN = {"2019-20": HOLDOUT_2019, "2023-24": VAL}
FIG = Path(__file__).resolve().parents[4] / "docs" / "presentation" / "figures"
SEED_KRW = 3_000_000
BLOCK = 20
N_BOOT = 2000


def block_boot_idx(n: int, block: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n - block + 1, size=math.ceil(n / block))
    return np.concatenate([np.arange(s, s + block) for s in starts])[:n]


def ann_stats(r: np.ndarray, b: np.ndarray) -> tuple[float, float, float]:
    yrs = len(r) / 252
    eq, be = np.cumprod(1 + r), np.cumprod(1 + b)
    exc = eq[-1] ** (1 / yrs) - be[-1] ** (1 / yrs)
    volr = r.std() / b.std()
    mdd = (eq / np.maximum.accumulate(eq) - 1).min() - (be / np.maximum.accumulate(be) - 1).min()
    return exc, volr, mdd


def pbo_cscv(M: np.ndarray, S: int = 10) -> dict:
    """M: T×N 일별 초과수익. IS에서 평균 최고인 후보가 OOS에서 중앙값 아래일 확률."""
    T, N = M.shape
    blocks = np.array_split(np.arange(T), S)
    logits, oos_best, oos_rank = [], [], []
    for c in itertools.combinations(range(S), S // 2):
        is_ = np.concatenate([blocks[i] for i in c])
        oos = np.concatenate([blocks[i] for i in range(S) if i not in c])
        sr_is = M[is_].mean(0) / (M[is_].std(0) + 1e-12)
        sr_oos = M[oos].mean(0) / (M[oos].std(0) + 1e-12)
        k = int(np.argmax(sr_is))
        w = (sr_oos < sr_oos[k]).sum() / (N - 1) if N > 1 else 0.5         # OOS 상대 순위 (0~1)
        w = min(max(w, 1e-3), 1 - 1e-3)
        logits.append(math.log(w / (1 - w)))
        oos_best.append(float(sr_oos[k] * math.sqrt(252)))
        oos_rank.append(w)
    lg = np.array(logits)
    return {"pbo": float((lg <= 0).mean()), "combos": len(lg), "median_oos_rank": float(np.median(oos_rank)),
            "oos_ir_of_is_best_mean": float(np.mean(oos_best)), "oos_ir_of_is_best_p10": float(np.percentile(oos_best, 10))}


def count_trials(names: list[str], registry_text: str) -> tuple[int, int]:
    """서로 다른 시도(run) 수. names = 이번 비교 후보(운용 사본 'live'는 같은 run이라 뺀다),
    registry_text = registry.jsonl 내용(한 run이 이어 학습할 때마다 같은 이름으로 여러 줄).
    반환: (시도 수 = 후보 ∪ registry run, registry의 서로 다른 run 수)"""
    runs: set[str] = set()
    for line in registry_text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            r = json.loads(line).get("run")
        except Exception:
            continue
        if r:
            runs.add(str(r))
    cands = {n for n in names if n != "live"}
    return len(cands | runs), len(runs)


def deflated_sharpe(x: np.ndarray, sr_trials: np.ndarray, n_trials: int) -> dict:
    """x: 고른 후보의 일별 초과수익. sr_trials: 후보들의 일별 SR(분산 추정용)."""
    from statistics import NormalDist
    nd = NormalDist()
    T = len(x)
    sr = x.mean() / x.std()
    sk = float(pd.Series(x).skew())
    ku = float(pd.Series(x).kurt()) + 3
    g = 0.5772156649
    v = float(np.var(sr_trials, ddof=1)) if len(sr_trials) > 1 else 0.0
    sr0 = math.sqrt(v) * ((1 - g) * nd.inv_cdf(1 - 1 / n_trials) + g * nd.inv_cdf(1 - 1 / (n_trials * math.e)))
    den = math.sqrt(max(1e-12, 1 - sk * sr + (ku - 1) / 4 * sr ** 2))
    dsr = nd.cdf((sr - sr0) * math.sqrt(T - 1) / den)
    psr = nd.cdf(sr * math.sqrt(T - 1) / den)
    return {"ir_ann": float(sr * math.sqrt(252)), "sr0_ann": float(sr0 * math.sqrt(252)), "n_trials": n_trials,
            "psr_vs_0": float(psr), "dsr": float(dsr)}


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    root = paths.models / "upper_ppo"
    # 후보마다 학습한 가격 기준(종목 배당 포함 여부)으로 평가한다 — 패널은 필요한 것만 한 번씩 읽는다 (2026-11-18 B4)
    panels: dict[bool, Panel] = {}

    def panel_for(tr: bool) -> Panel:
        if tr not in panels:
            panels[tr] = Panel.load(paths.data / "panel", extra=EXTRA, total_return=tr)
        return panels[tr]

    cands = {"live": root / "_live" / "model.pt"}
    for d in sorted(root.iterdir()):
        if d.is_dir() and not d.name.startswith("_") and (d / "best.pt").exists():
            cands[d.name] = d / "best.pt"

    daily: dict[str, pd.DataFrame] = {}
    builders: dict[tuple[str, bool], ObsBuilder] = {}
    excluded: dict[str, str] = {}
    for name, f in cands.items():
        try:
            ck = torch.load(f, map_location="cpu")
            args = ck["args"]
            if args.get("val_scheme", "1win") not in ("2win", "2win_tr"):   # 1구간 세대(v1·s30)는 2019-20을 학습에 썼다
                excluded[name] = f"val_scheme={args.get('val_scheme', '1win')} — 2019-20이 학습 구간 안"
                print(f"{name}: 제외 ({excluded[name]})", flush=True)
                continue
            fs = args.get("feats", "v1")
            tr = bool(args.get("total_return", 0))
            panel = panel_for(tr)
            if (fs, tr) not in builders:
                builders[(fs, tr)] = ObsBuilder(panel, n_max=args["n_max"], feats=fs)
            b = builders[(fs, tr)]
            net = build_net(b, args)
            net.load_state_dict(ck["net"])
            net.eval()
            ag = AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu")
            parts = []
            for wn, (a, z) in WIN.items():
                env = PortfolioEnv(panel, cfg, seed_krw=SEED_KRW, etf_max=args.get("etf_max"))
                df = run(env, ag, a, z, rebalance=args.get("decide_every", 5))
                parts.append(df[["ret", "bench_ret"]].assign(win=wn))
            daily[name] = pd.concat(parts)
            print(f"{name}: ok", flush=True)
        except Exception as e:                                       # 옛 형식 체크포인트 등
            print(f"{name}: 건너뜀 ({type(e).__name__}: {e})", flush=True)

    out: dict = {"candidates": list(daily), "excluded": excluded, "seed_krw": SEED_KRW}
    # 후보별 구간 성과
    per = {}
    for n, df in daily.items():
        per[n] = {}
        for wn, g in df.groupby("win"):
            m = metrics(g.assign(turnover=0.0, cost=0.0, equity=1.0, stops=0, n_stocks=0))
            per[n][wn] = {"excess": round(float(m["excess"]), 4), "risk_ok": m["risk_ok"]}
    out["per_candidate"] = per

    # 2) 블록 부트스트랩 (운용 모델)
    rng = np.random.default_rng(0)
    boot = {}
    for wn, g in daily["live"].groupby("win"):
        r, b = g["ret"].to_numpy(), g["bench_ret"].to_numpy()
        pt = ann_stats(r, b)
        sims = np.array([ann_stats(r[i], b[i]) for i in (block_boot_idx(len(r), BLOCK, rng) for _ in range(N_BOOT))])
        boot[wn] = {"excess": round(pt[0], 4), "excess_ci95": [round(float(x), 4) for x in np.percentile(sims[:, 0], [2.5, 97.5])],
                    "p_excess_gt_0": round(float((sims[:, 0] > 0).mean()), 3),
                    "vol_ratio": round(pt[1], 3), "vol_ratio_ci95": [round(float(x), 3) for x in np.percentile(sims[:, 1], [2.5, 97.5])],
                    "mdd_minus_bench": round(pt[2], 4), "mdd_diff_ci95": [round(float(x), 4) for x in np.percentile(sims[:, 2], [2.5, 97.5])],
                    "_sims": sims[:, 0]}
    # 3) PBO
    names = list(daily)
    common = daily["live"].index
    M = np.column_stack([(daily[n]["ret"] - daily[n]["bench_ret"]).reindex(common).fillna(0).to_numpy() for n in names])
    out["pbo"] = pbo_cscv(M)
    # 4) Deflated Sharpe
    try:
        reg_text = (paths.experiments / "registry.jsonl").read_text("utf-8")
    except Exception:
        reg_text = ""
    n_trials, n_reg = count_trials(names, reg_text)
    sr_trials = M.mean(0) / M.std(0)
    out["deflated_sharpe"] = deflated_sharpe(M[:, 0], sr_trials, max(2, n_trials))
    out["deflated_sharpe"]["n_candidates"], out["deflated_sharpe"]["n_registry_runs"] = len(names), n_reg

    # 그림
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    FIG.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, (wn, bt) in zip(axes, boot.items()):
        ax.hist(bt["_sims"] * 100, bins=50, color="#4C78A8", alpha=0.85)
        ax.axvline(0, color="#444", lw=1)
        ax.axvline(bt["excess"] * 100, color="#E45756", lw=2, label=f"실제 {bt['excess'] * 100:+.1f}%")
        lo, hi = bt["excess_ci95"]
        ax.axvspan(lo * 100, hi * 100, color="#E45756", alpha=0.08, label=f"95% [{lo * 100:+.1f}, {hi * 100:+.1f}]")
        ax.set_title(f"{wn} · P(초과>0) = {bt['p_excess_gt_0']:.0%}", fontsize=10)
        ax.set_xlabel("연 초과수익 % (vs KODEX 200 총수익)")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("부트스트랩 횟수")
    fig.suptitle("운용 모델 초과수익 — 20일 블록 부트스트랩 2000회")
    fig.tight_layout()
    fig.savefig(FIG / "s6_bootstrap.png", dpi=130)
    plt.close(fig)
    for bt in boot.values():
        bt.pop("_sims")
    out["bootstrap_live"] = boot

    fo = paths.experiments / "verify_s6.json"
    fo.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), "utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1, default=str))
    return 0


if __name__ == "__main__":
    sys.exit(main())
