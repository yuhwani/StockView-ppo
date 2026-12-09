"""3단계 검증: 데이터가 수익성·안정성에 기여하나, 누설은 없나 (VERIFICATION_PLAN 3단계). ~2024만, 2025~ 잠금.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.verify.s3_data

출력: experiments/verify_s3.json, 그림 docs/presentation/figures/s3_*.png
1) 데이터 목록·품질  2) 특성별 순위 IC(5·20일, 기간별) + 10분위  3) 안정성 IC(다음 20일 변동성·최대 하락)
4) 특성 간 상관  5) 시장 지표 → 다음 20일 KOSPI200 수익·변동성  6) 라벨 섞기 검사(지도학습)
7) RL 순열 중요도(특성 그룹을 그날 후보 안에서 섞었을 때 검증 성과 하락)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rl.agent.net import UpperNet

from rl.agent.prior import build_net
from rl.agent.obs import FEATSETS, N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, HOLDOUT_2019, VAL, AgentPolicy
from rl.agent.select import load_live
from rl.config import load_config
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths
from rl.research.verify import s2_baselines as s2

PERIODS = {"2010-18": ("2010-01-04", "2018-12-28"), "2019-20": HOLDOUT_2019,
           "2021-22": ("2021-01-04", "2022-12-29"), "2023-24": VAL}
GROUPS = {"추세·모멘텀": ["ret_1", "ret_5", "ret_10", "ret_20", "mom_12_1", "mom_6_1", "ma20_gap", "ma60_gap", "ma120_gap", "rs_20"],
          "변동성·유동성": ["vol_10", "vol_20", "ivol_60", "illiq_20", "vratio_20", "tv_20"],
          "수급(외국인·기관)": ["frgn_int_1", "frgn_int_5", "frgn_int_20", "orgn_int_1", "orgn_int_5", "orgn_int_20", "inst_part_20"]}
FIG = Path(__file__).resolve().parents[4] / "docs" / "presentation" / "figures"


def _font():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    return plt


def row_spearman(X: pd.DataFrame, Y: pd.DataFrame, rows) -> pd.Series:
    out = {}
    for t in rows:
        x, y = X.iloc[t], Y.iloc[t]
        ok = x.notna() & y.notna()
        if ok.sum() < 30:
            continue
        out[X.index[t]] = float(np.corrcoef(x[ok].rank(), y[ok].rank())[0, 1])
    return pd.Series(out)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    feats = FEATSETS["v2"]
    panel = Panel.load(paths.data / "panel", extra=tuple(dict.fromkeys(EXTRA + tuple(feats))))
    out: dict = {}
    dates = panel.dates
    end = dates.searchsorted(np.datetime64("2024-12-31"), side="right")
    rows = list(range(dates.searchsorted(np.datetime64("2010-01-04")), end - 21, 5))
    U = panel.f["universe"].fillna(False).astype(bool)
    px = panel.f["px"]

    # 1) 데이터 목록·품질
    rep = json.loads((paths.data / "panel" / "_report.json").read_text("utf-8"))
    ret = panel.f["ret"]
    lim = pd.Series(np.where(ret.index < "2015-06-15", 0.155, 0.305), index=ret.index)
    over = int((ret.abs().gt(lim, axis=0)).values.sum())
    Uw = U.loc["2010":"2024"]
    miss = {f: float((panel.f[f].loc["2010":"2024"].isna() & Uw).values.sum() / Uw.values.sum()) for f in feats}
    reg_rows = 0
    for f in list((paths.data / "daily").glob("*.parquet"))[:300]:
        d = pd.read_parquet(f, columns=["src"])
        reg_rows += int((d["src"].astype(str) == "reg").sum())
    out["inventory"] = {"panel": {k: rep.get(k) for k in ("dates", "codes", "cleaned_days", "universe_mean", "disclosures",
                                                          "fundamentals")},
                        "ret_over_limit_after_clean": over, "missing_rate_in_universe": miss,
                        "regular_session_rows_sample300": reg_rows}

    # 2) 순위 IC
    fwd = {h: (px.shift(-h) / px - 1).where(U) for h in (5, 20)}
    ic = {}
    for f in feats:
        X = panel.f[f].where(U)
        for h in (5, 20):
            s = row_spearman(X, fwd[h], rows)
            for pn, (a, z) in PERIODS.items():
                v = s.loc[a:z]
                ic[(f, h, pn)] = (float(v.mean()), float(v.mean() / (v.std() / np.sqrt(len(v)))) if len(v) > 2 else np.nan)
    out["ic"] = {f"{f}|{h}d|{p}": {"ic": round(m, 4), "t": round(t, 2)} for (f, h, p), (m, t) in ic.items()}
    # 부호 유지: 20일 IC가 네 기간 모두 같은 부호
    stable = []
    for f in feats:
        sg = [np.sign(ic[(f, 20, p)][0]) for p in PERIODS]
        if len(set(sg)) == 1 and abs(np.mean([ic[(f, 20, p)][0] for p in PERIODS])) > 0.01:
            stable.append((f, float(np.mean([ic[(f, 20, p)][0] for p in PERIODS]))))
    out["ic_stable_20d"] = sorted(stable, key=lambda x: -abs(x[1]))

    # 10분위 (2010-24 전체, 20일)
    dec = {}
    for f in ("vol_20", "ivol_60", "inst_part_20", "ret_20", "mom_12_1", "tv_20", "frgn_int_20", "fin_roe"):
        X = panel.f[f].where(U)
        acc = []
        for t in rows:
            x, y = X.iloc[t], fwd[20].iloc[t]
            ok = x.notna() & y.notna()
            if ok.sum() < 50:
                continue
            q = pd.qcut(x[ok].rank(method="first"), 10, labels=False)
            acc.append(y[ok].groupby(q.values).mean())
        dec[f] = [round(float(v), 4) for v in pd.DataFrame(acc).mean().values]
    out["deciles_20d"] = dec

    # 3) 안정성 IC: 다음 20일 실현 변동성, 다음 20일 최대 하락
    vol_f = ret.rolling(20).std().shift(-20).where(U)
    dd_f = (px.rolling(20).min().shift(-20) / px - 1).where(U)
    stab = {}
    for f in feats:
        X = panel.f[f].where(U)
        stab[f] = {"vol_ic": round(float(row_spearman(X, vol_f, rows[::2]).mean()), 4),
                   "drawdown_ic": round(float(row_spearman(X, dd_f, rows[::2]).mean()), 4)}
    out["stability_ic_20d"] = stab

    # 4) 특성 간 상관 (횡단면 순위 상관 평균)
    sample = rows[::10]
    C = np.zeros((len(feats), len(feats)))
    n = 0
    for t in sample:
        M = pd.DataFrame({f: panel.f[f].iloc[t][U.iloc[t]] for f in feats}).rank()
        C += np.nan_to_num(M.corr().to_numpy())
        n += 1
    C /= max(n, 1)
    pairs = [(feats[i], feats[j], round(float(C[i, j]), 2)) for i in range(len(feats)) for j in range(i + 1, len(feats))
             if abs(C[i, j]) > 0.7]
    out["high_corr_pairs"] = pairs

    # 5) 시장 지표 → 다음 20일 KOSPI200
    mk = panel.market
    k = mk["kospi200"].astype(float)
    k_f = k.shift(-20) / k - 1
    kv_f = k.pct_change().rolling(20).std().shift(-20)
    mm = {}
    for c in mk.columns:
        if c == "kospi200":
            continue
        x = mk[c].loc["2010":"2024"].iloc[::20]
        mm[c] = {"ret20": round(float(x.corr(k_f.reindex(x.index))), 3), "vol20": round(float(x.corr(kv_f.reindex(x.index))), 3)}
    out["market_features"] = mm

    # 6) 라벨 섞기 검사 — 지도학습을 섞은 라벨로 학습하면 성과가 무작위 수준이어야
    b = ObsBuilder(panel, n_max=200, feats="v1")
    model, _ = s2.train_rank_model(panel, b)
    rng = np.random.default_rng(0)

    def shuffled_model():
        import lightgbm as lgb
        Xs, ys = [], []
        dts = panel.dates
        lo = dts.searchsorted(np.datetime64("2010-01-04"))
        hi = dts.searchsorted(np.datetime64("2022-12-31"), side="right") - 21
        pxa = panel.a["px"]
        for t in range(lo, hi, 5):
            idx = list(b.order[t])
            if len(idx) < 20:
                continue
            fw = pxa[t + 20, idx] / pxa[t, idx] - 1
            ok = np.isfinite(fw)
            r = pd.Series(fw[ok]).rank(pct=True).to_numpy()
            Xs.append(np.nan_to_num(b.R[t, np.array(idx)[ok], :], nan=0.5))
            ys.append(rng.permutation(r))
        return lgb.train({"objective": "regression", "verbose": -1, "num_leaves": 15, "min_data_in_leaf": 200},
                         lgb.Dataset(np.vstack(Xs), np.concatenate(ys)), num_boost_round=300)
    sm = shuffled_model()
    lab = {}
    for wn, (a, z) in {"2019-20": HOLDOUT_2019, "2023-24": VAL}.items():
        for tag, m in (("real", model), ("shuffled", sm)):
            env = PortfolioEnv(panel, cfg, seed_krw=3_000_000)
            r = metrics(run(env, s2.RankModelPolicy(b, m), a, z, rebalance=5))
            lab[f"{wn}|{tag}"] = round(float(r["cagr"]), 4)
    out["label_shuffle"] = lab

    # 7) RL 순열 중요도
    ck, meta = load_live(paths.models)
    args = ck["args"]
    rb = ObsBuilder(panel, n_max=args["n_max"], feats=args.get("feats", "v1"))
    net = build_net(rb, args)
    net.load_state_dict(ck["net"])
    net.eval()
    fl = FEATSETS[args.get("feats", "v1")]

    def eval_with(builder, M=None):
        res = {}
        for wn, (a, z) in {"2019-20": HOLDOUT_2019, "2023-24": VAL}.items():
            env = PortfolioEnv(panel, cfg, seed_krw=3_000_000, etf_max=args.get("etf_max"))
            if M is not None:
                old = builder.M
                builder.M = M
            r = metrics(run(env, AgentPolicy(net, builder, args["K"], args["n_max"] + 16, "cpu"), a, z,
                            rebalance=args.get("decide_every", 5)))
            if M is not None:
                builder.M = old
            res[wn] = round(float(r["cagr"]), 4)
        return res
    base = eval_with(rb)
    imp = {"기준(섞지 않음)": base}
    R0 = rb.R.copy()
    w_rows = np.r_[np.arange(panel.dates.searchsorted(np.datetime64(HOLDOUT_2019[0])) - 5,
                             panel.dates.searchsorted(np.datetime64(HOLDOUT_2019[1]), side="right")),
                   np.arange(panel.dates.searchsorted(np.datetime64(VAL[0])) - 5,
                             panel.dates.searchsorted(np.datetime64(VAL[1]), side="right"))]
    for gname, gf in GROUPS.items():
        cols = [fl.index(f) for f in gf if f in fl]
        rb.R = R0.copy()
        for t in w_rows:
            idx = rb.order[t]
            if len(idx) < 2:
                continue
            perm = rng.permutation(len(idx))
            sub = rb.R[t][np.ix_(idx, cols)]
            rb.R[t][np.ix_(idx, cols)] = sub[perm]
        imp[gname] = eval_with(rb)
    rb.R = R0
    Mperm = rb.M.copy()
    Mperm[w_rows] = rb.M[rng.permutation(w_rows)]
    imp["시장 지표(M) 날짜 섞기"] = eval_with(rb, Mperm)
    out["rl_model"] = meta["model"]
    out["rl_permutation"] = imp

    # 그림
    FIG.mkdir(parents=True, exist_ok=True)
    plt = _font()
    H = pd.DataFrame({p: [ic[(f, 20, p)][0] for f in feats] for p in PERIODS}, index=feats)
    fig, ax = plt.subplots(figsize=(7, 10))
    im = ax.imshow(H.values, cmap="RdBu", vmin=-0.08, vmax=0.08, aspect="auto")
    ax.set_yticks(range(len(feats)), feats, fontsize=8)
    ax.set_xticks(range(len(PERIODS)), list(PERIODS))
    for i in range(len(feats)):
        for j in range(len(PERIODS)):
            ax.text(j, i, f"{H.values[i, j]:+.3f}", ha="center", va="center", fontsize=6)
    ax.set_title("특성별 순위 IC (다음 20일 수익, 후보 안 순위 상관)")
    fig.colorbar(im, ax=ax, shrink=0.5)
    fig.tight_layout()
    fig.savefig(FIG / "s3_ic_heatmap.png", dpi=130)
    plt.close(fig)
    fig, axes = plt.subplots(2, 4, figsize=(14, 6))
    for ax, (f, v) in zip(axes.ravel(), dec.items()):
        ax.bar(range(1, 11), [x * 100 for x in v], color=["#c0392b" if x < 0 else "#2a78d6" for x in v])
        ax.set_title(f, fontsize=10)
        ax.set_xlabel("10분위 (1=낮음)")
    axes[0, 0].set_ylabel("다음 20일 평균 수익 %")
    fig.suptitle("특성 10분위별 다음 20일 수익 (2010-2024)")
    fig.tight_layout()
    fig.savefig(FIG / "s3_deciles.png", dpi=130)
    plt.close(fig)
    names = [k for k in imp if k != "기준(섞지 않음)"]
    drop = [[base[w] - imp[n][w] for w in ("2019-20", "2023-24")] for n in names]
    fig, ax = plt.subplots(figsize=(8, 4))
    xs = np.arange(len(names))
    ax.bar(xs - 0.2, [d[0] * 100 for d in drop], 0.4, label="2019-20")
    ax.bar(xs + 0.2, [d[1] * 100 for d in drop], 0.4, label="2023-24")
    ax.set_xticks(xs, names, fontsize=9)
    ax.set_ylabel("섞었을 때 연수익 하락 (%p)")
    ax.set_title(f"RL 순열 중요도 ({meta['model']}, 시드 300만)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(FIG / "s3_permutation.png", dpi=130)
    plt.close(fig)

    f = paths.experiments / "verify_s3.json"
    f.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=str), "utf-8")
    print("저장:", f)
    return 0


if __name__ == "__main__":
    sys.exit(main())
