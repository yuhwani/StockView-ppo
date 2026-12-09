"""학습 곡선: 업데이트 횟수에 따른 학습 구간 성적과 검증 성적을 한 그래프에 (2026-12-09, 제출 검토 요청).

    backend\\venv-train\\Scripts\\python.exe -m rl.research.learning_curve                      # r11 시드 5개
    ... --runs r5_l0 r5_l01 --name r5                                                        # 다른 가족

출력: experiments/learning_curve_{name}.png (발표 자료용, 16:9), .csv (같은 숫자)
- 학습: 로그의 ep_excess_log(학습 에피소드 252일의 KODEX 대비 초과 로그수익, 벌점 전) — 업데이트마다 잡음이 커서 이동 평균(기본 50)
- 검증: 10업데이트마다 평가한 val_windows 두 구간의 평균(KODEX 200 대비 연 초과)
- 시드별 얇은 선 + 시드 평균 굵은 선, 검증 best 시점 표시
읽는 법: '학습은 오르는데 검증은 초반이 최고'(18번 장)가 한눈에 보이는지. r11은 종목 비중이 u1000~2000에 생긴다(34번 문서).
"""
from __future__ import annotations

import argparse
import csv
import json
import sys

import numpy as np

from rl.config import load_config
from rl.paths import resolve_paths


def load(path):
    tr_u, tr_v, va_u, va_v = [], [], [], []
    for line in path.read_text("utf-8").splitlines():
        try:
            r = json.loads(line)
        except Exception:
            continue
        u = r.get("update")
        if r.get("ep_excess_log") is not None:
            tr_u.append(u); tr_v.append(r["ep_excess_log"] * 100)
        w = r.get("val_windows")
        if w:
            va_u.append(u); va_v.append(float(np.mean(list(w.values()))) * 100)
    return np.array(tr_u), np.array(tr_v), np.array(va_u), np.array(va_v)


def smooth(x, k):
    if len(x) < k:
        return x
    c = np.cumsum(np.insert(x, 0, 0.0))
    out = (c[k:] - c[:-k]) / k
    return np.concatenate([x[: k - 1].cumsum() / np.arange(1, k), out])


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=["r11", "r11_s1", "r11_s2", "r11_s3", "r11_s4"])
    ap.add_argument("--name", default="r11")
    ap.add_argument("--smooth", type=int, default=50)
    a = ap.parse_args()
    paths = resolve_paths(load_config())
    data = {}
    for r in a.runs:
        f = paths.models / "upper_ppo" / r / "log.jsonl"
        if f.exists():
            data[r] = load(f)
    if not data:
        print("로그 없음:", a.runs)
        return 1
    out_csv = paths.experiments / f"learning_curve_{a.name}.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.writer(fh)
        wr.writerow(["run", "kind", "update", "value_pct"])
        for r, (tu, tv, vu, vv) in data.items():
            for u, v in zip(tu, smooth(tv, a.smooth)):
                wr.writerow([r, "train_smoothed", int(u), round(float(v), 3)])
            for u, v in zip(vu, vv):
                wr.writerow([r, "val", int(u), round(float(v), 3)])
    print("csv:", out_csv)
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        from matplotlib import font_manager
    except Exception:
        print("matplotlib 없음 — csv만 저장")
        return 0
    for fam in ("Malgun Gothic", "AppleGothic", "NanumGothic"):
        if any(fam in f.name for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam
            break
    plt.rcParams["axes.unicode_minus"] = False
    fig, ax = plt.subplots(figsize=(11, 5.2), dpi=160)
    green, navy = "#5DAA4A", "#27405E"
    umax = max(max(tu.max() if len(tu) else 0, vu.max() if len(vu) else 0) for tu, tv, vu, vv in data.values())
    grid = np.arange(0, umax + 10, 10)
    tr_all, va_all = [], []
    for r, (tu, tv, vu, vv) in data.items():
        ts = smooth(tv, a.smooth)
        ax.plot(tu, ts, color=green, alpha=0.25, lw=0.8)
        ax.plot(vu, vv, color=navy, alpha=0.25, lw=0.8)
        tr_all.append(np.interp(grid, tu, ts, left=np.nan, right=np.nan))
        va_all.append(np.interp(grid, vu, vv, left=np.nan, right=np.nan))
        if len(vv):
            b = int(np.nanargmax(vv))
            ax.scatter([vu[b]], [vv[b]], color=navy, s=18, zorder=3)
    tr_m, va_m = np.nanmean(tr_all, axis=0), np.nanmean(va_all, axis=0)
    ax.plot(grid, tr_m, color=green, lw=2.4, label=f"학습 구간 (에피소드 초과, 이동평균 {a.smooth})")
    ax.plot(grid, va_m, color=navy, lw=2.4, label="검증 구간 (2019-20·2023-24 평균)")
    ax.axhline(0, color="#7B8794", lw=0.8, ls="--")
    ax.set_xlabel("학습 업데이트 횟수")
    ax.set_ylabel("KODEX 200 대비 초과 (%)")
    ax.set_title(f"{a.name} 학습 곡선 — 시드 {len(data)}개 (얇은 선 = 시드, 굵은 선 = 평균, 점 = 시드별 검증 최고점)", fontsize=11)
    ax.grid(axis="y", color="#E3E7EE", lw=0.6)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    out_png = paths.experiments / f"learning_curve_{a.name}.png"
    fig.savefig(out_png)
    print("png:", out_png)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
