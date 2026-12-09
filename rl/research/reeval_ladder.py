"""기존 best.pt를 사다리 켬/끔으로 다시 평가 (2026-11-26, 근거 docs/verify/24 2-3·3절 1번) — 재학습 없음, 2025~ 잠금.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.reeval_ladder            # → experiments/reeval_ladder_YYYYMMDD.json/.md
    ... --runs r7 r7_s1 e6_d20_s0                                                    # 일부만

왜: KODEX 200만 들고 있어도 지금 사다리면 2019-20 연 −11.2%(없으면 −0.1%, 22번 5절). r2~r7의 best 점수는 두 구간 중 낮은 쪽이고
거의 항상 2019-20이었다 → "어떤 모델도 KODEX를 못 넘었다"(19·20번)의 크기에 사다리 몫이 섞여 있다. 같은 모델을 사다리 없이 다시 재면
종목 선택·비중 결정의 몫만 남는다.

주의
- 정책은 G(계좌 상태)에서 사다리 단계를 관측한다. 사다리를 끄면 단계가 늘 0이라 학습 때 못 본 입력 조합이 생길 수 있다(11번 문서의 '상호작용').
  그래서 결과는 "사다리를 뺀 몫의 상한·하한 범위"로 읽고, 켬/끔 차이를 함께 본다.
- 평가는 학습 때와 같은 `ppo.evaluate`(결정적 정책, 시드 1·3·5백만, 결정 주기·ETF 상한·후처리 = 체크포인트 그대로).
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from datetime import datetime

from rl.agent.ppo import HOLDOUT_2019, LADDERS, VAL, evaluate
from rl.config import load_config
from rl.paths import resolve_paths
from rl.research.profit_decomp import load_rl

FAMILIES = {
    "r5": ["r5_l0", "r5_l0_s1", "r5_l0_s2", "r5_l01", "r5_l01_s1", "r5_l01_s2"],
    "e6_d20": ["e6_d20_s0", "e6_d20_s1", "e6_d20_s2"],
    "e6_d20lad": ["e6_d20lad_s0", "e6_d20lad_s1", "e6_d20lad_s2"],
    "r7": ["r7", "r7_s1", "r7_s2", "r7_s3", "r7_s4"],
    "r8": ["r8", "r8_s1", "r8_s2", "r8_s3", "r8_s4"],
    "r9": ["r9", "r9_s1", "r9_s2", "r9_s3", "r9_s4"],
}
WINDOWS = [HOLDOUT_2019, VAL]


def cfg_with(cfg: dict, ladder: str) -> dict:
    c = copy.deepcopy(cfg)
    if ladder != "current":
        c["shield"]["ladder"] = LADDERS[ladder]
    return c


def one(paths, cache, cfg, name: str) -> dict | None:
    try:
        panel, pol, args = load_rl(paths, cache, name)
    except FileNotFoundError:
        return None
    trained = args.get("ladder") or "current"
    out = {"trained_ladder": trained, "decide_every": int(args.get("decide_every", 5))}
    for lad in ("current", "none"):
        ev = evaluate(pol.net, pol.b, panel, cfg_with(cfg, lad), pol.K, pol.n_pad, "cpu", every=out["decide_every"],
                      etf_max=args.get("etf_max"), windows=WINDOWS, hold_rank=int(args.get("hold_rank") or 0))
        sw = [m.get("stock_w") for res in ev["by_window"].values() for m in res.values() if m.get("stock_w") == m.get("stock_w")]
        out[lad] = {"win": {k: round(v, 4) for k, v in ev["win_vs_etf"].items()},
                    "min": round(min(ev["win_vs_etf"].values()), 4), "risk_ok": ev["risk_ok_all"],
                    "stock_w": round(sum(sw) / len(sw), 3) if sw else None}
    return out


def to_md(res: dict) -> str:
    lines = ["# 기존 모델 사다리 켬/끔 재평가", "",
             f"_{datetime.now():%Y-%m-%d %H:%M}_ · KODEX 200 총수익 대비 연 초과, 시드 1·3·5백만 평균 · 근거 docs/verify/24", "",
             "| run | 학습 사다리 | 2019-20 켬 → 끔 | 2023-24 켬 → 끔 | 낮은 쪽 켬 → 끔 | 종목 몫(끔) |", "|---|---|---|---|---|---|"]
    fams = {}
    for fam, runs in FAMILIES.items():
        for r in runs:
            x = res.get(r)
            if not x:
                continue
            w0, w1 = x["current"]["win"], x["none"]["win"]
            k19, k23 = list(w0)
            lines.append(f"| {r} | {x['trained_ladder']} | {w0[k19]:+.1%} → {w1[k19]:+.1%} | {w0[k23]:+.1%} → {w1[k23]:+.1%} | "
                         f"{x['current']['min']:+.1%} → {x['none']['min']:+.1%} | {x['none']['stock_w']} |")
            fams.setdefault(fam, []).append((x["current"]["min"], x["none"]["min"]))
    lines += ["", "| 가족 | 시드 | 낮은 쪽 평균 켬 | 끔 |", "|---|---|---|---|"]
    for fam, v in fams.items():
        lines.append(f"| {fam} | {len(v)} | {sum(a for a, _ in v) / len(v):+.1%} | {sum(b for _, b in v) / len(v):+.1%} |")
    return "\n".join(lines) + "\n"


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=None)
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg)
    names = a.runs or [r for runs in FAMILIES.values() for r in runs]
    cache: dict = {}
    res = {}
    for n in names:
        x = one(paths, cache, cfg, n)
        if x:
            res[n] = x
            print(n, json.dumps(x, ensure_ascii=False), flush=True)
    stamp = datetime.now().strftime("%Y%m%d")
    (paths.experiments / f"reeval_ladder_{stamp}.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    (paths.experiments / f"reeval_ladder_{stamp}.md").write_text(to_md(res), "utf-8")
    print(to_md(res))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
