"""RL 그림자 운용 — 주문 없이 "RL이었다면" 기록 (설계서 10.6·13장 챌린저, 모의 기간 후보 비교).

    python -m rl.agent.shadow --run live     # 운용 모델(_live/model.pt)
    python -m rl.agent.shadow --run prev     # 바로 전 운용 모델(_live/prev_model.pt) — 자동 되돌리기 비교용
    python -m rl.agent.shadow --run r4_l0    # 그 run의 지금 best.pt (챌린저)

**모델마다 기록 하나** (2026-11-11): experiments/shadow/{모델}.jsonl (예: r2_l0@u360.jsonl).
전에는 run 이름별 파일이라 best.pt·운용 모델이 바뀌면 한 기록에 여러 모델 결정이 섞였다
(shadow_live: 11-06은 s30_l0, 요약은 r2_l0 이름). 40거래일 관문·자동 되돌리기는 모델 하나의 연속 기록이 필요하다.

기록 시작일 = 그 모델이 고정된 날(체크포인트 파일 시각) 이후 첫 거래일, START 이후. 고정된 뒤의 날만
기록하므로 전진 기록이다. 매일 밤 시작일부터 환경을 다시 돌리되 이미 기록된 날짜는 그 결정을 그대로 쓰고
새 날짜만 모델에 묻는다(추가만). run의 best.pt가 바뀌면 새 모델 이름으로 새 기록이 시작되고 옛 기록은 멈춘다.
결과 요약: experiments/shadow/{모델}_summary.json (시드 1·3·5백만, 날짜별 자산 포함)
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from rl.agent.net import UpperNet

from rl.agent.prior import build_net
from rl.agent.obs import N_G, N_H, ObsBuilder
from rl.agent.ppo import EXTRA, SEEDS, AgentPolicy
from rl.config import load_config
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths

START = "2026-11-06"          # 모의투자 첫 매매일 근처부터


def shadow_dir(experiments: Path) -> Path:
    return experiments / "shadow"


def log_path(experiments: Path, tag: str) -> Path:
    return shadow_dir(experiments) / f"{tag}.jsonl"


def summary_path(experiments: Path, tag: str) -> Path:
    return shadow_dir(experiments) / f"{tag}_summary.json"


def start_date(log_f: Path, frozen: date, dates) -> str | None:
    """기록 시작일: 기록이 있으면 그 첫 날(밤마다 같은 날부터 다시 돌린다), 없으면 고정일 이후 첫 거래일(≥ START).
    dates = 패널 날짜(np.datetime64 배열). 아직 기록할 날이 없으면 None."""
    if log_f.exists():
        ds = [json.loads(x)["date"] for x in log_f.read_text("utf-8").splitlines() if x.strip()]
        if ds:
            return min(ds)
    lo = max(np.datetime64(START), np.datetime64(frozen.isoformat()))
    later = [d for d in dates if d >= lo]
    return str(np.datetime64(later[0], "D")) if later else None


def migrate_old(experiments: Path) -> list[str]:
    """옛 run별 기록(experiments/shadow_{run}.jsonl)을 모델별 기록으로 나눠 옮긴다. 원본은 shadow/_old/. 한 번만."""
    d = shadow_dir(experiments)
    moved = []
    for f in sorted(experiments.glob("shadow_*.jsonl")):
        rows = [json.loads(x) for x in f.read_text("utf-8").splitlines() if x.strip()]
        by: dict[str, list] = {}
        for r in rows:
            by.setdefault(r["model"], []).append(r)
        d.mkdir(parents=True, exist_ok=True)
        for tag, rs in by.items():
            lf = log_path(experiments, tag)
            have = set()
            if lf.exists():
                have = {(r["date"], r["seed"]) for r in map(json.loads, filter(str.strip, lf.read_text("utf-8").splitlines()))}
            with open(lf, "a", encoding="utf-8") as fh:
                for r in rs:
                    if (r["date"], r["seed"]) not in have:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        (d / "_old").mkdir(exist_ok=True)
        for g in (f, f.with_name(f.stem + "_summary.json")):
            if g.exists():
                shutil.move(str(g), str(d / "_old" / g.name))
        moved.append(f.name)
    return moved


class LoggedPolicy:
    def __init__(self, live: AgentPolicy, log_f: Path, seed: int, model_tag: str):
        self.live, self.f, self.seed, self.tag = live, log_f, seed, model_tag
        self.__name__ = "rl_shadow"
        self.log = {}
        if log_f.exists():
            for line in log_f.read_text("utf-8").splitlines():
                if line.strip():
                    r = json.loads(line)
                    self.log[(r["date"], r["seed"])] = r["weights"]

    def __call__(self, view, env) -> dict:
        key = (str(view.date.date()), self.seed)
        if key in self.log:
            return self.log[key]
        w = self.live(view, env)
        w = {k: round(float(v), 6) for k, v in w.items() if v > 1e-4}
        with open(self.f, "a", encoding="utf-8") as fh:
            fh.write(json.dumps({"date": key[0], "seed": self.seed, "model": self.tag, "weights": w,
                                 "at": datetime.now().isoformat(timespec="seconds")}, ensure_ascii=False) + "\n")
        self.log[key] = w
        return w


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="live",
                    help="live = 운용 모델(_live) / prev = 바로 전 운용 모델 / run 이름 = 그 run의 best.pt")
    a = ap.parse_args()
    cfg = load_config()
    paths = resolve_paths(cfg).ensure()
    for name in migrate_old(paths.experiments):
        print("옛 기록을 모델별로 옮김:", name)
    from rl.agent.select import live_paths, load_live
    mp, jp = live_paths(paths.models)
    if a.run == "live":
        got = load_live(paths.models)
        if got is None:
            print("고정된 운용 모델 없음 — 건너뜀")
            return 0
        ck, meta = got
        ck_f = mp
    elif a.run == "prev":
        ck_f, pj = mp.with_name("prev_model.pt"), jp.with_name("prev_meta.json")
        if not (ck_f.exists() and pj.exists()):
            print("바로 전 운용 모델 없음 — 건너뜀")
            return 0
        ck, meta = torch.load(ck_f, map_location="cpu"), json.loads(pj.read_text("utf-8"))
    else:
        ck_f = paths.models / "upper_ppo" / a.run / "best.pt"
        if not ck_f.exists():
            print("best.pt 없음 — 건너뜀")
            return 0
        ck = torch.load(ck_f, map_location="cpu")
        meta = {"model": f"{a.run}@u{ck.get('update')}"}
    args = ck["args"]
    panel = Panel.load(paths.data / "panel", extra=EXTRA,
                       total_return=bool(args.get("total_return", 0)))
    tag = meta["model"]
    log_f = log_path(paths.experiments, tag)
    log_f.parent.mkdir(parents=True, exist_ok=True)
    frozen = datetime.fromtimestamp(ck_f.stat().st_mtime).date()   # copy2라 고정 모델도 best.pt 저장 시각
    start = start_date(log_f, frozen, panel.dates)
    if start is None:
        print(f"{tag}: 고정일 {frozen} 이후 패널 날짜가 아직 없음 — 다음 밤에 시작")
        return 0
    b = ObsBuilder(panel, n_max=args["n_max"], train_end="2022-12-31", feats=args.get("feats", "v1"))
    net = build_net(b, args)
    net.load_state_dict(ck["net"])
    net.eval()
    live = AgentPolicy(net, b, args["K"], args["n_max"] + 16, "cpu",
                       hold_rank=int(cfg["upper"]["action"].get("hold_rank", 0) or 0))   # 실운용과 같은 규칙
    out = {"run": a.run, "model": tag, "frozen": frozen.isoformat(), "start": start,
           "end": str(panel.dates[-1].date()), "by_seed": {}}
    for seed in SEEDS:
        env = PortfolioEnv(panel, cfg, seed_krw=seed, etf_max=args.get("etf_max"))
        df = run(env, LoggedPolicy(live, log_f, int(seed), tag), start, None, rebalance=args.get("decide_every", 5))
        if len(df) >= 1:
            row = {"days": len(df), "cum": float(df["equity"].iloc[-1] / seed - 1),
                   "bench_cum": float((1 + df["bench_ret"]).prod() - 1), "vol": None, "mdd": None,
                   # 날짜별 장 마감 자산 — 자동 되돌리기(trader)가 교체일 이후 구간 수익을 이걸로 잰다
                   "equity": {str(pd.Timestamp(d).date()): round(float(v), 1) for d, v in df["equity"].items()}}
            if len(df) >= 2:
                m = metrics(df)
                row.update({k: float(m[k]) for k in ("vol", "mdd")})
            out["by_seed"][int(seed)] = row
    summary_path(paths.experiments, tag).write_text(json.dumps(out, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps(out, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
