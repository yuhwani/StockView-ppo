"""데이터 없이 전체 흐름을 돌려 보는 데모: 합성 시장 → PPO 학습(몇 번의 갱신) → 검증 평가.

    python -m rl.demo                 # 기본: r11 설정(KODEX 200 코어 + 기울이기), CPU로 약 10~30초
    python -m rl.demo --updates 20    # 더 길게
    python -m rl.demo --simple        # 제약 없는 기본 설정

실제 학습(rl.agent.ppo)은 증권사·거래소 데이터로 만든 패널이 필요한데, 그 데이터는 재배포할 수 없어 저장소에 없다.
이 데모는 무작위로 만든 가상 종목 12개(약 2.8년치 일봉)로 같은 코드 경로를 그대로 지난다:
관측 생성 → 행동 샘플(Plackett–Luce + Dirichlet) → 환경(체결·비용·방패) → 보상 → GAE → PPO 클립 갱신 → 검증 평가.
가상 시장이라 수익 숫자 자체에는 의미가 없다. 결과물은 임시 폴더에 저장되고 끝나면 요약을 출력한다.
"""
from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import pandas as pd

R11 = ["--decide-every", "20", "--mask", "1", "--kappa-mode", "safety", "--trunc-boot", "1", "--afford", "1",
       "--min-lot", "3", "--etf-max", "-1", "--active-max", "0.5", "--etf-bias", "4.5", "--stock-bias", "-3",
       "--ladder", "none", "--reserve-max", "0.05", "--down-rel", "1", "--trail-k", "99,99,99"]


def synthetic_panel(n: int = 700, k: int = 12, seed: int = 0):
    """가상 일봉 패널: 첫 열 = KODEX 200 역할(069500), 나머지 = 가상 종목. 특성은 무작위."""
    from rl.agent.obs import G6_FEATS, G7_FEATS, STOCK_FEATS
    from rl.env.portfolio import Panel
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-04", periods=n)
    codes = ["069500"] + [f"{i:05d}0" for i in range(1, k)]
    close = pd.DataFrame(10000 * np.exp(np.cumsum(0.01 * rng.standard_normal((n, k)), 0)), idx, codes)
    f = {"px": close / close.iloc[0], "ret": close.pct_change(), "close_raw": close}
    for c in ("open_rel", "high_rel", "low_rel"):
        f[c] = pd.DataFrame(1.0, idx, codes)
    f["tv20_krw"] = pd.DataFrame(rng.uniform(5e9, 5e10, (n, k)), idx, codes)
    uni = pd.DataFrame(True, idx, codes)
    uni["069500"] = False
    f["universe"] = uni
    for name in [*STOCK_FEATS, *G7_FEATS, *G6_FEATS]:
        if name not in f:
            f[name] = pd.DataFrame(rng.standard_normal((n, k)), idx, codes)
    f["vol_20"] = pd.DataFrame(0.02, idx, codes)
    market = pd.DataFrame({"kospi_ret_1": rng.standard_normal(n) * 0.01, "vix": 20.0,
                           "kospi200": close["069500"] / 50}, idx)
    return Panel(f, market)


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--updates", type=int, default=6, help="PPO 갱신 횟수")
    ap.add_argument("--simple", action="store_true", help="r11 제약 없이 기본 설정으로")
    a = ap.parse_args()

    from rl.agent import ppo
    from rl.paths import Paths

    tmp = Path(tempfile.mkdtemp(prefix="stockview_demo_"))
    paths = Paths(root=tmp, data=tmp / "data", models=tmp / "models", reports=tmp / "reports",
                  experiments=tmp / "experiments", db=tmp / "demo.db")
    panel = synthetic_panel()
    ppo.resolve_paths = lambda cfg: paths                       # 데이터 경로 대신 임시 폴더
    ppo.Panel.load = staticmethod(lambda *x, **y: panel)        # 실제 패널 대신 합성 패널
    sys.argv = ["ppo", "--run", "demo", "--updates", str(a.updates), "--envs", "4", "--rollout", "32",
                "--n-max", "12", "--train-end", "2022-05-31", "--wf-val", "2022-06-01:2023-08-31",
                "--eval-every", "2", "--smooth", "1", "--lambda-down", "0.1", "--seed", "0",
                *([] if a.simple else R11)]
    print(f"[데모] 합성 시장(가상 종목 11개 + KODEX 200 역할 1개), PPO 갱신 {a.updates}회, 설정 = {'기본' if a.simple else 'r11'}")
    print(f"[데모] 결과 폴더: {tmp}\n")
    t0 = time.time()
    ppo.main()

    rows = [json.loads(x) for x in (paths.models / "upper_ppo" / "demo" / "log.jsonl").read_text("utf-8").splitlines()]
    print("\n" + "=" * 72)
    print(f"{'갱신':>4} {'학습 에피소드 초과':>16} {'가치 손실':>9} {'KL':>8} {'종목 비중':>9} {'검증 초과(KODEX 대비)':>20}")
    for r in rows:
        ep = "-" if r.get("ep_excess_log") is None else f"{r['ep_excess_log'] * 100:+.2f}%"
        val = "-" if "val_windows" not in r else f"{np.mean(list(r['val_windows'].values())) * 100:+.2f}%"
        act = "-" if r.get("act_share") is None else f"{r['act_share'] * 100:.1f}%"
        print(f"{r['update']:>4} {ep:>16} {r['vloss']:>9.3f} {r['kl']:>8.4f} {act:>9} {val:>20}")
    print("=" * 72)
    print(f"[데모] 끝 ({time.time() - t0:.0f}초). 체크포인트: {paths.models / 'upper_ppo' / 'demo'} (best.pt, last.pt, log.jsonl)")
    print("[데모] 가상 시장이라 수익 숫자에는 의미가 없다. 실제 결과는 README 3절과 docs/의 제출 자료를 보라.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
