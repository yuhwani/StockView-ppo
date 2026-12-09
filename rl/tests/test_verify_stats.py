"""재검증 6단계 통계 도구 — 시도 횟수(DSR)·PBO 기본 성질."""
import json

import numpy as np

from rl.research.verify.s6_validation import count_trials, deflated_sharpe, pbo_cscv


def test_count_trials_counts_distinct_runs_not_registry_lines():
    """2026-11-18 B3: registry.jsonl은 이어 학습할 때마다 같은 run 이름으로 한 줄씩 쌓인다 → 줄 수가 아니라 run 수."""
    lines = [json.dumps({"run": r}) for r in ("r4_l0", "r4_l0", "r4_l0", "r4_l01", "e5_v3", "e5_v3")]
    text = "\n".join(lines + ["", "깨진 줄"]) + "\n"
    n_trials, n_reg = count_trials(["live", "r4_l0", "r4_l01", "r2_l0"], text)
    assert n_reg == 3                       # r4_l0, r4_l01, e5_v3
    assert n_trials == 4                    # 후보(live 제외) ∪ registry = r4_l0, r4_l01, r2_l0, e5_v3
    assert count_trials(["live", "a"], "") == (1, 0)


def test_more_trials_raise_the_luck_bar():
    rng = np.random.default_rng(0)
    x = rng.normal(0.0005, 0.01, 500)
    sr = rng.normal(0, 0.03, 20)
    few, many = deflated_sharpe(x, sr, 5), deflated_sharpe(x, sr, 50)
    assert many["sr0_ann"] > few["sr0_ann"] and many["dsr"] <= few["dsr"]


def test_pbo_of_pure_noise_is_near_half():
    rng = np.random.default_rng(1)
    M = rng.normal(0, 0.01, (1000, 12))
    assert 0.2 < pbo_cscv(M)["pbo"] < 0.8
