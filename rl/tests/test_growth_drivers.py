import numpy as np
import pandas as pd


def test_growth_clean_tests_skip_train_and_selection_windows_and_lock():
    from rl.research.growth import clean_tests
    assert clean_tests({"train_end": "2016-12-31", "wf_val": "2017-01-02:2018-12-28"}) == ["2019-20", "2021-22", "2023-24"]
    assert clean_tests({"train_end": "2020-12-31", "wf_val": "2021-01-04:2022-12-29"}) == ["2023-24"]
    assert clean_tests({"train_end": "2022-12-31", "wf_val": "2023-01-02:2024-12-30"}) == []     # 2025~ 잠금


def test_growth_runs_are_never_live_candidates():
    from rl.agent.select import _EXPERIMENT_RUN
    from rl.agent import nightly as nt
    for name in nt.EXPERIMENTS:
        assert _EXPERIMENT_RUN.match(name), name                 # 실험 run이 운용 후보로 섞이면 안 된다
    assert all(not _EXPERIMENT_RUN.match(r) for r in nt.RUNS)


def test_top_spread_finds_signal_and_charges_turnover():
    from rl.research import drivers as dv
    rng = np.random.default_rng(0)
    idx = pd.bdate_range("2015-01-01", periods=400)
    cols = [f"c{i}" for i in range(200)]
    X = pd.DataFrame(rng.standard_normal((400, 200)), idx, cols)
    Y = 0.01 * X + 0.02 * pd.DataFrame(rng.standard_normal((400, 200)), idx, cols)    # 신호가 다음 수익을 조금 맞힘
    rows = list(range(0, 380, 5))
    r = dv.top_spread(X, Y, rows, sign=1.0)
    assert r["gross_yr"] > 0 and r["t"] > 3
    assert 0.5 < r["turnover_per_rebal"] <= 1.0                  # 매번 새로 뽑히는 무작위 신호 → 회전율 높음
    assert abs(r["net_yr"] - (r["gross_yr"] - r["cost_yr"])) < 1e-12
    assert dv.top_spread(X, Y, rows, sign=-1.0)["gross_yr"] < 0
