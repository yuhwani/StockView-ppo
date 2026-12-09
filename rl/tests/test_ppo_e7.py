"""e7 학습 보조 (2026-11-19, 근거 docs/verify/14_ppo_lecture_review_2026-11-19.md):
시간 제한 이어 붙이기(gae boot), 같은 날짜 묶음 보상(group_relative), 보상 정규화(ReturnNorm), 시장 대비 하락 벌점(down_rel),
그리고 학습 루프 전체를 합성 패널로 한 번 돌리는 점검."""
import json
import math
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rl.agent import ppo  # noqa: E402
from rl.agent.ppo import ReturnNorm, gae, group_relative  # noqa: E402
from rl.config import load_config  # noqa: E402
from rl.env.portfolio import PortfolioEnv  # noqa: E402
from rl.tests.test_agent import synthetic_panel  # noqa: E402


def _t(xs):
    return [torch.tensor([float(x)]) for x in xs]


def test_gae_without_boot_matches_old_formula():
    r, v, d = _t([1, 2, 3]), _t([0.5, 0.4, 0.3]), _t([0, 0, 1])
    adv = gae(r, v, d, torch.tensor([9.0]), 0.9, 0.8)
    # 끝 칸은 done → 다음 가치 0: δ2 = 3 − 0.3
    assert float(adv[2]) == pytest.approx(2.7)
    d1 = 2 + 0.9 * 0.3 - 0.4
    assert float(adv[1]) == pytest.approx(d1 + 0.9 * 0.8 * 2.7)


def test_gae_boot_adds_terminal_value_but_still_cuts_trace():
    r, v, d = _t([1, 1]), _t([0.0, 0.0]), _t([1, 0])
    boot = _t([5, 0])
    adv = gae(r, v, d, torch.tensor([100.0]), 0.5, 1.0, boot)
    # t=0이 시간 제한 끝: δ0 = 1 + 0.5·5, 다음 칸(새 에피소드)의 우위는 섞이지 않는다
    assert float(adv[0]) == pytest.approx(1 + 2.5)
    assert float(adv[1]) == pytest.approx(1 + 0.5 * 100)


def test_group_relative_leave_one_out_removes_common_market():
    common = 0.05                                               # 같은 날 시장이 모두에게 +5%
    rs = [common + 0.01, common - 0.01, common + 0.0, common + 0.0]
    out = group_relative(rs, 2)
    assert out == pytest.approx([0.02, -0.02, 0.0, 0.0])
    assert group_relative(rs, 1) == rs


def test_return_norm_scales_to_unit_return_std():
    rng = np.random.default_rng(0)
    rn = ReturnNorm(8, 0.95)
    outs = []
    for _ in range(3000):
        rs = list(0.03 * rng.standard_normal(8))                # 결정당 ±3% (×100이면 ±3)
        outs.append(rn(rs, [False] * 8))
    # 할인 누적 보상의 표준편차 ≈ 0.03/√(1−0.95²) ≈ 0.096 → 정규화된 보상은 약 0.03/0.096 ≈ 0.31
    assert np.std(outs[-500:]) == pytest.approx(math.sqrt(1 - 0.95 ** 2), rel=0.15)
    st = rn.state()
    assert ReturnNorm(8, 0.95, st).var == st["var"]


def test_down_rel_does_not_penalise_matching_the_market():
    p = synthetic_panel()
    cfg = load_config()
    out = {}
    for rel in (False, True):
        env = PortfolioEnv(p, cfg, seed_krw=5_000_000, lambda_down=0.3, down_rel=rel, reward_bench="kodex200")
        env.reset(p.dates[0])
        tot, neg = 0.0, 0
        while env.state.t < 150:
            info = env.step({"069500": 1.0})                     # KODEX 200만 (ETF 상한 없음)
            tot += info.reward
            neg += info.ret < 0
        out[rel] = tot
    assert neg > 10
    # 시장만 따라가면 시장 대비 벌점은 거의 0, 절대 하락 벌점은 하락일마다 쌓인다
    assert out[True] > out[False] + 0.05


@pytest.mark.parametrize("e7", [True, False])
def test_training_loop_runs_with_and_without_e7_options(tmp_path, monkeypatch, e7):
    p = synthetic_panel(n=600)
    from rl.paths import Paths
    paths = Paths(root=tmp_path, data=tmp_path / "data", models=tmp_path / "models",
                  reports=tmp_path / "reports", experiments=tmp_path / "exp", db=tmp_path / "t.db")
    monkeypatch.setattr(ppo, "resolve_paths", lambda cfg: paths)
    monkeypatch.setattr(ppo.Panel, "load", staticmethod(lambda *a, **k: p))
    monkeypatch.setattr(sys, "argv", ["ppo", "--run", "t", "--updates", "1", "--envs", "4", "--rollout", "60",
                                      "--n-max", "8", "--eval-every", "1000"]
                        + (["--group", "2", "--rew-norm", "1", "--trunc-boot", "1", "--down-rel", "1"] if e7 else []))
    ppo.main()
    row = json.loads((tmp_path / "models/upper_ppo/t/log.jsonl").read_text("utf-8").splitlines()[-1])
    for k in ("kl_sel", "g_pg", "g_v", "ret_std", "r_raw_std", "conc"):
        assert row[k] is not None and math.isfinite(row[k]), k
    assert row["ep_reward"] is not None                         # 60결정 × 5일 > 252일 → 에피소드가 끝나 묶음째 새로
    ck = torch.load(tmp_path / "models/upper_ppo/t/last.pt", map_location="cpu")
    if e7:
        assert ck["args"]["group"] == 2 and "rew_norm" in ck["state"]
    else:                                                       # 끄면 예전 그대로
        assert ck["args"]["group"] == 1 and "rew_norm" not in ck["state"]
