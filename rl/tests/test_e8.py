"""e8 (2026-11-26, 근거 docs/verify/24): 종목 점수 보조 손실(rank_aux)·라벨 미래 정보 차단(fwd_labels)·
판정 2 조기 종료(--stall-at)·적극 비중/추적오차 기록."""
import json
import math
import sys

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from rl.agent import ppo  # noqa: E402
from rl.agent.ppo import fwd_labels, rank_aux  # noqa: E402
from rl.config import load_config  # noqa: E402
from rl.env.policies import etf_only  # noqa: E402
from rl.env.portfolio import PortfolioEnv, metrics, run  # noqa: E402
from rl.tests.test_agent import synthetic_panel  # noqa: E402


def test_rank_aux_prefers_scores_that_order_like_labels():
    lab = torch.tensor([[0.05, 0.02, -0.01, -0.03, 0.00, float("nan")]])
    good = torch.tensor([[3.0, 2.0, -1.0, -2.0, 0.0, 0.0]])
    bad = -good
    lg, icg = rank_aux(good, lab)
    lb, icb = rank_aux(bad, lab)
    assert lg.item() < lb.item()
    assert icg > 0.9 and icb < -0.9
    assert math.isfinite(lg.item())


def test_rank_aux_ignores_masked_and_short_rows():
    lab = torch.tensor([[0.05, 0.02, -0.01, -0.03, 0.00, 0.10]])
    s = torch.tensor([[3.0, 2.0, -1.0, -2.0, 0.0, float("-inf")]])   # 마스킹된 칸(라벨이 커도 무시)
    loss, ic = rank_aux(s, lab)
    assert math.isfinite(loss.item()) and ic > 0.9
    s.requires_grad_(True)
    loss, _ = rank_aux(s, lab)
    loss.backward()
    assert torch.isfinite(s.grad).all()
    loss2, ic2 = rank_aux(torch.zeros(1, 3), torch.tensor([[0.1, 0.2, 0.3]]))   # 유효 칸 < 5
    assert ic2 is None and loss2.item() == 0.0


def test_fwd_labels_never_look_past_episode_end():
    p = synthetic_panel()
    env = PortfolioEnv(p, load_config(), seed_krw=3_000_000)
    env.reset(p.dates[0], p.dates[50])
    codes = [c for c in p.codes if c != "069500"][:3]
    lab = fwd_labels(p, env, codes, 20)
    i = p.col[codes[0]]
    px = p.a["px"]
    assert lab[0] == pytest.approx(math.log(px[21, i] / px[1, i]), rel=1e-5)
    while env.state.t < 35:                                       # 35 + 1 + 20 > 50(에피소드 끝) → 라벨 없음
        env.step({"069500": 1.0})
    assert np.isnan(fwd_labels(p, env, codes, 20)).all()


def test_metrics_report_stock_share_and_tracking_error():
    p = synthetic_panel()
    m = metrics(run(PortfolioEnv(p, load_config(), seed_krw=3_000_000), etf_only, p.dates[0], p.dates[120], rebalance=5))
    assert m["stock_w"] == pytest.approx(0.0, abs=1e-9)          # KODEX만 → 종목 몫 0
    assert m["te"] >= 0 and math.isfinite(m["te"])


def _paths(tmp_path):
    from rl.paths import Paths
    return Paths(root=tmp_path, data=tmp_path / "data", models=tmp_path / "models", reports=tmp_path / "reports",
                 experiments=tmp_path / "exp", db=tmp_path / "t.db")


def test_training_with_aux_and_stall_stop(tmp_path, monkeypatch):
    p = synthetic_panel(n=600)
    monkeypatch.setattr(ppo, "resolve_paths", lambda cfg: _paths(tmp_path))
    monkeypatch.setattr(ppo.Panel, "load", staticmethod(lambda *a, **k: p))
    monkeypatch.setattr(sys, "argv", ["ppo", "--run", "t", "--updates", "4", "--envs", "2", "--rollout", "30", "--n-max", "8",
                                      "--train-end", "2022-05-31", "--wf-val", "2022-06-01:2022-12-30", "--eval-every", "1",
                                      "--smooth", "1", "--aux-rank", "1.0", "--stall-at", "2", "--stall-best", "150"])
    ppo.main()
    rows = [json.loads(x) for x in (tmp_path / "models/upper_ppo/t/log.jsonl").read_text("utf-8").splitlines()]
    assert rows[0]["aux_ic"] is not None and math.isfinite(rows[0]["aux_ic"])
    assert rows[0]["act_share"] is not None and 0 <= rows[0]["act_share"] <= 1
    assert "stock_w" in next(iter(rows[0]["val"].values()))
    assert len(rows) == 2 and "판정 2" in rows[-1]["early_stop"]   # best ≤ u150 인 채 update 2 → 멈춤
    ck = torch.load(tmp_path / "models/upper_ppo/t/last.pt", map_location="cpu")
    assert ck["state"]["best_update"] <= 2 and ck["args"]["aux_rank"] == 1.0
