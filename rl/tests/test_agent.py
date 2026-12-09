"""상위 RL Agent — 행동 분포·로그확률·관측·환경 연결 (torch 필요, 없으면 건너뜀)."""
import json
import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from rl.agent.net import UpperNet, logprob, pl_logprob, sample_action  # noqa: E402
from rl.agent.obs import N_G, N_H, STOCK_FEATS, ObsBuilder  # noqa: E402
from rl.agent.ppo import AgentPolicy, to_weights  # noqa: E402
from rl.common import CASH, ETF  # noqa: E402
from rl.config import load_config  # noqa: E402
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run  # noqa: E402


def test_plackett_luce_probabilities_sum_to_one():
    s = torch.tensor([[0.3, -0.2, 1.0]])
    tot = 0.0
    import itertools
    for a, b in itertools.permutations(range(3), 2):
        tot += math.exp(pl_logprob(s, torch.tensor([[a, b]])).item())
    assert abs(tot - 1.0) < 1e-5


def test_masked_candidates_never_selected():
    s = torch.tensor([[0.0, float("-inf"), 0.0, float("-inf")]])
    for _ in range(20):
        sel, w, _ = sample_action(s, torch.ones(1, 4), torch.ones(1, 3), K=3)
        picked = [i for i in sel[0].tolist() if i >= 0]
        assert set(picked) <= {0, 2} and len(picked) == 2 and sel[0, 2] == -1
        assert abs(w.sum().item() - 1) < 1e-5


def test_logprob_finite_and_consistent():
    s = torch.randn(4, 10)
    a_st, a_sp = torch.rand(4, 10) + 0.5, torch.rand(4, 3) + 0.5
    sel, w, _ = sample_action(s, a_st, a_sp, K=3)
    lp1, ent = logprob(s, a_st, a_sp, sel, w)
    lp2, _ = logprob(s, a_st, a_sp, sel, w)
    assert torch.isfinite(lp1).all() and torch.allclose(lp1, lp2) and torch.isfinite(ent).all()


def test_to_weights_sends_empty_slots_to_cash():
    class O:
        codes = ["000010", "000020"]
    w = to_weights(O(), np.array([1, -1]), np.array([0.2, 0.1, 0.5, 0.1, 0.1]), K=2)
    assert w["000020"] == 0.2 and abs(w[CASH] - 0.2) < 1e-12 and w[ETF] == 0.5


def synthetic_panel(n=300, k=8):
    rng = np.random.default_rng(0)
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
    for name in STOCK_FEATS:
        if name not in f:
            f[name] = pd.DataFrame(rng.standard_normal((n, k)), idx, codes)
    f["vol_20"] = pd.DataFrame(0.02, idx, codes)
    market = pd.DataFrame({"kospi_ret_1": rng.standard_normal(n) * 0.01, "vix": 20.0,
                           "kospi200": close["069500"] / 50}, idx)
    return Panel(f, market)


def test_agent_policy_runs_in_env_and_starts_etf_heavy():
    p = synthetic_panel()
    cfg = load_config()
    b = ObsBuilder(p, n_max=5, train_end="2021-06-30")
    net = UpperNet(b.n_feat, N_H, b.n_market, N_G)
    pol = AgentPolicy(net, b, K=3, n_pad=8, device="cpu")
    env = PortfolioEnv(p, cfg, seed_krw=3_000_000)
    env.reset(p.dates[0])
    w = pol(env.view, env)
    assert w[ETF] > 0.6                                         # 잔차 정책: 처음엔 ETF 대부분
    m = metrics(run(env, pol, p.dates[0], p.dates[120], rebalance=5))
    assert np.isfinite(m["cagr"])


def test_obs_uses_only_past():
    p = synthetic_panel()
    b1 = ObsBuilder(p, n_max=5)
    p2 = synthetic_panel()
    for name in STOCK_FEATS:                                    # 미래 행만 바꾼다
        p2.f[name].iloc[200:] = 99.0
    b2 = ObsBuilder(p2, n_max=5)
    assert np.allclose(np.nan_to_num(b1.R[:200]), np.nan_to_num(b2.R[:200]))


def test_new_start_is_stock_heavy_and_respects_etf_cap():
    p = synthetic_panel()
    cfg = load_config()
    act = cfg["upper"]["action"]
    b = ObsBuilder(p, n_max=5, train_end="2021-06-30")
    net = UpperNet(b.n_feat, N_H, b.n_market, N_G, etf_bias=act["etf_alpha_bias"], stock_bias=act["stock_alpha_bias"])
    pol = AgentPolicy(net, b, K=5, n_pad=8, device="cpu")
    env = PortfolioEnv(p, cfg, seed_krw=50_000_000, etf_max=act["etf_max"])
    env.reset(p.dates[0])
    w = pol(env.view, env)
    assert w[ETF] < 0.30                                         # 2026-11-06: 종목 위주로 시작
    applied = env.shield(w)
    assert applied[ETF] <= act["etf_max"] + 1e-9


def _fake_ck(tmp_path, run, lam, vs_etf, gate, etf_max=0.30, risk=True, scheme="2win_tr", gen=3):
    d = tmp_path / "upper_ppo" / run
    d.mkdir(parents=True)
    torch.save({"net": {}, "update": 10, "args": {"lambda_down": lam, "etf_max": etf_max, "feats": "v1",
                                                 "val_scheme": scheme, "gen": gen},
                "eval": {"val_vs_etf_mean": vs_etf, "val_excess_mean": vs_etf + 0.02,
                         "val_risk_ok_all": risk, "val_gate_pass": gate}}, d / "best.pt")


def test_select_prefers_smallest_lambda_among_passing_and_pins(tmp_path):
    from rl.agent import select as sel
    _fake_ck(tmp_path, "a_l0", 0.0, 0.01, False, risk=False)     # 위험 조건 실패
    _fake_ck(tmp_path, "b_l01", 0.1, 0.005, True)
    _fake_ck(tmp_path, "c_l03", 0.3, 0.03, True)                  # 초과는 크지만 λ가 큼
    _fake_ck(tmp_path, "old", 0.1, 0.09, True, etf_max=None)     # 다른 ETF 상한으로 학습 → 제외
    cands = sel.candidates(tmp_path, 0.30)
    assert {f.parent.name for f, _ in cands} == {"a_l0", "b_l01", "c_l03"}
    f, ck = sel.choose(cands, allow_unvalidated=False)
    assert f.parent.name == "b_l01"
    cfg = load_config()
    ck2, meta, new = sel.ensure_live(tmp_path, cfg, "mock")
    assert new and meta["model"] == "b_l01@u10" and meta["gate_pass"]
    # 나중에 run의 best.pt가 바뀌어도 고정 모델은 그대로
    _fake_ck(tmp_path, "d_l0", 0.0, 0.05, True)
    _, meta2, new2 = sel.ensure_live(tmp_path, cfg, "mock")
    assert not new2 and meta2["model"] == "b_l01@u10"


def test_select_unvalidated_only_for_mock(tmp_path):
    from rl.agent import select as sel
    _fake_ck(tmp_path, "a", 0.0, -0.01, False)
    cfg = load_config()
    with pytest.raises(SystemExit):
        sel.ensure_live(tmp_path, cfg, "real")                    # 실계좌는 통과 모델만
    _, meta, _ = sel.ensure_live(tmp_path, cfg, "mock")
    assert meta["model"] == "a@u10" and not meta["gate_pass"]
    with pytest.raises(SystemExit):
        sel.ensure_live(tmp_path, cfg, "real")                    # 고정된 미통과 모델도 실계좌는 거부


def test_sector_cap_uses_real_sectors_not_one_blank_sector():
    """2026-11-06 발견: 환경이 업종을 안 넘겨 모든 종목이 '' 업종 하나로 묶여 종목 합계가 35%로 잘렸다."""
    p = synthetic_panel()
    cfg = load_config()
    env = PortfolioEnv(p, cfg, seed_krw=50_000_000)
    env.reset(p.dates[0])
    picks = env.view.universe()[:5]
    w = {c: 0.15 for c in picks}
    w[ETF], w[CASH] = 0.20, 0.05
    assert sum(env.shield(w)[c] for c in picks) == pytest.approx(0.75)      # 업종 모름 → 종목마다 따로
    p.sector = {c: "전기전자" for c in picks}
    assert sum(env.shield(w)[c] for c in picks) == pytest.approx(0.35)      # 같은 업종이면 35%


def test_select_ignores_other_validation_scheme(tmp_path):
    from rl.agent import select as sel
    _fake_ck(tmp_path, "old_1win", 0.0, 0.20, True, scheme="1win")     # 한 구간 검증 — 점수 비교 불가
    _fake_ck(tmp_path, "new_2win", 0.1, 0.02, True)
    assert [f.parent.name for f, _ in sel.candidates(tmp_path, 0.30, "2win_tr")] == ["new_2win"]


def test_experiment_runs_never_become_live_candidates(tmp_path):
    """2026-11-11 전체 검토: e5_*(사다리 없음 등 운용과 다른 설정)가 통과하면 야간 --upgrade가 운용 모델로 바꿀 뻔했다."""
    from rl.agent import select as sel
    _fake_ck(tmp_path, "e5_ladnone", 0.0, 0.30, True)
    _fake_ck(tmp_path, "wf_2018", 0.0, 0.30, True)
    _fake_ck(tmp_path, "r4_l01", 0.1, 0.02, True)
    assert [f.parent.name for f, _ in sel.candidates(tmp_path, 0.30, "2win_tr")] == ["r4_l01"]


def test_upgrade_replaces_old_scheme_only_with_passing_new_model(tmp_path):
    from rl.agent import select as sel
    cfg = load_config()
    cfg["upper"]["rl_select"]["auto_upgrade"] = True
    _fake_ck(tmp_path, "s30_old", 0.0, 0.07, True, scheme="1win", gen=2)
    sel.pin(tmp_path, tmp_path / "upper_ppo" / "s30_old" / "best.pt",
            torch.load(tmp_path / "upper_ppo" / "s30_old" / "best.pt"), "test")
    _fake_ck(tmp_path, "r2_fail", 0.0, -0.01, False)
    assert sel.upgrade_if_better_scheme(tmp_path, cfg) is None             # 새 방식 미통과 → 그대로
    _fake_ck(tmp_path, "r2_pass", 0.1, 0.02, True)
    meta = sel.upgrade_if_better_scheme(tmp_path, cfg)
    assert meta and meta["model"] == "r2_pass@u10"                         # 2026-11-11: 후보로만 올린다
    assert sel.load_live(tmp_path)[1]["model"] == "s30_old@u10"
    assert sel.upgrade_if_better_scheme(tmp_path, cfg) is None             # 이미 후보 → 다시 올리지 않음
    assert sel.accept_candidate(tmp_path, "test")["model"] == "r2_pass@u10"
    assert sel.load_live(tmp_path)[1]["model"] == "r2_pass@u10"
    assert sel.upgrade_if_better_scheme(tmp_path, cfg) is None             # 이미 새 방식 → 더 바꾸지 않음


def test_candidate_propose_accept_drop_and_no_repropose_after_drop(tmp_path):
    """2026-11-11 교체 흐름: 후보 → (trader 승인) → 고정 / 거부·무응답이면 취소, 같은 모델은 다시 안 올림."""
    from rl.agent import select as sel
    cfg = load_config()
    cfg["upper"]["rl_select"]["auto_upgrade"] = True
    _fake_ck(tmp_path, "s30_old", 0.0, 0.07, True, scheme="1win", gen=2)
    f = tmp_path / "upper_ppo" / "s30_old" / "best.pt"
    sel.pin(tmp_path, f, torch.load(f), "test")
    _fake_ck(tmp_path, "r2_pass", 0.1, 0.02, True)
    assert sel.upgrade_if_better_scheme(tmp_path, cfg)["model"] == "r2_pass@u10"
    cp, cj = sel.candidate_paths(tmp_path)
    assert cp.exists() and cj.exists()
    assert sel.drop_candidate(tmp_path, "rejected")["model"] == "r2_pass@u10"
    assert not cj.exists() and sel.accept_candidate(tmp_path, "x") is None
    assert sel.upgrade_if_better_scheme(tmp_path, cfg) is None             # 거부된 모델은 다시 안 올림
    events = [json.loads(x)["event"] for x in sel.registry_path(tmp_path).read_text("utf-8").splitlines()]
    assert events == ["pin", "propose", "drop"]


def test_upgrade_replaces_old_generation_with_passing_gen3(tmp_path):
    """2026-11-10: 같은 2구간 검증이라도 옛 세대(종목 점수에 시장 정보) 고정 모델은 통과한 r3 모델로 교체."""
    from rl.agent import select as sel
    cfg = load_config()
    cfg["upper"]["rl_select"]["auto_upgrade"] = True
    _fake_ck(tmp_path, "r2_l0", 0.0, 0.03, True, gen=2)
    sel.pin(tmp_path, tmp_path / "upper_ppo" / "r2_l0" / "best.pt",
            torch.load(tmp_path / "upper_ppo" / "r2_l0" / "best.pt"), "test")
    assert sel.upgrade_if_better_scheme(tmp_path, cfg) is None             # r3 통과 모델 없음 → 유지
    _fake_ck(tmp_path, "r3_l01", 0.1, 0.01, True)
    meta = sel.upgrade_if_better_scheme(tmp_path, cfg)
    assert meta and meta["model"] == "r3_l01@u10"


def test_stock_scores_ignore_market_state_when_stock_ctx_off():
    p = synthetic_panel()
    cfg = load_config()
    b = ObsBuilder(p, n_max=5, train_end="2021-06-30")
    from rl.agent.ppo import to_batch
    env = PortfolioEnv(p, cfg, seed_krw=3_000_000)
    env.reset(p.dates[50])
    o = b.build(env)
    torch.manual_seed(0)
    for ctx, same in ((False, True), (True, False)):
        net = UpperNet(b.n_feat, N_H, b.n_market, N_G, stock_ctx=ctx)
        with torch.no_grad():
            for lin in (net.score, net.alpha):
                torch.nn.init.normal_(lin.weight)
        X, H, M, G, pad = to_batch([o], 8, "cpu")
        s1 = net(X, H, M, G, pad)[0]
        s2 = net(X, H, M + 3.0, G, pad)[0]                          # 시장 상태만 바꾼다
        fin = torch.isfinite(s1)
        assert torch.allclose(s1[fin], s2[fin]) is same


def test_reward_uses_kodex200_so_etf_only_is_near_zero():
    p = synthetic_panel()
    cfg = load_config()
    from rl.env.policies import etf_only
    # 가격지수는 배당만큼 ETF보다 매일 조금씩 뒤처진다고 가정 (하루 0.1%)
    drift = np.exp(-0.001 * np.arange(len(p.dates)))
    p.market["kospi200"] = p.market["kospi200"] * drift

    def mean_reward(bench):
        env = PortfolioEnv(p, cfg, seed_krw=50_000_000, reward_bench=bench)
        env.reset(p.dates[10])
        env.step(etf_only(env.view, env))                           # 첫날 매수(비용)
        return float(np.mean([env.step(env.weights_now()).reward for _ in range(30)]))
    assert abs(mean_reward("kodex200")) < 2e-4                      # ETF만 들면 보상 ≈ 0
    assert mean_reward("kospi200") > 8e-4                           # 가격지수 기준이면 공짜 보상이 생긴다


def test_nightly_moves_to_next_seed_after_early_stop(tmp_path):
    from rl.agent import nightly as nt
    d = tmp_path / "upper_ppo" / "r3_l0"
    d.mkdir(parents=True)
    (d / "log.jsonl").write_text('{"update": 5}\n', "utf-8")
    assert nt._next_run(tmp_path, "r3_l0") == ("r3_l0", 0)
    (d / "log.jsonl").write_text('{"update": 9, "early_stop": "x"}\n', "utf-8")
    assert nt._next_run(tmp_path, "r3_l0") == ("r3_l0_s1", 1)
    for k in (1, 2):
        e = tmp_path / "upper_ppo" / f"r3_l0_s{k}"
        e.mkdir()
        (e / "log.jsonl").write_text('{"early_stop": "x"}\n', "utf-8")
    assert nt._next_run(tmp_path, "r3_l0") is None


def test_nightly_parallel_seeds_skip_busy_and_use_seed_count(tmp_path):
    """r6: 같은 설정 시드를 동시에 — 돌고 있는 시드는 건너뛰고, 설정당 시드 수(RUN_SEEDS)까지."""
    from rl.agent import nightly as nt
    busy = set()
    got = []
    for _ in range(4):
        nxt = nt._next_run(tmp_path, "r6", 5, busy)
        got.append(nxt)
        busy.add(nxt[0])
    assert got == [("r6", 0), ("r6_s1", 1), ("r6_s2", 2), ("r6_s3", 3)]
    assert nt._next_run(tmp_path, "r6", 5, busy) == ("r6_s4", 4)
    busy.add("r6_s4")
    assert nt._next_run(tmp_path, "r6", 5, busy) is None
    for b in nt.RUNS:                                               # 지금 설정(r6 → r7 …)과 무관하게
        assert nt.RUN_PARALLEL.get(b, 1) <= nt.RUN_SEEDS.get(b, nt.SEEDS_PER_CONFIG)
        assert "--mask" in nt.RUN_EXTRA[b] and "safety" in nt.RUN_EXTRA[b]


def test_nightly_wf_r7_recipe_queue_is_locked_and_matches_r7():
    """11-24 걷기식 레시피: r7 설정 그대로, 학습 끝 2013~2022 × 시드 2, 선택 구간은 학습 끝 뒤 · 2025 전."""
    from rl.agent import nightly as nt
    wf = {k: v for k, v in nt.EXPERIMENTS.items() if k.startswith("wf_r7")}
    assert len(wf) == 20
    for k, v in wf.items():
        te = v[v.index("--train-end") + 1]
        a, z = v[v.index("--wf-val") + 1].split(":")
        assert te < a and z < "2025-01-01"
        base = [x for x in v if x not in ("--train-end", te, "--wf-val", f"{a}:{z}")][:-2]   # --seed k 제외
        assert base == nt.R7_RECIPE
    assert all(x in nt.RUN_EXTRA["r7"] for x in ("--afford", "--min-lot", "20"))
    assert nt.R7_RECIPE[nt.R7_RECIPE.index("--min-lot") + 1] == "2"


def test_pin_records_registry_and_rollback_swaps_back(tmp_path):
    from rl.agent import select as sel
    _fake_ck(tmp_path, "a", 0.0, 0.01, True)
    _fake_ck(tmp_path, "b", 0.1, 0.02, True)
    assert sel.rollback(tmp_path) is None                          # 전 모델 없음
    for run in ("a", "b"):
        f = tmp_path / "upper_ppo" / run / "best.pt"
        sel.pin(tmp_path, f, torch.load(f), f"test {run}")
    assert sel.load_live(tmp_path)[1]["model"] == "b@u10"
    meta = sel.rollback(tmp_path)
    assert meta["model"] == "a@u10" and sel.load_live(tmp_path)[1]["model"] == "a@u10"
    assert sel.rollback(tmp_path)["model"] == "b@u10"              # 한 번 더 하면 원래대로
    rows = [json.loads(x) for x in sel.registry_path(tmp_path).read_text("utf-8").splitlines()]
    assert [(r["event"], r["model"], r["prev"]) for r in rows] == [
        ("pin", "a@u10", None), ("pin", "b@u10", "a@u10"), ("rollback", "a@u10", "b@u10"), ("rollback", "b@u10", "a@u10")]


def test_auto_upgrade_off_keeps_pinned_model(tmp_path):
    """2026-11-11: 모델 고르기가 운과 구별되지 않아(PBO 0.51) 관문 재설계 전까지 자동 교체를 멈춘다."""
    from rl.agent import select as sel
    cfg = load_config()
    assert cfg["upper"]["rl_select"]["auto_upgrade"] is False
    _fake_ck(tmp_path, "r2_l0", 0.0, 0.03, True, gen=2)
    sel.pin(tmp_path, tmp_path / "upper_ppo" / "r2_l0" / "best.pt",
            torch.load(tmp_path / "upper_ppo" / "r2_l0" / "best.pt"), "test")
    _fake_ck(tmp_path, "r4_l01", 0.1, 0.05, True)                      # 통과한 새 세대가 있어도
    assert sel.upgrade_if_better_scheme(tmp_path, cfg) is None
    assert sel.load_live(tmp_path)[1]["model"] == "r2_l0@u10"


def test_hold_select_keeps_held_names_inside_buffer():
    from rl.agent.ppo import hold_select
    s = np.array([5.0, 4.0, 3.0, 2.0, 1.0, 0.5, -np.inf, 0.1])
    held = np.zeros(8, bool)
    held[[5, 6, 7]] = True                     # 5 = 6위(유지 구간 안), 6 = 거래 불가, 7 = 8위
    assert list(hold_select(s, held, K=3, hold_rank=0)) == [0, 1, 2]          # 끔 = 그냥 상위 K
    assert list(hold_select(s, held, K=3, hold_rank=6)) == [0, 1, 5]          # 6위 보유 종목 유지, 점수 순
    assert list(hold_select(s, held, K=3, hold_rank=8)) == [0, 5, 7]          # 8위까지 유지
    held[:] = True
    assert list(hold_select(s, held, K=3, hold_rank=6)) == [0, 1, 2]          # 다 보유면 점수 상위 K
    assert list(hold_select(np.array([1.0, -np.inf]), np.zeros(2, bool), K=3, hold_rank=5)) == [0, -1, -1]


def test_agent_policy_hold_rank_keeps_existing_position():
    from rl.agent.ppo import to_batch
    from rl.env.portfolio import Holding
    p = synthetic_panel()
    cfg = load_config()
    b = ObsBuilder(p, n_max=5, train_end="2021-06-30")
    torch.manual_seed(0)
    net = UpperNet(b.n_feat, N_H, b.n_market, N_G)
    net.eval()
    env = PortfolioEnv(p, cfg, seed_krw=50_000_000)
    env.reset(p.dates[200])
    for code in env.view.universe():                               # 보유하고서도 점수 상위 2위 밖인 종목을 찾는다
        env.state.hold = {code: Holding(units=10, cost=1.0, peak=1.0)}
        o = b.build(env)
        with torch.no_grad():
            s = net(*to_batch([o], 8, "cpu"))[0][0].numpy()
        order = [o.codes[int(i)] for i in np.argsort(-s) if np.isfinite(s[i])]
        if code in order[2:]:
            break
    else:
        pytest.skip("모든 보유 종목이 상위 2위 안")
    r = order.index(code)
    assert code not in AgentPolicy(net, b, 2, 8, "cpu")(env.view, env)
    kept = AgentPolicy(net, b, 2, 8, "cpu", hold_rank=r + 1)(env.view, env)
    assert code in kept and order[0] in kept and order[1] not in kept
    assert sum(kept.values()) == pytest.approx(1.0)


def test_sector_overrides_merge_shipbuilders(tmp_path):
    from rl.env.portfolio import load_sector_overrides, load_sectors
    ov = load_sector_overrides()
    assert ov["009540"] == ov["042660"] == "조선"                  # HD한국조선해양(키움 '금융') · 한화오션(키움 '운송장비')
    lst = tmp_path / "listing.parquet"
    pd.DataFrame({"Code": ["009540", "042660", "005930"], "Sector": ["금융", "운송장비", "전기전자"]}).to_parquet(lst)
    sec = load_sectors(lst)
    assert sec["009540"] == sec["042660"] == "조선" and sec["005930"] == "전기전자"
    assert load_sectors(tmp_path / "none.parquet", overrides={"1": "x"}) == {"000001": "x"}


def test_partial_rebalance_moves_part_way_and_keeps_caps():
    """2026-11-11 회전율 대책 후보(Gârleanu–Pedersen): 결정일에 목표 쪽으로 τ만큼만 이동, 결정 사이 날은 영향 없음."""
    p = synthetic_panel()
    cfg = load_config()
    assert cfg["upper"]["partial_rebalance"] == 1.0                    # 기본 끔
    cfg["upper"]["partial_rebalance"] = 0.5
    cfg["upper"]["no_trade_band"] = 0.0
    env = PortfolioEnv(p, cfg, seed_krw=50_000_000)
    env.reset(p.dates[200])
    a, b = env.view.universe()[:2]
    env.step({a: 0.10, CASH: 0.90})                                    # 처음: 0 → 10%의 절반 = 5%
    w0 = env.weights_now()
    assert w0[a] == pytest.approx(0.05, abs=0.01)
    tgt = env.shield({b: 0.10, CASH: 0.90})                            # a 5% → 2.5%, b 0 → 5%
    assert tgt[a] == pytest.approx(w0[a] / 2, abs=1e-6) and tgt[b] == pytest.approx(0.05, abs=1e-6)
    assert env.shield(env.weights_now())[a] == pytest.approx(w0[a], abs=1e-6)   # 결정 사이 = 현재 유지
    assert sum(tgt.values()) == pytest.approx(1.0)


def test_shadow_logs_are_per_model_and_old_mixed_logs_split(tmp_path):
    """2026-11-11: shadow_live.jsonl에 s30_l0 결정, 요약은 r2_l0 이름 → 모델마다 기록 하나로 나눈다."""
    from datetime import date

    from rl.agent import shadow as sh
    rows = [{"date": "2026-11-06", "seed": 1, "model": "a@u1", "weights": {}},
            {"date": "2026-11-13", "seed": 1, "model": "b@u2", "weights": {}}]
    (tmp_path / "shadow_live.jsonl").write_text("\n".join(json.dumps(r) for r in rows) + "\n", "utf-8")
    (tmp_path / "shadow_live_summary.json").write_text("{}", "utf-8")
    assert sh.migrate_old(tmp_path) == ["shadow_live.jsonl"]
    assert sh.migrate_old(tmp_path) == []                                   # 한 번만
    a, b = sh.log_path(tmp_path, "a@u1"), sh.log_path(tmp_path, "b@u2")
    assert [json.loads(x)["model"] for x in a.read_text("utf-8").splitlines()] == ["a@u1"]
    assert b.exists() and (sh.shadow_dir(tmp_path) / "_old" / "shadow_live_summary.json").exists()
    dates = np.array(["2026-11-05", "2026-11-06", "2026-11-09", "2026-11-10"], dtype="datetime64[ns]")
    assert sh.start_date(a, date(2026, 11, 9), dates) == "2026-11-06"      # 기록이 있으면 그 첫 날
    new = sh.log_path(tmp_path, "c@u3")
    assert sh.start_date(new, date(2026, 11, 8), dates) == "2026-11-09"    # 고정일 이후 첫 거래일
    assert sh.start_date(new, date(2026, 11, 1), dates) == "2026-11-06"    # START 이전은 안 씀
    assert sh.start_date(new, date(2026, 11, 11), dates) is None


def test_partial_rebalance_clears_small_residuals():
    """2026-11-12: 목표에서 빠진 종목의 작은 잔여를 밴드가 묶어 영원히 남기던 문제 (손절 연 50~70회 폭증)."""
    p = synthetic_panel()
    cfg = load_config()
    cfg["upper"]["partial_rebalance"] = 0.5
    env = PortfolioEnv(p, cfg, seed_krw=50_000_000)
    env.reset(p.dates[200])
    a, b = env.view.universe()[:2]
    for _ in range(4):                                                 # a를 14% 가까이 채운다
        env.step({a: 0.14, CASH: 0.86})
    assert env.weights_now()[a] > 0.10
    seen = []
    for _ in range(6):                                                 # 이제 목표에서 a를 뺀다
        env.step({b: 0.14, CASH: 0.86})
        seen.append(env.weights_now().get(a, 0.0))
    assert seen[-1] == 0.0                                             # 몇 번 반으로 줄다가 밴드 아래면 전부 정리
    assert seen[0] > 0.0                                               # 첫 결정은 절반만


# ── 방법 B: 팩터 기본 점수 + RL 보정 (2026-11-12) ─────────────
def test_prior_beta_follows_feature_set_and_validated_signs():
    from rl.agent.obs import FEATSETS
    from rl.agent.prior import prior_beta
    b1, b3 = prior_beta(FEATSETS["v1"]), prior_beta(FEATSETS["v3"])
    assert len(b1) == len(FEATSETS["v1"]) + 1 and b1[-1] == 0.0          # 마지막 = 결측 표시
    w3 = dict(zip(FEATSETS["v3"], b3))
    assert w3["ivol_60"] < 0 and w3["vol_20"] < 0 and w3["inst_part_20"] > 0 and w3["fin_roe"] > 0
    assert w3["disc_bad_20"] < 0 and w3["mom_12_1"] == 0.0                # 부호가 바뀌는 모멘텀은 안 넣음
    assert "fin_roe" not in FEATSETS["v1"]                                 # v1에는 재무가 없다


def _prior_net(p, cap=2.0):
    from rl.agent.prior import build_net
    b = ObsBuilder(p, n_max=5, train_end="2021-06-30", feats="v1")
    from rl.agent.prior import prior_beta
    args = {"prior": 1, "prior_beta": prior_beta(b.feats), "prior_scale": 2.0, "resid_cap": cap, "stock_ctx": False}
    return b, build_net(b, args), args


def test_prior_net_starts_from_prior_and_residual_is_capped():
    from rl.agent.ppo import to_batch
    from rl.agent.prior import prior_scores
    p = synthetic_panel()
    cfg = load_config()
    b, net, args = _prior_net(p)
    env = PortfolioEnv(p, cfg, seed_krw=50_000_000)
    env.reset(p.dates[200])
    o = b.build(env)
    X, H, M, G, pad = to_batch([o], 8, "cpu")
    with torch.no_grad():
        s = net(X, H, M, G, pad)[0][0, :len(o.codes)].numpy()
    pr = prior_scores(o.X, args["prior_beta"])
    assert list(np.argsort(-s)) == list(np.argsort(-pr))                  # 처음엔 기본 점수 순서 그대로
    with torch.no_grad():                                                  # 신경망 보정을 아주 크게 만들어도
        net.score.weight.fill_(50.0)
        s2 = net(X, H, M, G, pad)[0][0, :len(o.codes)].numpy()
    assert np.all(np.abs(s2 - 2.0 * pr) <= 2.0 + 1e-4)                    # ±resid_cap 안
    sel, w, _ = sample_action(*[t for t in net(X, H, M, G, pad)[:3]], K=3)
    assert torch.isfinite(logprob(*net(X, H, M, G, pad)[:3], sel, w)[0]).all()


def test_build_net_keeps_old_checkpoints_and_rejects_wrong_features():
    from rl.agent.prior import build_net
    p = synthetic_panel()
    b = ObsBuilder(p, n_max=5, feats="v1")
    assert build_net(b, {"stock_ctx": False}).pbeta is None                # 옛 체크포인트 = 예전 그대로
    with pytest.raises(ValueError):
        build_net(b, {"prior": 1, "prior_beta": [0.1, 0.2]})
    _, net, args = _prior_net(p)
    net2 = build_net(b, args)
    net2.load_state_dict(net.state_dict())                                 # 가중치는 state_dict 밖(args에서 다시 만듦)
    assert torch.allclose(net2.pbeta, net.pbeta)


def test_prior_policy_picks_top_prior_names():
    from rl.agent.prior import PriorPolicy, prior_scores
    p = synthetic_panel()
    cfg = load_config()
    b = ObsBuilder(p, n_max=5, feats="v1")
    pol = PriorPolicy(b, K=2, stock_w=0.7)
    env = PortfolioEnv(p, cfg, seed_krw=50_000_000)
    env.reset(p.dates[200])
    w = pol(env.view, env)
    o = b.build(env)
    top = [o.codes[i] for i in np.argsort(-prior_scores(o.X, pol.beta))[:2]]
    assert set(top) <= set(w) and w[top[0]] == pytest.approx(0.35) and w[ETF] == pytest.approx(0.29)


def test_nightly_runs_after_reboot_only_in_training_window():
    """2026-11-12: Windows 업데이트가 03:20에 재시작 → 부팅 때도 nightly를 부르고, 학습 시간대일 때만 이어서 돈다."""
    from datetime import datetime as dt

    from rl.agent.nightly import in_window, until_for
    thu, sat = (2026, 11, 12), (2026, 11, 14)
    assert in_window(dt(*thu, 3, 22)) and until_for(dt(*thu, 3, 22)) == "07:00"     # 새벽 재부팅 → 07:00까지
    assert in_window(dt(*thu, 18, 40)) and in_window(dt(*thu, 23, 0))
    assert not in_window(dt(*thu, 6, 40)) and not in_window(dt(*thu, 10, 0))        # 장 시간·장 전엔 안 돎
    assert not in_window(dt(*thu, 18, 0))
    assert in_window(dt(*sat, 10, 0)) and until_for(dt(*sat, 10, 0)) == "18:30"     # 주말 낮
    assert not in_window(dt(*sat, 18, 10)) and not in_window(dt(*sat, 7, 0))


def test_scheme_note_flags_old_validation():
    from rl.agent import select as sel
    assert "학습에 씀" in sel.scheme_note("1win") and "옛 기준" in sel.scheme_note("2win")
    assert sel.scheme_note("2win_tr") == ""
