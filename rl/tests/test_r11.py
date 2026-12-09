"""r11 (docs/verify/32): r9 + 트레일링 손절 끔. wf_r9 시드 0이 끝난 뒤 시작 (사용자 12-04)."""
import copy

from rl.agent import nightly as nt
from rl.config import load_config
from rl.research.growth import model_cfg


def test_nightly_r11_is_r9_without_trailing_stop():
    assert list(nt.RUNS) == ["r11"] and "r11" in nt.CHALLENGERS
    ex = nt.RUN_EXTRA["r11"]
    assert ex[:len(nt.RUN_EXTRA["r9"])] == nt.RUN_EXTRA["r9"] and ex[-2:] == ["--trail-k", "99,99,99"]
    assert nt.RUN_SEEDS["r11"] == 5 and nt.RUN_PARALLEL["r11"] == 4


def test_r11_gate_waits_for_wf_r9_seed0(tmp_path):
    m = tmp_path
    assert nt._gate_ok(m, "r9", today="2026-12-05")                 # 다른 설정은 조건 없음
    assert not nt._gate_ok(m, "r11", today="2026-12-05")            # 시드 0 안 끝남
    for r in nt.R11_GATE_RUNS:
        d = m / "upper_ppo" / r
        d.mkdir(parents=True)
        (d / "log.jsonl").write_text('{"update": 10, "early_stop": "x"}\n', encoding="utf-8")
    assert nt._gate_ok(m, "r11", today="2026-12-05")
    assert nt._gate_ok(tmp_path / "none", "r11", today=nt.R11_GATE_DATE)   # 날짜가 지나면 시작


def test_model_cfg_applies_trailing_k():
    cfg = load_config()
    before = copy.deepcopy(cfg["shield"]["trailing_atr"])
    c = model_cfg(cfg, {"ladder": "none", "trail_k": "99,99,99"})
    assert c["shield"]["trailing_atr"]["base"] == 99 and c["shield"]["trailing_atr"]["gain30"] == 99
    assert cfg["shield"]["trailing_atr"] == before                   # 원본은 그대로
    assert model_cfg(cfg, {}) is cfg


def test_nightly_wf_r11_is_r11_recipe_after_wf_r9():
    names = list(nt.EXPERIMENTS)
    w9 = [n for n in names if n.startswith("wf_r9_")]
    w11 = [n for n in names if n.startswith("wf_r11_")]
    assert len(w11) == 20 and w11[:10] == [f"wf_r11_{y}" for y in range(2013, 2023)]     # 시드 0 먼저
    assert names.index(w11[0]) > names.index(w9[-1])                                     # wf_r9 뒤
    ex = nt.EXPERIMENTS["wf_r11_2016_s1"]
    assert ex[:2] == ["--lambda-down", "0.1"] and ex[2:2 + len(nt.RUN_EXTRA["r11"])] == nt.RUN_EXTRA["r11"]
    assert ex[-6:] == ["--train-end", "2016-12-31", "--wf-val", nt._WF_VAL[2016], "--seed", "1"]


def test_nightly_wf_r11n_turns_off_stall_after_wf_r11():
    import argparse
    from rl.agent import nightly as nt
    names = list(nt.EXPERIMENTS)
    n = [k for k in names if k.startswith("wf_r11n_")]
    assert len(n) == 10 and min(names.index(k) for k in n) > max(names.index(k) for k in names if k.startswith("wf_r11_"))
    ex = nt.EXPERIMENTS["wf_r11n_2015"]
    ap = argparse.ArgumentParser(); ap.add_argument("--stall-at", type=int); ap.add_argument("--trail-k")
    a, _ = ap.parse_known_args(ex)
    assert a.stall_at == 0 and a.trail_k == "99,99,99"       # 마지막 값이 이김 → STALL 꺼짐, r11 레시피 유지
