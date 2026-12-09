import pytest

from rl.config import load_config


def _walk(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from _walk(v)
    elif isinstance(x, list):
        for v in x:
            yield from _walk(v)
    else:
        yield x


def test_no_numbers_parsed_as_strings(cfg):
    """PyYAML(YAML 1.1)은 '2.0e9'처럼 부호 없는 지수 표기를 문자열로 읽는다."""
    import re
    bad = [v for v in _walk(cfg) if isinstance(v, str) and re.fullmatch(r"[-+]?[\d.]+e[-+]?\d+", v)]
    assert not bad


def test_balanced_has_design_defaults(cfg):
    assert cfg["shield"]["caps"]["stock"] == 0.15
    assert cfg["shield"]["caps"]["n_stocks"] == 10
    assert cfg["upper"]["early_termination"] is False
    assert cfg["lower"]["role"] == "execution"
    assert cfg["costs"]["fee_rate"] == 0.00015
    assert cfg["assets"]["kospi200_etf"] == "069500"


def test_presets_override_and_replace_lists():
    agg = load_config("aggressive")
    assert agg["shield"]["caps"]["stock"] == 0.20
    assert agg["shield"]["caps"]["adv_frac"] == 0.02          # 덮어쓰지 않은 키는 유지
    assert [r["dd"] for r in agg["shield"]["ladder"]] == [-0.10, -0.15, -0.20, -0.25]
    con = load_config("conservative")
    assert all("rel_excess20" not in r for r in con["shield"]["ladder"])


def test_overrides_and_unknown_preset():
    c = load_config("balanced", overrides={"shield": {"abs_stop": -0.20}})
    assert c["shield"]["abs_stop"] == -0.20
    assert c["shield"]["caps"]["stock"] == 0.15
    with pytest.raises(ValueError):
        load_config("yolo")
