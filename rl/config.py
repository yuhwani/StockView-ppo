"""설정 로더 — configs/base.yaml 위에 성향 프리셋과 실험 설정을 덮어쓴다.

  cfg = load_config("balanced")
  cfg = load_config("aggressive", overrides={"shield": {"abs_stop": -0.20}})

딕셔너리는 재귀적으로 합치고, 리스트(사다리 등)는 통째로 교체한다.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

CONFIG_DIR = Path(__file__).resolve().parent / "configs"
PRESETS = ("conservative", "balanced", "aggressive")


def load_yaml(name: str) -> dict:
    path = CONFIG_DIR / name
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def load_config(preset: str = "balanced", overrides: dict[str, Any] | None = None) -> dict:
    if preset not in PRESETS:
        raise ValueError(f"알 수 없는 프리셋: {preset} (가능: {PRESETS})")
    cfg = deep_merge(load_yaml("base.yaml"), load_yaml(f"presets/{preset}.yaml"))
    cfg["costs"] = load_yaml("costs.yaml")
    cfg["assets"] = load_yaml("assets.yaml")
    return deep_merge(cfg, overrides or {})
