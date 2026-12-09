"""README의 데모 명령(python -m rl.demo)이 데이터 없이 끝까지 도는지."""
import sys

import pytest

pytest.importorskip("torch")


def test_demo_runs_end_to_end(monkeypatch, capsys):
    from rl import demo
    monkeypatch.setattr(sys, "argv", ["demo", "--updates", "2"])
    assert demo.main() == 0
    out = capsys.readouterr().out
    assert "[데모] 끝" in out and "검증 초과" in out
