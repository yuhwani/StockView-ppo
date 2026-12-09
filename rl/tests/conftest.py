import sys
from pathlib import Path

import pytest

# backend/ 를 import 경로에 (어느 디렉터리에서 pytest를 돌려도 `import rl` 이 되게)
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from rl.config import load_config  # noqa: E402


@pytest.fixture
def cfg():
    return load_config("balanced")
