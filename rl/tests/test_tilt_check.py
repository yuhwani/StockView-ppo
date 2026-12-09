"""tilt_check.split (docs/verify/32): 몫(풀·선택·배분·여유·비용)의 합 = 실제 초과."""
from types import SimpleNamespace

import numpy as np

from rl.common import BOND, CASH, ETF
from rl.research.tilt_check import split


def _env():
    # 종목 A·B·C + KODEX(K) + 단기채(S). 이틀째 수익: A +2%, B 0%, C −1%, K +1%, S 0%
    px = np.array([[100, 100, 100, 100, 100],
                   [102, 100, 99, 101, 100]], float)
    col = {"A": 0, "B": 1, "C": 2, "K": 3, "S": 4}
    p = SimpleNamespace(a={"px": px}, col=col, dates=[0, 1])
    return SimpleNamespace(p=p, ebench=px[:, 3], code_of={ETF: "K", BOND: "S"})


def test_split_adds_up():
    env = _env()
    b = SimpleNamespace(order=[np.array([0, 1, 2]), np.array([0, 1, 2])])
    w = {"A": 0.15, "B": 0.05, ETF: 0.7, CASH: 0.1}
    r_act = 0.15 * 0.02 + 0.7 * 0.01 - 0.001        # 실제 수익(비용 0.1% 뺌)
    rows = [(0, w, 0.0, 0.0), (1, w, r_act, 0.001)]
    d = split(env, b, rows)
    k = 0.01 * 252
    pool = (0.02 + 0 - 0.01) / 3 * 252
    ew, wt = 0.01 * 252, (0.15 * 0.02) / 0.2 * 252
    assert np.isclose(d["pool"], 0.2 * (pool - k))
    assert np.isclose(d["selection"], 0.2 * (ew - pool))
    assert np.isclose(d["sizing"], 0.2 * (wt - ew))
    assert np.isclose(d["reserve"], 0.1 * (0 - k))
    assert np.isclose(d["cost"], -0.001 * 252)
    assert np.isclose(d["actual"], (r_act - 0.01) * 252)
    assert abs(d["other"]) < 1e-9                    # 몫의 합이 실제 초과와 같다
    assert np.isclose(d["stock_w"], 0.2) and np.isclose(d["reserve_w"], 0.1)
