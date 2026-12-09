"""낙폭 사다리 검증 (2026-11-17): 같은 환경에서 KODEX 200만 들 때 방패 켬/끔, 요소별(사다리만·손절만) 끔.

    backend\\venv-train\\Scripts\\python.exe -m rl.research.ladder_check     # → experiments/ladder_check_YYYYMMDD.json

- 정책은 KODEX 200 보유뿐이라 학습이 없다 → 학습 구간(2008~)도 써도 과적합 문제 없음. 최종 시험(2025~)은 잠금.
- 손절(절대·트레일링·시간)은 ETF에 걸리지 않으므로 KODEX 200만일 때 차이는 사다리(노출 상한)에서만 나온다 → '요소별'로 확인.
"""
from __future__ import annotations

import copy
import json
import sys
from datetime import datetime

from rl.agent.ppo import EXTRA
from rl.config import load_config
from rl.env import policies as pol
from rl.env.portfolio import Panel, PortfolioEnv, metrics, run
from rl.paths import resolve_paths
from rl.research.factor_base import shield_off

WINDOWS = {"2008-09": ("2008-03-03", "2009-12-30"), "2010-11": ("2010-01-04", "2011-12-29"),
           "2012-14": ("2012-01-02", "2014-12-30"), "2015-16": ("2015-01-02", "2016-12-29"),
           "2017-18": ("2017-01-02", "2018-12-28"), "2019-20": ("2019-01-02", "2020-12-30"),
           "2021-22": ("2021-01-04", "2022-12-29"), "2023-24": ("2023-01-02", "2024-12-30"),
           "전체 2008-24": ("2008-03-03", "2024-12-30")}
SEED = 3_000_000


def ladder_off(cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    for r in c["shield"]["ladder"]:
        r["dd"] = -9.0
        r.pop("dd_abs", None)
        r.pop("seed_floor", None)
    return c


def stops_off(cfg: dict) -> dict:
    c = copy.deepcopy(cfg)
    sh = c["shield"]
    sh["abs_stop"] = -1.0
    sh["trailing_atr"].update(base=1e9, gain10=1e9, gain30=1e9)
    sh["time_stop"]["days"] = 10 ** 9
    return c


def main() -> int:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    cfg = load_config()
    paths = resolve_paths(cfg)
    panel = Panel.load(paths.data / "panel", extra=EXTRA)
    variants = {"켬": cfg, "끔": shield_off(cfg), "사다리만 끔": ladder_off(cfg), "손절만 끔": stops_off(cfg)}
    rows = []
    for wn, (s, e) in WINDOWS.items():
        r: dict = {"구간": wn}
        for name, c in variants.items():
            df = run(PortfolioEnv(panel, c, seed_krw=SEED), pol.etf_only, s, e, rebalance=5)
            m = metrics(df)
            r[name] = {k: round(float(m[k]), 4) for k in ("cagr", "excess", "mdd", "vol", "turnover_yr")}
            if name == "켬":
                st = df["stage"]
                r["일수"] = len(df)
                r["단계3+일수"] = int((st >= 3).sum())
                ch = st[st.diff().fillna(st) != 0]
                r["단계 변화"] = {str(d.date()): int(v) for d, v in ch.items()}
        rows.append(r)
        print(wn, f"켬 {r['켬']['cagr']:+.1%}/{r['켬']['mdd']:.0%}  끔 {r['끔']['cagr']:+.1%}/{r['끔']['mdd']:.0%}  "
              f"사다리만 끔 {r['사다리만 끔']['cagr']:+.1%}  손절만 끔 {r['손절만 끔']['cagr']:+.1%}  "
              f"단계3+ {r['단계3+일수']}/{r['일수']}일", flush=True)
    out = paths.experiments / f"ladder_check_{datetime.now():%Y%m%d}.json"
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=1), "utf-8")
    print("저장:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
