"""DART 연간 재무 (G6 특성, 설계서 6.3절) — 다중회사 주요계정 fnlttMultiAcnt (100개 회사씩).

    python -m rl.data.dart_fin --backfill       # 2014 ~ 작년 사업보고서, 이어받기

저장: data/fundamentals/annual.parquet
  stock_code, bsns_year, rcept_dt(접수일 = 공개일), fs_div(CFS 우선), assets, liabilities, equity, sales, op_income, net_income
시점 규칙: 접수일 **다음 거래일**부터 쓴다(panel). 결산일(12-31)이 아니라 공개일 기준(5.3절 '재무 = 공시일').
PBR·PER은 과거 시점 주식 수가 필요해 아직 넣지 않는다(현재 주식 수를 쓰면 미래 증자가 섞임).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import date
from pathlib import Path

import pandas as pd

from rl.config import load_config
from rl.data.dart_events import Dart
from rl.paths import resolve_paths

ACCOUNTS = {"자산총계": "assets", "부채총계": "liabilities", "자본총계": "equity",
            "매출액": "sales", "수익(매출액)": "sales", "영업수익": "sales",
            "영업이익": "op_income", "영업이익(손실)": "op_income",
            "당기순이익": "net_income", "당기순이익(손실)": "net_income"}


def _num(x) -> float | None:
    try:
        return float(str(x).replace(",", ""))
    except Exception:
        return None


def parse(items: list[dict]) -> pd.DataFrame:
    rows: dict[tuple, dict] = {}
    for it in items:
        key = ACCOUNTS.get(str(it.get("account_nm", "")).strip())
        if not key:
            continue
        k = (it["stock_code"], it["bsns_year"], it.get("fs_div", ""))
        r = rows.setdefault(k, {"stock_code": it["stock_code"], "bsns_year": int(it["bsns_year"]),
                                "fs_div": it.get("fs_div", ""), "rcept_dt": str(it.get("rcept_no", ""))[:8]})
        if key not in r:
            r[key] = _num(it.get("thstrm_amount"))
    df = pd.DataFrame(rows.values())
    if df.empty:
        return df
    df["pri"] = (df["fs_div"] == "CFS").astype(int)                # 연결 우선
    return df.sort_values("pri", ascending=False).drop_duplicates(["stock_code", "bsns_year"]).drop(columns="pri")


def backfill(out_dir: Path, codes: list[str], first_year: int = 2014) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    f = out_dir / "annual.parquet"
    done_f = out_dir / "_done.json"
    done = set(json.loads(done_f.read_text("utf-8"))) if done_f.exists() else set()
    dart = Dart(meta_dir=out_dir.parent / "meta")
    cm = dart.corp_map()
    corps = sorted({cm[c] for c in codes if c in cm})
    last_year = date.today().year - 1
    old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
    parts = [old]
    for y in range(first_year, last_year + 1):
        # 작년 사업보고서는 3월 말까지 계속 들어오므로 '완료' 표시하지 않고 매번 다시 받는다
        if str(y) in done and y < last_year:
            continue
        items = []
        for i in range(0, len(corps), 100):
            d = dart.get("fnlttMultiAcnt.json", corp_code=",".join(corps[i:i + 100]), bsns_year=str(y),
                         reprt_code="11011")
            if d.get("status") == "000":
                items += d.get("list", [])
            elif d.get("status") not in ("013",):
                print(f"  {y} 묶음 {i // 100}: {d.get('status')} {d.get('message')}", flush=True)
        df = parse(items)
        parts.append(df)
        if y < last_year:
            done.add(str(y))
        print(f"  {y}: {len(df):,}개 회사 · 호출 {dart.calls}", flush=True)
    all_ = pd.concat(parts, ignore_index=True)
    if len(all_):
        all_ = all_.sort_values("rcept_dt").drop_duplicates(["stock_code", "bsns_year"], keep="last")
        all_.to_parquet(f)
    done_f.write_text(json.dumps(sorted(done)), "utf-8")
    return {"rows": int(len(all_)), "calls": dart.calls, "corps": len(corps)}


def load_annual(out_dir: Path) -> pd.DataFrame:
    f = out_dir / "annual.parquet"
    return pd.read_parquet(f) if f.exists() else pd.DataFrame()


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--first-year", type=int, default=2014)
    a = ap.parse_args()
    paths = resolve_paths(load_config()).ensure()
    codes = sorted(f.stem for f in (paths.data / "daily").glob("*.parquet") if len(f.stem) == 6)
    if a.backfill:
        t0 = time.time()
        print(json.dumps(backfill(paths.data / "fundamentals", codes, a.first_year), ensure_ascii=False),
              f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
