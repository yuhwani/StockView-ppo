"""DART 사업보고서의 주식 수·배당 (PER·PBR·배당수익률 특성용, 설계서 6.3 G6).

    python -m rl.data.dart_shares --budget 12000      # 최근 연도부터, 하루 호출 예산 안에서 이어받기

회사 × 연도마다 2회 호출(stockTotqySttus, alotMatter) → 약 3,300개 회사 × 11년 ≈ 7만 회 → 4~5일에 나눠 받는다.
저장: data/fundamentals/shares_div.parquet
  stock_code, bsns_year, rcept_dt(공개일), shares(보통주 유통 주식 수 = 발행 − 자기주식), dps(보통주 주당 현금배당), payout(%)
시점 규칙: 접수일 다음 거래일부터 (panel). 현재 주식 수로 과거를 계산하지 않는다(미래 증자가 섞임).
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

FIRST_YEAR = 2015


MAX_TRIES = 5                  # 작년 사업보고서를 이만큼 못 받으면 그만 (상장폐지·미제출)


def _num(x) -> float | None:
    try:
        v = float(str(x).replace(",", "").strip())
        return v
    except Exception:
        return None


def is_common(se) -> bool:
    """보통주 행인가. 회사마다 '보통주' 또는 '의결권 있는 주식
(보통주)' 등 (12-01: 정확히 '보통주'만 보던 탓에 LG전자·POSCO·
    신한지주·KB금융 등 약 8%가 주식 수 없음)."""
    t = str(se or "").replace(" ", "")
    return "보통주" in t and "우선" not in t and "합계" not in t


def repair_shares(out_dir: Path, budget: int) -> dict:
    """주식 수가 빈 행만 주식 수 API로 다시 받는다(배당은 그대로). 받은 행은 공개일도 그 응답 것으로."""
    f = out_dir / "shares_div.parquet"
    sd = pd.read_parquet(f)
    dart = Dart(meta_dir=out_dir.parent / "meta")
    cm = dart.corp_map()
    fixed = 0
    todo = sd.index[sd["shares"].isna() & sd["stock_code"].isin(set(cm))]
    try:
        for n, i in enumerate(todo):
            if dart.calls + 1 > budget:
                break
            code, year = sd.at[i, "stock_code"], int(sd.at[i, "bsns_year"])
            a = dart.get("stockTotqySttus.json", corp_code=cm[code], bsns_year=str(year), reprt_code="11011")
            if a.get("status") == "020":
                raise RuntimeError("DART 호출 한도 초과")
            for it in a.get("list", []) if a.get("status") == "000" else []:
                if is_common(it.get("se")):
                    v = _num(it.get("distb_stock_co")) or _num(it.get("istc_totqy"))
                    if v:
                        sd.at[i, "shares"] = v
                        sd.at[i, "rcept_dt"] = str(it.get("rcept_no", ""))[:8] or sd.at[i, "rcept_dt"]
                        fixed += 1
                    break
            if (n + 1) % 500 == 0:
                print(f"  {n + 1:,}/{len(todo):,} · 고침 {fixed:,}", flush=True)
    finally:
        tmp = f.with_suffix(".tmp")
        sd.to_parquet(tmp)
        tmp.replace(f)
    return {"empty": int(len(todo)), "fixed": fixed, "calls": dart.calls, "left_empty": int(sd["shares"].isna().sum())}


def fetch_one(dart: Dart, corp: str, code: str, year: int) -> dict | None:
    row = {"stock_code": code, "bsns_year": year, "rcept_dt": None, "shares": None, "dps": None, "payout": None}
    a = dart.get("stockTotqySttus.json", corp_code=corp, bsns_year=str(year), reprt_code="11011")
    if a.get("status") == "020":                                   # 호출 한도 초과
        raise RuntimeError("DART 호출 한도 초과")
    for it in a.get("list", []) if a.get("status") == "000" else []:
        if is_common(it.get("se")):
            row["shares"] = _num(it.get("distb_stock_co")) or _num(it.get("istc_totqy"))
            row["rcept_dt"] = str(it.get("rcept_no", ""))[:8]
    b = dart.get("alotMatter.json", corp_code=corp, bsns_year=str(year), reprt_code="11011")
    if b.get("status") == "020":
        raise RuntimeError("DART 호출 한도 초과")
    for it in b.get("list", []) if b.get("status") == "000" else []:
        se, knd = str(it.get("se", "")), str(it.get("stock_knd", ""))
        if "주당 현금배당금" in se and knd in ("보통주", "-", ""):
            row["dps"] = _num(it.get("thstrm")) or 0.0
        elif "현금배당성향" in se and row["payout"] is None:
            row["payout"] = _num(it.get("thstrm"))
        row["rcept_dt"] = row["rcept_dt"] or str(it.get("rcept_no", ""))[:8]
    return row if row["rcept_dt"] else None


def collect(out_dir: Path, codes: list[str], budget: int) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    f, done_f = out_dir / "shares_div.parquet", out_dir / "_shares_done.json"
    done = set(json.loads(done_f.read_text("utf-8"))) if done_f.exists() else set()
    # 작년 것은 받아질 때까지 다시 시도하지만, 상장폐지 등으로 끝내 안 내는 종목이 매일 밤 호출 약 1,750번을 쓴다(11-28: 878개가 계속 남음)
    # → MAX_TRIES번 실패하면 그만 시도
    tries_f = out_dir / "_shares_tries.json"
    tries = json.loads(tries_f.read_text("utf-8")) if tries_f.exists() else {}
    dart = Dart(meta_dir=out_dir.parent / "meta")
    cm = dart.corp_map()
    last_year = date.today().year - 1
    rows, pending, n_new = 0, [], 0
    todo = [(y, c) for y in range(last_year, FIRST_YEAR - 1, -1) for c in codes
            if c in cm and f"{c}:{y}" not in done]

    def save():
        # 강제 종료(작업 재시작 등)되면 finally도 안 돈다 → 500건마다 저장해 그때까지 받은 것을 지킨다 (2026-11-10)
        nonlocal pending
        if pending:
            old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
            all_ = pd.concat([old, pd.DataFrame(pending)], ignore_index=True)
            tmp = f.with_suffix(".tmp")
            all_.drop_duplicates(["stock_code", "bsns_year"], keep="last").to_parquet(tmp)
            tmp.replace(f)
            pending = []
        tmp = done_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(sorted(done)), "utf-8")
        tmp.replace(done_f)
        tmp = tries_f.with_suffix(".tmp")
        tmp.write_text(json.dumps(tries), "utf-8")
        tmp.replace(tries_f)

    try:
        for y, c in todo:
            if dart.calls + 2 > budget:
                break
            r = fetch_one(dart, cm[c], c, y)
            if r:
                pending.append(r)
                rows += 1
            key = f"{c}:{y}"
            if y < last_year or (r and r["shares"]):                 # 작년 것은 받아질 때까지 다시 시도
                done.add(key)
            elif date.today().month >= 5:                            # 사업보고서 제출 기한(3월 말) 전에는 세지 않는다
                tries[key] = tries.get(key, 0) + 1
                if tries[key] >= MAX_TRIES:
                    done.add(key)
            n_new += 1
            if n_new % 500 == 0:
                save()
                print(f"  {n_new:,}건 · 호출 {dart.calls:,} · {y}", flush=True)
    finally:
        save()
    left = sum(1 for y, c in todo if f"{c}:{y}" not in done)
    return {"fetched": n_new, "rows": rows, "calls": dart.calls, "left": left}


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=12_000)
    ap.add_argument("--repair", action="store_true", help="주식 수가 빈 행만 다시 받기 (12-01 보통주 이름 수정)")
    a = ap.parse_args()
    paths = resolve_paths(load_config()).ensure()
    if a.repair:
        print(json.dumps(repair_shares(paths.data / "fundamentals", a.budget), ensure_ascii=False))
        return
    codes = sorted(f.stem for f in (paths.data / "daily").glob("*.parquet") if len(f.stem) == 6 and f.stem[-1] == "0")
    t0 = time.time()
    print(json.dumps(collect(paths.data / "fundamentals", codes, a.budget), ensure_ascii=False), f"{time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
