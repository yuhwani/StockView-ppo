"""DART 공시 — 악재 강제 매도(설계서 10.2절) + 과거 이력(G7 특성, 6.3절).

    python -m rl.data.dart_events --backfill            # 2010-01 ~ 어제, 이어받기 (하루 호출 한도 안에서)
    python -m rl.data.dart_events --check 005930,000660 --days 3

분류
- severe: 강제 매도 대상 — 횡령·배임, 감사의견 비적정(거절·부적정·한정), 상장폐지·상장적격성 실질심사, 회생·파산,
          부도·당좌거래정지, 해산사유, 영업정지. '해제·철회·해소' 등 풀림 공시는 제외, '정정'은 bad로 낮춤
- bad / good: 특성용 (StockView dart.py와 같은 키워드 + 감자)
저장: data/disclosures/{YYYY}.parquet  (rcept_dt, rcept_no, stock_code, corp_name, report_nm, pblntf_ty, tone)
시점 규칙: 공시 제출 시각은 목록에 없다 → 특성은 **제출일 다음 거래일부터** 쓴다(panel).
"""
from __future__ import annotations

import argparse
import io
import json
import os
import sys
import time
import xml.etree.ElementTree as ET
import zipfile
from datetime import date, datetime, timedelta
from pathlib import Path

import pandas as pd
import requests
from dotenv import dotenv_values

from rl.config import load_config
from rl.paths import resolve_paths

BASE = "https://opendart.fss.or.kr/api"
RL_DIR = Path(__file__).resolve().parents[1]
DAILY_BUDGET = 18_000          # 개인 키 하루 20,000회 한도보다 낮게
TYPES = ("B", "I")             # 주요사항보고, 거래소 수시공시 (지분공시 D는 대부분 임원 지분 신고)

SEVERE = ["횡령", "배임", "감사의견거절", "의견거절", "부적정의견", "감사범위제한", "한정의견",
          "상장폐지", "상장적격성실질심사", "회생절차", "파산", "부도", "당좌거래정지", "해산사유", "영업정지"]
RELIEF = ["해제", "철회", "취소", "기각", "종결", "미해당", "해소"]     # 악재가 풀림 → 분류 안 함
BAD = ["유상증자", "전환사채", "신주인수권부사채", "교환사채", "영업손실", "적자전환", "손상차손", "감자결정",
       "불성실공시", "관리종목", "거래정지"]
GOOD = ["자기주식취득", "자기주식소각", "신규시설투자", "유형자산양수", "단일판매", "공급계약", "무상증자",
        "매출액또는손익구조30", "흑자전환", "타법인주식및출자증권취득", "합병결정", "영업양수", "현금ㆍ현물배당", "현금현물배당"]


def norm(title: str) -> str:
    """완성형 한글·ASCII 영숫자만 (DART 구분자 'ㆍ' 등 제거, dart.py와 같은 규칙)."""
    return "".join(ch for ch in title if "가" <= ch <= "힣" or (ch.isascii() and ch.isalnum()))


def tone(title: str) -> str | None:
    n = norm(title)
    if any(k in n for k in SEVERE):
        if any(k in n for k in RELIEF):
            return None
        return "bad" if "정정" in n else "severe"                 # 정정 공시는 강제 매도 대신 악재 특성으로
    if any(norm(k) in n for k in BAD):
        return "bad"
    if any(norm(k) in n for k in GOOD):
        return "good"
    return None


def api_key() -> str:
    for src in (dotenv_values(RL_DIR / ".env.trader"), dotenv_values(RL_DIR.parent / ".env"), os.environ):
        v = (src.get("DART_API_KEY") or "").split("#")[0].strip()
        if v and v != "여기에_키_붙여넣기":
            return v
    return ""


class Dart:
    def __init__(self, key: str | None = None, meta_dir: Path | None = None):
        self.key = key if key is not None else api_key()
        self.meta = meta_dir
        self.calls = 0
        self._corp: dict[str, str] | None = None

    @property
    def enabled(self) -> bool:
        return bool(self.key)

    def get(self, path: str, **params) -> dict:
        self.calls += 1
        r = requests.get(f"{BASE}/{path}", params={"crtfc_key": self.key, **params}, timeout=20)
        return r.json()

    def corp_map(self) -> dict[str, str]:
        """종목코드 → corp_code (하루 1회 갱신, data/meta/dart_corp.json)."""
        if self._corp is not None:
            return self._corp
        f = self.meta / "dart_corp.json" if self.meta else None
        if f and f.exists() and time.time() - f.stat().st_mtime < 86400:
            self._corp = json.loads(f.read_text("utf-8"))
            return self._corp
        r = requests.get(f"{BASE}/corpCode.xml", params={"crtfc_key": self.key}, timeout=60)
        self.calls += 1
        z = zipfile.ZipFile(io.BytesIO(r.content))
        root = ET.fromstring(z.read(z.namelist()[0]))
        m = {}
        for it in root.iter("list"):
            sc, cc = (it.findtext("stock_code") or "").strip(), (it.findtext("corp_code") or "").strip()
            if sc and cc:
                m[sc] = cc
        if f:
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_text(json.dumps(m), "utf-8")
        self._corp = m
        return m

    def list_day_range(self, bgn: str, end: str, ty: str) -> list[dict]:
        """전 종목 공시 목록 (corp_code 없이 — 기간 3개월 이내). 유가·코스닥 상장사만 남긴다."""
        out, page = [], 1
        while True:
            d = self.get("list.json", bgn_de=bgn, end_de=end, pblntf_ty=ty, page_count=100, page_no=page)
            st = d.get("status")
            if st == "013":                               # 데이터 없음
                break
            if st != "000":
                raise RuntimeError(f"DART {st}: {d.get('message')}")
            for it in d.get("list", []):
                if it.get("stock_code") and it.get("corp_cls") in ("Y", "K"):
                    out.append(it)
            if page >= int(d.get("total_page") or 1):
                break
            page += 1
        return out

    def recent(self, codes: list[str], days: int = 3) -> list[dict]:
        """보유 종목 최근 공시 (종목별 조회). 강제 매도 확인용."""
        cm = self.corp_map()
        bgn = (date.today() - timedelta(days=days)).strftime("%Y%m%d")
        out = []
        for code in codes:
            cc = cm.get(code)
            if not cc:
                continue
            for ty in TYPES:
                d = self.get("list.json", corp_code=cc, bgn_de=bgn, pblntf_ty=ty, page_count=100)
                for it in d.get("list", []) if d.get("status") == "000" else []:
                    out.append({**it, "tone": tone(it.get("report_nm", ""))})
        return out


# ── 과거 이력 백필 ──────────────────────────────────────
def _rows(items: list[dict], ty: str) -> pd.DataFrame:
    return pd.DataFrame([{"rcept_dt": it["rcept_dt"], "rcept_no": it["rcept_no"], "stock_code": it["stock_code"],
                          "corp_name": it.get("corp_name", ""), "report_nm": it.get("report_nm", ""),
                          "pblntf_ty": ty, "tone": tone(it.get("report_nm", ""))} for it in items])


def backfill(out_dir: Path, start: str = "2010-01-01", budget: int = DAILY_BUDGET) -> dict:
    """한 달씩 받는다. 끝난 달은 _done.json에 기록 → 다음 실행이 이어서. 하루 호출 한도에 닿으면 멈춤."""
    out_dir.mkdir(parents=True, exist_ok=True)
    done_f = out_dir / "_done.json"
    done = set(json.loads(done_f.read_text("utf-8"))) if done_f.exists() else set()
    dart = Dart(meta_dir=out_dir.parent / "meta")
    if not dart.enabled:
        raise RuntimeError("DART_API_KEY 없음 (.env.trader)")
    today = date.today()
    months = pd.period_range(start, today - timedelta(days=1), freq="M")
    added = 0
    for m in months:
        key = str(m)
        current = m == pd.Period(today, "M")
        if key in done and not current:
            continue
        if dart.calls > budget:
            break
        bgn = m.start_time.strftime("%Y%m%d")
        end = min(m.end_time.date(), today - timedelta(days=1)).strftime("%Y%m%d")
        items = []
        for ty in TYPES:
            items += [(it, ty) for it in dart.list_day_range(bgn, end, ty)]
        df = pd.concat([_rows([it], ty) for it, ty in items], ignore_index=True) if items else pd.DataFrame()
        f = out_dir / f"{m.year}.parquet"
        old = pd.read_parquet(f) if f.exists() else pd.DataFrame()
        merged = pd.concat([old, df], ignore_index=True)
        if len(merged):
            merged = merged.drop_duplicates("rcept_no").sort_values("rcept_dt")
            merged.to_parquet(f)
        added += len(df)
        if not current:
            done.add(key)
            done_f.write_text(json.dumps(sorted(done)), "utf-8")
        print(f"  {key}: {len(df):,}건 · 호출 {dart.calls:,}", flush=True)
    return {"added": added, "calls": dart.calls, "months_done": len(done), "months_total": len(months)}


def load_history(out_dir: Path) -> pd.DataFrame:
    fs = sorted(out_dir.glob("*.parquet"))
    if not fs:
        return pd.DataFrame(columns=["rcept_dt", "stock_code", "tone"])
    return pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)


def main() -> None:
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass
    ap = argparse.ArgumentParser()
    ap.add_argument("--backfill", action="store_true")
    ap.add_argument("--start", default="2010-01-01")
    ap.add_argument("--check", help="쉼표로 구분한 종목코드")
    ap.add_argument("--days", type=int, default=3)
    a = ap.parse_args()
    paths = resolve_paths(load_config()).ensure()
    if a.backfill:
        t0 = time.time()
        r = backfill(paths.data / "disclosures", a.start)
        print(json.dumps(r, ensure_ascii=False), f"{time.time() - t0:.0f}s")
    if a.check:
        d = Dart(meta_dir=paths.data / "meta")
        codes = [c.strip().zfill(6) for c in a.check.split(",") if c.strip()]
        for it in d.recent(codes, a.days):
            print(it["rcept_dt"], it["stock_code"], it.get("tone"), it["report_nm"])


if __name__ == "__main__":
    main()
