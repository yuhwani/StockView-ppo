"""종목 목록·업종·규모·상태 — 키움 ka10099 (설계서 5.1·5.4절).

KRX 정보데이터시스템(data.krx.co.kr)은 자동 대량 조회를 약관(제10조 제2호)으로 금지하고
2026-11-03 이 PC의 IP를 하루 차단했다. 그래서 종목 메타는 키움에서 받는다.
FDR의 StockListing('KRX'·'KRX-DESC'·'KRX-DELISTING')도 같은 사이트를 쓰므로 정기 작업에 쓰지 않는다.

저장 (data/meta/):
  listing.parquet            오늘 상장 목록 (KOSPI·KOSDAQ 전 종목, ETF 포함)
  delisted_detected.parquet  어제 목록에 있고 오늘 없는 종목 (date, code, name) — 상장폐지 감지
  delisted.parquet           2026-11-03 FDR로 한 번 받은 과거 상장폐지 목록 (갱신 안 함)
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

KST = ZoneInfo("Asia/Seoul")
MARKETS = {"0": "KOSPI", "10": "KOSDAQ"}
EXCLUDE_AUDIT = ("관리종목", "거래정지", "투자경고", "투자위험")   # 설계서 5.4 일별 후보 제외


def _num(v) -> float:
    try:
        return float(str(v).strip() or 0)
    except ValueError:
        return 0.0


def fetch_listing(cli) -> pd.DataFrame:
    """키움 종목정보 리스트 → 정규화 DataFrame."""
    rows = []
    for mt in MARKETS:
        key = ""
        while True:
            data, key = cli.call("ka10099", "/api/dostk/stkinfo", {"mrkt_tp": mt}, key)
            lk = [k for k in data if isinstance(data[k], list)]
            rows += data[lk[0]] if lk else []
            if not key:
                break
    df = pd.DataFrame(rows)
    out = pd.DataFrame({
        "Code": df["code"].astype(str).str.strip(),
        "Name": df["name"].astype(str).str.strip(),
        "Kind": df["marketName"].astype(str).str.strip(),          # 거래소/코스닥/ETF/ETN/리츠
        "Market": df["marketCode"].map({"0": "KOSPI", "10": "KOSDAQ"}).fillna(""),
        "Shares": df["listCount"].map(_num),
        "Price": df["lastPrice"].map(_num),
        "Sector": df["upName"].astype(str).str.strip(),
        "Size": df["upSizeName"].astype(str).str.strip(),           # 대형주/중형주/소형주
        "Audit": df["auditInfo"].astype(str).str.strip(),           # 정상/관리종목/거래정지/…
        "Warning": df["orderWarning"].astype(str).str.strip(),
        "State": df["state"].astype(str).str.strip(),
        "RegDay": df["regDay"].astype(str).str.strip(),
    })
    out["Marcap"] = out["Shares"] * out["Price"]
    return out.drop_duplicates("Code").reset_index(drop=True)


def common_stocks(df: pd.DataFrame) -> pd.DataFrame:
    """보통주만: 거래소·코스닥 구분, 코드 끝자리 0(우선주 제외), 스팩 제외."""
    x = df[df["Kind"].isin(["거래소", "코스닥"])]
    x = x[x["Code"].str.fullmatch(r"\d{5}0") & ~x["Name"].str.contains("스팩|SPAC", regex=True)]
    return x


def tradable(df: pd.DataFrame) -> pd.DataFrame:
    return df[~df["Audit"].isin(EXCLUDE_AUDIT)]


def update_meta(meta_dir: Path, cli) -> dict:
    """오늘 목록을 저장하고, 어제 목록에서 사라진 보통주를 상장폐지로 기록."""
    meta_dir.mkdir(parents=True, exist_ok=True)
    f = meta_dir / "listing.parquet"
    old = pd.read_parquet(f) if f.exists() else None
    new = fetch_listing(cli)
    if len(new) < 1000:                                   # 응답 이상 — 덮어쓰지 않음
        raise RuntimeError(f"종목 목록이 비정상적으로 짧습니다 ({len(new)}행)")
    gone = []
    if old is not None and "Kind" in old:
        prev = set(common_stocks(old)["Code"])
        gone = sorted(prev - set(new["Code"]))
        if gone:
            today = pd.Timestamp(datetime.now(KST).date())
            names = old.set_index("Code")["Name"]
            add = pd.DataFrame({"date": today, "code": gone, "name": [names.get(c, "") for c in gone]})
            g = meta_dir / "delisted_detected.parquet"
            add = pd.concat([pd.read_parquet(g), add]) if g.exists() else add
            add.drop_duplicates("code", keep="first").to_parquet(g)
    tmp = f.with_suffix(".tmp")
    new.to_parquet(tmp)
    tmp.replace(f)
    return {"listed": len(new), "common": len(common_stocks(new)), "gone": gone}


def read_listing(meta_dir: Path) -> pd.DataFrame | None:
    f = meta_dir / "listing.parquet"
    if not f.exists():
        return None
    df = pd.read_parquet(f)
    return df if "Kind" in df else None                    # FDR 형식(구버전)이면 무시
