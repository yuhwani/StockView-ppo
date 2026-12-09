"""데이터·모델·리포트·원장 DB 경로 — 설계서 4.3절.

코드는 저장소(OneDrive 안이어도 됨)에 두고, 런타임 산출물은 data_root 아래에 둔다.
data_root가 클라우드 동기화 폴더 안이면 거부한다:
SQLite(trading.db)가 동기화와 충돌해 깨질 수 있고, 계좌 기록이 클라우드로 올라간다(P10).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

SYNC_MARKERS = ("onedrive", "dropbox", "google drive", "googledrive", "icloud")


class SyncedFolderError(RuntimeError):
    pass


def is_synced(path: Path) -> bool:
    p = str(path.resolve()).lower().replace("\\", "/")
    for var in ("OneDrive", "OneDriveConsumer", "OneDriveCommercial"):
        root = os.environ.get(var)
        if root and p.startswith(str(Path(root).resolve()).lower().replace("\\", "/")):
            return True
    return any(f"/{m}" in p for m in SYNC_MARKERS)


@dataclass(frozen=True)
class Paths:
    root: Path
    data: Path
    models: Path
    reports: Path
    experiments: Path
    db: Path

    def ensure(self) -> "Paths":
        for d in (self.data, self.models, self.reports, self.experiments):
            d.mkdir(parents=True, exist_ok=True)
        return self


def resolve_paths(cfg: dict, allow_synced: bool = False) -> Paths:
    p = cfg["paths"]
    root = Path(os.environ.get("STOCKVIEW_DATA_ROOT") or p["data_root"]).expanduser()
    if not allow_synced and is_synced(root):
        raise SyncedFolderError(
            f"data_root가 클라우드 동기화 폴더 안입니다: {root}\n"
            "configs/base.yaml 의 paths.data_root 또는 환경변수 STOCKVIEW_DATA_ROOT 를 "
            "동기화되지 않는 폴더(예: C:/StockViewData)로 바꾸세요.")
    return Paths(root=root, data=root / p["data"], models=root / p["models"],
                 reports=root / p["reports"], experiments=root / p["experiments"],
                 db=root / p["db"])
