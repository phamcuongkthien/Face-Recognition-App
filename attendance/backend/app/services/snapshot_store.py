from __future__ import annotations
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional
import cv2
from app.core.imgio import imwrite_unicode
import numpy as np


@dataclass
class SnapshotFaceItem:
    face_id: str
    bbox_norm: List[float]
    bbox_px: List[int]
    face_px: float
    tier: str
    quality_ok: bool
    quality_reason: str
    quality_score: float
    suggested_student_id: Optional[int]
    suggested_student_code: str
    suggested_student_name: str
    cosine: float
    embedding: Optional[np.ndarray] = field(repr=False, default=None)


@dataclass
class SnapshotEntry:
    snapshot_id: str
    class_id: int
    session_id: Optional[int]
    image_path: str
    created_at: float
    expires_at: float
    faces: Dict[str, SnapshotFaceItem]


class SnapshotStore:
    def __init__(self, base_dir: Path, ttl_seconds: int = 300) -> None:
        self.base_dir = base_dir
        self.base_dir.mkdir(parents=True, exist_ok=True)
        self.ttl_seconds = ttl_seconds
        self._lock = threading.Lock()
        self._items: Dict[str, SnapshotEntry] = {}

    def put(
        self,
        class_id: int,
        session_id: Optional[int],
        frame_bgr: np.ndarray,
        detected_items: List[dict],
    ) -> SnapshotEntry:
        self.cleanup()
        sid = uuid.uuid4().hex[:12]
        img_file = self.base_dir / f"snap_{sid}.jpg"
        imwrite_unicode(img_file, frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 90])

        faces_map: Dict[str, SnapshotFaceItem] = {}
        for idx, it in enumerate(detected_items):
            fid = f"f_{idx}_{uuid.uuid4().hex[:6]}"
            faces_map[fid] = SnapshotFaceItem(
                face_id=fid,
                bbox_norm=it["bbox_norm"],
                bbox_px=it["bbox_px"],
                face_px=it["face_px"],
                tier=it["tier"],
                quality_ok=it["quality_ok"],
                quality_reason=it["quality_reason"],
                quality_score=it["quality_score"],
                suggested_student_id=it["suggested_student_id"],
                suggested_student_code=it["suggested_student_code"],
                suggested_student_name=it["suggested_student_name"],
                cosine=it["cosine"],
                embedding=it["embedding"],
            )

        now = time.time()
        entry = SnapshotEntry(
            snapshot_id=sid,
            class_id=class_id,
            session_id=session_id,
            image_path=str(img_file),
            created_at=now,
            expires_at=now + self.ttl_seconds,
            faces=faces_map,
        )
        with self._lock:
            self._items[sid] = entry
        return entry

    def get(self, snapshot_id: str) -> Optional[SnapshotEntry]:
        self.cleanup()
        with self._lock:
            return self._items.get(snapshot_id)

    def cleanup(self) -> None:
        now = time.time()
        with self._lock:
            expired = [k for k, v in self._items.items() if v.expires_at < now]
            for k in expired:
                self._items.pop(k, None)