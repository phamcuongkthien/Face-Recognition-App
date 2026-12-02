from __future__ import annotations
import logging
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Dict, List, Optional
import cv2
import numpy as np

from app.ai.antispoof import MiniFASNetAntiSpoof
from app.ai.camera import CameraReader
from app.ai.detector_recognizer import ArcFaceOnnxRecognizer, SCRFDOnnxDetector
from app.ai.matcher import ClassMatcher
from app.ai.presence_engine import PresenceEngine
from app.ai.quality import evaluate_face_quality
from app.ai.tracker import ByteFaceTracker
from app.config import BACKEND_DIR, YamlAppConfig

logger = logging.getLogger(__name__)


class AIWorker:
    """Dieu phoi pipeline: Camera -> Detect (2-3Hz) -> Track (8-10Hz) -> Presence (1Hz)."""

    def __init__(
        self,
        cfg: YamlAppConfig,
        on_metadata: Optional[Callable[[dict], None]] = None,
        on_interval_closed: Optional[Callable[[int, dict], None]] = None,
        on_spoof_alert: Optional[Callable[[int, dict, np.ndarray], None]] = None,
    ) -> None:
        self.cfg = cfg
        self.on_metadata = on_metadata
        self.on_interval_closed = on_interval_closed
        self.on_spoof_alert = on_spoof_alert

        self.camera = CameraReader(
            source=cfg.camera.source,
            backend=cfg.camera.backend,
            width=cfg.camera.width,
            height=cfg.camera.height,
            fps=cfg.camera.fps,
            reconnect_delay_sec=cfg.camera.reconnect_delay_sec,
        )
        self.detector = SCRFDOnnxDetector(
            BACKEND_DIR / cfg.detect.det_model_path,
            det_size=tuple(cfg.detect.det_size),
            det_thresh=cfg.detect.det_thresh,
            nms_thresh=cfg.detect.nms_thresh,
        )
        self.recognizer = ArcFaceOnnxRecognizer(BACKEND_DIR / cfg.detect.rec_model_path)
        self.antispoof = MiniFASNetAntiSpoof(
            BACKEND_DIR / cfg.detect.antispoof_model_path,
            thresh=cfg.thresholds.liveness_thresh,
        )
        self.tracker = ByteFaceTracker(
            high_thresh=cfg.detect.det_thresh,
            vote_window=cfg.thresholds.vote_window,
        )
        self.matcher = ClassMatcher()
        self.presence: Optional[PresenceEngine] = None
        self.student_names: Dict[int, tuple[str, str]] = {}  # id -> (code, full_name)

        self._lock = threading.Lock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._latest_boxes: List[dict] = []
        self._metrics: dict = {
            "detect_fps": 0.0,
            "track_fps": 0.0,
            "detect_ms": 0.0,
            "recog_ms": 0.0,
            "antispoof_ms": 0.0,
        }
        self._spoof_cooldown: Dict[int, float] = {}

    def start(self) -> None:
        self.camera.start()
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="AIWorkerThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self.camera.stop()

    def bind_session(
        self,
        engine: Optional[PresenceEngine],
        gallery: List[tuple[int, np.ndarray]],
        student_info: Dict[int, tuple[str, str]],
    ) -> None:
        with self._lock:
            self.presence = engine
            self.student_names = student_info
            self.matcher.load_gallery(gallery)
            self.tracker = ByteFaceTracker(
                high_thresh=self.cfg.detect.det_thresh,
                vote_window=self.cfg.thresholds.vote_window,
            )

    def get_latest_boxes(self) -> List[dict]:
        with self._lock:
            return list(self._latest_boxes)

    def get_metrics(self) -> dict:
        with self._lock:
            return {**self._metrics, "camera": self.camera.status}

    def capture_raw_frame(self) -> Optional[np.ndarray]:
        frame, _, _ = self.camera.get_latest()
        return frame

    def update_gallery(self, gallery: List[tuple[int, np.ndarray]], student_info: Dict[int, tuple[str, str]]) -> None:
        """Nạp lại gallery khi dữ liệu sinh viên/khuôn mặt thay đổi giữa buổi (không reset tracker)."""
        with self._lock:
            self.student_names = student_info
            self.matcher.load_gallery(gallery)

    def detect_and_embed_snapshot(
        self,
        frame_bgr: np.ndarray,
        matcher: Optional[ClassMatcher] = None,
        names: Optional[Dict[int, tuple[str, str]]] = None,
    ) -> List[dict]:
        """Quet anh tinh (Quet lop / Quet bo sung) tra ve box chuan hoa 0-1 + embedding."""
        matcher = matcher or self.matcher
        names = names if names is not None else self.student_names
        h, w = frame_bgr.shape[:2]
        faces = self.detector.detect(frame_bgr)
        items = []
        for idx, f in enumerate(faces):
            q = evaluate_face_quality(
                frame_bgr,
                f.bbox,
                f.kps,
                min_face_px_full=self.cfg.thresholds.min_face_px_full,
                min_face_px_recog=self.cfg.thresholds.min_face_px_recog,
                min_sharpness=self.cfg.thresholds.min_sharpness,
                max_yaw_deg=self.cfg.thresholds.max_yaw_deg,
                max_pitch_deg=self.cfg.thresholds.max_pitch_deg,
            )
            emb = self.recognizer.get_embedding(frame_bgr, f) if q.tier != "low_res" else None
            match_res = (
                matcher.match(emb, self.cfg.thresholds.cosine_match, self.cfg.thresholds.margin)
                if emb is not None
                else None
            )
            sid = match_res.student_id if (match_res and match_res.matched) else None
            code, name = names.get(sid, ("", "")) if sid else ("", "")
            x1, y1, x2, y2 = f.bbox.tolist()
            items.append(
                {
                    "face_idx": idx,
                    "bbox_norm": [
                        round(x1 / w, 4),
                        round(y1 / h, 4),
                        round(x2 / w, 4),
                        round(y2 / h, 4),
                    ],
                    "bbox_px": [int(x1), int(y1), int(x2), int(y2)],
                    "face_px": round(q.face_px, 1),
                    "tier": q.tier,
                    "quality_ok": q.ok,
                    "quality_reason": q.reason,
                    "quality_score": q.quality_score,
                    "suggested_student_id": sid,
                    "suggested_student_code": code,
                    "suggested_student_name": name,
                    "cosine": match_res.score if match_res else 0.0,
                    "embedding": emb,
                }
            )
        return items

    def _loop(self) -> None:
        last_detect_t = 0.0
        last_track_t = 0.0
        last_presence_t = 0.0
        last_frame_id = -1

        while not self._stop_evt.is_set():
            now = time.monotonic()
            track_interval = self.cfg.detect.track_interval_ms / 1000.0
            detect_interval = self.cfg.detect.detect_interval_ms / 1000.0

            if now - last_track_t < track_interval:
                time.sleep(0.005)
                continue

            dt_track = max(1e-3, now - last_track_t)
            last_track_t = now
            track_fps = round(1.0 / dt_track, 1)

            frame, frame_id, _ = self.camera.get_latest()
            if frame is None:
                continue

            h, w = frame.shape[:2]
            do_detect = (now - last_detect_t >= detect_interval) and (frame_id != last_frame_id)

            detect_ms = recog_ms = spoof_ms = 0.0
            detect_fps = self._metrics["detect_fps"]

            with self._lock:
                if do_detect:
                    dt_det = max(1e-3, now - last_detect_t) if last_detect_t > 0 else detect_interval
                    last_detect_t = now
                    last_frame_id = frame_id
                    detect_fps = round(1.0 / dt_det, 2)

                    t0 = time.perf_counter()
                    faces = self.detector.detect(frame)
                    detect_ms = round((time.perf_counter() - t0) * 1000.0, 1)

                    det_pairs = [(f.bbox, f.score) for f in faces]
                    tracks, det_to_tid = self.tracker.update(det_pairs)
                    tid_to_track = {t.track_id: t for t in tracks}

                    for di, f in enumerate(faces):
                        tid = det_to_tid.get(di)
                        tr = tid_to_track.get(tid) if tid is not None else None
                        if tr is None:
                            continue

                        q = evaluate_face_quality(
                            frame,
                            f.bbox,
                            f.kps,
                            min_face_px_full=self.cfg.thresholds.min_face_px_full,
                            min_face_px_recog=self.cfg.thresholds.min_face_px_recog,
                            min_sharpness=self.cfg.thresholds.min_sharpness,
                            max_yaw_deg=self.cfg.thresholds.max_yaw_deg,
                            max_pitch_deg=self.cfg.thresholds.max_pitch_deg,
                        )
                        tr.tier = q.tier
                        tr.quality_reason = q.reason

                        if q.tier == "low_res" or not q.ok:
                            continue

                        t1 = time.perf_counter()
                        emb = self.recognizer.get_embedding(frame, f)
                        mres = self.matcher.match(
                            emb, self.cfg.thresholds.cosine_match, self.cfg.thresholds.margin
                        )
                        recog_ms += (time.perf_counter() - t1) * 1000.0

                        is_live: Optional[bool] = None
                        live_score = 1.0
                        if q.tier == "full":
                            t2 = time.perf_counter()
                            is_live, live_score = self.antispoof.predict(frame, f.bbox)
                            spoof_ms += (time.perf_counter() - t2) * 1000.0

                        tr.push_vote(
                            student_id=mres.student_id if mres.matched else None,
                            is_live=is_live,
                            cosine=mres.score,
                            liveness=live_score,
                        )

                        # Kiem tra canh bao gia mao sau bo phieu 3/5
                        voted_live = tr.voted_liveness(self.cfg.thresholds.vote_min_hits)
                        if voted_live is False and self.presence is not None:
                            last_alert = self._spoof_cooldown.get(tr.track_id, 0.0)
                            if now - last_alert > 15.0:
                                self._spoof_cooldown[tr.track_id] = now
                                if self.on_spoof_alert:
                                    self.on_spoof_alert(
                                        self.presence.session_id,
                                        {
                                            "track_id": tr.track_id,
                                            "student_id": tr.voted_student_id(2),
                                            "liveness_score": live_score,
                                            "face_px": round(q.face_px, 1),
                                        },
                                        frame.copy(),
                                    )
                else:
                    tracks = self.tracker.step_predict_only()

                # Cap nhat presence_engine & chuan hoa box 0-1
                now_utc = datetime.now(timezone.utc)
                boxes_out = []
                for tr in tracks:
                    if tr.hits < 2:
                        continue  # chua on dinh: chua hien khung (tranh chop tat)
                    sid = tr.voted_student_id(self.cfg.thresholds.vote_min_hits)
                    voted_live = tr.voted_liveness(self.cfg.thresholds.vote_min_hits)
                    if sid is not None and voted_live is not False and self.presence is not None:
                        self.presence.on_face_seen(sid, now_utc, confidence=tr.last_cosine)

                    code, name = self.student_names.get(sid, ("", "")) if sid else ("", "")
                    x1, y1, x2, y2 = tr.bbox.tolist()
                    boxes_out.append(
                        {
                            "track_id": tr.track_id,
                            "bbox": [
                                round(max(0.0, min(1.0, x1 / w)), 4),
                                round(max(0.0, min(1.0, y1 / h)), 4),
                                round(max(0.0, min(1.0, x2 / w)), 4),
                                round(max(0.0, min(1.0, y2 / h)), 4),
                            ],
                            "student_id": sid,
                            "student_code": code,
                            "student_name": name,
                            "cosine": tr.last_cosine,
                            "liveness": tr.last_liveness,
                            "is_spoof": voted_live is False,
                            "tier": tr.tier,
                            "quality_reason": tr.quality_reason,
                        }
                    )

                self._latest_boxes = boxes_out
                if do_detect:
                    self._metrics = {
                        "detect_fps": detect_fps,
                        "track_fps": track_fps,
                        "detect_ms": round(detect_ms, 1),
                        "recog_ms": round(recog_ms, 1),
                        "antispoof_ms": round(spoof_ms, 1),
                    }
                else:
                    self._metrics["track_fps"] = track_fps

                # Presence tick 1 Hz
                if now - last_presence_t >= self.cfg.presence.tick_interval_sec:
                    last_presence_t = now
                    if self.presence is not None:
                        closed_list = self.presence.tick(now_utc)
                        if closed_list and self.on_interval_closed:
                            for item in closed_list:
                                self.on_interval_closed(self.presence.session_id, item)

            if self.on_metadata:
                self.on_metadata(
                    {
                        "type": "telemetry",
                        "ts": datetime.now(timezone.utc).isoformat(),
                        "session_id": self.presence.session_id if self.presence else None,
                        "metrics": self.get_metrics(),
                        "faces": boxes_out,
                    }
                )