from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np


@dataclass
class QualityResult:
    ok: bool
    reason: str  # ok | low_res | blurry | pose_angle | out_of_bounds
    face_px: float
    tier: str    # full (>=80) | recog_only (45-80) | low_res (<45)
    sharpness: float
    yaw_deg: float
    pitch_deg: float
    quality_score: float


def estimate_pose_from_kps(kps: Optional[np.ndarray]) -> tuple[float, float]:
    """Uoc luong nhanh goc yaw/pitch (do) tu 5 diem moc mat (2 mat, mui, 2 khoe mieng)."""
    if kps is None or kps.shape != (5, 2):
        return 0.0, 0.0
    left_eye, right_eye, nose, left_mouth, right_mouth = kps
    eye_mid_x = 0.5 * (left_eye[0] + right_eye[0])
    eye_dist = max(float(np.linalg.norm(right_eye - left_eye)), 1.0)
    yaw_ratio = (nose[0] - eye_mid_x) / (0.5 * eye_dist)
    yaw_deg = float(np.clip(yaw_ratio * 35.0, -75.0, 75.0))

    eye_mid_y = 0.5 * (left_eye[1] + right_eye[1])
    mouth_mid_y = 0.5 * (left_mouth[1] + right_mouth[1])
    face_v = max(float(mouth_mid_y - eye_mid_y), 1.0)
    pitch_ratio = ((nose[1] - eye_mid_y) / face_v) - 0.55
    pitch_deg = float(np.clip(pitch_ratio * 70.0, -60.0, 60.0))
    return yaw_deg, pitch_deg


def evaluate_face_quality(
    frame_bgr: np.ndarray,
    bbox_xyxy: np.ndarray,
    kps: Optional[np.ndarray] = None,
    min_face_px_full: int = 80,
    min_face_px_recog: int = 45,
    min_sharpness: float = 35.0,
    max_yaw_deg: float = 35.0,
    max_pitch_deg: float = 30.0,
) -> QualityResult:
    h, w = frame_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox_xyxy[:4]]
    bw = max(0.0, x2 - x1)
    bh = max(0.0, y2 - y1)
    face_px = min(bw, bh)

    if face_px < min_face_px_recog:
        return QualityResult(False, "low_res", face_px, "low_res", 0.0, 0.0, 0.0, 0.0)

    tier = "full" if face_px >= min_face_px_full else "recog_only"

    ix1, iy1 = max(0, int(x1)), max(0, int(y1))
    ix2, iy2 = min(w, int(x2)), min(h, int(y2))
    if ix2 - ix1 < 16 or iy2 - iy1 < 16:
        return QualityResult(False, "out_of_bounds", face_px, tier, 0.0, 0.0, 0.0, 0.0)

    crop = frame_bgr[iy1:iy2, ix1:ix2]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray_std = cv2.resize(gray, (64, 64))
    sharpness = float(cv2.Laplacian(gray_std, cv2.CV_64F).var())

    yaw_deg, pitch_deg = estimate_pose_from_kps(kps)

    if sharpness < min_sharpness:
        return QualityResult(False, "blurry", face_px, tier, sharpness, yaw_deg, pitch_deg, 0.1)
    if abs(yaw_deg) > max_yaw_deg or abs(pitch_deg) > max_pitch_deg:
        return QualityResult(False, "pose_angle", face_px, tier, sharpness, yaw_deg, pitch_deg, 0.2)

    size_score = min(1.0, face_px / 120.0)
    sharp_score = min(1.0, sharpness / 150.0)
    pose_score = max(0.0, 1.0 - (abs(yaw_deg) / max_yaw_deg) * 0.5)
    q_score = round(0.4 * size_score + 0.35 * sharp_score + 0.25 * pose_score, 3)

    return QualityResult(True, "ok", face_px, tier, sharpness, yaw_deg, pitch_deg, q_score)