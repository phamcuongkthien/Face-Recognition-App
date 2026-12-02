from __future__ import annotations
import logging
from pathlib import Path
import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

logger = logging.getLogger(__name__)


def _crop_with_scale(image_bgr: np.ndarray, bbox: np.ndarray, scale: float = 2.7, out_size: int = 80) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
    bw, bh = x2 - x1, y2 - y1
    cx, cy = x1 + bw * 0.5, y1 + bh * 0.5
    side = max(bw, bh) * scale
    nx1 = max(0, int(cx - side * 0.5))
    ny1 = max(0, int(cy - side * 0.5))
    nx2 = min(w, int(cx + side * 0.5))
    ny2 = min(h, int(cy + side * 0.5))
    crop = image_bgr[ny1:ny2, nx1:nx2]
    if crop.size == 0:
        return np.zeros((out_size, out_size, 3), dtype=np.uint8)
    return cv2.resize(crop, (out_size, out_size))


class MiniFASNetAntiSpoof:
    """Chong gia mao MiniFASNet ONNX cho vung mat >= 80px."""

    def __init__(self, model_path: Path, thresh: float = 0.55) -> None:
        self.thresh = thresh
        self.session = None
        if ort is not None and model_path.exists():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 2
            self.session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            logger.info("Da nap MiniFASNet ONNX: %s", model_path.name)
        else:
            logger.warning("Khong tim thay %s -> dung heuristic frequency/moire du phong", model_path)

    def predict(self, image_bgr: np.ndarray, bbox: np.ndarray) -> tuple[bool, float]:
        patch = _crop_with_scale(image_bgr, bbox, scale=2.7, out_size=80)
        if self.session is not None:
            inp = patch.astype(np.float32).transpose(2, 0, 1)[None, ...]
            logits = self.session.run([self.output_name], {self.input_name: inp})[0][0]
            exp = np.exp(logits - np.max(logits))
            probs = exp / np.sum(exp)
            # MiniFASNet: class 1 = live
            live_score = float(probs[1]) if len(probs) >= 2 else float(probs[0])
            return live_score >= self.thresh, round(live_score, 4)

        # Heuristic du phong: phat hien man hinh dien thoai bi bao hoa/phan chieu qua muc
        hsv = cv2.cvtColor(patch, cv2.COLOR_BGR2HSV)
        glare_ratio = float(np.mean((hsv[:, :, 2] > 245) & (hsv[:, :, 1] < 25)))
        score = float(np.clip(0.85 - glare_ratio * 2.5, 0.05, 0.98))
        return score >= self.thresh, round(score, 4)