from __future__ import annotations
import logging
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional
import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

logger = logging.getLogger(__name__)

# 5 diem chuan ArcFace 112x112
ARCFACE_DST = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


@dataclass
class DetectedFace:
    bbox: np.ndarray        # [x1, y1, x2, y2] theo pixel anh goc
    score: float
    kps: Optional[np.ndarray]  # (5, 2) hoặc None
    embedding: Optional[np.ndarray] = None  # (512,) float32 L2-normalized


def align_face_112(image_bgr: np.ndarray, kps: Optional[np.ndarray], bbox: np.ndarray) -> np.ndarray:
    if kps is not None and kps.shape == (5, 2):
        M, _ = cv2.estimateAffinePartial2D(kps.astype(np.float32), ARCFACE_DST, method=cv2.LMEDS)
        if M is not None:
            return cv2.warpAffine(image_bgr, M, (112, 112), borderValue=0.0)
    h, w = image_bgr.shape[:2]
    x1, y1, x2, y2 = [int(v) for v in bbox[:4]]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(w, x2), min(h, y2)
    crop = image_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return np.zeros((112, 112, 3), dtype=np.uint8)
    return cv2.resize(crop, (112, 112))


def _nms(dets: np.ndarray, thresh: float) -> List[int]:
    if len(dets) == 0:
        return []
    x1, y1, x2, y2, scores = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3], dets[:, 4]
    areas = (x2 - x1 + 1) * (y2 - y1 + 1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w = np.maximum(0.0, xx2 - xx1 + 1)
        h = np.maximum(0.0, yy2 - yy1 + 1)
        inter = w * h
        ovr = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(ovr <= thresh)[0]
        order = order[inds + 1]
    return keep


class SCRFDOnnxDetector:
    """Tu giai ma SCRFD ONNX (det_2.5g / det_500m) khong phu thuoc C++ build tools."""

    def __init__(self, model_path: Path, det_size: tuple[int, int] = (640, 640),
                 det_thresh: float = 0.5, nms_thresh: float = 0.4) -> None:
        self.det_size = det_size
        self.det_thresh = det_thresh
        self.nms_thresh = nms_thresh
        self.session = None
        self.fallback_cascade = None

        if ort is not None and model_path.exists():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_names = [o.name for o in self.session.get_outputs()]
            self.fmc = 3
            self.feat_stride_fpn = [8, 16, 32]
            self.num_anchors = 2
            self.use_kps = len(self.output_names) == 9
            self._center_cache: dict = {}
            logger.info("Da nap SCRFD ONNX: %s (kps=%s)", model_path.name, self.use_kps)
        else:
            xml = Path(cv2.data.haarcascades) / "haarcascade_frontalface_default.xml"
            self.fallback_cascade = cv2.CascadeClassifier(str(xml))
            logger.warning("Khong tim thay %s -> dung Haar Cascade du phong", model_path)

    def detect(self, image_bgr: np.ndarray) -> List[DetectedFace]:
        if self.session is None:
            return self._detect_fallback(image_bgr)

        im_h, im_w = image_bgr.shape[:2]
        in_w, in_h = self.det_size
        im_ratio = float(im_h) / im_w
        model_ratio = float(in_h) / in_w
        if im_ratio > model_ratio:
            new_h = in_h
            new_w = int(new_h / im_ratio)
        else:
            new_w = in_w
            new_h = int(new_w * im_ratio)
        det_scale = float(new_h) / im_h
        resized = cv2.resize(image_bgr, (new_w, new_h))
        det_img = np.zeros((in_h, in_w, 3), dtype=np.uint8)
        det_img[:new_h, :new_w, :] = resized

        blob = cv2.dnn.blobFromImage(
            det_img, 1.0 / 128.0, (in_w, in_h), (127.5, 127.5, 127.5), swapRB=True
        )
        net_outs = self.session.run(self.output_names, {self.input_name: blob})

        scores_list, bboxes_list, kpss_list = [], [], []
        for idx, stride in enumerate(self.feat_stride_fpn):
            scores = net_outs[idx]
            bbox_preds = net_outs[idx + self.fmc] * stride
            if self.use_kps:
                kps_preds = net_outs[idx + self.fmc * 2] * stride

            height = in_h // stride
            width = in_w // stride
            key = (height, width, stride)
            if key in self._center_cache:
                anchor_centers = self._center_cache[key]
            else:
                ac = np.stack(np.mgrid[:height, :width][::-1], axis=-1).astype(np.float32)
                ac = (ac * stride).reshape((-1, 2))
                ac = np.stack([ac] * self.num_anchors, axis=1).reshape((-1, 2))
                self._center_cache[key] = ac
                anchor_centers = ac

            pos_inds = np.where(scores >= self.det_thresh)[0]
            if pos_inds.size == 0:
                continue
            bboxes = np.stack(
                [
                    anchor_centers[:, 0] - bbox_preds[:, 0],
                    anchor_centers[:, 1] - bbox_preds[:, 1],
                    anchor_centers[:, 0] + bbox_preds[:, 2],
                    anchor_centers[:, 1] + bbox_preds[:, 3],
                ],
                axis=-1,
            )[pos_inds]
            scores_list.append(scores[pos_inds])
            bboxes_list.append(bboxes)

            if self.use_kps:
                kps = np.zeros((pos_inds.size, 5, 2), dtype=np.float32)
                for k in range(5):
                    kps[:, k, 0] = anchor_centers[pos_inds, 0] + kps_preds[pos_inds, k * 2]
                    kps[:, k, 1] = anchor_centers[pos_inds, 1] + kps_preds[pos_inds, k * 2 + 1]
                kpss_list.append(kps)

        if not scores_list:
            return []

        scores_all = np.vstack(scores_list).ravel()
        bboxes_all = np.vstack(bboxes_list) / det_scale
        kpss_all = (np.vstack(kpss_list) / det_scale) if self.use_kps else None

        pre_det = np.hstack((bboxes_all, scores_all[:, None])).astype(np.float32)
        keep = _nms(pre_det, self.nms_thresh)
        results: List[DetectedFace] = []
        for idx in keep:
            box = np.clip(pre_det[idx, :4], [0, 0, 0, 0], [im_w, im_h, im_w, im_h])
            kps = kpss_all[idx] if kpss_all is not None else None
            results.append(DetectedFace(bbox=box, score=float(pre_det[idx, 4]), kps=kps))
        return results

    def _detect_fallback(self, image_bgr: np.ndarray) -> List[DetectedFace]:
        if self.fallback_cascade is None or self.fallback_cascade.empty():
            logger.error("Khong nap duoc Haar Cascade va cung khong co model ONNX -> khong the detect")
            return []
        gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
        faces = self.fallback_cascade.detectMultiScale(gray, scaleFactor=1.15, minNeighbors=5, minSize=(40, 40))
        out: List[DetectedFace] = []
        for (x, y, w, h) in faces:
            box = np.array([x, y, x + w, y + h], dtype=np.float32)
            out.append(DetectedFace(bbox=box, score=0.85, kps=None))
        return out


class ArcFaceOnnxRecognizer:
    """Trich xuat vector 512 chieu tu w600k_mbf.onnx."""

    def __init__(self, model_path: Path) -> None:
        self.session = None
        if ort is not None and model_path.exists():
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 4
            self.session = ort.InferenceSession(
                str(model_path), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            self.input_name = self.session.get_inputs()[0].name
            self.output_name = self.session.get_outputs()[0].name
            logger.info("Da nap ArcFace ONNX: %s", model_path.name)
        else:
            logger.warning("Khong tim thay %s -> dung histogram/DCT embedding du phong", model_path)

    def get_embedding(self, image_bgr: np.ndarray, face: DetectedFace) -> np.ndarray:
        aligned = align_face_112(image_bgr, face.kps, face.bbox)
        if self.session is not None:
            blob = cv2.dnn.blobFromImage(
                aligned, 1.0 / 127.5, (112, 112), (127.5, 127.5, 127.5), swapRB=True
            )
            feat = self.session.run([self.output_name], {self.input_name: blob})[0][0]
            vec = np.asarray(feat, dtype=np.float32).flatten()
        else:
            gray = cv2.cvtColor(aligned, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
            small = cv2.resize(gray, (32, 16)).flatten()
            vec = small.astype(np.float32)

        norm = np.linalg.norm(vec)
        if norm > 1e-8:
            vec = vec / norm
        face.embedding = vec
        return vec