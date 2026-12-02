from __future__ import annotations
from collections import Counter, deque
from dataclasses import dataclass, field
from typing import ClassVar, Deque, Dict, List, Optional, Tuple
import numpy as np


def _iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.zeros((len(boxes_a), len(boxes_b)), dtype=np.float32)
    ax1, ay1, ax2, ay2 = boxes_a[:, 0:1], boxes_a[:, 1:2], boxes_a[:, 2:3], boxes_a[:, 3:4]
    bx1, by1, bx2, by2 = boxes_b[:, 0], boxes_b[:, 1], boxes_b[:, 2], boxes_b[:, 3]
    ix1 = np.maximum(ax1, bx1)
    iy1 = np.maximum(ay1, by1)
    ix2 = np.minimum(ax2, bx2)
    iy2 = np.minimum(ay2, by2)
    iw = np.maximum(0.0, ix2 - ix1)
    ih = np.maximum(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = np.maximum(0.0, ax2 - ax1) * np.maximum(0.0, ay2 - ay1)
    area_b = np.maximum(0.0, bx2 - bx1) * np.maximum(0.0, by2 - by1)
    return inter / (area_a + area_b - inter + 1e-6)


@dataclass
class FaceTrack:
    track_id: int
    bbox: np.ndarray
    score: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.float32))
    hits: int = 1
    missed: int = 0
    id_votes: Deque[Optional[int]] = field(default_factory=lambda: deque(maxlen=5))
    live_votes: Deque[Optional[bool]] = field(default_factory=lambda: deque(maxlen=5))
    last_cosine: float = 0.0
    last_liveness: float = 1.0
    tier: str = "full"
    quality_reason: str = "ok"

    DEADZONE_SHIFT: ClassVar[float] = 0.05  # < 5% be rong khung
    DEADZONE_SIZE: ClassVar[float] = 0.10   # < ~10% doi kich thuoc

    def predict(self) -> np.ndarray:
        """Nguoi ngoi hoc gan nhu dung yen: KHONG ngoai suy vi tri giua 2 lan detect.

        Ban cu cong them van toc vao tung goc cua khung, khien khung phong to/thu nho
        theo nhip detect (hieu ung "tim dap"). Nay chi giu nguyen khung da lam muot.
        """
        return self.bbox

    def update(self, new_bbox: np.ndarray, score: float) -> None:
        """Lam muot khung theo (tam x, tam y, rong, cao) thay vi gan truc tiep ket qua detect.

        - Vung chet: dao dong nho cua detector (nhieu moi lan detect) bi bo qua.
        - Dich chuyen that (nguoi di chuyen dau) duoc theo kip nhanh hon.
        - Kich thuoc duoc lam muot rieng, manh hon, de khung khong to/nho lien tuc.
        """
        nb = np.asarray(new_bbox, dtype=np.float32)
        ob = self.bbox
        ow, oh = max(1.0, float(ob[2] - ob[0])), max(1.0, float(ob[3] - ob[1]))
        nw, nh = max(1.0, float(nb[2] - nb[0])), max(1.0, float(nb[3] - nb[1]))
        ocx, ocy = float(ob[0] + ob[2]) * 0.5, float(ob[1] + ob[3]) * 0.5
        ncx, ncy = float(nb[0] + nb[2]) * 0.5, float(nb[1] + nb[3]) * 0.5

        shift = float(np.hypot(ncx - ocx, ncy - ocy)) / ow  # dich chuyen so voi be rong khung
        dsize = max(abs(float(np.log(nw / ow))), abs(float(np.log(nh / oh))))

        self.score = score
        self.hits += 1
        self.missed = 0

        if shift < self.DEADZONE_SHIFT and dsize < self.DEADZONE_SIZE:
            return  # dao dong nho: giu nguyen khung

        a_pos = float(np.clip(0.20 + 2.5 * shift, 0.20, 0.85))
        a_size = 0.12 if dsize < 0.20 else 0.50
        cx = ocx + a_pos * (ncx - ocx)
        cy = ocy + a_pos * (ncy - ocy)
        w = ow * (nw / ow) ** a_size
        h = oh * (nh / oh) ** a_size
        self.bbox = np.array(
            [cx - w * 0.5, cy - h * 0.5, cx + w * 0.5, cy + h * 0.5], dtype=np.float32
        )

    def push_vote(self, student_id: Optional[int], is_live: Optional[bool], cosine: float, liveness: float) -> None:
        self.id_votes.append(student_id)
        if is_live is not None:
            self.live_votes.append(is_live)
        self.last_cosine = cosine
        self.last_liveness = liveness

    def voted_student_id(self, min_hits: int = 3) -> Optional[int]:
        valid = [s for s in self.id_votes if s is not None]
        if not valid:
            return None
        sid, count = Counter(valid).most_common(1)[0]
        return sid if count >= min_hits else None

    def voted_liveness(self, min_hits: int = 3) -> Optional[bool]:
        if len(self.live_votes) == 0:
            return None
        true_cnt = sum(1 for v in self.live_votes if v is True)
        false_cnt = sum(1 for v in self.live_votes if v is False)
        if false_cnt >= min_hits:
            return False
        if true_cnt >= min_hits:
            return True
        return None


class ByteFaceTracker:
    """ByteTrack 2 vong (high-conf truoc, low-conf sau) kem bo phieu 3/5."""

    def __init__(self, high_thresh: float = 0.5, low_thresh: float = 0.25,
                 iou_thresh: float = 0.3, max_missed: int = 30, vote_window: int = 5) -> None:
        self.high_thresh = high_thresh
        self.low_thresh = low_thresh
        self.iou_thresh = iou_thresh
        self.max_missed = max_missed
        self.vote_window = vote_window
        self._next_id = 1
        self.tracks: List[FaceTrack] = []

    def step_predict_only(self) -> List[FaceTrack]:
        """Chay o nhip tracking 8-10 Hz giua cac lan detect."""
        active = []
        for t in self.tracks:
            t.predict()
            t.missed += 1
            if t.missed <= self.max_missed:
                active.append(t)
        self.tracks = active
        return self.tracks

    def update(self, detections: List[Tuple[np.ndarray, float]]) -> Tuple[List[FaceTrack], Dict[int, int]]:
        """
        detections: list of (bbox[4], score).
        Tra ve (active_tracks, map_det_index_to_track_id).
        """
        for t in self.tracks:
            t.predict()

        high_idx = [i for i, (_, s) in enumerate(detections) if s >= self.high_thresh]
        low_idx = [i for i, (_, s) in enumerate(detections) if self.low_thresh <= s < self.high_thresh]

        unmatched_tracks = list(range(len(self.tracks)))
        det_to_track: Dict[int, int] = {}

        # Vong 1: ghep high-confidence detections
        unmatched_high = self._match_subset(high_idx, detections, unmatched_tracks, det_to_track)
        # Vong 2: ghep low-confidence detections voi cac track con lai
        self._match_subset(low_idx, detections, unmatched_tracks, det_to_track)

        # Tang missed cho track khong khop
        surviving: List[FaceTrack] = []
        for ti, t in enumerate(self.tracks):
            if ti in unmatched_tracks:
                t.missed += 1
            if t.missed <= self.max_missed:
                surviving.append(t)
        self.tracks = surviving

        # Tao track moi cho high-conf detection chua ghep
        for di in unmatched_high:
            box, sc = detections[di]
            tr = FaceTrack(
                track_id=self._next_id,
                bbox=box.astype(np.float32),
                score=sc,
                id_votes=deque(maxlen=self.vote_window),
                live_votes=deque(maxlen=self.vote_window),
            )
            self._next_id += 1
            self.tracks.append(tr)
            det_to_track[di] = tr.track_id

        return self.tracks, det_to_track

    def _match_subset(
        self,
        det_indices: List[int],
        detections: List[Tuple[np.ndarray, float]],
        unmatched_tracks: List[int],
        det_to_track: Dict[int, int],
    ) -> List[int]:
        if not det_indices or not unmatched_tracks:
            return list(det_indices)

        t_boxes = np.array([self.tracks[ti].bbox for ti in unmatched_tracks], dtype=np.float32)
        d_boxes = np.array([detections[di][0] for di in det_indices], dtype=np.float32)
        ious = _iou_matrix(t_boxes, d_boxes)

        matched_d = set()
        # Greedy theo IoU giam dan
        pairs = np.argwhere(ious >= self.iou_thresh)
        if len(pairs) > 0:
            order = np.argsort([ious[r, c] for r, c in pairs])[::-1]
            used_t = set()
            for idx in order:
                r, c = int(pairs[idx][0]), int(pairs[idx][1])
                if r in used_t or c in matched_d:
                    continue
                used_t.add(r)
                matched_d.add(c)
                ti = unmatched_tracks[r]
                di = det_indices[c]
                box, sc = detections[di]
                self.tracks[ti].update(box, sc)
                det_to_track[di] = self.tracks[ti].track_id

            for r in sorted(used_t, reverse=True):
                unmatched_tracks.pop(r)

        return [det_indices[c] for c in range(len(det_indices)) if c not in matched_d]