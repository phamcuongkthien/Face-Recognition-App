from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List, Optional, Protocol
import numpy as np


@dataclass
class MatchResult:
    student_id: Optional[int]
    score: float
    second_score: float
    matched: bool


class VectorIndexBackend(Protocol):
    def build(self, student_ids: List[int], vectors: np.ndarray) -> None: ...
    def search(self, query: np.ndarray, cosine_thresh: float, margin: float) -> MatchResult: ...


class NumpyCosineIndex:
    """So khop cosine tren CPU voi ma tran (N, 512) da chuan hoa L2."""

    def __init__(self) -> None:
        self.student_ids: List[int] = []
        self.matrix: Optional[np.ndarray] = None  # (N, D) float32

    def build(self, student_ids: List[int], vectors: np.ndarray) -> None:
        if len(student_ids) == 0 or vectors is None or vectors.size == 0:
            self.student_ids = []
            self.matrix = None
            return
        mat = np.asarray(vectors, dtype=np.float32)
        if mat.ndim == 1:
            mat = mat.reshape(1, -1)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.maximum(norms, 1e-8)
        self.matrix = mat / norms
        self.student_ids = list(student_ids)

    def search(self, query: np.ndarray, cosine_thresh: float = 0.45, margin: float = 0.05) -> MatchResult:
        if self.matrix is None or len(self.student_ids) == 0 or query is None:
            return MatchResult(None, 0.0, 0.0, False)

        q = np.asarray(query, dtype=np.float32).flatten()
        qn = np.linalg.norm(q)
        if qn < 1e-8:
            return MatchResult(None, 0.0, 0.0, False)
        q = q / qn

        sims = self.matrix @ q  # (N,)
        best_per_student: Dict[int, float] = {}
        for sid, sim in zip(self.student_ids, sims.tolist()):
            if sid not in best_per_student or sim > best_per_student[sid]:
                best_per_student[sid] = float(sim)

        if not best_per_student:
            return MatchResult(None, 0.0, 0.0, False)

        ranked = sorted(best_per_student.items(), key=lambda x: x[1], reverse=True)
        top_sid, top_score = ranked[0]
        second_score = ranked[1][1] if len(ranked) > 1 else 0.0

        is_ok = (top_score >= cosine_thresh) and ((top_score - second_score) >= margin)
        return MatchResult(
            student_id=top_sid if is_ok else None,
            score=round(top_score, 4),
            second_score=round(second_score, 4),
            matched=is_ok,
        )


class ClassMatcher:
    def __init__(self, backend: Optional[VectorIndexBackend] = None) -> None:
        self.index: VectorIndexBackend = backend or NumpyCosineIndex()

    def load_gallery(self, items: List[tuple[int, np.ndarray]]) -> None:
        if not items:
            self.index.build([], np.empty((0, 512), dtype=np.float32))
            return
        valid_items = [(sid, vec) for sid, vec in items if vec is not None and len(vec) > 0]
        if not valid_items:
            self.index.build([], np.empty((0, 512), dtype=np.float32))
            return
        sids = [sid for sid, _ in valid_items]
        vecs = np.vstack([np.asarray(v, dtype=np.float32).reshape(1, -1) for _, v in valid_items])
        self.index.build(sids, vecs)

    def match(self, embedding: np.ndarray, cosine_thresh: float = 0.45, margin: float = 0.05) -> MatchResult:
        if embedding is None:
            return MatchResult(None, 0.0, 0.0, False)
        return self.index.search(embedding, cosine_thresh=cosine_thresh, margin=margin)