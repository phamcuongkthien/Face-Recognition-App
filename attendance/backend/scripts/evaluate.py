"""Danh gia FAR, FRR, TAR tren tap face_embeddings da gan trong database."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from app.core.security import decrypt_embedding
from app.db.models import FaceEmbedding
from app.db.session import SessionLocal


def main() -> None:
    db = SessionLocal()
    rows = db.query(FaceEmbedding).filter(FaceEmbedding.is_active == True).all()
    db.close()

    items = [(r.student_id, decrypt_embedding(r.embedding_enc)) for r in rows]
    if len(items) < 2:
        print("Can it nhat 2 mau embedding trong DB (dung tinh nang Quet lop de gan mau truoc).")
        return

    genuine_scores, impostor_scores = [], []
    for i in range(len(items)):
        for j in range(i + 1, len(items)):
            sid_a, va = items[i]
            sid_b, vb = items[j]
            sim = float(np.dot(va, vb))
            if sid_a == sid_b:
                genuine_scores.append(sim)
            else:
                impostor_scores.append(sim)

    print(f"Tong mau: {len(items)} | Cap cung nguoi: {len(genuine_scores)} | Cap khac nguoi: {len(impostor_scores)}")
    print("Nguong | TAR (%) | FRR (%) | FAR (%)")
    for th in [0.35, 0.40, 0.45, 0.50, 0.55, 0.60]:
        tar = (sum(s >= th for s in genuine_scores) / max(1, len(genuine_scores))) * 100
        frr = 100.0 - tar
        far = (sum(s >= th for s in impostor_scores) / max(1, len(impostor_scores))) * 100
        print(f" {th:.2f}  | {tar:6.2f}% | {frr:6.2f}% | {far:6.2f}%")


if __name__ == "__main__":
    main()