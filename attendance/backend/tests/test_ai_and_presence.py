from datetime import datetime, timedelta, timezone
import numpy as np
from app.ai.matcher import ClassMatcher
from app.ai.presence_engine import PresenceEngine
from app.core.security import decrypt_embedding, encrypt_embedding


def test_encrypt_decrypt_embedding():
    rng = np.random.default_rng(42)
    vec = rng.normal(size=512).astype(np.float32)
    blob = encrypt_embedding(vec)
    out = decrypt_embedding(blob)
    expected = vec / np.linalg.norm(vec)
    assert np.allclose(out, expected, atol=1e-6)


def test_matcher_threshold_and_margin():
    rng = np.random.default_rng(7)
    v1 = rng.normal(size=512).astype(np.float32)
    v2 = rng.normal(size=512).astype(np.float32)
    matcher = ClassMatcher()
    matcher.load_gallery([(101, v1), (102, v2)])

    q_match = v1 + rng.normal(scale=0.05, size=512).astype(np.float32)
    res_ok = matcher.match(q_match, cosine_thresh=0.45, margin=0.05)
    assert res_ok.matched is True
    assert res_ok.student_id == 101

    q_ambiguous = (v1 / np.linalg.norm(v1)) + (v2 / np.linalg.norm(v2))
    res_amb = matcher.match(q_ambiguous, cosine_thresh=0.45, margin=0.05)
    assert res_amb.matched is False


def test_presence_engine_lifecycle():
    t0 = datetime(2026, 11, 18, 7, 30, tzinfo=timezone.utc)
    t_end = t0 + timedelta(minutes=90)
    eng = PresenceEngine(session_id=1, session_start=t0, planned_end=t_end, late_grace_minutes=10, absent_gap_seconds=120)
    eng.register_students([1, 2, 3])

    # SV 1: den dung gio, ngoi du 85 phut
    for m in range(0, 86):
        eng.on_face_seen(1, t0 + timedelta(minutes=m), 0.85)
        eng.tick(t0 + timedelta(minutes=m))

    # SV 2: di muon 20 phut
    for m in range(20, 88):
        eng.on_face_seen(2, t0 + timedelta(minutes=m), 0.80)
        eng.tick(t0 + timedelta(minutes=m))

    summary = {r["student_id"]: r for r in eng.finalize_session(t_end)}
    assert summary[1]["status"] == "present"
    assert summary[1]["presence_ratio"] > 0.9
    assert summary[2]["status"] == "late"
    assert summary[3]["status"] == "absent"