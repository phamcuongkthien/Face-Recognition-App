import numpy as np

from app.ai.tracker import ByteFaceTracker

BASE = np.array([300, 200, 380, 290], dtype=np.float32)  # khung ~80x90 px


def _run(noise_px: float, steps: int = 60, seed: int = 1):
    rng = np.random.default_rng(seed)
    trk = ByteFaceTracker()
    areas, cx = [], []
    for _ in range(steps):
        det = BASE + rng.normal(scale=noise_px, size=4).astype(np.float32)
        trk.update([(det, 0.9)])
        for _ in range(3):  # 3 nhip tracking giua hai lan detect
            trk.step_predict_only()
        b = trk.tracks[0].bbox
        areas.append((b[2] - b[0]) * (b[3] - b[1]))
        cx.append((b[0] + b[2]) / 2)
    return np.array(areas), np.array(cx)


def test_seated_face_box_does_not_pulse():
    """Nguoi ngoi yen: khung khong duoc phong to/thu nho theo nhip detect."""
    areas, cx = _run(noise_px=3.0)
    assert np.std(areas) / np.mean(areas) < 0.05  # dien tich dao dong < 5%
    assert np.std(cx) < 2.0  # tam khung dao dong < 2 px


def test_box_follows_real_movement():
    trk = ByteFaceTracker()
    for i in range(25):
        det = BASE + np.array([i * 4, 0, i * 4, 0], dtype=np.float32)
        trk.update([(det, 0.9)])
    assert abs(float(trk.tracks[0].bbox[0] - det[0])) < 15  # theo kip nguoi di chuyen


def test_track_survives_missed_detections():
    trk = ByteFaceTracker()
    trk.update([(BASE, 0.9)])
    for _ in range(6):  # 6 lan detect hut lien tiep
        trk.update([])
        for _ in range(3):
            trk.step_predict_only()
    assert len(trk.tracks) == 1
