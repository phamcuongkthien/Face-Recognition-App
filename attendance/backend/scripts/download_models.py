"""Tai model InsightFace buffalo_s (det_500m + w600k_mbf) vao backend/models/.
Chay: python scripts/download_models.py
"""
import io
import sys
import zipfile
from pathlib import Path

import requests

URL = "https://github.com/deepinsight/insightface/releases/download/v0.7/buffalo_s.zip"
MODELS_DIR = Path(__file__).resolve().parent.parent / "models"
NEED = ["det_500m.onnx", "w600k_mbf.onnx"]


def main() -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    if all((MODELS_DIR / n).exists() for n in NEED):
        print("Da co du model, bo qua.")
        return
    print("Dang tai", URL, "(~120MB)...")
    r = requests.get(URL, timeout=300)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        for member in z.namelist():
            name = Path(member).name
            if name in NEED:
                (MODELS_DIR / name).write_bytes(z.read(member))
                print("  da luu", name)
    missing = [n for n in NEED if not (MODELS_DIR / n).exists()]
    if missing:
        print("THIEU:", missing)
        sys.exit(1)
    print("Xong.")


if __name__ == "__main__":
    main()
