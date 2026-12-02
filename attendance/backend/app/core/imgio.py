"""Doc/ghi anh an toan voi duong dan Unicode (tieng Viet, khoang trang) tren Windows.
cv2.imread/imwrite khong ho tro duong dan non-ASCII tren Windows."""
from __future__ import annotations
from pathlib import Path
from typing import Optional, Sequence
import cv2
import numpy as np


def imwrite_unicode(path, img: np.ndarray, params: Optional[Sequence[int]] = None) -> bool:
    p = Path(path)
    ext = p.suffix or ".jpg"
    ok, buf = cv2.imencode(ext, img, list(params) if params else [])
    if not ok:
        return False
    p.parent.mkdir(parents=True, exist_ok=True)
    buf.tofile(str(p))
    return True


def imread_unicode(path) -> Optional[np.ndarray]:
    p = Path(path)
    if not p.exists():
        return None
    data = np.fromfile(str(p), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, cv2.IMREAD_COLOR)
