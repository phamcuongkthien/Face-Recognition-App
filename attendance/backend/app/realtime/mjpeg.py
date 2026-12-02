from __future__ import annotations
import asyncio
import time
import cv2
import numpy as np
from fastapi.responses import StreamingResponse
from app.ai.worker import AIWorker


def _build_placeholder_jpeg(text: str = "Dang cho tin hieu camera...") -> bytes:
    img = np.zeros((360, 640, 3), dtype=np.uint8)
    img[:] = (28, 32, 38)
    cv2.putText(img, text, (45, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (210, 220, 235), 2)
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    return buf.tobytes() if ok else b""


async def mjpeg_generator(worker: AIWorker, target_fps: int = 12):
    interval = 1.0 / max(1, target_fps)
    placeholder = _build_placeholder_jpeg()
    while True:
        t0 = time.monotonic()
        frame = worker.capture_raw_frame()
        if frame is not None:
            ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
            jpg = buf.tobytes() if ok else placeholder
        else:
            jpg = placeholder

        yield (
            b"--frame\r\n"
            b"Content-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
        )
        elapsed = time.monotonic() - t0
        await asyncio.sleep(max(0.01, interval - elapsed))


def create_mjpeg_response(worker: AIWorker) -> StreamingResponse:
    return StreamingResponse(
        mjpeg_generator(worker),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )