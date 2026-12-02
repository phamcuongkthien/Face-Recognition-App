from __future__ import annotations
import logging
import threading
import time
from typing import Optional, Tuple, Union
import cv2
import numpy as np

logger = logging.getLogger(__name__)

BACKEND_MAP = {
    "DSHOW": cv2.CAP_DSHOW,
    "MSMF": cv2.CAP_MSMF,
    "ANY": cv2.CAP_ANY,
}


class CameraReader:
    """Doc camera tren thread rieng, giu latest-frame, tu dong ket noi lai."""

    def __init__(
        self,
        source: Union[int, str] = 0,
        backend: str = "DSHOW",
        width: int = 1280,
        height: int = 720,
        fps: int = 30,
        reconnect_delay_sec: float = 2.0,
    ) -> None:
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.backend_name = backend.upper()
        self.width = width
        self.height = height
        self.fps = fps
        self.reconnect_delay_sec = reconnect_delay_sec

        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id: int = 0
        self._last_ts: float = 0.0
        self._connected: bool = False
        self._error: Optional[str] = None
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None

    def start(self) -> None:
        if self._thread and self._thread.is_alive():
            return
        self._stop_evt.clear()
        self._thread = threading.Thread(target=self._loop, name="CameraReaderThread", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_evt.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=3.0)
        self._connected = False

    def switch_source(self, source: Union[int, str], backend: Optional[str] = None) -> None:
        self.stop()
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        if backend:
            self.backend_name = backend.upper()
        self.start()

    def _open_capture(self) -> Optional[cv2.VideoCapture]:
        if isinstance(self.source, int):
            api = BACKEND_MAP.get(self.backend_name, cv2.CAP_DSHOW)
            cap = cv2.VideoCapture(self.source, api)
        else:
            cap = cv2.VideoCapture(self.source)
        if not cap.isOpened():
            cap.release()
            return None
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _loop(self) -> None:
        cap: Optional[cv2.VideoCapture] = None
        fail_count = 0
        while not self._stop_evt.is_set():
            if cap is None:
                cap = self._open_capture()
                if cap is None:
                    self._connected = False
                    self._error = f"Khong mo duoc camera source={self.source}"
                    logger.warning("%s. Thu lai sau %.1fs", self._error, self.reconnect_delay_sec)
                    self._stop_evt.wait(self.reconnect_delay_sec)
                    continue
                self._connected = True
                self._error = None
                fail_count = 0
                logger.info("Da ket noi camera source=%s (%s)", self.source, self.backend_name)

            ok, frame = cap.read()
            if not ok or frame is None:
                fail_count += 1
                if fail_count >= 15:
                    logger.warning("Mat tin hieu camera, dang khoi dong lai...")
                    cap.release()
                    cap = None
                    self._connected = False
                    self._stop_evt.wait(self.reconnect_delay_sec)
                else:
                    time.sleep(0.01)
                continue

            fail_count = 0
            now = time.time()
            with self._lock:
                self._frame = frame
                self._frame_id += 1
                self._last_ts = now

        if cap is not None:
            cap.release()
        self._connected = False

    def get_latest(self) -> Tuple[Optional[np.ndarray], int, float]:
        with self._lock:
            if self._frame is None:
                return None, 0, 0.0
            return self._frame.copy(), self._frame_id, self._last_ts

    @property
    def status(self) -> dict:
        with self._lock:
            h, w = self._frame.shape[:2] if self._frame is not None else (0, 0)
            return {
                "connected": self._connected,
                "source": str(self.source),
                "backend": self.backend_name,
                "resolution": f"{w}x{h}" if w else None,
                "frame_id": self._frame_id,
                "error": self._error,
            }