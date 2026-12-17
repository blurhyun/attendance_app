"""Webcam access.

:class:`CameraStream` owns a ``cv2.VideoCapture`` and a tiny reader thread that
keeps only the *latest* frame.  The Tk thread simply asks for that frame from an
``after()`` callback, so ``cap.read()`` (which can block for tens of ms) never
runs inside the render loop.

The device is opened on the calling (Tk) thread on purpose: on macOS the camera
permission prompt must be triggered from the main thread.
"""
from __future__ import annotations

import logging
import threading
import time
from typing import Optional

import cv2
import numpy as np

import config

log = logging.getLogger(__name__)


class CameraError(Exception):
    """Camera missing, busy or not permitted.  Message is Lao."""


class CameraStream:
    """Background-threaded webcam reader."""

    def __init__(self, index: int = config.CAMERA_INDEX,
                 width: int = config.CAMERA_WIDTH,
                 height: int = config.CAMERA_HEIGHT) -> None:
        self.index = index
        self.width = width
        self.height = height
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._failed = False

    # ------------------------------------------------------------------ #
    @property
    def is_open(self) -> bool:
        return self._cap is not None and self._cap.isOpened() and not self._failed

    @property
    def failed(self) -> bool:
        """True if the device stopped delivering frames (e.g. unplugged)."""
        return self._failed

    def open(self) -> None:
        """Open the device and start the reader thread.

        Raises:
            CameraError: no camera, in use by another app, or permission denied.
        """
        if self._cap is not None:
            return
        cap = self._try_open()
        if cap is None or not cap.isOpened():
            if cap is not None:
                cap.release()
            hint = (" (macOS: System Settings > Privacy & Security > Camera)"
                    if config.IS_MACOS else "")
            raise CameraError("ບໍ່ສາມາດເປີດກ້ອງໄດ້ ກະລຸນາກວດສອບວ່າມີກ້ອງ "
                              "ບໍ່ຖືກໃຊ້ງານໂດຍໂປຣແກຣມອື່ນ ແລະ ອະນຸຍາດໃຫ້ໃຊ້ກ້ອງ" + hint)
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        ok, frame = cap.read()                       # prove frames really arrive
        if not ok or frame is None:
            cap.release()
            raise CameraError("ເປີດກ້ອງໄດ້ແຕ່ບໍ່ໄດ້ຮັບພາບ (ອາດບໍ່ໄດ້ຮັບອະນຸຍາດໃຫ້ໃຊ້ກ້ອງ)")
        self._cap = cap
        self._frame, self._frame_id = frame, 1
        self._failed = False
        self._stop.clear()
        self._thread = threading.Thread(target=self._reader, name="camera-reader",
                                        daemon=True)
        self._thread.start()

    def _try_open(self) -> Optional[cv2.VideoCapture]:
        try:
            if config.IS_WINDOWS:                    # DirectShow opens much faster
                cap = cv2.VideoCapture(self.index, cv2.CAP_DSHOW)
                if cap.isOpened():
                    return cap
                cap.release()
            return cv2.VideoCapture(self.index)
        except cv2.error as exc:
            log.error("VideoCapture failed: %s", exc)
            return None

    def _reader(self) -> None:
        misses = 0
        while not self._stop.is_set():
            cap = self._cap
            if cap is None:
                break
            ok, frame = cap.read()
            if ok and frame is not None:
                misses = 0
                with self._lock:
                    self._frame = frame
                    self._frame_id += 1
            else:
                misses += 1
                if misses > 50:
                    self._failed = True
                    break
                time.sleep(0.02)

    def read(self) -> tuple[Optional[np.ndarray], int]:
        """Return ``(latest_frame_copy, frame_id)``; frame is None if not open."""
        with self._lock:
            if self._frame is None:
                return None, self._frame_id
            return self._frame.copy(), self._frame_id

    def release(self) -> None:
        """Stop the thread and free the device.  Safe to call repeatedly."""
        self._stop.set()
        thread, self._thread = self._thread, None
        if thread is not None and thread is not threading.current_thread():
            thread.join(timeout=2.0)
        cap, self._cap = self._cap, None
        if cap is not None:
            try:
                cap.release()
            except cv2.error:  # pragma: no cover
                pass
        with self._lock:
            self._frame = None

    def __enter__(self) -> "CameraStream":
        self.open()
        return self

    def __exit__(self, *exc: object) -> None:
        self.release()
