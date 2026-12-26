from __future__ import annotations

from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

from edge_loop.config import resolve_path


class FrameSource:
    def __init__(self, source: str | int, loop: bool = False) -> None:
        self.raw = source
        self.loop = loop
        self.cap: cv2.VideoCapture | None = None
        self.is_camera = False
        self._open()

    def _open(self) -> None:
        if isinstance(self.raw, int) or (isinstance(self.raw, str) and self.raw.isdigit()):
            index = int(self.raw)
            self.cap = cv2.VideoCapture(index, cv2.CAP_DSHOW)
            self.is_camera = True
        else:
            path = resolve_path(str(self.raw))
            if not path.exists():
                raise FileNotFoundError(f"source not found: {path}")
            self.cap = cv2.VideoCapture(str(path))
            self.is_camera = False
        if self.cap is None or not self.cap.isOpened():
            raise RuntimeError(f"failed to open source: {self.raw}")

    @property
    def fps(self) -> float:
        assert self.cap is not None
        value = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0)
        return value if value > 1e-3 else 25.0

    @property
    def size(self) -> tuple[int, int]:
        assert self.cap is not None
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        return w, h

    def read(self) -> tuple[bool, np.ndarray | None]:
        assert self.cap is not None
        ok, frame = self.cap.read()
        if ok:
            return True, frame
        if self.loop and not self.is_camera:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
            ok, frame = self.cap.read()
            return ok, frame
        return False, None

    def frames(self, max_frames: int = 0) -> Iterator[np.ndarray]:
        count = 0
        while True:
            ok, frame = self.read()
            if not ok or frame is None:
                break
            yield frame
            count += 1
            if max_frames and count >= max_frames:
                break

    def release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None


def parse_source(value: str) -> str | int:
    if value.isdigit():
        return int(value)
    return value
