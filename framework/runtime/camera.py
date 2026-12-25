"""Camera sources for the live runtime. Each yields uint8 RGB frames resized to a CameraSpec.

The runtime only needs ``read() -> (H, W, 3) uint8 RGB``. ``MockCameraSource`` is numpy-only (the default
for tests and the offline demo); ``WebcamSource`` / ``VideoFileSource`` use OpenCV, imported lazily so this
module imports with plain python when cv2 is absent.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

from framework.runtime.types import CameraSpec


def _import_cv2():
    try:
        import cv2  # noqa: PLC0415
    except ImportError as e:  # pragma: no cover - exercised only without opencv
        raise ImportError(
            "This camera source needs OpenCV. Install it with: pip install opencv-python"
        ) from e
    return cv2


class CameraSource(ABC):
    """Yields uint8 RGB frames of shape ``spec.shape`` (H, W, 3)."""

    def __init__(self, spec: CameraSpec):
        self.spec = spec

    @abstractmethod
    def read(self) -> np.ndarray:
        """Return the current frame as (H, W, 3) uint8 RGB, resized to ``self.spec``."""

    def close(self) -> None:
        """Release any backend handle. No-op by default."""


class MockCameraSource(CameraSource):
    """Synthetic frames: a coloured square drifting over a table-coloured background. numpy only."""

    def __init__(self, spec: CameraSpec | None = None, height: int = 256, width: int = 256):
        super().__init__(spec or CameraSpec(name="ego_view", height=height, width=width))
        self._t = 0

    def read(self) -> np.ndarray:
        h, w = self.spec.height, self.spec.width
        frame = np.empty((h, w, 3), dtype=np.uint8)
        frame[:] = (170, 150, 120)  # table-brown background
        side = max(4, min(h, w) // 6)
        # drift the square on a slow Lissajous path, kept fully inside the frame
        cx = int((w - side) * (0.5 + 0.4 * np.sin(self._t * 0.12)))
        cy = int((h - side) * (0.5 + 0.4 * np.cos(self._t * 0.09)))
        frame[cy:cy + side, cx:cx + side] = (220, 40, 40)  # red cube
        self._t += 1
        return frame


class WebcamSource(CameraSource):
    """Live webcam via OpenCV ``VideoCapture(index)``. Converts BGR->RGB and resizes to the spec."""

    def __init__(self, spec: CameraSpec, index: int = 0):
        super().__init__(spec)
        cv2 = _import_cv2()
        self._cv2 = cv2
        self._cap = cv2.VideoCapture(index)
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open webcam index {index}")

    def read(self) -> np.ndarray:
        ok, bgr = self._cap.read()
        if not ok:
            raise RuntimeError("webcam read failed")
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        rgb = self._cv2.resize(rgb, (self.spec.width, self.spec.height))  # cv2 wants (w, h)
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def close(self) -> None:
        self._cap.release()


class VideoFileSource(CameraSource):
    """A video file played on loop via OpenCV. Converts BGR->RGB and resizes to the spec."""

    def __init__(self, spec: CameraSpec, path: str):
        super().__init__(spec)
        cv2 = _import_cv2()
        self._cv2 = cv2
        self._path = path
        self._cap = cv2.VideoCapture(path)
        if not self._cap.isOpened():
            raise RuntimeError(f"could not open video file {path!r}")

    def read(self) -> np.ndarray:
        ok, bgr = self._cap.read()
        if not ok:  # loop back to start
            self._cap.set(self._cv2.CAP_PROP_POS_FRAMES, 0)
            ok, bgr = self._cap.read()
            if not ok:
                raise RuntimeError(f"video file {self._path!r} has no readable frames")
        rgb = self._cv2.cvtColor(bgr, self._cv2.COLOR_BGR2RGB)
        rgb = self._cv2.resize(rgb, (self.spec.width, self.spec.height))
        return np.ascontiguousarray(rgb, dtype=np.uint8)

    def close(self) -> None:
        self._cap.release()


def open_camera(name: str, spec: CameraSpec) -> CameraSource:
    """Factory: ``"mock"``, ``"webcam"`` / ``"webcam:2"``, or ``"video:/path/to.mp4"``."""
    if name == "mock":
        return MockCameraSource(spec)
    if name == "webcam" or name.startswith("webcam:"):
        index = int(name.split(":", 1)[1]) if ":" in name else 0
        return WebcamSource(spec, index=index)
    if name.startswith("video:"):
        return VideoFileSource(spec, path=name.split(":", 1)[1])
    raise ValueError(f"unknown camera {name!r}; use 'mock', 'webcam[:index]' or 'video:<path>'")
