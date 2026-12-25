"""Optional live display. If OpenCV + a display are present, show the frame with an overlay; else no-op.

``make_viewer()`` returns a callable ``viewer(frame_rgb, text_lines)`` that never raises in the loop: any
OpenCV / display failure downgrades to headless logging so a missing display can't crash the runtime.
"""

from __future__ import annotations

import os


class _HeadlessViewer:
    """Logs occasionally instead of drawing. Used when OpenCV or a display is unavailable."""

    def __init__(self):
        self._n = 0

    def __call__(self, frame_rgb, text_lines) -> None:
        if self._n % 20 == 0:  # don't spam
            print("[viewer:headless] " + " | ".join(text_lines))
        self._n += 1

    def close(self) -> None:
        pass


class _CvViewer:
    def __init__(self, cv2, window: str):
        self._cv2 = cv2
        self._window = window
        cv2.namedWindow(window, cv2.WINDOW_NORMAL)

    def __call__(self, frame_rgb, text_lines) -> None:
        cv2 = self._cv2
        bgr = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR)
        y = 20
        for line in text_lines:
            cv2.putText(bgr, line, (8, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)
            y += 22
        cv2.imshow(self._window, bgr)
        cv2.waitKey(1)  # required or nothing renders

    def close(self) -> None:
        try:
            self._cv2.destroyWindow(self._window)
        except Exception:
            pass


def make_viewer(window: str = "code-red-vortex live"):
    """Return a viewer callable; headless no-op if OpenCV or a display is missing."""
    if not os.environ.get("DISPLAY") and os.name != "nt":
        return _HeadlessViewer()
    try:
        import cv2  # noqa: PLC0415
        v = _CvViewer(cv2, window)
        # probe once so a broken display downgrades now, not mid-loop
        import numpy as np
        v(np.zeros((16, 16, 3), np.uint8), [])
        return v
    except Exception as e:  # cv2 missing, or cv2.error with no display
        print(f"[viewer] display unavailable ({e.__class__.__name__}), running headless")
        return _HeadlessViewer()
