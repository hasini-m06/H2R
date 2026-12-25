"""Depth + 3D-localization for the live perception loop.

A 2D detector (e.g. YOLO) gives a pixel; a DepthSource gives aligned metric depth there;
``deproject`` lifts it to a 3D camera-frame point; ``transform_to_base`` moves it into the
robot base frame for a scripted/IK controller. numpy-only at import time (cv2/lzfse lazy).
"""

from framework.perception.depth import (
    ArkitStreamSource,
    DepthFrame,
    DepthSource,
    McapSpatialSource,
    MockDepthSource,
)
from framework.perception.geometry import (
    Intrinsics,
    deproject,
    identity_hand_eye,
    transform_to_base,
)

__all__ = [
    "ArkitStreamSource",
    "DepthFrame",
    "DepthSource",
    "Intrinsics",
    "McapSpatialSource",
    "MockDepthSource",
    "deproject",
    "identity_hand_eye",
    "transform_to_base",
]
