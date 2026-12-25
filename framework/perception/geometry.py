"""Pinhole geometry: pixel + depth -> 3D point, and camera frame -> robot base frame.

Pure numpy, no cv2/torch. These are the two steps a live pick-place needs once a 2D
detector (e.g. YOLO) has given a pixel and a depth source has given metres at that pixel:
``deproject`` lifts the pixel to a 3D point in the camera frame, ``transform_to_base`` moves
it into the robot's base frame so an IK/scripted controller can reach for it.

Camera frame convention: OpenCV pinhole -- x right, y down, z forward (into the scene),
origin at the optical centre. NOTE: ARKit camera *poses* (e.g. McapSpatialSource.pose, from /tf)
may use a different axis convention. We never read poses here, but any real hand-eye
matrix fed to ``transform_to_base`` must account for that flip, or the base-frame point is
mirrored. Document the convention of whatever calibration you plug in.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """Pinhole intrinsics in pixels, for the resolution the depth/RGB are aligned to."""

    fx: float
    fy: float
    cx: float
    cy: float

    def scaled(self, sx: float, sy: float) -> "Intrinsics":
        """Intrinsics for an image resized by (sx, sy). Needed when RGB and depth differ in size
        (iPhone LiDAR depth is ~256x192 while RGB/K are full-res): resize one to the other and
        scale fx, fy, cx, cy by the same ratio, or every deprojected point is off by that factor."""
        return Intrinsics(self.fx * sx, self.fy * sy, self.cx * sx, self.cy * sy)


def deproject(u, v, depth, intrinsics: Intrinsics) -> np.ndarray:
    """Lift pixel(s) (u, v) with metric ``depth`` to 3D point(s) in the camera frame.

    ``x = (u - cx) * z / fx``, ``y = (v - cy) * z / fy``, ``z = depth`` (OpenCV convention).
    Scalars give an ``(3,)`` point; equal-length arrays give ``(N, 3)``.
    """
    u = np.asarray(u, dtype=np.float64)
    v = np.asarray(v, dtype=np.float64)
    z = np.asarray(depth, dtype=np.float64)
    x = (u - intrinsics.cx) * z / intrinsics.fx
    y = (v - intrinsics.cy) * z / intrinsics.fy
    return np.stack([x, y, z], axis=-1).astype(np.float64)


def transform_to_base(xyz_cam, T_cam_base: np.ndarray) -> np.ndarray:
    """Map camera-frame point(s) into the robot base frame: ``p_base = T_cam_base @ [p_cam, 1]``.

    ``T_cam_base`` is the 4x4 hand-eye matrix placing the camera in the base frame (rotation +
    translation). Identity means "camera frame == base frame", which is only right for a quick
    demo; a real robot needs a measured hand-eye calibration or the reach will be off.
    Accepts a single ``(3,)`` point or a batch ``(N, 3)``; returns the same shape.
    """
    T = np.asarray(T_cam_base, dtype=np.float64)
    if T.shape != (4, 4):
        raise ValueError(f"T_cam_base must be 4x4, got {T.shape}")
    p = np.asarray(xyz_cam, dtype=np.float64)
    single = p.ndim == 1
    p = np.atleast_2d(p)  # (N, 3)
    hom = np.concatenate([p, np.ones((p.shape[0], 1))], axis=1)  # (N, 4)
    out = (hom @ T.T)[:, :3]  # (N, 3)
    return out[0] if single else out


def identity_hand_eye() -> np.ndarray:
    """4x4 identity: camera frame treated as base frame. Replace with real calibration."""
    return np.eye(4, dtype=np.float64)
