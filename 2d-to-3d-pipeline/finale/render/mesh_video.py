"""Render the SOMA body mesh as video: a turntable (body alone) and an overlay on the source video.

Callers: finale/render/gemx_render.py, in the GEM-X env (cv2, numpy).
Input: vertices (T, V, 3) in the camera frame (x right, y down, z forward, metres) and triangle faces (F, 3).
Painter's algorithm: faces are drawn back to front, shaded by their normal, back faces are culled.
"""
import math
from pathlib import Path

import cv2
import numpy as np

LIGHT = np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8])  # from the camera, up-left
BASE = np.array([235, 170, 95], float)                                   # clear blue-cyan (BGR), easy to see


def _shade(normals: np.ndarray) -> np.ndarray:
    lam = np.clip(-(normals @ LIGHT), 0, 1)           # facing the camera and the light
    return (BASE[None] * (0.45 + 0.55 * lam[:, None])).clip(0, 255).astype(np.uint8)


def _draw(img: np.ndarray, P2: np.ndarray, depth: np.ndarray, F: np.ndarray, normals: np.ndarray,
          cull: np.ndarray, alpha_layer=None) -> None:
    keep = np.where(cull)[0]
    order = keep[np.argsort(-depth[keep])]            # far to near
    colors = _shade(normals[order])
    polys = P2[F[order]].astype(np.int32)
    target = img if alpha_layer is None else alpha_layer
    for poly, col in zip(polys, colors):
        cv2.fillConvexPoly(target, poly, col.tolist())


def turntable(V: np.ndarray, F: np.ndarray, out: Path, size: int = 640, fps: float = 30.0,
              seconds_per_turn: float = 8.0, scale: float | None = None) -> None:
    # Centre each frame on its own bounding box, and fit the body height to 80% of the frame.
    lo, hi = np.percentile(V, 0.5, axis=1), np.percentile(V, 99.5, axis=1)  # (T, 3)
    mid = (lo + hi) / 2
    if scale is None:
        height = float((hi[:, 1] - lo[:, 1]).max())
        scale = 0.8 * size / max(height, 1e-3)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    for t in range(len(V)):
        a = 2 * math.pi * t / (fps * seconds_per_turn)
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        X = (V[t] - mid[t]) @ R.T
        P2 = np.stack([size / 2 + X[:, 0] * scale, size / 2 + X[:, 1] * scale], axis=1)
        depth = X[:, 2]
        tri = X[F]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
        cull = normals[:, 2] < 0                      # facing the viewer (camera looks along +z after rotation)
        img = np.full((size, size, 3), 40, np.uint8)
        _draw(img, P2, depth[F].mean(axis=1), F, normals, cull)
        writer.write(img)
    writer.release()


def overlay(V: np.ndarray, F: np.ndarray, K: np.ndarray, source: Path, out: Path,
            out_fps: float = 30.0, alpha: float = 0.65) -> None:
    cap = cv2.VideoCapture(str(source))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    src_fps = cap.get(cv2.CAP_PROP_FPS) or out_fps
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), out_fps, (W, H))
    step = src_fps / out_fps
    for t in range(len(V)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * step)))
        ok, frame = cap.read()
        if not ok:
            break
        X = V[t]
        fx, fy, cx, cy = K[t, 0, 0], K[t, 1, 1], K[t, 0, 2], K[t, 1, 2]
        P2 = np.stack([fx * X[:, 0] / X[:, 2] + cx, fy * X[:, 1] / X[:, 2] + cy], axis=1)
        tri = X[F]
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.linalg.norm(normals, axis=1, keepdims=True) + 1e-9
        cull = normals[:, 2] < 0                      # facing the camera (camera looks along +z)
        layer = np.zeros_like(frame)
        _draw(frame, P2, X[F].mean(axis=1)[:, 2], F, normals, cull, alpha_layer=layer)
        mask = np.any(layer > 0, axis=2)
        frame[mask] = (alpha * layer[mask] + (1 - alpha) * frame[mask]).astype(np.uint8)
        writer.write(frame)
    cap.release()
    writer.release()
