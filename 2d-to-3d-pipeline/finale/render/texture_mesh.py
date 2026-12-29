"""Map the person's video pixels onto the 3D SOMA body surface, face by face.

Callers: finale/render/gemx_render.py (GEM-X env: cv2, numpy).
Method: for each frame, rasterise a face-id map (painter's order, so the nearest face wins). A face's colour is the
source pixel at its projected centre, taken in every frame where the face is visible; the per-face median over the clip
is its colour. Faces never seen stay neutral grey, and coverage is reported, so the output does not claim more than the video shows.
"""
import math
from pathlib import Path

import cv2
import numpy as np

NEUTRAL = np.array([150, 150, 150], np.uint8)


def _project(X, K_t):
    fx, fy, cx, cy = K_t[0, 0], K_t[1, 1], K_t[0, 2], K_t[1, 2]
    return np.stack([fx * X[:, 0] / X[:, 2] + cx, fy * X[:, 1] / X[:, 2] + cy], axis=1)


def face_colours(V: np.ndarray, F: np.ndarray, K: np.ndarray, source: Path, out_fps: float = 30.0):
    """Returns (colours (F, 3) uint8 BGR, coverage fraction of faces that were seen at least once)."""
    cap = cv2.VideoCapture(str(source))
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    step = (cap.get(cv2.CAP_PROP_FPS) or out_fps) / out_fps
    samples = [[] for _ in range(len(F))]
    for t in range(len(V)):
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(t * step)))
        ok, frame = cap.read()
        if not ok:
            break
        X = V[t]
        P2 = _project(X, K[t])
        tri = X[F]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        keep = np.where(n[:, 2] < 0)[0]                     # facing the camera
        depth = tri.mean(axis=1)[:, 2]
        order = keep[np.argsort(-depth[keep])]              # far to near: nearest drawn last
        ids = np.zeros((H, W), np.int32)
        polys = P2[F[order]].astype(np.int32)
        for f, poly in zip(order, polys):
            cv2.fillConvexPoly(ids, poly, int(f) + 1)
        centres = P2[F].mean(axis=1)
        for f in np.unique(ids[ids > 0]) - 1:
            x, y = centres[f]
            xi, yi = int(round(x)), int(round(y))
            if 0 <= xi < W and 0 <= yi < H:
                samples[f].append(frame[yi, xi])
    cap.release()
    colours = np.tile(NEUTRAL, (len(F), 1)).astype(np.uint8)
    seen = 0
    for f, s in enumerate(samples):
        if s:
            colours[f] = np.median(np.array(s), axis=0).astype(np.uint8)
            seen += 1
    return colours, seen / len(F)


def turntable(V: np.ndarray, F: np.ndarray, colours: np.ndarray, out: Path, size: int = 640,
              fps: float = 30.0, seconds_per_turn: float = 8.0) -> None:
    lo, hi = np.percentile(V, 0.5, axis=1), np.percentile(V, 99.5, axis=1)
    mid = (lo + hi) / 2
    scale = 0.8 * size / max(float((hi[:, 1] - lo[:, 1]).max()), 1e-3)
    writer = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    light = np.array([0.3, -0.5, -0.8]) / np.linalg.norm([0.3, -0.5, -0.8])
    for t in range(len(V)):
        a = 2 * math.pi * t / (fps * seconds_per_turn)
        R = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
        X = (V[t] - mid[t]) @ R.T
        P2 = np.stack([size / 2 + X[:, 0] * scale, size / 2 + X[:, 1] * scale], axis=1)
        tri = X[F]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-9
        keep = np.where(n[:, 2] < 0)[0]
        order = keep[np.argsort(-tri.mean(axis=1)[keep, 2])]
        shade = np.clip(-(n @ light), 0, 1)
        img = np.full((size, size, 3), 40, np.uint8)
        polys = P2[F[order]].astype(np.int32)
        for f, poly in zip(order, polys):
            col = colours[f].astype(float) * (0.5 + 0.5 * shade[f])
            cv2.fillConvexPoly(img, poly, col.clip(0, 255).tolist())
        writer.write(img)
    writer.release()
