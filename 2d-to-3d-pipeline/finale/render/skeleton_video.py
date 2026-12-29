"""Render a keypoints.npz skeleton to an MP4, slowly orbiting the vertical axis.

Callers: manual use (python -m finale.render.skeleton_video CLIP_MOCAP_DIR OUT.mp4).
Runs in the pose env (needs cv2 and numpy only).
"""
import sys

import cv2
import numpy as np

BONES = [("pelvis", "torso"), ("pelvis", "l_knee"), ("l_knee", "l_ankle"), ("pelvis", "r_knee"),
         ("r_knee", "r_ankle"), ("torso", "l_elbow"), ("l_elbow", "l_wrist"), ("torso", "r_elbow"),
         ("r_elbow", "r_wrist")]


def render(npz: str, out: str, size: int = 640, seconds_per_turn: float = 8.0) -> None:
    d = np.load(npz)
    names = [str(n) for n in d["names"]]
    P = d["positions"]                       # (T, K, 3), Z up, metres
    fps = float(d["fps"])
    idx = {n: i for i, n in enumerate(names)}
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (size, size))
    scale = size / 2.4                       # px per metre, about 2.4 m of height fits
    # Floor is the lowest ankle over the whole clip, in absolute height.
    floor = min(P[:, idx[n], 2].min() for n in names if n.endswith("ankle"))
    for t in range(len(P)):
        az = 2 * np.pi * t / (fps * seconds_per_turn)
        pts = P[t] - P[t, idx["pelvis"]]
        x = pts[:, 0] * np.cos(az) - pts[:, 1] * np.sin(az)
        z = pts[:, 2]
        px = (size / 2 + x * scale).astype(int)
        py = (size * 0.8 - (P[t, :, 2] - floor) * scale).astype(int)
        img = np.zeros((size, size, 3), np.uint8)
        cv2.line(img, (20, int(size * 0.8)), (size - 20, int(size * 0.8)), (60, 60, 60), 1)
        for a, b in BONES:
            cv2.line(img, (px[idx[a]], py[idx[a]]), (px[idx[b]], py[idx[b]]), (240, 240, 240), 3, cv2.LINE_AA)
        for i in range(len(names)):
            cv2.circle(img, (px[i], py[i]), 4, (122, 226, 126) if names[i] == "pelvis" else (240, 240, 240), -1)
        cv2.putText(img, f"{t / fps:5.2f}s", (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 147), 1)
        writer.write(img)
    writer.release()


if __name__ == "__main__":
    render(sys.argv[1], sys.argv[2])
