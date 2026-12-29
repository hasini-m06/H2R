"""Side-by-side check video: source frames with the 2D detections (left) and the 3D skeleton (right).

Callers: manual use (python -m finale.render.check_video CLIP_MOCAP_DIR SOURCE.mp4 OUT.mp4).
Reads: mocap/pose_image.npz (2D, normalised), mocap/keypoints.npz (3D, Z up, metres).
Runs in the pose env (cv2, numpy).
"""
import sys

import cv2
import numpy as np

from finale.render.skeleton_video import BONES

MP_BONES = [(11, 13), (13, 15), (12, 14), (14, 16), (11, 12), (23, 24), (11, 23), (12, 24),
            (23, 25), (25, 27), (24, 26), (26, 28)]


def run(mocap_dir: str, source: str, out: str, size: int = 480) -> None:
    img = np.load(f"{mocap_dir}/pose_image.npz")["image"]        # (T, 33, 2)
    kin = np.load(f"{mocap_dir}/keypoints.npz")
    names = [str(n) for n in kin["names"]]; P = kin["positions"]; fps = float(kin["fps"])
    idx = {n: i for i, n in enumerate(names)}
    cap = cv2.VideoCapture(source)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(src_fps / fps))
    writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (size * 2, size))
    floor = min(P[:, idx[n], 2].min() for n in names if n.endswith("ankle"))
    n = 0; t = 0
    while t < len(img):
        ok, frame = cap.read()
        if not ok:
            break
        if n % stride == 0 and t < len(img):
            h, w = frame.shape[:2]
            left = cv2.resize(frame, (size, int(size * h / w)))
            left = cv2.resize(left, (size, size))
            for a, b in MP_BONES:
                pa, pb = img[t, a], img[t, b]
                if np.isnan(pa).any() or np.isnan(pb).any(): continue
                cv2.line(left, (int(pa[0] * size), int(pa[1] * size)), (int(pb[0] * size), int(pb[1] * size)), (126, 226, 126), 2)
            right = np.zeros((size, size, 3), np.uint8)
            pts = P[t] - P[t, idx["pelvis"]]
            az = 0.6
            x = pts[:, 0] * np.cos(az) - pts[:, 1] * np.sin(az)
            px = (size / 2 + x * size / 2.4).astype(int)
            py = (size * 0.8 - (P[t, :, 2] - floor) * size / 2.4).astype(int)
            for a, b in BONES:
                cv2.line(right, (px[idx[a]], py[idx[a]]), (px[idx[b]], py[idx[b]]), (240, 240, 240), 3, cv2.LINE_AA)
            for i in range(len(names)):
                cv2.circle(right, (px[i], py[i]), 4, (240, 240, 240), -1)
            cv2.putText(right, f"3D  {t / fps:4.2f}s", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 147), 1)
            writer.write(np.hstack([left, right]))
            t += 1
        n += 1
    writer.release()


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2], sys.argv[3])
