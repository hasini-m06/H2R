"""Standalone MediaPipe pose worker. Runs inside its own env (~/envs/finale-pose), not the app env.

Usage: python pose_worker.py VIDEO MODEL.task OUT.npz [target_fps]
Writes: OUT.npz with positions (T, 33, 3) MediaPipe world landmarks in metres (hip-centred, y down),
        visibility (T, 33), and fps. Frames without a detected person are filled with NaN.
Imports only mediapipe, cv2 and numpy, so it can run in any env that has them.
"""
import sys

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mpt
from mediapipe.tasks.python import vision


def main(video: str, model: str, out: str, target_fps: float = 30.0) -> None:
    cap = cv2.VideoCapture(video)
    if not cap.isOpened():
        raise SystemExit(f"cannot open {video}")
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    stride = max(1, round(src_fps / target_fps))
    opts = vision.PoseLandmarkerOptions(
        base_options=mpt.BaseOptions(model_asset_path=model),
        running_mode=vision.RunningMode.VIDEO,
        num_poses=1,
    )
    positions, visibility, img2d = [], [], []
    n = 0
    with vision.PoseLandmarker.create_from_options(opts) as landmarker:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if n % stride == 0:
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
                ts_ms = int(1000 * n / src_fps)
                res = landmarker.detect_for_video(image, ts_ms)
                if res.pose_world_landmarks:
                    lm = res.pose_world_landmarks[0]
                    positions.append([[p.x, p.y, p.z] for p in lm])
                    visibility.append([p.visibility for p in lm])
                    img2d.append([[p.x, p.y] for p in res.pose_landmarks[0]])
                else:
                    positions.append([[np.nan] * 3] * 33)
                    visibility.append([0.0] * 33)
                    img2d.append([[np.nan] * 2] * 33)
            n += 1
    cap.release()
    fps = src_fps / stride
    np.savez(out, positions=np.array(positions, dtype=float),
             visibility=np.array(visibility, dtype=float), image=np.array(img2d, dtype=float),
             fps=np.float64(fps))
    print(f"frames={len(positions)} fps={fps:.2f} source_frames={n}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], a[2], float(a[3]) if len(a) > 3 else 30.0)
