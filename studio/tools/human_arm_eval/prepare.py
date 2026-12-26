"""Clip -> raw frames that track.js and eval.js read. Give iPhone spatial recordings (.zip, with LiDAR truth) or videos (no truth).

  python tools/human_arm_eval/prepare.py OUT_DIR CLIP [CLIP ...]      # OUT_DIR/<name>.{json,rgba,depth}

Needs numpy, opencv-python, mcap, mcap-ros2-support. The files show people: keep OUT_DIR out of git.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live3d_eval"))
from prepare import read, rotation  # noqa: E402

FPS = 30  # a webcam's rate; the phone recorded 60
MAX_GAP = 20e6  # ns: a frame without depth and pose this close in time is left out
VIDEO_HEIGHT, VIDEO_SECONDS = 480, 15
WORLD_UP = np.array([0.0, 0.0, 1.0])  # ARKit aligns its world to gravity; the recorder writes it in the ROS convention, z up


def recording(clip, out):
    colour, depth, pose, k = read(clip, True)
    dk, pk = np.array(sorted(depth)), np.array(sorted(pose))
    frames, last = [], -np.inf
    for stamp, bgr in colour:
        d, p = dk[np.abs(dk - stamp).argmin()], pk[np.abs(pk - stamp).argmin()]
        if stamp - last < 0.9e9 / FPS or max(abs(d - stamp), abs(p - stamp)) > MAX_GAP:
            continue
        frames.append((stamp, bgr, depth[d], (rotation(pose[p][3:]).T @ WORLD_UP).tolist()))
        last = stamp
    np.stack([f[2] for f in frames]).astype("<f4").tofile(out.with_suffix(".depth"))
    return [f[:2] for f in frames], {"K": [k[0], k[2], k[5]], "up": [f[3] for f in frames]}


def video(clip, _out):
    cap, frames = cv2.VideoCapture(str(clip)), []
    fps = cap.get(cv2.CAP_PROP_FPS)
    while len(frames) < VIDEO_SECONDS * fps:
        ok, bgr = cap.read()
        if not ok:
            break
        w = round(bgr.shape[1] * VIDEO_HEIGHT / bgr.shape[0])
        frames.append((len(frames) * 1e9 / fps, cv2.resize(bgr, (w, VIDEO_HEIGHT), interpolation=cv2.INTER_AREA)))
    return frames, {}


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    folder = Path(sys.argv[1])
    folder.mkdir(parents=True, exist_ok=True)
    for clip in map(Path, sys.argv[2:]):
        name = f"{clip.parent.name}_{clip.stem}" if clip.suffix == ".zip" else clip.stem
        frames, extra = (recording if clip.suffix == ".zip" else video)(clip, folder / name)
        np.stack([cv2.cvtColor(b, cv2.COLOR_BGR2RGBA) for _, b in frames]).tofile(folder / f"{name}.rgba")
        h, w = frames[0][1].shape[:2]
        t = [(s - frames[0][0]) / 1e9 for s, _ in frames]
        (folder / f"{name}.json").write_text(json.dumps({"name": name, "n": len(frames), "w": w, "h": h, "t": t, **extra}))
        print(f"{name}: {len(frames)} frames of {w}x{h}, {t[-1]:.1f} s")


if __name__ == "__main__":
    main()
