"""Real clip -> the trackers' landmarks per frame and, for an iPhone recording, where the LiDAR says the right arm is.

  python tools/desk_arm_eval/prepare.py OUT_DIR CLIP [CLIP ...]     # .zip (iPhone, with truth) or .webm (landmarks only)

Runs on the CPU, one process per clip. Needs the packages of ../live3d_eval/prepare.py --truth.
The clips show people: keep OUT_DIR out of git.

Truth: the LiDAR point at the tracker's own shoulder, elbow and wrist pixels, moved INSET behind the skin and turned upright
with the phone's tracked pose. So a wrong pixel is not counted as an error, and the LiDAR's own error is in the result.
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = ""
import cv2  # noqa: E402
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "live3d_eval"))
from prepare import read, rotation  # noqa: E402

STRIDE = 2  # 60 -> 30 fps, what a webcam gives
MODELS = Path(__file__).resolve().parents[2] / "web/assets/models"
JOINTS = {"l_shoulder": 11, "shoulder": 12, "elbow": 14, "wrist": 16}
INSET = {"l_shoulder": 0.05, "shoulder": 0.05, "elbow": 0.035, "wrist": 0.025}  # m from the skin to the joint, typical adult
MAX_GAP = 20e6  # ns between a picture and its depth or pose


def trackers():
    import mediapipe as mp  # noqa: PLC0415
    from mediapipe.tasks import python as tasks  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415

    base = lambda name: tasks.BaseOptions(model_asset_path=str(MODELS / name), delegate=tasks.BaseOptions.Delegate.CPU)  # noqa: E731
    pose = vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
        base_options=base("pose_landmarker_full.task"), running_mode=vision.RunningMode.VIDEO, num_poses=1))
    hand = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=base("hand_landmarker.task"), running_mode=vision.RunningMode.VIDEO, num_hands=2))
    flat = lambda points, *more: [[round(float(getattr(p, k)), 5) for k in ("x", "y", "z", *more)] for p in points]  # noqa: E731

    def track(bgr, ms):
        img = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        p, h = pose.detect_for_video(img, ms), hand.detect_for_video(img, ms)
        return {"image": [flat(x, "visibility") for x in p.pose_landmarks], "world": [flat(x, "visibility") for x in p.pose_world_landmarks],
                "hands": [flat(x) for x in h.hand_landmarks], "handsWorld": [flat(x) for x in h.hand_world_landmarks]}
    return track


def lidar(depth, k, image, pose):
    """{joint: [x, y, up] in metres}, only for joints inside the picture with a depth reading."""
    out, (h, w) = {}, depth.shape
    for name, i in JOINTS.items():
        u, v = image[i][0] * w, image[i][1] * h
        if not (3 < u < w - 4 and 3 < v < h - 4):
            continue
        patch = depth[int(v) - 1:int(v) + 2, int(u) - 1:int(u) + 2]
        patch = patch[patch > 0.1]
        if len(patch) < 5:
            continue
        ray = np.array([(u - k[2]) / k[0], (v - k[5]) / k[4], 1.0])
        p = ray * (np.median(patch) + INSET[name] / np.linalg.norm(ray))
        out[name] = [round(float(c), 4) for c in rotation(pose[3:]) @ p + np.array(pose[:3])]
    return out


def zipped(clip):
    colour, depth, pose, k = read(clip, True)
    dk, pk = np.array(sorted(depth)), np.array(sorted(pose))
    for stamp, bgr in colour[::STRIDE]:
        d, p = dk[np.abs(dk - stamp).argmin()], pk[np.abs(pk - stamp).argmin()]
        near = max(abs(d - stamp), abs(p - stamp)) <= MAX_GAP
        yield (stamp - colour[0][0]) / 1e9, cv2.resize(bgr, None, fx=2, fy=2), (depth[d], k, pose[p]) if near else None


def filmed(clip):
    video = cv2.VideoCapture(str(clip))
    fps, n = video.get(cv2.CAP_PROP_FPS), 0
    while True:
        ok, bgr = video.read()
        if not ok:
            return
        yield n / fps, bgr, None
        n += 1


def run(job):
    clip, out = job
    track, frames, size = trackers(), [], None
    for t, bgr, sensors in (zipped if clip.suffix == ".zip" else filmed)(clip):
        size = bgr.shape[1::-1]
        seen = track(bgr, int(t * 1000))
        truth = lidar(sensors[0], sensors[1], seen["image"][0], sensors[2]) if sensors and seen["image"] else None
        frames.append({"t": round(t, 4), **seen, "truth": truth})
    name = f"{clip.parent.name}_{clip.stem}" if clip.suffix == ".zip" else clip.stem
    (out / f"{name}.json").write_text(json.dumps({"w": size[0], "h": size[1], "frames": frames}))
    return f"{name}: {len(frames)} frames, {frames[-1]['t']:.0f} s"


def main():
    if len(sys.argv) < 3:
        raise SystemExit(__doc__)
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(6) as pool:
        for line in pool.map(run, [(Path(c), out) for c in sys.argv[2:]]):
            print(line, flush=True)


if __name__ == "__main__":
    main()
