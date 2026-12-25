"""iPhone spatial recording (zip with recording.mcap) -> a .webm the Studio can open, and optionally the LiDAR truth.

  python tools/live3d_eval/prepare.py CLIP.zip OUT_DIR            # OUT_DIR/<folder>_<clip>.webm
  python tools/live3d_eval/prepare.py CLIP.zip OUT_DIR --truth    # also what eval.js needs (15 fps)

Needs numpy, opencv-python, mcap, mcap-ros2-support; --truth also needs mediapipe.
The recordings show people: keep OUT_DIR out of git.
"""
import argparse
import json
import tempfile
import zipfile
from pathlib import Path

import cv2
import numpy as np
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

COLOR, DEPTH, INFO, TF = "/camera/color/image/compressed", "/camera/depth/image_rect", "/camera/color/camera_info", "/tf"
STRIDE = 4  # 60 -> 15 fps for the truth files
MAX_GAP = 20e6  # ns: a frame without depth and pose this close in time is left out
MIN_FLAT = 0.7  # share of points around the objects that must lie on the fitted table
MODEL = Path(__file__).resolve().parents[2] / "web/assets/models/hand_landmarker.task"


def read(clip, want_truth):
    colour, depth, pose, k = [], {}, {}, None
    with tempfile.TemporaryDirectory() as tmp, zipfile.ZipFile(clip) as z:
        name = next(n for n in z.namelist() if n.endswith(".mcap"))
        with open(z.extract(name, tmp), "rb") as f:
            topics = [COLOR, INFO, DEPTH, TF] if want_truth else [COLOR]
            for _, ch, _, m in make_reader(f, decoder_factories=[DecoderFactory()]).iter_decoded_messages(topics=topics):
                if ch.topic == INFO:
                    k = m.k
                elif ch.topic == TF:
                    for q in m.transforms:
                        t, r = q.transform.translation, q.transform.rotation
                        pose[q.header.stamp.sec * 10**9 + q.header.stamp.nanosec] = (t.x, t.y, t.z, r.x, r.y, r.z, r.w)
                else:
                    stamp = m.header.stamp.sec * 10**9 + m.header.stamp.nanosec
                    if ch.topic == COLOR:
                        colour.append((stamp, cv2.imdecode(np.frombuffer(bytes(m.data), np.uint8), cv2.IMREAD_COLOR)))
                    else:
                        depth[stamp] = np.frombuffer(bytes(m.data), np.float32).reshape(m.height, m.width)
    return colour, depth, pose, k


def rotation(q):
    x, y, z, w = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def table_plane(bgr, d, f, cx, cy):
    """Table under the coloured objects of the first frame: origin, image-right, image-down and up axes (camera frame)."""
    h, w = d.shape
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    pts = np.stack([(u - cx) * d / f, (v - cy) * d / f, d], -1)
    hue, sat, val = cv2.split(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV))
    paper = (sat > 110) & (val > 150) & (((hue > 19) & (hue < 40)) | ((hue > 88) & (hue < 100)) | (hue > 172)) & (d > 0.1) & (d < 1.6)
    c = np.median(pts[paper], 0)
    near = pts[(np.linalg.norm(pts - c, axis=-1) < 0.35) & (d > 0.1)]
    rng, best = np.random.default_rng(0), (0, None, None)
    for _ in range(400):
        a, b, e = near[rng.choice(len(near), 3, False)]
        n = np.cross(b - a, e - a)
        if np.linalg.norm(n) < 1e-4:
            continue
        n /= np.linalg.norm(n)
        score = (np.abs((near - a) @ n) < 0.005).sum()
        if score > best[0]:
            best = (score, n, a)
    inliers = near[np.abs((near - best[2]) @ best[1]) < 0.006]
    o = inliers.mean(0)
    n = np.linalg.svd(inliers - o, full_matrices=False)[2][2]
    n = -n if n @ o > 0 else n
    r = np.array([1.0, 0, 0]) - n[0] * n
    r /= np.linalg.norm(r)
    down = np.cross(r, n)
    down = -down if down[1] < 0 else down
    return c - (c - o) @ n * n, r, down, n, best[0] / len(near)


def truth(colour, depth, pose, k, out, name):
    import mediapipe as mp  # noqa: PLC0415
    from mediapipe.tasks import python as tasks  # noqa: PLC0415
    from mediapipe.tasks.python import vision  # noqa: PLC0415

    f, cx, cy = k[0], k[2], k[5]
    dk, pk = np.array(sorted(depth)), np.array(sorted(pose))
    frames = [x for x in colour[::STRIDE] if max(np.abs(dk - x[0]).min(), np.abs(pk - x[0]).min()) <= MAX_GAP]
    if len(frames) < len(colour[::STRIDE]):
        print(f"{name}: {len(colour[::STRIDE]) - len(frames)} frames left out, no depth or pose within {MAX_GAP / 1e6:.0f} ms")
    if not frames:
        raise SystemExit(f"{name}: no frame has depth and pose")
    near = lambda keys, s: keys[np.abs(keys - s).argmin()]  # noqa: E731
    d = np.stack([depth[near(dk, s)] for s, _ in frames])
    poses = np.array([pose[near(pk, s)] for s, _ in frames])
    t = [(s - frames[0][0]) / 1e9 for s, _ in frames]
    hands = vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
        base_options=tasks.BaseOptions(model_asset_path=str(MODEL)), running_mode=vision.RunningMode.VIDEO, num_hands=2))
    found = []
    for i, (_, bgr) in enumerate(frames):
        rgb = cv2.cvtColor(cv2.resize(bgr, None, fx=2, fy=2), cv2.COLOR_BGR2RGB)
        r = hands.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(t[i] * 1000) + i)
        found.append([{"landmarks": [[p.x, p.y] for p in a], "world": [[p.x, p.y, p.z] for p in b]}
                      for a, b in zip(r.hand_landmarks, r.hand_world_landmarks)])
    o, right, down, up, flat = table_plane(frames[0][1], d[0], f, cx, cy)
    h, w = d[0].shape
    np.stack([cv2.cvtColor(b, cv2.COLOR_BGR2RGBA) for _, b in frames]).tofile(out / f"{name}.rgba")
    d.astype("<f4").tofile(out / f"{name}.depth")
    shift = np.linalg.norm(poses[:, :3] - poses[0, :3], axis=1).max()
    first = rotation(poses[0, 3:])
    turn = max(np.degrees(np.arccos(np.clip((np.trace(first.T @ rotation(p[3:])) - 1) / 2, -1, 1))) for p in poses)
    # Height the LiDAR gives, frame by frame, to pixels that lay on the table at the start: the sensor's own drift.
    u, v = np.meshgrid(np.arange(w), np.arange(h))
    ray = np.stack([(u - cx) / f, (v - cy) / f, np.ones((h, w))], -1)
    start = ray * d[0][..., None]
    table = (np.abs((start - o) @ up) < 0.01) & (np.linalg.norm(start - o, axis=-1) < 0.3)
    drift = [float(np.median((ray[table] * z[table][:, None] - o) @ up)) for z in d]
    good = np.mean(np.abs(drift) < 0.02)
    if flat < MIN_FLAT or good < 0.9:
        print(f"{name}: WARNING, LiDAR not trustworthy: {flat:.0%} of points on the fitted table, table within 2 cm in {good:.0%} of frames")
    (out / f"{name}.json").write_text(json.dumps({
        "n": len(frames), "w": w, "h": h, "K": [f, cx, cy], "t": t, "hands": found, "camera_moved_m": float(shift), "camera_turned_deg": float(turn),
        "table_inliers": float(flat), "table_drift_m": drift,
        "plane": {"o": o.tolist(), "r": right.tolist(), "w": down.tolist(), "n": up.tolist()}}))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("clip", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--truth", action="store_true")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    name = f"{a.clip.parent.name}_{a.clip.stem}"
    colour, depth, pose, k = read(a.clip, a.truth)
    h, w = colour[0][1].shape[:2]
    fps = (len(colour) - 1) / ((colour[-1][0] - colour[0][0]) / 1e9)
    video = cv2.VideoWriter(str(a.out / f"{name}.webm"), cv2.VideoWriter_fourcc(*"VP80"), fps, (w * 2, h * 2))
    if not video.isOpened():
        raise SystemExit("this OpenCV build cannot write VP8 .webm files")
    for _, bgr in colour:
        video.write(cv2.resize(bgr, None, fx=2, fy=2))
    video.release()
    if a.truth:
        truth(colour, depth, pose, k, a.out, name)
    print(f"{name}: {len(colour)} frames, {fps:.0f} fps -> {a.out / (name + '.webm')}")


if __name__ == "__main__":
    main()
