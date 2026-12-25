"""Convert SO-101 Isaac Lab / MimicGen HDF5 demos to the LeRobot v2 layout Isaac-GR00T loads.

python so101_to_lerobot.py IN.hdf5 [IN2.hdf5 ...] OUT_DIR [--test N] [--units rad|deg]   -> OUT_DIR/train (and OUT_DIR/test)
python so101_to_lerobot.py --self-test
Runs in isaac62 (h5py, pyarrow, numpy; no pandas) plus ffmpeg. Then run so101_check.py for the stats.

state  = joint positions [5 arm, gripper]; action = joint position targets commanded at that step.
Units default to radians (sim native, what SO101-PickPlace-Bin-Joint-Teleop-v0 takes). --units deg writes real
LeRobot units (degrees, gripper 0..100; see so101_units.py). The choice is recorded in meta/info.json.
"""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import h5py
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from so101_units import UNITS, check_units, from_rad, to_rad

FPS, CHUNK, CAMERAS = 30, 1000, ("front", "wrist")
TASK = "Pick up the red cube and place it in the blue bin"
NAMES = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
DATA_PATH = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO_PATH = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


def demos(paths):
    """Yield every successful demo, in file then numeric demo order."""
    for path in paths:
        with h5py.File(path, "r") as f:
            for name in sorted(f["data"], key=lambda n: int(n.split("_")[-1])):
                if f["data"][name].attrs.get("success", False):
                    yield f"{path}:{name}", f["data"][name]


def clear_of(demo, keep_out, radius=0.001):
    """False if the demo starts its cube on an evaluated position (training must never include one)."""
    if not keep_out:
        return True
    xy = demo["obs/cube_pos"][0][:2]
    return bool(np.linalg.norm(np.asarray(keep_out) - xy, axis=1).min() > radius)


def write_video(path, frames):
    path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames.shape[1:3]
    subprocess.run(
        ["ffmpeg", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}", "-framerate", str(FPS),
         "-i", "-", "-c:v", "libx264", "-crf", "20", "-g", "30", "-pix_fmt", "yuv420p", str(path)],
        input=frames.tobytes(), check=True)


def state_action(demo):
    state = demo["obs/joint_pos"][:].astype(np.float32)
    if "obs/joint_pos_target" not in demo:
        raise ValueError("demo has no obs/joint_pos_target: record it with the current SO-101 env")
    target = demo["obs/joint_pos_target"][:].astype(np.float32)
    # obs[t] is read before action[t], so the target applied by action[t] shows up in obs[t+1]; hold at the end
    action = np.concatenate([target[1:], target[-1:]])
    if state.shape[1:] != (6,) or action.shape != state.shape or not np.isfinite([state, action]).all():
        raise ValueError(f"bad state/action: {state.shape} {action.shape}")
    return state, action


def write_split(episodes, out, units="rad"):
    """episodes: iterable of (source, demo) pairs."""
    (out / "meta").mkdir(parents=True)  # fails if it exists: stale stats are never recomputed by GR00T
    rows, total, shape = [], 0, None
    for i, (source, demo) in enumerate(episodes):
        state, action = (from_rad(x, units) for x in state_action(demo))
        n = len(state)
        for cam in CAMERAS:
            frames = demo[f"obs/{cam}"][:]
            if len(frames) != n or frames.dtype != np.uint8 or frames.mean() < 1:
                raise ValueError(f"{source}: bad {cam} frames")
            shape = list(frames.shape[1:])
            write_video(out / VIDEO_PATH.format(episode_chunk=i // CHUNK, episode_index=i,
                                                video_key=f"observation.images.{cam}"), frames)
        parquet = out / DATA_PATH.format(episode_chunk=i // CHUNK, episode_index=i)
        parquet.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.table({
            "observation.state": pa.array(list(state), pa.list_(pa.float32())),
            "action": pa.array(list(action), pa.list_(pa.float32())),
            "timestamp": pa.array(np.arange(n) / FPS, pa.float32()),
            "frame_index": np.arange(n), "episode_index": np.full(n, i), "index": np.arange(total, total + n),
            "task_index": np.zeros(n, np.int64),
        }), parquet)
        rows.append({"episode_index": i, "tasks": [TASK], "length": n, "source": source})
        total += n
        print(f"{out.name} episode {i}: {n} steps <- {source}", flush=True)
    if not rows:
        raise ValueError(f"no episodes for {out}")

    def feature(dtype, shape, **kw):
        return {"dtype": dtype, "shape": shape, **kw}

    info = {
        "codebase_version": "v2.1", "robot_type": "so101_follower", "source": "Isaac Sim + MimicGen",
        "units": units, "fps": FPS, "total_episodes": len(rows), "total_frames": total, "total_tasks": 1,
        "total_videos": 2 * len(rows), "total_chunks": (len(rows) - 1) // CHUNK + 1, "chunks_size": CHUNK,
        "splits": {"train": f"0:{len(rows)}"}, "data_path": DATA_PATH, "video_path": VIDEO_PATH,
        "features": {
            **{k: feature("float32", [6], names=[f"{j}.pos" for j in NAMES]) for k in ("observation.state", "action")},
            **{f"observation.images.{c}": feature("video", shape, names=["height", "width", "channels"])
               for c in CAMERAS},
            "timestamp": feature("float32", [1]),
            **{k: feature("int64", [1]) for k in ("frame_index", "episode_index", "index", "task_index")},
        },
    }
    slices = {"single_arm": {"start": 0, "end": 5}, "gripper": {"start": 5, "end": 6}}
    modality = {"state": slices, "action": slices,
                "video": {c: {"original_key": f"observation.images.{c}"} for c in CAMERAS},
                "annotation": {"human.task_description": {"original_key": "task_index"}}}
    (out / "meta/info.json").write_text(json.dumps(info, indent=2))
    (out / "meta/modality.json").write_text(json.dumps(modality, indent=2))
    (out / "meta/tasks.jsonl").write_text(json.dumps({"task_index": 0, "task": TASK}) + "\n")
    (out / "meta/episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def convert(inputs, out, n_test=0, units="rad", keep_out=()):
    from itertools import islice

    def kept():
        return ((source, demo) for source, demo in demos(inputs) if clear_of(demo, keep_out))

    total = sum(1 for _ in kept())
    if total <= n_test:
        raise ValueError(f"{total} successful demos, cannot hold out {n_test}")
    write_split(islice(kept(), total - n_test), Path(out) / "train", units)
    if n_test:
        write_split(islice(kept(), total - n_test, None), Path(out) / "test", units)
    return total


def self_test():
    n = 8
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        target = np.arange(n * 6, dtype=np.float32).reshape(n, 6) / 100
        with h5py.File(tmp / "in.hdf5", "w") as f:
            for name, ok in (("demo_10", True), ("demo_2", True), ("demo_3", False)):
                g = f.create_group(f"data/{name}")
                g.attrs["success"] = ok
                g["obs/joint_pos"], g["obs/joint_pos_target"] = target + 0.5, target
                g["obs/cube_pos"] = np.full((n, 3), 0.01 * int(name[5:]), np.float32)  # demo_2 at 2 cm
                for cam in CAMERAS:
                    g[f"obs/{cam}"] = np.full((n, 48, 64, 3), 128, np.uint8)
        assert convert([tmp / "in.hdf5"], tmp / "out", n_test=1) == 2
        eps = json.loads((tmp / "out/train/meta/episodes.jsonl").read_text())
        assert eps["source"].endswith(":demo_2") and eps["length"] == n  # numeric order, failure skipped
        t = pq.read_table(tmp / "out/test" / DATA_PATH.format(episode_chunk=0, episode_index=0))
        action, state = np.array(t["action"].to_pylist()), np.array(t["observation.state"].to_pylist())
        assert np.array_equal(action[:-1], target[1:]) and np.array_equal(action[-1], target[-1])
        assert np.array_equal(state, target + 0.5)
        video = tmp / "out/train" / VIDEO_PATH.format(episode_chunk=0, episode_index=0,
                                                       video_key="observation.images.wrist")
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"],
                             capture_output=True, check=True).stdout
        assert len(raw) == n * 48 * 64 * 3
        check_units(tmp / "out/train", "rad")
        assert convert([tmp / "in.hdf5"], tmp / "kept", keep_out=[[0.02, 0.0205]]) == 1  # demo_2 dropped
        convert([tmp / "in.hdf5"], tmp / "deg", units="deg")
        check_units(tmp / "deg/train", "deg")
        t = pq.read_table(tmp / "deg/train" / DATA_PATH.format(episode_chunk=0, episode_index=0))
        assert np.allclose(to_rad(t["observation.state"].to_pylist(), "deg"), target + 0.5, atol=1e-6)
    print("self-test OK")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("paths", nargs="*", help="IN.hdf5 [...] OUT_DIR")
    p.add_argument("--test", type=int, default=0, help="hold out the last N successful demos")
    p.add_argument("--units", choices=UNITS, default="rad", help="unit of the written state/action")
    p.add_argument("--keep-out", help="JSON list of cube [x, y]: skip demos starting within 1 mm of one")
    p.add_argument("--self-test", action="store_true")
    a = p.parse_args()
    if a.self_test:
        self_test()
    elif len(a.paths) < 2:
        p.error("need IN.hdf5 [...] OUT_DIR")
    else:
        keep_out = json.loads(Path(a.keep_out).read_text()) if a.keep_out else ()
        print("successful demos:", convert(a.paths[:-1], a.paths[-1], a.test, a.units, keep_out))
