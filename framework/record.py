"""Record successful scripted pick-places as a LeRobot v2.1 dataset (``pickplace --record DIR``).

One episode per cube. state and action are [x, y, z (m, arm base frame), gripper (1 open, 0 closed)]; action is
what was commanded. state xyz is measured only if the driver also has ``read_xyz()``, else it is the previous
command. Nothing is written until the episode is confirmed. Needs pyarrow and ffmpeg. One writer per DIR.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import threading
import time
from pathlib import Path

import numpy as np

EVERY, DT = 5, 0.02  # one row per EVERY waypoints of DT seconds (pickplace.DT)
FPS = round(1 / (EVERY * DT))
MIN_FRAMES = 16  # new_arm.HORIZON
CAMERA = "observation.images.front"
DATA = "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
VIDEO = "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"


class LatestFrame:
    """Drains a CameraSource in a thread, so a recorded frame is current and not one buffered a while ago."""

    def __init__(self, cam, max_age_s: float = 0.5):
        self.cam, self.max_age_s = cam, max_age_s
        self._new, self._frame, self._n, self._t, self._error, self._done = threading.Condition(), None, 0, 0.0, None, False
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def _loop(self):
        try:
            while not self._done:
                frame = self.cam.read()
                with self._new:
                    self._frame, self._n, self._t = frame, self._n + 1, time.monotonic()
                    self._new.notify_all()
                time.sleep(0.001)  # a source that does not block must not spin
        except Exception as e:  # re-raised in the caller's thread
            with self._new:
                self._error = e
                self._new.notify_all()

    def read(self):
        """Wait for the next new frame."""
        with self._new:
            n = self._n
            self._new.wait_for(lambda: self._n > n or self._error, timeout=2.0)
            if self._error or self._n == n:
                raise RuntimeError(f"camera stopped delivering frames: {self._error}")
            return self._frame.copy()

    def latest(self):
        with self._new:
            if self._n == 0:
                self._new.wait_for(lambda: self._n or self._error, timeout=2.0)
            if self._error or self._n == 0 or time.monotonic() - self._t > self.max_age_s:
                raise RuntimeError(f"camera stopped delivering frames: {self._error}")
            return self._frame.copy()

    def close(self):
        self._done = True
        self._thread.join(timeout=2.0)
        self.cam.close()


class Recorder:
    def __init__(self, root, size, confirm, grab=None):
        """``size`` is (width, height); ``confirm(colour) -> bool`` asks a person; ``grab()`` returns RGB."""
        import pyarrow  # noqa: F401, PLC0415  (fail before the arm moves)

        if not shutil.which("ffmpeg"):
            raise RuntimeError("--record needs ffmpeg on PATH")
        self.root, self.size, self.confirm, self.grab = Path(root), tuple(size), confirm, grab
        self.read_xyz = None  # set from the driver by pickplace.run
        self.grip, self.rows = 1.0, None
        self.episodes, self.tasks = [], []
        info = self.root / "meta/info.json"
        if info.exists():
            old = json.loads(info.read_text())
            shape = old.get("features", {}).get(CAMERA, {}).get("shape")
            if old.get("source") != "scripted pickplace" or old.get("fps") != FPS or shape != [size[1], size[0], 3]:
                raise RuntimeError(f"{self.root} holds a different dataset or camera size; record into a new folder")
            self.state_source = old["state_source"]
            self.episodes = _jsonl(self.root / "meta/episodes.jsonl")
            self.tasks = [t["task"] for t in _jsonl(self.root / "meta/tasks.jsonl")]
        elif self.root.exists() and any(self.root.iterdir()):
            raise RuntimeError(f"{self.root} is not empty and not a recording; record into a new folder")
        else:
            self.state_source = None

    def start(self, colour, read_xyz=None):
        source = "measured xyz" if read_xyz else "commanded (NOT measured)"
        if self.state_source not in (None, source):
            raise RuntimeError(f"dataset state is {self.state_source!r}, this driver gives {source!r}; use a new folder")
        self.state_source, self.read_xyz = source, read_xyz
        self.task, self.rows = f"put the {colour} cube on the {colour} target", []

    def observe(self, commanded_xyz):
        xyz = self.read_xyz() if self.read_xyz else commanded_xyz
        state = np.array([*xyz, self.grip], np.float32)
        if state.shape != (4,) or not np.isfinite(state).all():
            raise RuntimeError(f"bad state from read_xyz(): {state}")
        self._obs = (self.grab(), state, time.monotonic())

    def act(self, commanded_xyz):
        self.rows.append((*self._obs, np.array([*commanded_xyz, self.grip], np.float32)))

    def finish(self, success: bool, log=print) -> bool:
        rows, self.rows = self.rows, None
        if not success:
            log("episode discarded: success not confirmed")
            return False
        if len(rows) < MIN_FRAMES:
            log(f"episode discarded: only {len(rows)} frames")
            return False
        period = (rows[-1][2] - rows[0][2]) / (len(rows) - 1)
        if period > 1.2 / FPS:  # timestamps would lie about the motion's speed
            log(f"episode discarded: recorded at {1 / period:.1f} fps, not {FPS}; the driver calls are too slow")
            return False
        self._save(rows)
        log(f"episode {len(self.episodes) - 1} saved: {len(rows)} frames")
        return True

    def _save(self, rows):
        import pyarrow as pa  # noqa: PLC0415
        import pyarrow.parquet as pq  # noqa: PLC0415

        i, n = len(self.episodes), len(rows)
        total = sum(e["length"] for e in self.episodes)
        frames, states, _, actions = zip(*rows)
        width, height = self.size
        if any(f.shape != (height, width, 3) for f in frames):
            raise RuntimeError(f"camera frames are not {width}x{height} RGB")
        video = self.root / VIDEO.format(episode_chunk=i // 1000, episode_index=i, video_key=CAMERA)
        video.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
             "-framerate", str(FPS), "-i", "-", "-c:v", "libx264", "-crf", "20", "-g", "30", "-pix_fmt", "yuv420p",
             str(video)], input=np.stack(frames).astype(np.uint8).tobytes(), check=True)
        parquet = self.root / DATA.format(episode_chunk=i // 1000, episode_index=i)
        parquet.parent.mkdir(parents=True, exist_ok=True)
        if self.task not in self.tasks:
            self.tasks.append(self.task)
        pq.write_table(pa.table({
            "observation.state": pa.array(list(states), pa.list_(pa.float32())),
            "action": pa.array(list(actions), pa.list_(pa.float32())),
            "timestamp": pa.array(np.arange(n) / FPS, pa.float32()),
            "frame_index": np.arange(n), "episode_index": np.full(n, i), "index": np.arange(total, total + n),
            "task_index": np.full(n, self.tasks.index(self.task)),
        }), parquet)
        self.episodes.append({"episode_index": i, "tasks": [self.task], "length": n})

        def feature(dtype, shape, **kw):
            return {"dtype": dtype, "shape": shape, **kw}

        info = {
            "codebase_version": "v2.1", "robot_type": "scripted_cartesian_arm", "source": "scripted pickplace",
            "units": "metres in the arm base frame; gripper 1 open, 0 closed", "state_source": self.state_source,
            "fps": FPS, "total_episodes": i + 1, "total_frames": total + n, "total_tasks": len(self.tasks),
            "total_videos": i + 1, "total_chunks": i // 1000 + 1, "chunks_size": 1000,
            "splits": {"train": f"0:{i + 1}"}, "data_path": DATA, "video_path": VIDEO,
            "features": {
                **{k: feature("float32", [4], names=["x", "y", "z", "gripper"])
                   for k in ("observation.state", "action")},
                CAMERA: feature("video", [height, width, 3], names=["height", "width", "channels"]),
                "timestamp": feature("float32", [1]),
                **{k: feature("int64", [1]) for k in ("frame_index", "episode_index", "index", "task_index")},
            },
        }
        _write(self.root / "meta/tasks.jsonl",
               "".join(json.dumps({"task_index": j, "task": t}) + "\n" for j, t in enumerate(self.tasks)))
        _write(self.root / "meta/episodes.jsonl", "".join(json.dumps(e) + "\n" for e in self.episodes))
        _write(self.root / "meta/info.json", json.dumps(info, indent=2))


def _jsonl(path):
    return [json.loads(x) for x in path.read_text().splitlines() if x]


def _write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(text)
    tmp.replace(path)


def rows_for(seconds: float) -> int:
    return max(1, math.ceil(seconds * FPS))
