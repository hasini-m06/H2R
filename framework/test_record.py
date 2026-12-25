"""Recording on a mock arm and synthetic images. Needs pyarrow (absent from some envs: skipped there)."""

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

from framework.pickplace import MockArm, run
from framework.record import FPS, LatestFrame, Recorder
from framework.runtime.camera import MockCameraSource
from framework.test_pickplace import CUBES, PAPERS, RGB, calib, knowledge, scene

pq = pytest.importorskip("pyarrow.parquet")
pytest.importorskip("cv2")
if not shutil.which("ffmpeg"):
    pytest.skip("no ffmpeg", allow_module_level=True)
quiet = lambda *_: None  # noqa: E731


def record(root, confirm, arm=None):
    rec = Recorder(root, (640, 480), confirm, scene)
    run(scene, calib(), knowledge(), arm or MockArm(), live=True, sleep=quiet, log=quiet, rec=rec)
    return rec


def test_only_confirmed_episodes_are_kept_and_reruns_append(tmp_path):
    root = tmp_path / "data"
    record(root, lambda colour: False)
    assert not root.exists()
    record(root, lambda colour: colour != "blue")
    record(root, lambda colour: colour == "blue")
    info = json.loads((root / "meta/info.json").read_text())
    assert info["total_episodes"] == 3 and info["total_tasks"] == 3 and "NOT measured" in info["state_source"]
    total = 0
    for i in range(3):
        t = pq.read_table(root / f"data/chunk-000/episode_{i:06d}.parquet").to_pydict()
        state, action = np.array(t["observation.state"]), np.array(t["action"])
        assert np.allclose(state[1:], action[:-1])  # state is the previous command
        assert state[0, 3] == 1 and action[:, 3].min() == 0 and action[-1, 3] == 1
        assert np.allclose(np.diff(t["timestamp"]), 1 / FPS) and t["index"][0] == total
        total += len(state)
    assert info["total_frames"] == total

    sys.path.append(str(Path(__file__).resolve().parents[1] / "isaac/groot"))
    from new_arm import layout

    modality, cameras, reps = layout(info)
    assert modality["action"] == {"single_arm": {"start": 0, "end": 3}, "gripper": {"start": 3, "end": 4}}
    assert cameras == {"front": (480, 640)} and reps == {"single_arm": "RELATIVE", "gripper": "ABSOLUTE"}
    with pytest.raises(RuntimeError, match="new folder"):
        Recorder(root, (320, 240), None)


def test_measured_xyz_and_slow_driver(tmp_path):
    class Measured(MockArm):
        def read_xyz(self):
            return (0.3, 0.0, 0.1)

    record(tmp_path / "m", lambda _: True, Measured())
    t = pq.read_table(tmp_path / "m/data/chunk-000/episode_000000.parquet").to_pydict()
    assert np.allclose(np.array(t["observation.state"])[:, :3], (0.3, 0.0, 0.1))
    rec = Recorder(tmp_path / "s", (640, 480), None, scene)
    rec.start("red")
    rec.rows = [(scene(), np.zeros(4), i * 0.5, np.zeros(4)) for i in range(20)]
    assert not rec.finish(True, quiet) and not (tmp_path / "s").exists()


def test_latest_frame_reports_a_dead_camera():
    cam = LatestFrame(MockCameraSource(height=64, width=64))
    assert cam.read().shape == cam.latest().shape == (64, 64, 3)
    cam.close()

    class Dead(MockCameraSource):
        def read(self):
            raise OSError("unplugged")

    with pytest.raises(RuntimeError, match="unplugged"):
        LatestFrame(Dead()).latest()


def test_camera_confirms_cubes_seen_on_their_targets(tmp_path):
    def placed(n):  # the first n cubes moved to their target positions, no paper to merge with
        img = np.full((480, 640, 3), 150, np.uint8)
        for i, colour in enumerate(("red", "blue", "yellow")):
            u, v = (PAPERS if i < n else CUBES)[colour]
            img[v - 20:v + 20, u - 20:u + 20] = RGB[colour]
        return img

    frames = iter([scene(), placed(1), placed(1), placed(2), placed(2), placed(3)])  # detect/verify per cube
    rec = Recorder(tmp_path / "d", (640, 480), lambda _: pytest.fail("operator asked"), scene)
    run(lambda: next(frames), calib(), knowledge(), MockArm(), live=True, sleep=quiet, log=quiet, rec=rec)
    assert len(rec.episodes) == 3
