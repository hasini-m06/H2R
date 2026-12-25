"""Scripted pick-place on synthetic images and a mock arm."""

import json
import threading
import time

import numpy as np
import pytest

from framework.perception.tabletop import KNOWLEDGE, Calibration, detect, main as calibrate
from framework.pickplace import DT, MockArm, Stopped, execute, run

pytest.importorskip("cv2")

# 640x480 image, 1 px = 1 mm: table x = 0.10 + v/1000, table y = 0.32 - u/1000
PIXELS = [(40, 40), (600, 40), (600, 440), (40, 440), (320, 240)]
TABLE = [(0.10 + v / 1000, 0.32 - u / 1000) for u, v in PIXELS]
RGB = {"red": (170, 25, 50), "blue": (80, 190, 230), "yellow": (250, 190, 10), "lime": (180, 240, 80)}
CUBES = {"red": (100, 100), "blue": (200, 100), "yellow": (300, 100), "lime": (400, 100)}
PAPERS = {"red": (100, 330), "blue": (220, 330), "yellow": (340, 330), "lime": (460, 330)}


def knowledge(**over):
    k = json.loads(KNOWLEDGE.read_text())
    k.update(table_z_m=0.0, home_xyz_m=[0.2, 0.0, 0.2], workspace_m={"min": [0.1, -0.32, 0.0], "max": [0.58, 0.32, 0.3]})
    k.update(over)
    return k


def calib(table=TABLE):
    return Calibration(PIXELS, table, (640, 480), 0.008)


def scene():
    img = np.full((480, 640, 3), 150, np.uint8)
    for colour, (u, v) in PAPERS.items():
        img[v - 38:v + 38, u - 38:u + 38] = RGB[colour]
    for colour, (u, v) in CUBES.items():
        img[v - 20:v + 20, u - 20:u + 20] = RGB[colour]
    return img


def xy(u, v):
    return (0.10 + v / 1000, 0.32 - u / 1000)


def test_detects_cubes_and_targets_in_metres():
    seen = detect(scene(), calib(), knowledge())
    for kind, truth in (("cube", CUBES), ("target", PAPERS)):
        assert sorted(seen[kind]) == ["blue", "red", "yellow"]  # lime is not a task colour
        for colour, p in seen[kind].items():
            assert np.allclose(p, xy(*truth[colour]), atol=0.002), (kind, colour, p)


def test_camera_height_pulls_cube_toward_nadir():
    flat = np.array(detect(scene(), calib(), knowledge())["cube"]["red"])
    fixed = np.array(detect(scene(), calib(), knowledge(camera_height_m=0.8))["cube"]["red"])
    nadir = np.array(xy(320, 240))
    assert np.allclose(fixed - nadir, (flat - nadir) * (1 - 0.04 / 0.8))


def test_wrong_point_fails_calibration_and_blocks_motion():
    swapped = [TABLE[1], TABLE[0]] + TABLE[2:]
    bad = calib(swapped)
    assert not bad.passed and calib().passed
    arm = MockArm()
    with pytest.raises(RuntimeError, match="calibration"):
        run(scene, bad, knowledge(), arm, live=True)
    assert arm.log == []
    with pytest.raises(ValueError):
        Calibration(PIXELS[:4], TABLE[:4], (640, 480), 0.008)
    with pytest.raises(ValueError, match="line"):
        Calibration([(0, 0), (1, 1), (2, 2), (0, 9), (5, 5)], TABLE, (640, 480), 0.008)
    with pytest.raises(ValueError, match="checks nothing"):
        Calibration(PIXELS[:4] + PIXELS[:1], TABLE[:4] + TABLE[:1], (640, 480), 0.008)


def test_calibration_tool_and_reload(tmp_path):
    fmt = lambda pts: " ".join(f"{a},{b}" for a, b in pts)  # noqa: E731
    out = tmp_path / "c.json"
    assert calibrate(["--points", fmt(TABLE), "--pixels", fmt(PIXELS), "--out", str(out)]) == 0
    assert Calibration.load(out, 0.008).passed
    with pytest.raises(ValueError, match="calibration was made"):
        detect(np.zeros((240, 320, 3), np.uint8), Calibration.load(out, 0.008), knowledge())


def test_dry_run_is_default_and_never_touches_the_arm():
    arm = MockArm()
    assert run(scene, calib(), knowledge(), arm, log=lambda *_: None) == ["red", "blue", "yellow"]
    assert arm.log == []


def test_live_sorts_all_three_within_speed_limit_and_box():
    arm, k = MockArm(), knowledge()
    assert run(scene, calib(), k, arm, live=True, sleep=lambda _: None, log=lambda *_: None) == ["red", "blue", "yellow"]
    pos, grips = np.array(k["home_xyz_m"]), []
    for op, *p in arm.log:
        if op == "home":
            pos = np.array(k["home_xyz_m"])
        elif op == "move":
            assert np.linalg.norm(np.array(p) - pos) <= k["max_speed_mps"] * DT + 1e-9
            assert np.all(np.array(p) >= k["workspace_m"]["min"]) and np.all(np.array(p) <= k["workspace_m"]["max"])
            pos = np.array(p)
        else:
            grips.append((op, pos.copy()))
    closes = [p for op, p in grips if op == "close"]
    releases = [p for op, p in grips if op == "open"][1::2]
    for colour, pick, place in zip(("red", "blue", "yellow"), closes, releases):
        assert np.allclose(pick[:2], xy(*CUBES[colour]), atol=0.002) and np.isclose(pick[2], 0.02)
        assert np.allclose(place[:2], xy(*PAPERS[colour]), atol=0.002)


def test_outside_box_refuses_before_moving():
    arm = MockArm()
    small = knowledge(workspace_m={"min": [0.1, -0.32, 0.0], "max": [0.3, 0.32, 0.3]})  # papers are at x=0.43
    with pytest.raises(RuntimeError, match="outside"):
        run(scene, calib(), small, arm, live=True, log=lambda *_: None)
    assert arm.log == [("home",)]
    with pytest.raises(RuntimeError, match="workspace_m"):
        run(scene, calib(), knowledge(workspace_m=None), arm)


def test_stop_key_halts_immediately():
    stop, arm = threading.Event(), MockArm()

    def sleep(_):
        if len(arm.log) >= 5:
            stop.set()

    with pytest.raises(Stopped):
        execute(arm, [("move", (0.4, 0.0, 0.2)), ("open",)], knowledge(), (0.2, 0.0, 0.2), stop, sleep)
    assert len(arm.log) == 5


def test_detection_is_real_time():
    img, c, k = scene(), calib(), knowledge()
    times = []
    for _ in range(20):
        t = time.perf_counter()
        detect(img, c, k)
        times.append(time.perf_counter() - t)
    assert np.median(times) < 0.1, f"detection median {np.median(times) * 1000:.1f} ms"
