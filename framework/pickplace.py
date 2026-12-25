"""Scripted colour pick-and-place for an unknown arm: no training. Dry run unless ``--live``.

  python -m framework.pickplace --knowledge my_arm.json --calib calib.json                # print the moves
  python -m framework.pickplace --knowledge my_arm.json --calib calib.json --driver my_driver:MyArm --live

``--record DIR`` (with ``--live``) saves confirmed successes as training data (framework/record.py).
A new arm needs only a ``CartesianArm`` subclass. Press any key (or Ctrl-C) to stop a live run.
This stop is software, between waypoints: it does not replace a physical e-stop.
"""

from __future__ import annotations

import argparse
import importlib
import json
import queue
import sys
import threading
import time
from abc import ABC, abstractmethod
from pathlib import Path

import numpy as np

from framework.perception.tabletop import KNOWLEDGE, Calibration, detect
from framework.record import EVERY, FPS, LatestFrame, Recorder, rows_for

DT = 0.02  # waypoint period, s


class CartesianArm(ABC):
    """The whole per-arm driver. Metres in the arm's base frame, tool pointing down. Calls must block until done."""

    @abstractmethod
    def move_to(self, x: float, y: float, z: float) -> None:
        """Go to a waypoint (a few mm from the previous one)."""

    @abstractmethod
    def open(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def home(self) -> None:
        """SLOWLY go to ``home_xyz_m``, out of the camera's view. The speed limit cannot cover this motion."""


class MockArm(CartesianArm):
    def __init__(self):
        self.log: list[tuple] = []

    def move_to(self, x, y, z):
        self.log.append(("move", x, y, z))

    def open(self):
        self.log.append(("open",))

    def close(self):
        self.log.append(("close",))

    def home(self):
        self.log.append(("home",))


class Stopped(Exception):
    pass


def check_setup(k: dict, calib: Calibration) -> None:
    """Refuse to plan without a passing calibration and a measured workspace."""
    if not (isinstance(calib, Calibration) and calib.passed):
        raise RuntimeError(f"calibration did not pass (check error {getattr(calib, 'error_m', float('inf')):.3f} m)")
    for key in ("workspace_m", "home_xyz_m", "table_z_m"):
        if k.get(key) is None:
            raise RuntimeError(f"set {key!r} in your copy of the knowledge JSON (measure it on your arm)")
    if not k["max_speed_mps"] > 0:
        raise RuntimeError("max_speed_mps must be > 0")
    _inside(k, k["home_xyz_m"])


def _inside(k, xyz):
    lo, hi = np.array(k["workspace_m"]["min"]), np.array(k["workspace_m"]["max"])
    if not (np.isfinite(xyz).all() and np.all(lo <= xyz) and np.all(xyz <= hi)):
        raise RuntimeError(f"point {np.round(xyz, 3).tolist()} is outside the workspace box")


def plan(cube_xy, target_xy, k: dict) -> list[tuple]:
    """Steps for one cube. Every point is checked against the box BEFORE anything moves (never clipped)."""
    grasp = k["table_z_m"] + k["cube_height_m"] / 2
    high = k["table_z_m"] + k["travel_above_table_m"]
    (cx, cy), (tx, ty) = cube_xy, target_xy
    steps = [("open",), ("move", (cx, cy, high)), ("move", (cx, cy, grasp)), ("close",), ("move", (cx, cy, high)),
             ("move", (tx, ty, high)), ("move", (tx, ty, grasp + 0.005)), ("open",), ("move", (tx, ty, high))]
    for s in steps:
        if s[0] == "move":
            _inside(k, s[1])
    return steps


def execute(arm: CartesianArm, steps, k: dict, start, stop: threading.Event, sleep=time.sleep, rec=None):
    """Run steps from ``start``, never faster than max_speed_mps. Returns the last commanded point."""
    pos = np.array(start, float)
    for step in steps:
        if stop.is_set():
            raise Stopped
        if step[0] != "move":
            if rec is None:
                getattr(arm, step[0])()
                sleep(k["gripper_wait_s"])
                continue
            for i in range(rows_for(k["gripper_wait_s"])):  # keep recording while the gripper moves
                if stop.is_set():
                    raise Stopped
                rec.observe(pos)
                if i == 0:
                    getattr(arm, step[0])()
                    rec.grip = float(step[0] == "open")
                rec.act(pos)
                sleep(1 / FPS)
            continue
        goal = np.array(step[1], float)
        n = max(1, int(np.ceil(np.linalg.norm(goal - pos) / (k["max_speed_mps"] * DT))))
        if rec:
            n = -(-n // EVERY) * EVERY  # whole rows only (slightly slower, never faster)
        for i in range(1, n + 1):
            if stop.is_set():
                raise Stopped
            t = time.perf_counter()
            point = pos + (goal - pos) * i / n
            if rec and (i - 1) % EVERY == 0:
                rec.observe(pos + (goal - pos) * (i - 1) / n)
            arm.move_to(*point.tolist())
            if rec and i % EVERY == 0:
                rec.act(point)
            sleep(max(0.0, DT - (time.perf_counter() - t)))
        pos = goal
    return pos


def run(read_frame, calib, k: dict, arm: CartesianArm | None = None, live: bool = False,
        stop: threading.Event | None = None, sleep=time.sleep, log=print, rec: Recorder | None = None) -> list[str]:
    """Sort every visible cube onto the target of its colour. Returns the colours handled."""
    check_setup(k, calib)
    if live and arm is None:
        raise RuntimeError("live run needs a driver")
    stop = stop or threading.Event()
    if live:
        if stop.is_set():
            raise Stopped
        arm.home()
    seen = detect(read_frame(), calib, k)  # arm is at home: targets are read once, before anything covers them
    targets, done = seen["target"], []
    for colour in k["colours"]:
        if done:
            seen = detect(read_frame(), calib, k)
        cube, target = seen["cube"].get(colour), targets.get(colour)
        if cube is None or target is None:
            log(f"{colour}: skipped, {'no cube' if cube is None else 'no target'} seen")
            continue
        if np.hypot(cube[0] - target[0], cube[1] - target[1]) < k["placed_within_m"]:
            log(f"{colour}: already on its target")
            continue
        steps = plan(cube, target, k)
        log(f"{colour}: cube {np.round(cube, 3).tolist()} -> target {np.round(target, 3).tolist()}")
        if live:
            if rec:
                rec.start(colour, getattr(arm, "read_xyz", None))
            execute(arm, steps, k, k["home_xyz_m"], stop, sleep, rec)
            if stop.is_set():
                raise Stopped
            arm.home()
            if rec:
                # A cube on paper of its own colour often merges with it and is not seen: then a person decides.
                cube_now = detect(read_frame(), calib, k)["cube"].get(colour)
                ok = cube_now is not None and np.hypot(cube_now[0] - target[0],
                                                       cube_now[1] - target[1]) < k["placed_within_m"]
                ok = ok or rec.confirm(colour)
                rec.finish(ok and not stop.is_set(), log)
                if stop.is_set():
                    raise Stopped
        else:
            for s in steps:
                log("  dry-run " + s[0] + (f" {np.round(s[1], 3).tolist()}" if s[0] == "move" else ""))
        done.append(colour)
    return done


def _watch_keys(stop: threading.Event, asking: threading.Event, answers: queue.Queue):
    """Any key sets ``stop``, except y/n while ``asking``. Returns a function that restores the terminal."""
    import termios  # noqa: PLC0415
    import tty  # noqa: PLC0415

    if not sys.stdin.isatty():
        raise RuntimeError("--live needs an interactive terminal, otherwise the stop key cannot work")
    old = termios.tcgetattr(sys.stdin)
    tty.setcbreak(sys.stdin)

    def watch():
        while True:
            key = sys.stdin.read(1).lower()
            if asking.is_set() and key in ("y", "n"):
                asking.clear()
                answers.put(key == "y")
                continue
            stop.set()
            answers.put(False)  # releases a pending question
            return

    threading.Thread(target=watch, daemon=True).start()
    return lambda: termios.tcsetattr(sys.stdin, termios.TCSADRAIN, old)


def main(argv=None) -> int:
    from framework.runtime.camera import open_camera  # noqa: PLC0415
    from framework.runtime.types import CameraSpec  # noqa: PLC0415

    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--knowledge", default=str(KNOWLEDGE))
    ap.add_argument("--calib", required=True)
    ap.add_argument("--camera", default="webcam")
    ap.add_argument("--driver", help="module:Class, a CartesianArm")
    ap.add_argument("--live", action="store_true", help="MOVE THE ARM (default is a dry run)")
    ap.add_argument("--record", metavar="DIR", help="with --live: save confirmed successes as LeRobot v2.1 data")
    a = ap.parse_args(argv)
    if a.record and not a.live:
        ap.error("--record needs --live")
    k = json.loads(Path(a.knowledge).read_text())
    calib = Calibration.load(a.calib, k["max_calibration_error_m"])
    check_setup(k, calib)
    cam = open_camera(a.camera, CameraSpec(name="table", height=calib.size[1], width=calib.size[0]))

    def read_frame():
        for _ in range(4):  # drop frames buffered while the arm was moving
            cam.read()
        return cam.read()

    stop, restore, arm, rec = threading.Event(), None, None, None
    asking, answers = threading.Event(), queue.Queue()

    def confirm(colour):
        if stop.is_set():
            return False
        asking.set()
        print(f"Is the {colour} cube on its target? y = keep, n = discard, other key = stop (no Enter)", flush=True)
        return answers.get()

    try:
        if a.record:
            rec = Recorder(a.record, calib.size, confirm)
            cam = LatestFrame(cam)
            rec.grab = cam.latest
        if a.live:
            if not a.driver:
                raise RuntimeError("--live needs --driver module:Class")
            module, cls = a.driver.split(":")
            arm = getattr(importlib.import_module(module), cls)()
            restore = _watch_keys(stop, asking, answers)
        t = time.perf_counter()
        done = run(read_frame, calib, k, arm, a.live, stop, rec=rec)
        print(f"{'moved' if a.live else 'planned'} {done} in {time.perf_counter() - t:.2f} s")
    except (Stopped, KeyboardInterrupt):
        print("STOPPED: no further commands sent; the arm holds where it is")
        return 1
    finally:
        cam.close()
        if restore:
            restore()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
