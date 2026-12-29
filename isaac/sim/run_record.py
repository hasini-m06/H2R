"""One "code-red/run@1" record per episode (format: studio/web/core/run-record.js) and the attempt tracker behind it.

No torch or Isaac here. Positions are env-frame (Isaac's negated x), heights in metres, one step is 1/20 s.
"""
import json
import os
import re
import shutil
import subprocess
import time
import uuid
from pathlib import Path

import numpy as np

from recorder import ENV

RUNS = Path(os.environ.get("CODERED_RUNS", Path(__file__).resolve().parents[2] / "data/runs"))
SERVERS = Path(os.environ.get("CODERED_SERVERS", Path(__file__).resolve().parents[1] / "groot/outputs/servers"))

# shortcut: thresholds chosen on the fake world and the planner's geometry, never calibrated; tune on real Isaac runs
CLOSE, OPEN = 0.6, 0.3  # hand closure with hysteresis: 0 = the open pose, 1 = the closed pose
NEAR = 0.06             # cube to grasp point when the hand shuts: an attempt
LIFT = 0.04             # rise above where it was grabbed: lifted
HOLD = 0.10             # cube to grasp point while carried
SETTLE = 15             # steps after letting go before judging where the cube ended up


def closure_fraction(joints, open_pose, closed_pose):
    """Project measured hand joints onto this run's open-to-closed command span."""
    joints, opened, closed = (np.asarray(x, dtype=float) for x in (joints, open_pose, closed_pose))
    span = closed - opened
    denom = float(span @ span)
    if joints.shape != opened.shape or closed.shape != opened.shape or denom <= 1e-12:
        raise ValueError("hand closure poses must have the same shape and a nonzero span")
    return float(np.clip(((joints - opened) @ span) / denom, 0.0, 1.0))


def initial_state_record(robot_state, base_position, base_quaternion, expected_robot_state,
                         cubes, expected_cubes, bins, expected_bins,
                         wrist_tolerance=0.04, quaternion_tolerance=0.05, hand_tolerance=0.08, layout_tolerance=0.005):
    """Compact post-reset snapshot plus explicit checks against intended idle/layout state."""
    state = np.asarray(robot_state, dtype=float)
    expected = np.asarray(expected_robot_state, dtype=float)
    if state.shape != (38,) or expected.shape != (38,) or not np.isfinite(state).all():
        raise ValueError("initial robot state must contain 38 finite values")
    wrist_errors = [float(np.linalg.norm(state[a:a + 3] - expected[a:a + 3])) for a in (0, 7)]
    quaternion_errors = [float(min(np.linalg.norm(state[a:a + 4] - expected[a:a + 4]),
                                   np.linalg.norm(state[a:a + 4] + expected[a:a + 4]))) for a in (3, 10)]
    hand_error = float(np.max(np.abs(state[14:] - expected[14:])))

    def positions(actual, target):
        if set(actual) != set(target):
            return {}, False
        errors = {name: float(np.linalg.norm(np.asarray(actual[name], dtype=float) - np.asarray(target[name], dtype=float)))
                  for name in target}
        return errors, all(np.isfinite(v) and v <= layout_tolerance for v in errors.values())

    cube_errors, cubes_ok = positions(cubes, expected_cubes)
    bin_errors, bins_ok = positions(bins, expected_bins)
    robot_ok = max(wrist_errors) <= wrist_tolerance and max(quaternion_errors) <= quaternion_tolerance and hand_error <= hand_tolerance
    return {
        "robot_state": np.round(state, 5).tolist(),
        "base_position": np.round(np.asarray(base_position, dtype=float), 5).tolist(),
        "base_quaternion_xyzw": np.round(np.asarray(base_quaternion, dtype=float), 5).tolist(),
        "cubes": {k: np.round(np.asarray(v, dtype=float), 5).tolist() for k, v in cubes.items()},
        "bins": {k: np.round(np.asarray(v, dtype=float), 5).tolist() for k, v in bins.items()},
        "verification": {"verified": bool(robot_ok and cubes_ok and bins_ok), "robot_idle": bool(robot_ok),
                         "cubes_match_layout": bool(cubes_ok), "bins_match_layout": bool(bins_ok),
                         "wrist_error_m": [round(v, 5) for v in wrist_errors], "hand_error": round(hand_error, 5),
                         "wrist_quaternion_error": [round(v, 5) for v in quaternion_errors],
                         "cube_error_m": {k: round(v, 5) for k, v in cube_errors.items()},
                         "bin_error_m": {k: round(v, 5) for k, v in bin_errors.items()}},
    }


def verified_pick_place(events, colour, placement_confirmed=True, cube_index=None):
    """True only for ordered grasp -> release -> place events and a final correct-bin check."""
    if not placement_confirmed:
        return False
    stage, last_t = 0, -float("inf")
    for event in events:
        if event.get("cube") != colour or (cube_index is not None and event.get("cube_index") != cube_index):
            continue
        kind, stamp = event.get("type"), event.get("t")
        if not isinstance(stamp, (int, float)) or stamp < last_t:
            return False
        last_t = stamp
        if kind in ("disturb", "drop", "wrong_bin"):
            stage = 0
        elif kind == "grasp":
            stage = 1
        elif kind == "release" and stage == 1:
            stage = 2
        elif kind == "place" and stage == 2:
            stage = 3
    return stage == 3


def validate_model_provenance(record, require_actions=True):
    """Fail-closed checks for records driven by a model or an assisted model run."""
    mode, policy = record.get("mode"), record.get("policy") or {}
    if mode not in ("model", "assisted"):
        return "not a model evaluation mode"
    expected_kind = ("groot", "bc") if mode == "model" else ("groot",)
    if policy.get("kind") not in expected_kind:
        return f"{mode} mode has incompatible policy kind"
    checkpoint = record.get("checkpoint") or {}
    if not isinstance(checkpoint.get("name"), str) or not checkpoint["name"].strip():
        return "checkpoint name is missing"
    if not isinstance(checkpoint.get("sha256"), str) or not re.fullmatch(r"[0-9a-fA-F]{64}", checkpoint["sha256"]):
        return "checkpoint SHA-256 is missing or invalid"
    git = record.get("git") or {}
    if not isinstance(git.get("sha"), str) or not re.fullmatch(r"(?:[0-9a-fA-F]{40}|[0-9a-fA-F]{64})", git["sha"]):
        return "Git commit is missing or invalid"
    if not isinstance(record.get("args"), list) or not all(isinstance(a, str) for a in record["args"]):
        return "evaluation arguments are missing or invalid"
    if require_actions and (not isinstance(record.get("policy_action_count"), int) or record["policy_action_count"] < 1):
        return "no policy get_action calls were recorded"
    initial = record.get("initial_state") or {}
    if not (initial.get("verification") or {}).get("verified"):
        return "initial reset/settling verification did not pass"
    if not isinstance(record.get("final_positions"), dict):
        return "final cube placements are missing"
    if not isinstance(record.get("cubes"), list) or not isinstance(record.get("events"), list):
        return "per-cube outcomes or tracked events are missing"
    return None


class Tracker:
    """Attempts, drops and failure labels from cube/wrist positions and measured hand-joint closure."""

    def __init__(self, colours, bins, off, bin_half, bin_top):
        """colours: one per cube object. bins: {colour: (x, y)}, or None when there is no wrong bin (stack)."""
        self.colours, self.bins, self.bin_half, self.bin_top = colours, bins, bin_half, bin_top
        self.off = np.array([off, (-off[0], off[1], off[2])])
        self.attempts, self.drops, self.events = [0] * len(colours), 0, []
        self.shut = [False, False]
        self.cube = [None] * len(colours)
        for k in range(len(colours)):
            self.reset(k)

    def reset(self, k):
        """Cube k was teleported: forget what was happening to it (attempts already made stay counted)."""
        self.cube[k] = {"tried": False, "lifted": False, "dropped": False, "pending": None, "held": None,
                        "released": None, "z0": 0.0}

    def event(self, step, kind, k=None, colour=None):
        event = {"t": round(step / 20, 2), "type": kind, "cube": colour if k is None else self.colours[k]}
        if k is not None:
            event["cube_index"] = k
        self.events.append(event)

    def _wrong_bin(self, k, q):
        return self.bins is not None and q[2] < self.bin_top and any(
            np.abs(q[:2] - xy).max() < self.bin_half for c, xy in self.bins.items() if c != self.colours[k])

    def _judge(self, step, k, q, ok):
        self.cube[k]["released"] = None
        if ok:
            self.event(step, "place", k)
        elif self._wrong_bin(k, q):
            self.event(step, "wrong_bin", k)
        else:
            self.cube[k]["dropped"] = True
            self.drops += 1
            self.event(step, "drop", k)

    def _miss(self, step, k):
        self.cube[k]["pending"] = None
        self.event(step, "miss", k)

    def update(self, step, pos, wrists, closure, ok, present):
        """pos (M,3), wrists (2,3), closure (2,), ok and present (M,)."""
        grasp = np.asarray(wrists) + self.off
        for h in (0, 1):
            was = self.shut[h]
            self.shut[h] = closure[h] > (OPEN if was else CLOSE)
            if self.shut[h] and not was:
                near = [(np.linalg.norm(pos[k] - grasp[h]), k) for k, s in enumerate(self.cube)
                        if present[k] and s["held"] is None]
                if near and min(near)[0] < NEAR:
                    k = min(near)[1]
                    s = self.cube[k]
                    if s["released"] is not None:
                        self._judge(step, k, pos[k], ok[k])
                    s.update(tried=True, pending=h, z0=float(pos[k][2]))
                    self.attempts[k] += 1
        for k, s in enumerate(self.cube):
            for h in (0, 1):
                near = np.linalg.norm(pos[k] - grasp[h]) < HOLD
                if s["pending"] == h:
                    if not self.shut[h]:
                        self._miss(step, k)
                    elif near and pos[k][2] - s["z0"] > LIFT:
                        s.update(pending=None, held=h, lifted=True)
                        self.event(step, "grasp", k)
                elif s["held"] == h and not (self.shut[h] and near):
                    s.update(held=None, released=step)
                    self.event(step, "release", k)
            if s["released"] is not None and step - s["released"] >= SETTLE:
                self._judge(step, k, pos[k], ok[k])

    def finish(self, step, pos, ok):
        """End of the episode: resolve what is pending and return one label (or None) per cube."""
        labels = []
        for k, s in enumerate(self.cube):
            if s["pending"] is not None:
                self._miss(step, k)
            if s["released"] is not None:
                self._judge(step, k, pos[k], ok[k])
            if ok[k] and not any(e["type"] == "place" and e["cube"] == self.colours[k] for e in self.events):
                # Record the geometric placement even when no tracked grasp/release preceded it.
                # verified_pick_place() keeps that placement separate from a verified pick-and-place.
                self.event(step, "place", k)
            if ok[k]:
                labels.append(None)
            elif self._wrong_bin(k, pos[k]):
                labels.append("wrong bin")
            elif s["held"] is not None:
                labels.append("unfinished")
            elif s["dropped"]:
                labels.append("dropped")
            elif s["tried"] and not s["lifted"]:
                labels.append("missed grip")
            else:
                labels.append("unfinished")
        return labels


def source(layout, seed):
    """Which human clip the layout came from, or None."""
    lineage = layout.get("lineage") or {}
    if layout.get("judge") or not lineage.get("clip_id"):
        return None
    return {"clip_id": Path(str(lineage["clip_id"])).name, "source_seed": lineage["source_seed"],
            "jittered": lineage["jittered"], "held_out": bool(lineage.get("held_out"))}


def public_args(argv):
    """argv without anyone's directory layout: absolute paths become file names."""
    out = []
    for a in argv:
        flag, eq, value = a.rpartition("=")
        # Evaluation may run on Windows while receiving POSIX paths via WSL/remote wrappers.
        out.append(flag + eq + (Path(value).name if value.startswith(("~", "/")) or os.path.isabs(value) else value))
    return out


def git_info():
    def git(*args):
        try:
            r = subprocess.run(["git", "-C", str(Path(__file__).parent), *args], capture_output=True, text=True,
                               env=ENV, timeout=30)
        except (OSError, subprocess.SubprocessError):
            return None
        return r.stdout.strip() if r.returncode == 0 else None

    status = git("status", "--porcelain", "--untracked-files=no")
    return {"sha": git("rev-parse", "HEAD"), "dirty": None if status is None else bool(status)}


def served_checkpoint(address, servers=None):
    """{name, sha256} from groot/serve.sh's sidecar, only for a local server whose process is still alive."""
    host, port = address.rsplit(":", 1)
    if host not in ("127.0.0.1", "localhost", "0.0.0.0", "::1") or os.name == "nt":  # os.kill(pid, 0) kills on Windows
        return None
    try:
        side = json.loads((Path(servers or SERVERS) / f"{int(port)}.json").read_text())
        if side["port"] != int(port) or int(side["pid"]) <= 0:
            return None
        os.kill(int(side["pid"]), 0)
        name, digest = str(side["checkpoint"]), str(side["sha256"])
        if not name.strip() or not re.fullmatch(r"[0-9a-fA-F]{64}", digest):
            return None
        return {"name": name, "sha256": digest}
    except (OSError, ValueError, KeyError, TypeError):
        return None


def new_id(mode, task, seed):
    return f"{time.strftime('%Y%m%dT%H%M%SZ', time.gmtime())}_{mode}_{task}_{seed}_{uuid.uuid4().hex[:6]}"


def write(record, video=None, frame=None, root=None):
    """Media first, the JSON last and atomically, so a reader never sees a record pointing at nothing."""
    if record.get("simulator") == "isaac" and record.get("mode") in ("model", "assisted"):
        why = validate_model_provenance(record)
        if why:
            raise ValueError(f"refusing model run record: {why}")
    root = Path(root or RUNS)
    root.mkdir(parents=True, exist_ok=True)
    stem = record["run_id"]
    record.update(video=None, camera_image=None)
    if frame is not None:
        h, w, _ = frame.shape
        if subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                           "-i", "-", "-frames:v", "1", str(root / f"{stem}.png")],
                          input=frame.tobytes(), env=ENV).returncode == 0:
            record["camera_image"] = f"{stem}.png"
    if video is not None:
        dest = root / f"{stem}.mp4"
        try:
            os.link(video, dest)  # the Recorder replaces seed_XXXX.mp4 on a rerun; the link keeps this run's file
        except OSError:
            shutil.copyfile(video, dest)
        record["video"] = dest.name
    part = root / f".{stem}.part"
    part.write_text(json.dumps(record, indent=1))
    os.replace(part, root / f"{stem}.json")
