"""`ScriptedPickPlace` — a real, phase-based pick-and-place policy for the cube-sort task.

This is a genuine scripted expert (unlike the test-only ``ScriptedReach`` in scripted.py): it drives the
G1's correct wrist through approach -> descend -> close -> lift -> carry -> place -> open, one cube at a
time, until every cube is in its bin. It is a numpy-only, Isaac-free port of the sim expert's state
machine (``isaac/sim/expert.py``): same phase names/step counts, same grasp geometry and constants, same
smoothstep interpolation and ``fix`` tracking term. Because it only consumes an ``Observation`` plus
ground-truth object positions and emits absolute (horizon, 38) action rows, it runs and is tested on CPU.

Ground truth: in sim the target cube/bin locations come from ``RobotAdapter.read_object_positions()`` (no
detector needed). Construct with that callable and the task's bin targets, e.g.::

    policy = ScriptedPickPlace.from_task(cube_sort_task(1000), robot.read_object_positions)

Deliberate simplifications vs expert.py (all only matter for, and are validated in, the real simulator):
  * wrist orientation is held at the base grasp quat ``QUAT``; the expert's extra 20 deg inward-yaw per
    cube (``quat_mul(rot, QW)``) is omitted. It needs quaternion math whose xyzw/wxyz convention cannot be
    verified without a running Isaac Lab, and only refines finger clearance.
  * grasp offset is axis-aligned (the yaw=0 case of the expert's ``quat_apply(rot, offset)``).
  * the fine servo1/servo2/side/slide phases are folded into reach/place; the dominant geometry is kept.
  * the closed-hand pose is a constructor arg (``closed_hands``): the real pose is
    ``lo + fraction*(hi-lo)`` over the active hand's joint limits (expert.py:92 ``hand_pose``), which are
    only available from a live env, so the default here is a plain fraction placeholder.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from framework.models.base import ActionChunk, Observation, PolicyAdapter
from framework.registry import register_model

_LAYOUTS = Path(__file__).resolve().parents[2] / "isaac" / "sim" / "layouts.json"
_BIN = json.loads(_LAYOUTS.read_text())["bin"]
_CUBE = json.loads(_LAYOUTS.read_text())["cube"]

# Constants copied from the sim expert (each with its source), numeric so this stays Isaac-free.
QUAT = (0.0, 0.0, 0.707, 0.707)                              # common.py:20 base wrist orientation
IDLE_L = (-0.1487, 0.2038, 1.0952)                          # common.py:21
IDLE_R = (0.1487, 0.2038, 1.0952)                           # common.py:21
L_HAND = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 22]        # common.py:22 left-hand slots in 24 hand dofs
R_HAND = [k for k in range(24) if k not in L_HAND]          # common.py:101
HAND_SLOTS = (L_HAND, R_HAND)
OFF = (0.042, 0.17, -0.02)                                  # expert.py:40 cube-minus-wrist at a good grasp
TOP = 0.98                                                  # scene.py:8 table top

# (phase, steps) — subset of expert.py:138 PHASES, keeping the real per-phase step counts so the motion
# runs at the validated speed (a 50-step carry spans several 16-row chunks, not one).
PHASES = [("over", 40), ("reach", 30), ("close", 30), ("lift", 30),
          ("carry", 50), ("place", 25), ("open", 25), ("up", 30), ("home", 30)]
_STEPS = dict(PHASES)
_GOAL_Z = TOP + _BIN["height"] + _CUBE / 2 + 0.012          # expert.py:198 bin-drop height


@register_model("scripted_pickplace")
class ScriptedPickPlace(PolicyAdapter):
    """Phase-based cube-sort policy. Picks each not-yet-sorted cube and drives the matching wrist to its bin."""

    def __init__(self, object_positions=None, bin_targets=None, closed_hands=None,
                 horizon: int = 16, hands_closed_fraction: float = 0.8, off=OFF):
        # object_positions: callable()->{name:(3,)} or a static dict (ground truth, from the robot in sim).
        # bin_targets: {cube_name: (x, y)} env-frame bin centre per cube.
        self._object_positions = object_positions
        self._bins = {k: np.asarray(v, dtype=np.float32)[:2] for k, v in (bin_targets or {}).items()}
        self._closed = (np.full(24, float(hands_closed_fraction), dtype=np.float32)
                        if closed_hands is None else np.asarray(closed_hands, dtype=np.float32))
        self._horizon = int(horizon)
        self._off = off  # cube minus wrist at a good grasp; differs between sim experts
        # motion state
        self._ref = self._idle_wrists()                     # (2, 3) current reference wrist positions
        self._hands = np.zeros(24, dtype=np.float32)        # current reference hand dofs
        self._fix = np.zeros((2, 3), dtype=np.float32)      # integral tracking term (expert.py:319)
        self._phase: str | None = None
        self._job: dict | None = None
        self._t = 0
        self._r0 = self._ref.copy()
        self._r1 = self._ref.copy()
        self._h0 = self._hands.copy()
        self._h1 = self._hands.copy()
        self.done = False

    @property
    def name(self) -> str:
        return "scripted_pickplace"

    @classmethod
    def from_task(cls, task, object_positions, **kw) -> "ScriptedPickPlace":
        """Build bin targets from a TaskSpec (objects[k] sorts into targets[k]); pass the robot's provider."""
        bins = {o.name: t.xy for o, t in zip(task.objects, task.targets)}
        return cls(object_positions=object_positions, bin_targets=bins, **kw)

    def load(self) -> None:
        pass

    # --- geometry -------------------------------------------------------------------------------------
    @staticmethod
    def _idle_wrists() -> np.ndarray:
        return np.array([IDLE_L, IDLE_R], dtype=np.float32)

    def _positions(self) -> dict:
        if self._object_positions is None:
            raise RuntimeError("ScriptedPickPlace needs object_positions (a provider or dict); got None")
        p = self._object_positions() if callable(self._object_positions) else self._object_positions
        return {k: np.asarray(v, dtype=np.float32) for k, v in p.items()}

    def _choose(self, pos: dict) -> dict | None:
        """Next cube not yet in its bin and reachable on the table (ports expert.py:168 choose/correct)."""
        for name, bin_xy in self._bins.items():
            if name not in pos:
                continue
            q = pos[name]
            in_bin = bool(np.all(np.abs(q[:2] - bin_xy) < _BIN["inner"]))
            reachable = (TOP - 0.02 < q[2] < TOP + 0.2) and abs(q[0]) < 0.33 and 0.08 < q[1] < 0.45
            if not in_bin and reachable:
                right = bool(q[0] > 0)
                side = -1.0 if right else 1.0
                offset = np.array([side * self._off[0], self._off[1], self._off[2]], dtype=np.float32)
                return {"cube": name, "hand": int(right), "side": side,
                        "grasp": q - offset, "offset": offset, "bin": bin_xy}
        return None

    def _phase_target(self, phase: str, job: dict) -> tuple[np.ndarray, np.ndarray]:
        """Return (wrist (2,3), hands (24,)) targets for a phase. Idle hand stays put; active hand moves."""
        wrist = self._idle_wrists()
        hands = np.zeros(24, dtype=np.float32)
        if phase == "home" or job is None:   # both wrists idle, hands open
            return wrist.astype(np.float32), hands
        h, side, grasp, offset = job["hand"], job["side"], job["grasp"], job["offset"]
        goal = np.array([job["bin"][0], job["bin"][1], _GOAL_Z], dtype=np.float32)
        shut = np.zeros(24, dtype=np.float32)
        shut[HAND_SLOTS[h]] = self._closed[HAND_SLOTS[h]]
        if phase == "over":
            wrist[h] = grasp + (side * -0.04, -0.02, 0.14)
        elif phase == "reach":
            wrist[h] = grasp
        elif phase == "close":
            wrist[h], hands = grasp, shut
        elif phase == "lift":
            wrist[h], hands = grasp + (0, 0, 0.17), shut
        elif phase == "carry":
            wrist[h], hands = goal - offset + (0, 0, 0.09), shut
        elif phase == "place":
            wrist[h], hands = goal - offset, shut
        elif phase == "open":
            wrist[h] = goal - offset
        elif phase == "up":
            wrist[h] = goal - offset + (side * -0.035, 0, 0.12)
        # "home": both idle, hands open (defaults above)
        return wrist.astype(np.float32), hands

    def _begin(self, phase: str) -> None:
        """Start a phase segment from the current reference toward the phase target."""
        self._phase, self._t = phase, 0
        self._r0, self._h0 = self._ref.copy(), self._hands.copy()
        self._r1, self._h1 = self._phase_target(phase, self._job)

    def _advance_phase(self, pos: dict) -> None:
        """Called when a segment finishes: set up the next phase, or choose the next cube (or finish)."""
        if self._phase is None or self._phase == "home":
            self._job = self._choose(pos)
            if self._job is None:
                self.done = True
                self._begin("home")
                return
            self._begin("over")
            return
        names = [p for p, _ in PHASES]
        self._begin(names[names.index(self._phase) + 1])

    # --- policy ---------------------------------------------------------------------------------------
    def predict(self, observation: Observation) -> ActionChunk:
        pos = self._positions()
        state = np.asarray(observation.state, dtype=np.float32)
        measured = np.array([state[0:3], state[7:10]], dtype=np.float32)
        if self._phase is None:
            # start from where the robot is, so a mid-task handover does not jump the wrists or hands
            self._ref, self._hands = measured.copy(), state[14:38].copy()
            self._advance_phase(pos)

        # fix: nudge the reference by the measured tracking error, once per chunk (expert.py:319).
        self._fix = np.clip(self._fix + 0.08 * (self._ref - measured), -0.08, 0.08).astype(np.float32)

        rows = np.empty((self._horizon, 38), dtype=np.float32)
        quat = np.asarray(QUAT, dtype=np.float32)
        for i in range(self._horizon):
            self._t += 1
            s = min(self._t / _STEPS[self._phase], 1.0)
            smooth = s * s * (3 - 2 * s)
            self._ref = (self._r0 + smooth * (self._r1 - self._r0)).astype(np.float32)
            self._hands = (self._h0 + s * (self._h1 - self._h0)).astype(np.float32)
            cmd = self._ref + self._fix
            rows[i] = np.concatenate([cmd[0], quat, cmd[1], quat, self._hands])
            if self._t >= _STEPS[self._phase]:
                self._advance_phase(pos)
        return ActionChunk(actions=rows)
