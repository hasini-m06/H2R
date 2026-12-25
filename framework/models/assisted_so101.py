"""`So101AssistedPolicy`: `AssistedPolicy` for the SO-101 (joint space, one cube, one bin).

Same bookkeeping and reporting; different detectors and recovery. Recovery does NOT pick the cube itself
(there is no SO-101 IK here): it opens the gripper, drives the joints back to the episode's start pose and
lets the learned policy try again. ``recovered`` in its events means that pose was reached, not that the cube
was placed. Thresholds were read off the 160 simulated demos in data/so101/mimic160.hdf5; unverified on hardware.
Needs cube positions (sim, or perception on hardware).
"""

from __future__ import annotations

import numpy as np

from framework.models.assisted import AssistedPolicy
from framework.models.base import ActionChunk, PolicyAdapter
from framework.robots.so101 import LOWER, UPPER
from so101_units import MARGIN

KNOWLEDGE = {
    "colour_to_bin": {"red": "bin_blue"},
    "table_z_m": 0.0, "resting_below_m": 0.03, "lifted_above_table_m": 0.035, "fallen_below_table_m": 0.05,
    "progress_m": 0.01,
    "stall_chunks": 24,  # demos lift the cube within 101 steps (~13 chunks of 8 rows)
    "open_rad": 0.5, "empty_rad": 0.09,  # jaws stop at >= 0.175 rad on the cube; an empty close reaches 0.0
    "recovery_open_rad": 1.7, "recovery_step_rad": 0.04,  # per 30 Hz row
    "recovery_chunks": 12, "retry_limit": 2,
}


class _GoHome:
    """Joint-space retract: gripper open on the way, start gripper value once the arm is home."""

    def __init__(self, home: np.ndarray, k: dict):
        self.home, self.k, self.done = home, k, False

    def predict(self, observation) -> ActionChunk:
        state = np.asarray(observation.state, np.float32)
        reach = self.k["recovery_step_rad"] * np.arange(1, 9, dtype=np.float32)[:, None]
        rows = np.tile(state, (8, 1))
        rows[:, :5] += np.clip(self.home[:5] - state[:5], -reach, reach)
        arrived = np.all(np.abs(rows[:, :5] - self.home[:5]) < 1e-4, axis=1)
        rows[:, 5] = np.where(arrived, self.home[5], self.k["recovery_open_rad"])
        self.done = bool(arrived.all())  # one whole chunk at home, so the gripper has time to close
        return ActionChunk(actions=rows)


class So101AssistedPolicy(AssistedPolicy):
    def __init__(self, learned: PolicyAdapter, task, object_positions, knowledge: dict | None = None,
                 assist: bool = True):
        super().__init__(learned, task, object_positions, knowledge or KNOWLEDGE, assist)

    def _new_episode(self) -> None:
        super()._new_episode()
        self._home = None  # first state of the episode, i.e. the reset pose

    def _reset_detectors(self) -> None:
        super()._reset_detectors()
        self._opened = False

    def _detect(self, state: np.ndarray, pos: dict) -> tuple[str, str] | None:
        k = self.k
        if self._home is None:
            self._home = state.copy()
        todo = {n: q for n, q in pos.items() if n not in self._given_up and not self._sorted(n, q)}
        was_lifted = self._lifted
        self._lifted = {n for n, q in todo.items() if q[2] > k["lifted_above_table_m"]}
        self._opened |= bool(state[5] > k["open_rad"])
        for n, q in todo.items():
            if q[2] < -k["fallen_below_table_m"] or (n in was_lifted and q[2] < k["resting_below_m"]):
                return "dropped", n
            if self._opened and state[5] < k["empty_rad"] and n not in self._lifted:
                return "missed_grasp", n
        if not todo:
            return None
        cube = sorted(todo)[0]
        # without forward kinematics the only progress signals are the lift and the cube-to-bin distance
        lifted = cube in self._lifted
        key, dist = ("carry", np.linalg.norm(todo[cube][:2] - self._bins[cube].xy)) if lifted else ("reach", 0.0)
        if key != self._best[0] or dist < self._best[1] - k["progress_m"]:
            self._best, self._stall = (key, float(dist)), 0
        else:
            self._stall += 1
        return ("no_progress", cube) if self._stall >= k["stall_chunks"] else None

    def _recovery_policy(self, cube: str):
        pos = self._positions()
        fallen = cube not in pos or pos[cube][2] < -self.k["fallen_below_table_m"]
        return None if fallen or self._home is None else _GoHome(self._home, self.k)

    def _recovered(self, cube: str, pos: dict) -> bool:
        return self._recovery[0].done

    def _valid(self, actions: np.ndarray) -> bool:
        return bool(actions.ndim == 2 and actions.shape[0] > 0 and actions.shape[1] == 6
                    and np.isfinite(actions).all()
                    and (actions >= LOWER - MARGIN).all() and (actions <= UPPER + MARGIN).all())
