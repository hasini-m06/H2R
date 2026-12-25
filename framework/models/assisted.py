"""`AssistedPolicy`: a learned policy with a scripted safety net.

Once per chunk it checks object positions and wrist state for a failure (no progress, missed grasp, dropped
cube, wrong bin). On failure it hands that one cube to ``ScriptedPickPlace``, then returns control. Every
chunk is also gated (finite, wrists inside the workspace); a rejected chunk is replaced by a hold.

An episode counts as ``learned_success`` only if the wrapper never changed an action. ``assist=False`` never
hands over but still logs detections; the safety gate stays on.

Not registered: it needs a policy, task and position provider, and the registry constructs with no args.
G1 (38-D layout); the SO-101 variant is assisted_so101.py. Call ``end_episode(success)`` after each run.
"""

from __future__ import annotations

import json
import time
from collections import Counter
from pathlib import Path

import numpy as np

from framework.models.base import ActionChunk, Observation, PolicyAdapter
from framework.models.scripted_pickplace import OFF, ScriptedPickPlace

KNOWLEDGE = Path(__file__).resolve().parents[1] / "tasks" / "cube_sort_knowledge.json"
WRISTS = (slice(0, 3), slice(7, 10))  # left, right


def _grasp(off) -> np.ndarray:
    """Cube position minus wrist position at a good grasp, per hand."""
    return np.array([off, (-off[0], off[1], off[2])], dtype=np.float32)


GRASP = _grasp(OFF)


class AssistedPolicy(PolicyAdapter):
    def __init__(self, learned: PolicyAdapter, task, object_positions, knowledge: dict | None = None,
                 assist: bool = True, **scripted_kw):
        self.learned = learned
        self.assist = assist
        self.k = knowledge if knowledge is not None else json.loads(KNOWLEDGE.read_text())
        self._provider = object_positions
        self._scripted_kw = scripted_kw
        self._grasp = _grasp(scripted_kw.get("off", OFF))
        targets = {t.name: t for t in task.targets}
        self._bins = {o.name: targets[self.k["colour_to_bin"][o.colour]] for o in task.objects}
        self.episodes: list[dict] = []
        self._new_episode()

    @property
    def name(self) -> str:
        return f"assisted_{self.learned.name}" if self.assist else self.learned.name

    def load(self) -> None:
        """Start of an episode (LiveController.run calls this after robot.reset())."""
        self._new_episode()
        self.learned.load()

    def _new_episode(self) -> None:
        self.events: list[dict] = []
        self._chunk = 0
        self._retries: Counter = Counter()
        self._recovery = None  # (ScriptedPickPlace, event, chunks_left)
        self._given_up: set = set()  # cubes we will not help again, ignored so they cannot mask the others
        self._reset_detectors()

    def _reset_detectors(self) -> None:
        self._lifted: set = set()
        self._near: set = set()     # (hand, cube) that reached grasp pose
        self._wrong: set = set()    # cubes seen resting in a wrong bin last chunk
        self._best = (None, 0.0)
        self._stall = 0

    # --- observation ----------------------------------------------------------------------------------
    def _positions(self) -> dict:
        raw = self._provider() if callable(self._provider) else self._provider
        out = {k: np.asarray(v, dtype=np.float32) for k, v in raw.items() if k in self._bins}
        return {k: v for k, v in out.items() if v.shape == (3,) and np.isfinite(v).all()}

    def _inside(self, q, target) -> bool:
        return bool(np.all(np.abs(q[:2] - target.xy) < target.half_extent))

    def _sorted(self, name, q) -> bool:
        table = self.k["table_z_m"]
        return bool(self._inside(q, self._bins[name])
                    and table - self.k["fallen_below_table_m"] < q[2] < table + self.k["resting_below_m"])

    def _detect(self, state: np.ndarray, pos: dict) -> tuple[str, str] | None:
        """Return (reason, cube) for the first failure seen this chunk, else None."""
        k, table = self.k, self.k["table_z_m"]
        todo = {n: q for n, q in pos.items() if n not in self._given_up and not self._sorted(n, q)}
        grasps = [state[w] + self._grasp[h] for h, w in enumerate(WRISTS)]
        was_lifted = self._lifted
        self._lifted = {n for n, q in todo.items() if q[2] > table + k["lifted_above_table_m"]}

        wrong = {n for n, q in todo.items() if q[2] < table + k["resting_below_m"]
                 and any(self._inside(q, b) for m, b in self._bins.items() if m != n)}
        confirmed, self._wrong = wrong & self._wrong, wrong
        if confirmed:
            return "wrong_bin", sorted(confirmed)[0]

        for n, q in todo.items():
            fallen = q[2] < table - k["fallen_below_table_m"]
            landed = (n in was_lifted and q[2] < table + k["resting_below_m"]
                      and not self._inside(q, self._bins[n]) and n not in wrong)
            if fallen or landed:
                return "dropped", n

        for h, g in enumerate(grasps):
            for n, q in todo.items():
                if n in self._lifted or n in wrong:
                    self._near.discard((h, n))
                elif np.linalg.norm(g - q) < k["grasp_near_m"]:
                    self._near.add((h, n))
                elif (h, n) in self._near and g[2] - q[2] > k["grasp_rise_m"]:
                    return "missed_grasp", n

        if not todo:
            return None
        if self._lifted:
            cube = sorted(self._lifted)[0]
            key, dist = ("carry", cube), np.linalg.norm(todo[cube][:2] - self._bins[cube].xy)
        else:
            dist, cube = min((min(np.linalg.norm(g - q) for g in grasps), n) for n, q in todo.items())
            key = "reach"
        if key != self._best[0] or dist < self._best[1] - k["progress_m"]:
            self._best, self._stall = (key, float(dist)), 0
        else:
            self._stall += 1
        return ("no_progress", cube) if self._stall >= k["stall_chunks"] else None

    def _handle(self, reason: str, cube: str) -> None:
        """Hand the cube to the scripted policy, or log why not and stop watching it."""
        if not self.assist:
            self._log(reason, cube)
        elif self._retries[cube] >= self.k["retry_limit"]:
            self._log("retry_limit", cube)
        else:
            policy = self._recovery_policy(cube)
            if policy is not None:
                self._retries[cube] += 1
                self._recovery = (policy, self._log(reason, cube, took_over=True), self.k["recovery_chunks"])
                return
            self._log(reason, cube)  # unreachable: taking over would only drive both hands home
        self._given_up.add(cube)

    def _recovery_policy(self, cube: str):
        """A policy (``predict``, ``done``) that can fix this cube, or None if nothing can."""
        policy = ScriptedPickPlace(object_positions=self._positions,
                                   bin_targets={cube: self._bins[cube].xy}, **self._scripted_kw)
        return policy if policy._choose(self._positions()) is not None else None

    def _recovered(self, cube: str, pos: dict) -> bool:
        return cube in pos and self._sorted(cube, pos[cube])

    # --- actions --------------------------------------------------------------------------------------
    def _log(self, reason: str, cube: str | None, took_over: bool = False, modified: bool = False) -> dict:
        event = {"time": time.time(), "chunk": self._chunk, "reason": reason, "cube": cube,
                 "took_over": took_over, "modified": modified or took_over, "recovered": None}
        self.events.append(event)
        return event

    def _valid(self, actions: np.ndarray) -> bool:
        if actions.ndim != 2 or actions.shape[0] == 0 or actions.shape[1] != 38 or not np.isfinite(actions).all():
            return False
        box = self.k["wrist_workspace_m"]
        return all(bool(np.all((actions[:, w] >= box["min"]) & (actions[:, w] <= box["max"]))) for w in WRISTS)

    def predict(self, observation: Observation) -> ActionChunk:
        state = np.asarray(observation.state, dtype=np.float32)
        if not np.isfinite(state).all():
            raise ValueError("robot state is not finite; refusing to command anything")
        self._chunk += 1
        pos = self._positions()

        if self._recovery:
            policy, event, left = self._recovery
            if policy.done or left <= 0:
                cube = event["cube"]
                event["recovered"] = self._recovered(cube, pos)
                self._recovery = None
                self._reset_detectors()

        if not self._recovery:
            failure = self._detect(state, pos)
            if failure:
                reason, cube = failure
                self._reset_detectors()
                self._handle(reason, cube)

        if self._recovery:
            policy, event, left = self._recovery
            self._recovery = (policy, event, left - 1)
            chunk = policy.predict(observation)
        else:
            chunk = self.learned.predict(observation)

        actions = np.asarray(chunk.actions, dtype=np.float32)
        if self._valid(actions):
            return ActionChunk(actions=actions)
        if self._recovery:
            self._recovery[1]["recovered"] = False
            self._recovery = None
        self._log("invalid_action", None, modified=True)
        return ActionChunk(actions=np.tile(state, (16, 1)))  # hold

    # --- reporting ------------------------------------------------------------------------------------
    def end_episode(self, success: bool) -> str:
        assisted = any(e["modified"] for e in self.events)
        outcome = "failure" if not success else "assisted_success" if assisted else "learned_success"
        self.episodes.append({"outcome": outcome, "assist": self.assist, "events": self.events})
        self._new_episode()
        return outcome

    def report(self) -> dict:
        events = [e for ep in self.episodes for e in ep["events"]]
        outcomes = Counter(ep["outcome"] for ep in self.episodes)
        return {
            "assist": self.assist,
            "episodes": len(self.episodes),
            "learned_success": outcomes["learned_success"],
            "assisted_success": outcomes["assisted_success"],
            "failure": outcomes["failure"],
            "interventions": sum(e["took_over"] for e in events),
            "safety_holds": sum(e["reason"] == "invalid_action" for e in events),
            "by_reason": dict(Counter(e["reason"] for e in events)),
        }
