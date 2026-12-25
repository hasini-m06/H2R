"""AssistedPolicy against a grasp-aware mock: each failure type, the safety gate, and honest reporting."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest

from framework.models.assisted import GRASP, KNOWLEDGE, WRISTS, AssistedPolicy
from framework.models.base import ActionChunk, PolicyAdapter
from framework.models.mock import MockPolicy
from framework.models.scripted_pickplace import HAND_SLOTS, IDLE_L, IDLE_R, QUAT, ScriptedPickPlace
from framework.robots.mock import MockRobotAdapter
from framework.runtime.live import LiveController
from framework.tasks.cube_sort import cube_sort_task

TASK = cube_sort_task(1000)
BINS = {o.name: np.array(t.xy, np.float32) for o, t in zip(TASK.objects, TASK.targets)}


class World(MockRobotAdapter):
    """Mock robot with cubes that can be grasped, carried and dropped (no physics beyond that)."""

    def __init__(self):
        super().__init__(alpha=1.0, carry={})
        self.reset()

    def reset(self, seed=None):
        super().reset()
        self._state[0:3], self._state[7:10] = IDLE_L, IDLE_R
        self._state[3:7] = self._state[10:14] = QUAT
        self.cubes = {o.name: np.array([*o.start_xy, 1.005], np.float32) for o in TASK.objects}
        self.held = [None, None]

    def read_object_positions(self):
        return {k: v.copy() for k, v in self.cubes.items()}

    def apply_action(self, row):
        super().apply_action(row)
        for h, wrist in enumerate(WRISTS):
            grasp = self._state[wrist] + GRASP[h]
            closed = self._state[14:38][HAND_SLOTS[h]].mean() > 0.5
            if closed and self.held[h] is None:
                self.held[h] = next((n for n, q in self.cubes.items() if np.linalg.norm(q - grasp) < 0.03), None)
            name = self.held[h]
            if name is None:
                continue
            self.cubes[name] = grasp.astype(np.float32)
            if not closed:  # released: fall to bin floor or table
                in_bin = any(np.all(np.abs(grasp[:2] - b) < 0.05) for b in BINS.values())
                self.cubes[name][2] = 1.013 if in_bin else 1.005
                self.held[h] = None


class Script(PolicyAdapter):
    """Fake learned policy: a list of (left wrist xyz, left hand closed) targets, one chunk each."""

    name = "fake"

    def __init__(self, *steps):
        self.steps, self.i = steps, 0

    def load(self):
        self.i = 0

    def predict(self, observation):
        row = observation.state.copy()
        if self.i < len(self.steps):
            xyz, closed = self.steps[self.i]
            row[0:3] = xyz
            row[14:38][HAND_SLOTS[0]] = 0.8 if closed else 0.0
        self.i += 1
        return ActionChunk(np.tile(row, (16, 1)))


def _run(learned, chunks=150, **kw):
    world = World()
    policy = AssistedPolicy(learned, TASK, world.read_object_positions, **kw)
    ctrl = LiveController(world, policy, TASK, rate_hz=1e9)
    ctrl.run(max_chunks=chunks, stop_on_success=True)
    return ctrl, policy, world


def _at(cube, dz=0.0):
    """Left wrist position that grasps the named cube at its start (raised by dz)."""
    start = np.array([*next(o.start_xy for o in TASK.objects if o.name == cube), 1.005], np.float32)
    return start - GRASP[0] + (0, 0, dz)


def _over_bin(cube, dz):
    return np.array([*BINS[cube], 1.005], np.float32) - GRASP[0] + (0, 0, dz)


def _first_takeover(policy):
    return next(e for e in policy.events if e["took_over"])


@pytest.mark.parametrize("reason, steps", [
    ("no_progress", []),
    ("missed_grasp", [(_at("cube_blue"), False), (_at("cube_blue", 0.15), True)]),
    ("dropped", [(_at("cube_blue"), True), (_at("cube_blue", 0.17), True), (_at("cube_blue", 0.17), False)]),
    ("wrong_bin", [(_at("cube_blue"), True), (_at("cube_blue", 0.17), True), (_over_bin("cube_red", 0.17), True),
                   (_over_bin("cube_red", 0.0), True), (_over_bin("cube_red", 0.0), False)]),
])
def test_each_failure_is_detected_and_recovered(reason, steps):
    ctrl, policy, _ = _run(Script(*steps))
    first = _first_takeover(policy)
    assert first["reason"] == reason, policy.events
    assert first["recovered"] is True, policy.events
    assert policy.learned.i > len(steps), "control was returned to the learned policy"
    assert ctrl.succeeded
    assert policy.end_episode(ctrl.succeeded) == "assisted_success"
    report = policy.report()
    assert report["learned_success"] == 0 and report["assisted_success"] == 1 and report["interventions"] >= 1


def test_assist_off_never_takes_over():
    ctrl, policy, _ = _run(MockPolicy(), chunks=40, assist=False)
    assert policy.events and not any(e["modified"] for e in policy.events)
    assert policy.end_episode(ctrl.succeeded) == "failure"
    assert policy.report()["interventions"] == 0


def test_competent_policy_is_never_interrupted():
    """No false alarms: a policy that does the job gets zero events and counts as learned."""
    world = World()
    good = ScriptedPickPlace.from_task(TASK, world.read_object_positions)
    policy = AssistedPolicy(good, TASK, world.read_object_positions)
    ctrl = LiveController(world, policy, TASK, rate_hz=1e9)
    ctrl.run(max_chunks=150, stop_on_success=True)
    assert ctrl.succeeded and policy.events == []
    assert policy.end_episode(ctrl.succeeded) == "learned_success"


def test_retry_limit():
    world = World()
    world.apply_action = lambda row: None  # robot stuck: recovery cannot work
    policy = AssistedPolicy(MockPolicy(), TASK, world.read_object_positions)
    LiveController(world, policy, TASK, rate_hz=1e9).run(max_chunks=400)
    takeovers = [e["cube"] for e in policy.events if e["took_over"]]
    assert sorted(takeovers) == sorted(2 * list(BINS)), takeovers  # every cube gets its two tries
    assert any(e["reason"] == "retry_limit" for e in policy.events)


@pytest.mark.parametrize("assist", [True, False])
def test_unrecoverable_cube_does_not_mask_the_others(assist):
    class Fallen(World):
        def reset(self, seed=None):
            super().reset()
            self.cubes["cube_blue"][2] = 0.2  # off the table

    world = Fallen()
    policy = AssistedPolicy(MockPolicy(), TASK, world.read_object_positions, assist=assist)
    LiveController(world, policy, TASK, rate_hz=1e9).run(max_chunks=120)
    blue = [e for e in policy.events if e["cube"] == "cube_blue"]
    assert [(e["reason"], e["took_over"]) for e in blue] == [("dropped", False)], policy.events
    others = {e["cube"] for e in policy.events} - {"cube_blue"}
    assert others == {"cube_red", "cube_yellow"}, policy.events
    if assist:
        assert all(world.cubes[c][2] == pytest.approx(1.013) for c in others)
    else:
        assert len(policy.events) == 3


@pytest.mark.parametrize("assist", [True, False])
@pytest.mark.parametrize("bad", [np.nan, np.inf, 2.0])
def test_bad_actions_are_replaced_by_hold(bad, assist):
    world = World()
    policy = AssistedPolicy(Script(((bad, 0.2, 1.1), False)), TASK, world.read_object_positions, assist=assist)
    obs = LiveController(world, policy, TASK).observe()
    assert np.array_equal(policy.predict(obs).actions, np.tile(obs.state, (16, 1)))
    assert policy.end_episode(True) == "assisted_success"
    assert policy.report()["safety_holds"] == 1


def test_scripted_recovery_stays_in_workspace_for_every_layout():
    import json

    from framework.tasks import cube_sort

    for seed in json.loads(cube_sort._LAYOUTS.read_text())["layouts"]:
        task = cube_sort_task(int(seed))
        world = World()
        world.cubes = {o.name: np.array([*o.start_xy, 1.005], np.float32) for o in task.objects}
        gate = AssistedPolicy(MockPolicy(), task, world.read_object_positions)
        scripted = ScriptedPickPlace.from_task(task, world.read_object_positions)
        ctrl = LiveController(world, scripted, task, rate_hz=1e9)
        while not scripted.done:
            assert gate._valid(ctrl.step().actions), seed
            assert ctrl.last_result.index < 200, seed


def test_handover_starts_at_the_current_wrist():
    world = World()
    world._state[0:3] = (-0.05, 0.1, 1.2)
    scripted = ScriptedPickPlace.from_task(TASK, world.read_object_positions)
    first = scripted.predict(LiveController(world, scripted, TASK).observe()).actions[0]
    assert np.linalg.norm(first[0:3] - (-0.05, 0.1, 1.2)) < 0.01


def test_knowledge_agrees_with_the_task():
    import json

    mapping = json.loads(KNOWLEDGE.read_text())["colour_to_bin"]
    assert [mapping[o.colour] for o in TASK.objects] == [t.name for t in TASK.targets]
