"""GPU-free success-path test. Run: python framework/test_success.py (numpy only).

Proves: the task success predicate can now be evaluated in the live loop; a scripted policy drives the
mock's carried object into its bin so success fires and stops the run early; the hold policy does NOT
(negative control, so a stop that always fired would fail here); read_object_positions has the right
shape; run() without the flag is unchanged; and G1's build_env raises a clear, specific error on CPU.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import framework  # noqa: F401
import framework.robots.mock  # noqa: F401  (registers the "mock" robot)
from framework.models.mock import MockPolicy
from framework.models.scripted import ScriptedReach
from framework.registry import get_robot, get_task
from framework.robots.g1_inspire import G1InspireAdapter
from framework.robots.mock import MockRobotAdapter
from framework.runtime.live import LiveController


def _one_cube_task():
    """A 1-object sort task: cube_red into bin_red. _sort_success loops over len(pos), so N=1 works."""
    t = get_task("cube_sort")
    return replace(t, objects=t.objects[:1], targets=t.targets[:1])


def main() -> None:
    task = _one_cube_task()
    obj, zone = task.objects[0], task.targets[0]
    assert obj.name == "cube_red", obj.name

    # read_object_positions: shape/dtype, and it rides the left_wrist_pos slice (default carry).
    robot0 = MockRobotAdapter()
    objs = robot0.read_object_positions()
    assert set(objs) == {"cube_red"}, objs
    assert objs["cube_red"].shape == (3,) and objs["cube_red"].dtype == np.float32
    assert np.allclose(objs["cube_red"], robot0.read_state()[0:3])
    print("PASS read_object_positions shape (3,) float32, tracks left_wrist_pos")

    # success fires: scripted reach drives the cube to bin_red xy at floor-band z=1.01.
    target = np.array([zone.xy[0], zone.xy[1], 1.01], dtype=np.float32)
    robot = MockRobotAdapter()
    policy = ScriptedReach(target, slice_=robot.spec.state_slices["left_wrist_pos"], horizon=16)
    ctrl = LiveController(robot, policy, task, rate_hz=200.0)
    ctrl.run(max_chunks=10, stop_on_success=True)
    assert ctrl.succeeded, "scripted reach should drive the cube into the bin"
    assert ctrl.last_result.index == 0, f"should stop at the first chunk, stopped at {ctrl.last_result.index}"
    final = robot.read_object_positions()["cube_red"]
    assert task.success(final[None], np.array([zone.xy], np.float32)) == [True], final
    print(f"PASS scripted sort succeeded and stopped at chunk {ctrl.last_result.index}; cube at {final.round(3)}")

    # negative control: hold policy never sorts, so it runs all chunks with succeeded=False.
    ctrl_hold = LiveController(MockRobotAdapter(), MockPolicy(horizon=8), task, rate_hz=200.0)
    ctrl_hold.run(max_chunks=10, stop_on_success=True)
    assert not ctrl_hold.succeeded, "hold policy must not report success"
    assert ctrl_hold.last_result.index == 9, ctrl_hold.last_result.index
    print("PASS hold policy (negative control) ran all 10 chunks, succeeded=False")

    # backward compat: run() without the flag behaves exactly as before (no success eval, runs to max).
    ctrl_bc = LiveController(MockRobotAdapter(), ScriptedReach(target, (0, 3), 4), task, rate_hz=200.0)
    ctrl_bc.run(max_chunks=5)
    assert ctrl_bc.last_result.index == 4 and ctrl_bc.succeeded is False, ctrl_bc.last_result.index
    print("PASS run() without stop_on_success unchanged (ran all 5 chunks, succeeded=False)")

    # fail-loud: stop_on_success on a robot that can't report the object raises a clear ValueError.
    from framework.robots.base import CameraSpec, EmbodimentSpec

    spec7 = EmbodimentSpec("arm7", state_dim=7, action_dim=7, action_hz=10.0,
                           cameras=(CameraSpec("ego_view", 128, 160),),
                           state_slices={"joints": (0, 7)}, action_slices={"joints": (0, 7)})
    r7 = MockRobotAdapter(spec=spec7)
    assert r7.read_object_positions() == {}, "arm7 has no carry slice, so no objects"
    LiveController(r7, MockPolicy(horizon=2), task, rate_hz=200.0).run(max_chunks=2)  # no flag: fine
    try:
        LiveController(r7, MockPolicy(horizon=2), task, rate_hz=200.0).run(max_chunks=2, stop_on_success=True)
        raise AssertionError("expected ValueError for stop_on_success on a robot with no object")
    except ValueError as e:
        assert "cube_red" in str(e), e
    print("PASS arbitrary-dim robot runs; stop_on_success without objects fails loud with a clear error")

    # G1 build_env is a clear, specific stub on CPU (no Isaac needed to see the message).
    assert hasattr(G1InspireAdapter, "build_env")
    try:
        G1InspireAdapter.build_env(seed=1000)
        raise AssertionError("build_env should raise")
    except NotImplementedError as e:
        assert "expert.py" in str(e) and "Isaac script" in str(e), e
    print("PASS G1 build_env raises a clear, specific NotImplementedError (not a cryptic ImportError)")

    print("success test OK")


if __name__ == "__main__":
    main()
