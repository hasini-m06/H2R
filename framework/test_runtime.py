"""GPU-free runtime test. Run: python framework/test_runtime.py (numpy only).

Proves the mock live loop runs N chunks, produces right-shaped chunks, re-queries once per chunk boundary
(predict calls == chunks, apply calls == chunks x horizon), paces near the target rate, and that camera
frames match the robot's CameraSpec.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import framework  # noqa: F401
import framework.robots.mock  # noqa: F401  (registers the "mock" robot)
from framework.models.mock import MockPolicy
from framework.registry import get_robot, get_task, list_robots
from framework.robots.mock import MockRobotAdapter
from framework.runtime.camera import MockCameraSource, open_camera
from framework.runtime.live import LiveController


class _CountingPolicy(MockPolicy):
    def __init__(self, horizon):
        super().__init__(horizon=horizon)
        self.predicts = 0

    def predict(self, obs):
        self.predicts += 1
        return super().predict(obs)


class _CountingRobot(MockRobotAdapter):
    def __init__(self, **kw):
        super().__init__(**kw)
        self.applies = 0

    def apply_action(self, row):
        self.applies += 1
        super().apply_action(row)


def main() -> None:
    # mock robot registers only when its module is imported (keeps selftest's list_robots invariant).
    assert "mock" in list_robots() and get_robot("mock") is MockRobotAdapter
    print("PASS mock robot registered on module import:", list_robots())

    # camera frames match the robot's CameraSpec.
    robot0 = MockRobotAdapter()
    cam_spec = robot0.spec.cameras[0]
    frame = robot0.read_cameras()[cam_spec.name]
    assert frame.shape == cam_spec.shape and frame.dtype == np.uint8, (frame.shape, frame.dtype)
    assert open_camera("mock", cam_spec).read().shape == cam_spec.shape
    print("PASS camera frame matches spec", cam_spec.shape, frame.dtype)

    # start state is non-degenerate: quaternion slices are identity (0,0,0,1), not zeros.
    s = robot0.read_state()
    assert s[6] == 1.0 and s[13] == 1.0, s[:14]
    print("PASS mock start state has identity quaternions")

    # live loop: 3 chunks, horizon 4, 10 Hz.
    horizon, chunks, rate = 4, 3, 10.0
    robot = _CountingRobot(camera=MockCameraSource(cam_spec))
    policy = _CountingPolicy(horizon)
    ctrl = LiveController(robot, policy, get_task("cube_sort"), rate_hz=rate)

    seen = []
    ctrl.run(max_chunks=chunks, on_step=seen.append)

    assert len(seen) == chunks, len(seen)
    for r in seen:
        assert r.chunk_shape == (horizon, robot.spec.action_dim), r.chunk_shape
        assert r.requeried and r.rows_applied == horizon
    # re-query boundary: one predict per chunk, horizon applies per chunk.
    assert policy.predicts == chunks, policy.predicts
    assert robot.applies == chunks * horizon, robot.applies
    print(f"PASS loop ran {chunks} chunks; predicts={policy.predicts} applies={robot.applies} "
          f"(1 re-query/chunk, {horizon} rows/chunk)")

    # pacing: achieved row rate within tolerance of target (generous for a shared CI box).
    assert 0.7 * rate <= ctrl.achieved_hz <= 1.15 * rate, ctrl.achieved_hz
    print(f"PASS pacing: achieved {ctrl.achieved_hz:.2f} Hz vs target {rate:.1f} Hz "
          f"({ctrl._rows_total} rows in {ctrl._run_seconds:.2f}s)")

    # arbitrary-dim robot: "any robot" is demonstrable.
    from framework.robots.base import CameraSpec, EmbodimentSpec

    spec7 = EmbodimentSpec("arm7", state_dim=7, action_dim=7, action_hz=10.0,
                           cameras=(CameraSpec("ego_view", 128, 160),),
                           state_slices={"joints": (0, 7)}, action_slices={"joints": (0, 7)})
    r7 = MockRobotAdapter(spec=spec7)
    assert r7.read_state().shape == (7,)
    assert r7.read_cameras()["ego_view"].shape == (128, 160, 3)
    LiveController(r7, MockPolicy(horizon=2), get_task("cube_sort"), rate_hz=50.0).run(max_chunks=2)
    print("PASS arbitrary-dim robot (7-D, 128x160) runs through the same loop")

    print("runtime test OK")


if __name__ == "__main__":
    main()
