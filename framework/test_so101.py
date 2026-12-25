"""SO-101 adapters and assist layer. GPU-free and Isaac-free: fake env, fake transport, mock robot.

The last test talks to GR00T's own server code (isaac/groot/fake_server.py, no model) when a GR00T python
exists; this file doubles as its client: `python test_so101.py PORT` (needs zmq + msgpack).
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np

import framework.robots.mock  # noqa: F401
from framework.models.assisted_so101 import KNOWLEDGE, So101AssistedPolicy
from framework.models.base import ActionChunk, Observation, PolicyAdapter
from framework.models.groot_so101 import GrootSO101Policy
from framework.registry import get_robot, get_task
from framework.robots.so101 import LOWER, SO101_SPEC, UPPER, So101Adapter
from framework.runtime.live import LiveController

TASK = get_task("so101_pickplace")
HOME = np.array([-0.012, -0.62, 0.817, 0.606, 0.01, 0.0], np.float32)  # demo start pose
CUBE = np.array([0.20, 0.08, 0.017], np.float32)


def observation(state=HOME):
    frames = {c: np.zeros((480, 640, 3), np.uint8) for c in ("front", "wrist")}
    return Observation(state=np.asarray(state, np.float32), frames=frames, instruction="x")


def raises(error, fn):
    try:
        fn()
    except error:
        return True
    return False


class Server:
    """Fake transport: echoes the state it was sent as 16 action rows."""

    def __init__(self, cameras=("front", "wrist"), bad=None):
        self.cameras, self.bad, self.sent = list(cameras), bad, None

    def _request(self, endpoint, data=None):
        if endpoint == "get_modality_config":
            return {"video": {"modality_keys": self.cameras}}
        if endpoint == "get_action":
            self.sent = data["observation"]
            out = {k: np.repeat(v, 16, axis=1) for k, v in self.sent["state"].items()}
            if self.bad is not None:
                out["gripper"] = out["gripper"] * self.bad
            return [out, {}]
        return {}


def test_policy_wire_format_and_units(tmp_path):
    server = Server()
    policy = GrootSO101Policy(client=server)
    policy.load()
    chunk = policy.predict(observation()).actions
    assert chunk.shape == (8, 6) and np.allclose(chunk, HOME)
    assert server.sent["video"]["wrist"].shape == (1, 1, 480, 640, 3)
    assert server.sent["state"]["single_arm"].shape == (1, 1, 5)
    assert server.sent["language"]["annotation.human.task_description"] == [["x"]]

    (tmp_path / "meta").mkdir()
    (tmp_path / "meta/info.json").write_text(json.dumps({"units": "deg"}))
    degrees = GrootSO101Policy(client=server, units="deg", dataset=str(tmp_path))
    degrees.load()
    assert np.allclose(degrees.predict(observation()).actions, HOME, atol=1e-5)  # deg on the wire, rad outside
    assert np.isclose(server.sent["state"]["single_arm"][0, 0, 1], np.degrees(HOME[1]), atol=1e-4)
    assert raises(ValueError, lambda: GrootSO101Policy(units="deg"))
    assert raises(ValueError, lambda: GrootSO101Policy(units="rad", dataset=str(tmp_path)))


def test_policy_refuses_bad_server():
    assert raises(RuntimeError, GrootSO101Policy(client=Server(cameras=["ego_view"])).load)
    for bad in (np.nan, 1e6):
        policy = GrootSO101Policy(client=Server(bad=bad))
        state = np.r_[HOME[:5], 1.0]
        assert raises(ValueError, lambda: policy.predict(observation(state)))


def test_adapter_against_fake_env():
    import pytest

    torch = pytest.importorskip("torch")

    class Env:
        num_envs, device = 1, "cpu"

        def __init__(self):
            self.actions = []

        def _obs(self):
            image = torch.zeros((1, 480, 640, 3), dtype=torch.uint8)
            return {"policy": {"joint_pos": torch.tensor(HOME[None]), "cube_pos": torch.tensor(CUBE[None]),
                               "front": image, "wrist": image}}

        def reset(self):
            return self._obs(), {}

        def step(self, action):
            self.actions.append(action)
            return self._obs(), 0, False, False, {}

    env = Env()
    robot = So101Adapter(env)
    robot.reset()
    assert np.allclose(robot.read_state(), HOME) and list(robot.read_cameras()) == ["front", "wrist"]
    assert np.allclose(robot.read_object_positions()["cube_red"], CUBE)
    robot.apply_action(UPPER + 0.1)  # small overshoot is clipped
    assert env.actions[0].shape == (1, 6) and np.allclose(env.actions[0][0], UPPER, atol=1e-6)
    assert raises(ValueError, lambda: robot.apply_action(np.degrees(HOME)))
    assert raises(ValueError, lambda: robot.apply_action(np.full(6, np.nan)))


def test_control_loop_on_mock_robot():
    robot = get_robot("mock_so101")()
    policy = GrootSO101Policy(client=Server())
    controller = LiveController(robot, policy, TASK, rate_hz=0)
    controller.run(max_chunks=2)
    assert controller.last_result.chunk_shape == (8, 6)
    assert {k: v.shape for k, v in robot.read_cameras().items()} == {c.name: c.shape for c in SO101_SPEC.cameras}


def test_success_predicate():
    bins = np.array([TASK.targets[0].xy])
    assert TASK.success(np.array([[0.20, -0.10, 0.019]]), bins) == [True]
    assert TASK.success(np.array([[0.20, -0.10, 0.045]]), bins) == [False]  # still held under the rim
    assert TASK.success(CUBE[None], bins) == [False]


class Hold(PolicyAdapter):
    name = "hold"
    row = None

    def load(self):
        pass

    def predict(self, obs):
        return ActionChunk(np.tile(obs.state if self.row is None else self.row, (8, 1)))


def assist(**kw):
    cube = {"cube_red": CUBE.copy()}
    policy = So101AssistedPolicy(Hold(), TASK, lambda: cube, **kw)
    return policy, cube


def run(policy, gripper=0.0, arm=HOME):
    return policy.predict(observation(np.r_[arm[:5], gripper])).actions


def reasons(policy):
    return [e["reason"] for e in policy.events]


def test_start_pose_and_a_good_grasp_are_not_failures():
    policy, cube = assist()
    for gripper in (0.0, 1.7, 0.18):
        run(policy, gripper)
    cube["cube_red"][2] = 0.13
    run(policy, 0.18)
    cube["cube_red"][:] = 0.20, -0.10, 0.019
    run(policy, 1.7)
    assert not policy.events and policy.end_episode(True) == "learned_success"


def test_missed_grasp_recovers_to_start_pose():
    policy, _ = assist()
    run(policy)
    away = HOME + np.array([0.5, 0.5, -0.5, 0.3, 0, 0], np.float32)
    run(policy, 1.7, away)
    rows = run(policy, 0.0, away)
    assert reasons(policy) == ["missed_grasp"] and policy.events[0]["took_over"]
    assert rows[0, 5] == np.float32(KNOWLEDGE["recovery_open_rad"])
    assert np.abs(np.diff(rows[:, :5], axis=0)).max() <= KNOWLEDGE["recovery_step_rad"] + 1e-6
    arm = rows[-1]
    for _ in range(3):
        rows = run(policy, arm[5], arm)
        arm = rows[-1]
    assert policy.events[0]["recovered"] and reasons(policy) == ["missed_grasp"]
    assert np.allclose(arm, HOME) and policy.end_episode(True) == "assisted_success"


def test_dropped_stalled_and_fallen():
    policy, cube = assist()
    run(policy)
    cube["cube_red"][2] = 0.10
    run(policy, 0.18)
    cube["cube_red"][2] = 0.017
    run(policy, 0.18)
    assert reasons(policy) == ["dropped"]

    policy, _ = assist(assist=False)
    for _ in range(KNOWLEDGE["stall_chunks"] + 1):
        assert np.allclose(run(policy), HOME)  # log only, never intervenes
    assert reasons(policy) == ["no_progress"]

    policy, cube = assist()
    cube["cube_red"][2] = -0.5
    run(policy)
    assert reasons(policy) == ["dropped"] and not policy.events[0]["took_over"]


def test_safety_gate_holds():
    policy, _ = assist()
    policy.learned.row = np.degrees(HOME)
    assert np.allclose(run(policy), HOME) and reasons(policy) == ["invalid_action"]
    assert policy._valid(np.tile(LOWER, (2, 1)))


def test_round_trip_through_groot_server():
    import pytest

    groot_py = Path(os.environ.get("GROOT_PYTHON", Path.home() / "miniconda3/envs/gr00t/bin/python"))
    repo = Path(os.environ.get("GROOT_REPO", Path.home() / "robotics/Isaac-GR00T"))
    if not (groot_py.is_file() and repo.is_dir()):
        pytest.skip("no GR00T python / checkout")
    env = {**os.environ, "PYTHONPATH": str(repo), "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1",
           "PYTHONDONTWRITEBYTECODE": "1"}
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    server = subprocess.Popen([str(groot_py), str(ROOT / "isaac/groot/fake_server.py"), str(port), "so101"], env=env)
    try:
        r = subprocess.run([str(groot_py), __file__, str(port)], env=env, capture_output=True, text=True, timeout=300)
        assert r.returncode == 0 and "round trip OK" in r.stdout, r.stdout + r.stderr[-3000:]
    finally:
        server.terminate()
        server.wait(timeout=30)


if __name__ == "__main__":
    policy = GrootSO101Policy(port=int(sys.argv[1]), timeout_ms=240000)
    policy.load()
    chunk = policy.predict(observation()).actions
    assert chunk.shape == (8, 6) and np.allclose(chunk[:, 1:], HOME[1:], atol=1e-6)
    assert np.allclose(chunk[:, 0], HOME[0] + 0.01 * np.arange(8), atol=1e-6)
    print("round trip OK")
