"""Run sim/record_front.py on the CPU against a fake kinematic world: fake_isaac.py [record_front options].

A closed hand carries any cube within 6 cm of its grasp point; nothing else is physics. This checks the script's
own logic (layouts, pick order, batching, episode writing), NOT whether the real grasp works.
"""
import os
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import torch

SIM = Path(__file__).resolve().parents[1] / "sim"
sys.path.insert(0, str(SIM))
T = types.SimpleNamespace


def module(name, **attrs):
    sys.modules[name] = m = types.ModuleType(name)
    m.__dict__.update(attrs)
    return m


def quat_mul(a, b):  # xyzw
    av, aw, bv, bw = a[..., :3], a[..., 3:], b[..., :3], b[..., 3:]
    av, bv = torch.broadcast_tensors(av, bv)
    return torch.cat([aw * bv + bw * av + torch.cross(av, bv, dim=-1), aw * bw - (av * bv).sum(-1, keepdim=True)], -1)


def quat_apply(q, v):
    xyz, v = torch.broadcast_tensors(q[..., :3], v)
    t = 2 * torch.cross(xyz, v, dim=-1)
    return v + q[..., 3:] * t + torch.cross(xyz, t, dim=-1)


def quat_from_euler_xyz(r, p, y):  # the script only rolls and yaws by small amounts
    h = lambda a: torch.stack([torch.sin(a / 2), torch.cos(a / 2)])
    (sr, cr), (sp, cp), (sy, cy) = h(r), h(p), h(y)
    return torch.stack([cy * sr * cp - sy * cr * sp, cy * cr * sp + sy * sr * cp,
                        sy * cr * cp - cy * sr * sp, cy * cr * cp + sy * sr * sp])


L_HAND = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 22]
R_HAND = [k for k in range(24) if k not in L_HAND]


class Env:
    device = "cpu"

    def __init__(self, cfg, viewer=None):
        n = cfg.num_envs
        self.action = torch.zeros(n, 38)
        self.slip, self.steps = int(os.environ.get("FAKE_SLIP_STEPS", 0)), 0  # env 0 cannot grasp this long
        self.cubes, self.held = {}, {}
        self.eject, self.settled = int(os.environ.get("FAKE_EJECT", 0)), 0  # env 1: this many sorted steps, then red leaves its bin once
        for name in vars(cfg):
            if name.startswith(("cube_", "extra_")):
                self.cubes[name] = self._body(torch.zeros(n, 3))
        self.bin_floors = {name: torch.zeros(n, 3) for name in vars(cfg) if name.startswith("bin_") and name.endswith("floor")}
        self.robot = self._body(None)
        self.robot.body_names = ["left_wrist_yaw_link", "right_wrist_yaw_link"]
        idle = torch.tensor(((-0.1487, 0.2038, 1.0952), (0.1487, 0.2038, 1.0952)))  # IDLE_L, IDLE_R
        self.robot.data.body_pos_w = T(torch=idle.repeat(n, 1, 1))
        self.robot.data.root_pos_w = T(torch=torch.zeros(n, 3))
        self.robot.data.root_quat_w = T(torch=torch.tensor((0.0, 0.0, 0.0, 1.0)).repeat(n, 1))
        frames = torch.zeros(n, 256, 256, 3, dtype=torch.uint8)
        sensors = {"camera": T(data=T(output={"rgb": T(torch=frames)}), update=lambda *a, **k: None,
                               set_world_poses_from_view=lambda *a: None)} if hasattr(cfg, "camera") else {}
        frames[..., 1] = 200  # a green policy frame, to be found again in the PNG and the video inset
        if hasattr(cfg, "view"):
            view = torch.zeros(n, 720, 1280, 3, dtype=torch.uint8)
            sensors["view"] = T(data=T(output={"rgb": T(torch=view)}), update=lambda *a, **k: None,
                                set_world_poses_from_view=lambda *a: None)
        env = self

        class Scene(dict):
            env_origins = torch.zeros(n, 3)

        self.scene = Scene(robot=self.robot, **self.cubes)
        for name, pos in self.bin_floors.items():
            self.scene[name] = self._writer(pos)
        for name in vars(cfg):
            if name.startswith("bin_") and name not in self.scene:
                self.scene[name] = self._writer(torch.zeros(n, 3))
        env.scene.sensors = sensors
        self.sim = T(render=lambda: None)

    def _writer(self, store):
        def write(root_pose, env_ids):
            store[env_ids] = root_pose[:, :3].clone()

        return T(write_root_pose_to_sim_index=write, write_root_velocity_to_sim_index=lambda **k: None)

    def _body(self, store):
        if store is None:
            return T(data=T())
        body = self._writer(store)
        body.data = T(root_pos_w=T(torch=store))
        return body

    def reset(self):
        self.held.clear()

    def _eject(self):
        sorted_up = all(any((b.data.root_pos_w.torch[1, :2] - f[1, :2]).abs().max() < 0.05 for f in self.bin_floors.values())
                        for b in self.cubes.values()) and not any(e == 1 for e, _ in self.held)
        self.settled = self.settled + 1 if sorted_up else 0
        if self.settled == self.eject:
            self.cubes["cube_red"].data.root_pos_w.torch[1] = torch.tensor((0.0, 0.22, 1.005))
            self.eject = 0

    def step(self, a):
        self.steps += 1
        self.action = a.clone()
        if self.eject:
            self._eject()
        n = len(a)
        wr = torch.stack([a[:, 0:3], a[:, 7:10]], 1)
        self.robot.data.body_pos_w.torch[:] = wr
        for e in range(n):
            for hand, slots in enumerate((L_HAND, R_HAND)):
                closed = float(a[e, 14:][slots].sum()) > 1.0
                grasp = wr[e, hand] + torch.tensor((-0.016 if hand else 0.016, 0.19, -0.004))
                key = (e, hand)
                if closed and key not in self.held and not (e == 0 and self.steps < self.slip):
                    for body in self.cubes.values():
                        p = body.data.root_pos_w.torch[e]
                        if (p - grasp).norm() < 0.06:
                            self.held[key] = (body, p - wr[e, hand])
                            break
                if key in self.held:
                    body, rel = self.held[key]
                    p = body.data.root_pos_w.torch[e]
                    if closed:
                        p[:] = wr[e, hand] + rel
                    else:  # fall onto a bin floor or the table
                        inside = any((p[:2] - f[e, :2]).abs().max() < 0.05 for f in self.bin_floors.values())
                        p[2] = 0.98 + 0.025 + (0.008 if inside else 0.0)
                        del self.held[key]


def hand_pose(env, fraction, slots=L_HAND):
    out = torch.zeros(24)
    out[slots] = fraction
    return out


def read_state(env):
    state = env.action.clone()
    state[:, 0:3], state[:, 7:10] = env.robot.data.body_pos_w.torch[:, 0], env.robot.data.body_pos_w.torch[:, 1]
    state[:, [6, 13]] = 1.0
    return state


class Client:
    """Stands in for groot/policy_client.py: holds still."""

    def __init__(self, host, port):
        self.calls = 0

    def _request(self, endpoint, data=None):
        return {}

    def get_action(self, state, frame, instruction):
        assert state.shape == (38,) and frame.shape == (256, 256, 3) and instruction
        return np.repeat(state[None].astype(np.float32), 16, 0)


class AppLauncher:
    def __init__(self, args):
        left = [int(os.environ.get("FAKE_APP_CALLS", 0))]  # 0 = the window is never closed

        def is_running():
            left[0] -= 1
            return left[0] != 0

        self.app = T(is_running=is_running, close=lambda: None)


module("isaaclab", FAKE=True)  # run records say simulator "fake"
module("isaaclab.app", AppLauncher=AppLauncher)
module("isaaclab.assets", RigidObjectCfg=MagicMock())
module("isaaclab.sensors", CameraCfg=MagicMock())
module("isaaclab.utils")
module("isaaclab_visualizers")
module("isaaclab_visualizers.kit", KitVisualizerCfg=MagicMock())
module("carb", settings=MagicMock())
module("isaaclab.utils.math", quat_apply=quat_apply, quat_mul=quat_mul, quat_from_euler_xyz=quat_from_euler_xyz)


class BaseSceneCfg:
    def __init__(self, num_envs=1, env_spacing=2.5):
        self.num_envs = num_envs
        self.light = T(spawn=T(intensity=2000.0))


module("common", torch=torch, sim_utils=MagicMock(), configclass=lambda c: c, BaseSceneCfg=BaseSceneCfg,
       box=lambda *a, **k: None, cube=lambda *a, **k: None, make_env=Env, hand_pose=hand_pose, read_state=read_state,
       L_HAND=L_HAND, R_HAND=R_HAND, QUAT=(0.0, 0.0, 0.707, 0.707), IDLE_L=(-0.1487, 0.2038, 1.0952),
       IDLE_R=(0.1487, 0.2038, 1.0952))
module("policy_client", PolicyClient=Client, INSTRUCTIONS={"sort": "sort", "stack": "stack"})

sys.argv[0] = str(SIM / "record_front.py")
runpy.run_path(sys.argv[0], run_name="__main__")
