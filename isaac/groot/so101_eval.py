"""Closed-loop SO-101 evaluation in Isaac Lab with joint-position actions (the dataset's action space).

isaac62 python, with the so101_pickplace package installed:
  so101_eval.py --label ckpt-10000             against a GR00T server (serve.sh, port 5555); --episodes per split
  so101_eval.py --replay DEMOS.hdf5            no model: replay recorded targets to check env + action mapping
Needs pyzmq + msgpack for the server mode; if isaac62 lacks them: pip install --target DIR pyzmq msgpack
and set GROOT_PYLIBS=DIR.
A model trained on --units deg data needs --units deg --dataset TRAIN_DIR (the sim itself is always radians).

Splits (cube position, fixed by --seed): "in" = the original +-5 cm box, bin fixed; "wide" = inside the wide
training box but outside the original one; "out" = outside both, held out from every model. Bin moves in the
last two. Each episode is appended to --results (JSON lines); --videos DIR keeps front|wrist video of each one.
"""

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path

# keep in step with so101_pickplace/wide_env_cfg.py (outside this repo) and pickplace_env_cfg.py
NARROW = ((0.15, 0.25), (0.03, 0.13))
WIDE = ((0.13, 0.26), (0.02, 0.16))
OUTER = ((0.11, 0.29), (0.01, 0.20))
BIN_NOMINAL, BIN_WIDE = (0.20, -0.10), ((0.17, 0.23), (-0.13, -0.08))
MAX_REACH = 0.31  # [m] cube distance from the base; a guess, not measured
SPLITS = ("in", "wide", "out")


def inside(x, y, box):
    return box[0][0] <= x <= box[0][1] and box[1][0] <= y <= box[1][1]


def layouts(split, n, seed):
    """n fixed (cube x, cube y, cube yaw, bin x, bin y) for a split."""
    rng = random.Random(f"{seed}:{split}")
    box, excluded = {"in": (NARROW, None), "wide": (WIDE, NARROW), "out": (OUTER, WIDE)}[split]
    out = []
    while len(out) < n:
        x, y = rng.uniform(*box[0]), rng.uniform(*box[1])
        if (excluded and inside(x, y, excluded)) or math.hypot(x, y) > MAX_REACH:
            continue
        yaw = math.radians(rng.uniform(-15, 15) if split == "in" else rng.uniform(-45, 45))
        bin_xy = BIN_NOMINAL if split == "in" else (rng.uniform(*BIN_WIDE[0]), rng.uniform(*BIN_WIDE[1]))
        out.append((x, y, yaw, *bin_xy))
    return out


def self_test():
    for split in SPLITS:
        a = layouts(split, 200, 1000)
        assert a == layouts(split, 200, 1000) and a[:5] == layouts(split, 5, 1000) and a != layouts(split, 200, 1)
        for x, y, *_ in a:
            assert inside(x, y, {"in": NARROW, "wide": WIDE, "out": OUTER}[split])
            assert split != "wide" or not inside(x, y, NARROW)
            assert split != "out" or not inside(x, y, WIDE)
    # cube (half size 0.015) and bin (half width ~0.0625) can never overlap
    assert OUTER[1][0] - 0.015 > BIN_WIDE[1][1] + 0.0625
    print("self-test OK")


if __name__ == "__main__" and "--self-test" in sys.argv:
    self_test()
    sys.exit()

if __name__ == "__main__" and "--layouts" in sys.argv:  # --layouts SEED...: every evaluated cube xy, as JSON
    seeds = sys.argv[sys.argv.index("--layouts") + 1:]
    print(json.dumps([p[:2] for seed in seeds for s in SPLITS for p in layouts(s, 10, int(seed))]))
    sys.exit()

from isaaclab.app import add_launcher_args, launch_simulation  # noqa: E402

sys.path.append(str(Path(__file__).resolve().parent))
from so101_to_lerobot import TASK, demos, state_action, write_video  # noqa: E402
from so101_units import UNITS, check_units, from_rad, to_rad  # noqa: E402

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--replay", help="HDF5 demos to replay instead of querying a policy")
parser.add_argument("--units", choices=UNITS, default="rad", help="unit the served model was trained in")
parser.add_argument("--dataset", help="the model's training dataset dir; its recorded unit must equal --units")
parser.add_argument("--episodes", type=int, default=10, help="per split")
parser.add_argument("--splits", nargs="+", choices=SPLITS, default=list(SPLITS))
parser.add_argument("--visuals", choices=("nominal", "wide"), default="nominal", help="wide: camera/cube shade jitter")
parser.add_argument("--label", help="which checkpoint the server holds; recorded in the results")
parser.add_argument("--results", default=str(Path(__file__).resolve().parents[2] / "data/so101/eval_results.jsonl"))
parser.add_argument("--host", default="127.0.0.1")
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--horizon", type=int, default=8, help="actions executed per query (of 16)")
parser.add_argument("--max_steps", type=int, default=450)
parser.add_argument("--seed", type=int, default=1000)
parser.add_argument("--videos", help="directory for one mp4 per episode")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True
if args.dataset:
    check_units(args.dataset, args.units)
elif args.units != "rad":
    parser.error("--units deg needs --dataset: a radian model served as degrees cannot be detected from its output")
if not args.replay and not args.label:
    parser.error("--label is required: the server does not say which checkpoint it serves")

if not args.replay:
    from policy_client import PolicyClient, zmq  # finds zmq/msgpack in GROOT_PYLIBS

    class Client(PolicyClient):
        def __init__(self):  # PolicyClient's own init only accepts the G1 checkpoint
            self.address, self.timeout_ms = f"tcp://{args.host}:{args.port}", 60000
            self.context = zmq.Context()
            keys = self._request("get_modality_config")["video"]["modality_keys"]
            if keys != ["front", "wrist"]:
                sys.exit(f"server is not serving an SO-101 checkpoint: video keys {keys}")

    client = Client()  # fail before the slow simulator start

import gymnasium as gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

import so101_pickplace  # noqa: E402,F401
from isaaclab_tasks.contrib.stack import mdp as stack_mdp  # noqa: E402
from isaaclab_tasks.contrib.stack.config.so101 import stack_joint_teleop_env_cfg as teleop  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

# the IK-Abs env the data came from (same high-PD gains), driven by joint targets instead of IK
env_id = f"SO101-PickPlace-Bin-{'Wide-' if args.visuals == 'wide' else ''}IK-Abs-v0"
cfg = parse_env_cfg(env_id, device="cuda:0", num_envs=1)
joints = dict(asset_name="robot", scale=1.0, use_default_offset=False)
cfg.actions = teleop.SO101JointTeleopActionsCfg(
    arm_action=stack_mdp.JointPositionActionCfg(
        joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], **joints),
    gripper_action=stack_mdp.JointPositionActionCfg(joint_names=["gripper"], **joints),
)
cfg.seed = args.seed
success_term, cfg.terminations.success, cfg.terminations.time_out = cfg.terminations.success, None, None
cfg.terminations.cube_dropped = None  # its auto-reset would give a fallen cube a new layout inside the same episode


def read_state(group):
    return {k: read_state(v) if hasattr(v, "keys") else torch.tensor(v[:], device="cuda:0") for k, v in group.items()}


with launch_simulation(cfg, args):
    env = gym.make(env_id, cfg=cfg).unwrapped
    source = demos([args.replay]) if args.replay else None
    results = []
    if args.replay:
        plan = [(None, None)] * args.episodes
    else:
        plan = [(s, pose) for s in args.splits for pose in layouts(s, args.episodes, args.seed)]
        Path(args.results).parent.mkdir(parents=True, exist_ok=True)
    for episode, (split, pose) in enumerate(plan):
        obs, _ = env.reset(seed=None if args.replay else args.seed + episode)
        if not args.replay:
            x, y, yaw, bin_x, bin_y = pose
            state = env.scene.get_state(is_relative=True)
            cube, bin_ = state["rigid_object"]["cube"], state["rigid_object"]["bin"]
            cube["root_pose"][0] = torch.tensor([x, y, 0.017, 0, 0, math.sin(yaw / 2), math.cos(yaw / 2)])  # xyzw
            cube["root_velocity"][:] = 0
            bin_["root_pose"][0, :2] = torch.tensor([bin_x, bin_y])
            obs, _ = env.reset_to(state, torch.tensor([0], device=env.device), is_relative=True)
        if args.replay:
            item = next(source, None)
            if item is None:
                break
            queue = list(state_action(item[1])[1])
            obs, _ = env.reset_to(read_state(item[1]["initial_state"]),
                                  torch.tensor([0], device=env.device), is_relative=True)
        else:
            queue = []
            client._request("reset", {"options": None})
        streak, frames = 0, []
        for _ in range(args.max_steps):
            if args.videos:
                frames.append(np.concatenate([obs["policy"][c][0].cpu().numpy() for c in ("front", "wrist")], 1)
                              .astype(np.uint8))
            if not queue:
                if args.replay:
                    break
                p = obs["policy"]
                state = from_rad(p["joint_pos"][0].cpu().numpy(), args.units)
                observation = {
                    "video": {c: p[c][0].cpu().numpy()[None, None].astype(np.uint8) for c in ("front", "wrist")},
                    "state": {"single_arm": state[None, None, :5], "gripper": state[None, None, 5:]},
                    "language": {"annotation.human.task_description": [[TASK]]},
                }
                action, _info = client._request("get_action", {"observation": observation, "options": None})
                chunk = np.concatenate([action["single_arm"][0], action["gripper"][0]], axis=1)
                if chunk.shape[1] != 6 or not np.isfinite(chunk).all():
                    sys.exit(f"bad action from server: {chunk.shape}")
                queue = list(to_rad(chunk[: args.horizon], args.units))
            obs, *_ = env.step(torch.tensor(np.asarray(queue.pop(0))[None], dtype=torch.float32, device=env.device))
            streak = streak + 1 if bool(success_term.func(env, **success_term.params)[0]) else 0
            if streak >= 10:
                break
        results.append(streak >= 10 or (bool(args.replay) and streak > 0))
        print(f"[EPISODE {episode}] split={split} success={results[-1]}", flush=True)
        if frames:
            write_video(Path(args.videos) / f"ep{episode:02d}_{split}_{'ok' if results[-1] else 'fail'}.mp4",
                        np.stack(frames))
        if not args.replay:
            row = {"time": time.strftime("%F %T"), "label": args.label, "split": split, "episode": episode,
                   "seed": args.seed, "visuals": args.visuals, "horizon": args.horizon, "max_steps": args.max_steps,
                   "cube_xy_yaw": pose[:3], "bin_xy": pose[3:], "success": bool(results[-1])}
            with open(args.results, "a") as f:  # appended per episode, so a crash keeps what already ran
                f.write(json.dumps(row) + "\n")
    if not args.replay:
        for s in args.splits:
            got = [r for r, (split, _) in zip(results, plan) if split == s]
            print(f"SO101 {s}: {sum(got)}/{len(got)}", flush=True)
    print(f"SO101 SUCCESS {sum(results)}/{len(results)}", flush=True)
    env.close()
