"""Drive the SO-101 sim through framework.LiveController, a GR00T server and the assist layer.

isaac62 python with so101_pickplace installed, run_gr00t_server.py on --port:  so101_live.py --episodes 5
(pyzmq/msgpack: GROOT_PYLIBS, see so101_eval.py).  NEVER RUN YET: the env setup mirrors so101_eval.py.
"""

import argparse
import json
import sys
from pathlib import Path

from isaaclab.app import add_launcher_args, launch_simulation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=5555)
parser.add_argument("--units", default="rad", help="unit the served model was trained in")
parser.add_argument("--dataset", help="training dataset dir, required with --units deg")
parser.add_argument("--episodes", type=int, default=5)
parser.add_argument("--max_chunks", type=int, default=120)  # x 8 rows @ 30 Hz = 32 s
parser.add_argument("--no-assist", action="store_true", help="only log failures, never intervene")
add_launcher_args(parser)
args = parser.parse_args()
args.enable_cameras = True

from framework.models.assisted_so101 import So101AssistedPolicy  # noqa: E402
from framework.models.groot_so101 import GrootSO101Policy  # noqa: E402
from framework.robots.so101 import So101Adapter  # noqa: E402
from framework.runtime.live import LiveController  # noqa: E402
from framework.tasks import so101_pickplace as task_module  # noqa: E402,F401
from framework.registry import get_task  # noqa: E402

policy = GrootSO101Policy(port=args.port, units=args.units, dataset=args.dataset)
policy.load()  # fail before the slow simulator start

import gymnasium as gym  # noqa: E402

import so101_pickplace  # noqa: E402,F401
from isaaclab_tasks.contrib.stack import mdp as stack_mdp  # noqa: E402
from isaaclab_tasks.contrib.stack.config.so101 import stack_joint_teleop_env_cfg as teleop  # noqa: E402
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg  # noqa: E402

cfg = parse_env_cfg("SO101-PickPlace-Bin-IK-Abs-v0", device="cuda:0", num_envs=1)
joints = dict(asset_name="robot", scale=1.0, use_default_offset=False)
cfg.actions = teleop.SO101JointTeleopActionsCfg(
    arm_action=stack_mdp.JointPositionActionCfg(
        joint_names=["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll"], **joints),
    gripper_action=stack_mdp.JointPositionActionCfg(joint_names=["gripper"], **joints),
)
cfg.seed = 1000
# cube_dropped too: its auto-reset would hide the fall from the assist layer and credit a fresh episode to this one
cfg.terminations.success = cfg.terminations.time_out = cfg.terminations.cube_dropped = None

with launch_simulation(cfg, args):
    env = gym.make("SO101-PickPlace-Bin-IK-Abs-v0", cfg=cfg).unwrapped
    robot, task = So101Adapter(env), get_task("so101_pickplace")
    assisted = So101AssistedPolicy(policy, task, robot.read_object_positions, assist=not args.no_assist)
    controller = LiveController(robot, assisted, task)
    for episode in range(args.episodes):
        controller.run(max_chunks=args.max_chunks, stop_on_success=True)
        print(f"[EPISODE {episode}] {assisted.end_episode(controller.succeeded)}", flush=True)
    print(json.dumps(assisted.report()), flush=True)
    env.close()
