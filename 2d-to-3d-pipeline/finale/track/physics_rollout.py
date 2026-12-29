"""Physics rollout of a trained SuperMimic policy on the Unitree G1 in MuJoCo.

Runs in the SuperMimic venv (it needs mjlab and supermimic):
  .venv/bin/python -I physics_rollout.py MOTION.npz CHECKPOINT_DIR RETARGET_REPORT.json OUT_DIR [--seeds 0,1,2,3,4] [--zero]

Reads: MOTION.npz (mjlab reference motion, 50 fps), CHECKPOINT_DIR/{world_model.pt, actor.pt} (or none with --zero),
       RETARGET_REPORT.json (joint names, in the CSV column order the retarget stage writes).
Writes: OUT_DIR/seed_<k>/motion.csv and report.json (base xyz, base quaternion xyzw, joint angles in rad; the layout
        robot_demo.py reads), and OUT_DIR/summary.json (all seeds).

--zero runs a baseline that sends zero actions through the same code path. A policy only counts if it beats it.
The recording is taken before each env step, so it is always a valid state. The env resets itself after a
termination or at the end of the reference, so recording stops when the motion's time index wraps or the env terminates.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

import mjlab.tasks  # noqa: F401
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg

import supermimic.tasks  # noqa: F401
from supermimic.runners.supermimic_runner import SuperMimicRunnerCfg, build_actor, build_world_model
from supermimic.scripts.viewers import SuperMimicViewerMixin

TASK = "SuperMimic-GenCoord-G1"
MOCAP_FPS = 50.0  # mjlab reference motions are stored at 50 fps


class _Headless(SuperMimicViewerMixin):
    """The viewer's own policy step (ground-truth observations), without a window."""

    def __init__(self, env, policy, dynamics, representation, sim_context, task_specs, steps):
        self.env = env
        self.policy = policy
        self._is_paused = False
        self._step_count = 0
        self._stats_steps = 0
        self.setup_supermimic(dynamics, representation, steps, sim_context, task_specs, "motion")

    def pause(self) -> None:  # the viewer's step calls this after an error; the caller reads _last_error
        self._is_paused = True


def _arg(name: str, default: str) -> str:
    return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default


def _run_seed(env, head, cmd, names, qadr, seed: int, ref: dict, fps: float, out: Path) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    snaps, times = [], []
    state = {"terminated": False, "term": None, "ended": False}
    orig_step = env.step

    def step(actions):
        t_idx = int(cmd.time_steps[0].item())
        if times and t_idx <= times[-1]:  # the motion wrapped back to its start: stop recording
            state["ended"] = True
        elif not state["ended"]:
            snaps.append(env.unwrapped.sim.data.qpos[0].detach().cpu().numpy().copy())
            times.append(t_idx)
        out_ = orig_step(actions)
        if out_[2].any() and not state["ended"]:  # the env ended the episode: the snapshot above is the last valid state
            tm = env.unwrapped.termination_manager
            term = next((t for t in tm.active_terms if bool(tm.get_term(t)[0])), "unknown")
            state["term"] = term
            # motion_end is the reference running out, not a fall; any other term is a fall
            state["terminated"] = term not in ("motion_end", "time_out")
        return out_

    env.step = step
    env.reset()
    error = None
    max_steps = len(ref["joint_pos"]) + 5
    for _ in range(max_steps):
        if not head.step_and_predict(force=True):
            error = getattr(head, "_last_error", "policy step failed")
            break
        if state["terminated"] or state["ended"]:
            break
    env.step = orig_step

    if not snaps:
        raise RuntimeError(error or "no frames were recorded")
    Q = np.stack(snaps)
    idx = np.array(times)
    n = len(Q)
    base_xyz = Q[:, 0:3]
    base_xyzw = Q[:, [4, 5, 6, 3]]  # MuJoCo stores wxyz; the CSV is xyzw
    joints = Q[:, qadr]
    out.mkdir(parents=True, exist_ok=True)
    np.savetxt(out / "motion.csv", np.hstack([base_xyz, base_xyzw, joints]), delimiter=",", fmt="%.6f")

    ref_idx = np.clip(idx, 0, len(ref["joint_pos"]) - 1)  # the env's own motion index, same 50 fps grid
    joint_err = np.abs(joints - ref["joint_pos"][ref_idx]).mean(axis=1)
    root_err = np.linalg.norm(base_xyz - ref["root_pos_w"][ref_idx], axis=1)
    w, x, y, z = Q[:, 3], Q[:, 4], Q[:, 5], Q[:, 6]
    tilt = np.degrees(np.arccos(np.clip(1 - 2 * (x * x + y * y), -1, 1)))  # tilt of the body's up axis
    survived = n / fps
    motion_s = len(ref["joint_pos"]) / MOCAP_FPS
    report = {
        "seed": seed,
        "joints": names,
        "fps": fps,
        "frames": n,
        "motion_s": round(motion_s, 3),
        "survival_s": round(survived, 3),
        "fell": bool(state["terminated"]),
        "termination": state["term"],
        "completed": bool(state["term"] == "motion_end" or survived >= motion_s - 2.0 / fps),
        "joint_err_rad_median": round(float(np.median(joint_err)), 4),
        "root_err_m_median": round(float(np.median(root_err)), 4),
        "max_tilt_deg": round(float(tilt.max()), 1),
        "error": error,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


def main() -> None:
    motion, ckpt, retarget_report, out = (Path(a) for a in sys.argv[1:5])
    seeds = [int(s) for s in _arg("--seeds", "0").split(",")]
    zero = "--zero" in sys.argv
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    names = json.loads(retarget_report.read_text())["joints"]
    ref_npz = np.load(motion)
    ref = {"joint_pos": ref_npz["joint_pos"], "root_pos_w": ref_npz["root_pos_w"]}

    env_cfg = load_env_cfg(TASK, play=True)  # play: no pushes, no start randomisation, no episode time limit
    env_cfg.scene.num_envs = 1
    env_cfg.commands["motion"].motion_file = str(motion)
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device=device))
    fps = 1.0 / float(env.unwrapped.step_dt)
    cmd = env.unwrapped.command_manager.get_term("motion")

    cfg = SuperMimicRunnerCfg()
    wm = build_world_model(cfg, env, device)
    policy = build_actor(cfg, wm, device)  # also gives the task specs the viewer step needs
    if not zero:
        wm.load_bundle(torch.load(ckpt / "world_model.pt", map_location=device))
        wm.dynamics.eval()
        policy.load_state_dict(torch.load(ckpt / "actor.pt", map_location=device))
        policy.eval()
    mj = env.unwrapped.sim.mj_model
    by_name = {mj.joint(i).name.split("/")[-1]: int(mj.joint(i).qposadr[0]) for i in range(mj.njnt)}
    qadr = [by_name[n] for n in names]

    head = _Headless(env, policy, wm.dynamics, wm.representation, wm.sim_context, policy.task_specs, steps=10**9)
    if zero:  # same code path, zero actions: attributes come from the real actor, only the action is zero
        n_act = int(wm.num_actions)

        class _ZeroPolicy:
            def __init__(self, inner):
                self._inner = inner

            def __getattr__(self, name):
                return getattr(self._inner, name)

            def __call__(self, td):
                return torch.zeros(1, n_act, device=device)

        head.policy = _ZeroPolicy(policy)
    reports = [_run_seed(env, head, cmd, names, qadr, s, ref, fps, out / f"seed_{s}") for s in seeds]
    summary = {
        "zero_action_baseline": zero,
        "seeds": seeds,
        "survival_s": [r["survival_s"] for r in reports],
        "completed": sum(r["completed"] for r in reports),
        "fell": sum(r["fell"] for r in reports),
        "motion_s": reports[0]["motion_s"],
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
