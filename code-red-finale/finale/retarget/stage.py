"""Retarget stage: keypoints.npz (human, metres, Z up) -> G1 joint CSV (Unitree convention).

Callers: finale/pipeline.py (retarget stage).
Reads: mocap/keypoints.npz (names, positions (T,K,3), fps).
Writes: retarget/motion.csv, one row per frame: base xyz (3), base quaternion xyzw (4), 29 joint angles (rad);
        retarget/report.json.
Limits (v1): root fixed, base orientation identity, fingers not driven.
"""
import json
import os
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
import pinocchio as pin

from . import g1_ik

DEFAULT_URDF = Path(os.environ.get(
    "CRV_G1_URDF", Path(__file__).resolve().parents[3] / "studio" / "web" / "assets" / "g1" / "g1.urdf"))
SMOOTH_SIGMA_FRAMES = 1.0  # Gaussian over the targets, in frames; see the note at the solve
MAX_MEDIAN_ERR_M = 0.03   # pass limit: median per-frame keypoint error after the solve
MAX_UNREACHED_FRAC = 0.15  # pass limit: share of frames where some keypoint is off by more than 5 cm
# shortcut: torso is dropped as a target because the G1's torso_link is its waist (0.04 m above
# pelvis), not the shoulders. upgrade with a shoulder link or an orientation-only target.
IK_KEYPOINTS = [k for k in g1_ik.KEYPOINT_TO_LINK if k != "torso"]


def _leg_length(model, data) -> float:
    """Pelvis-to-ankle height of the G1 in its neutral pose, metres."""
    pin.forwardKinematics(model, data, pin.neutral(model))
    pin.updateFramePlacements(model, data)
    pelvis = data.oMf[model.getFrameId("pelvis")].translation[2]
    ankle = min(data.oMf[model.getFrameId(n)].translation[2]
                for n in ("left_ankle_roll_link", "right_ankle_roll_link"))
    return pelvis - ankle


# Free-root solve needs damping this high; at 1e-4 the root swings and the solve diverges (~1 m error).
FREE_ROOT_DAMPING = 1e-2


def run(mocap_dir: Path, out_dir: Path, urdf: Path = DEFAULT_URDF, free_root: bool = True) -> dict:
    kin = np.load(mocap_dir / "keypoints.npz")
    names = [str(n) for n in kin["names"]]
    P = kin["positions"]
    fps = float(kin["fps"])
    kp = {n: P[:, i, :] for i, n in enumerate(names) if n in g1_ik.KEYPOINT_TO_LINK}
    missing = sorted(set(IK_KEYPOINTS) - set(kp))
    if missing:
        return {"pass": False, "error": f"keypoints missing: {', '.join(missing)}"}

    model, data = g1_ik.load_model(urdf)
    g1_leg = _leg_length(model, data)

    # Scale so the person's pelvis-to-ankle height (clip median) maps to the G1's leg length.
    ankle_z = np.minimum(kp["l_ankle"][:, 2], kp["r_ankle"][:, 2])
    human_leg = float(np.median(kp["pelvis"][:, 2] - ankle_z))
    k = g1_leg / human_leg

    # Rotate the human about the vertical axis so its left-right ankle line lies along the G1's +y
    # (G1 left). The root is fixed, so the IK cannot rotate the whole body itself.
    # The shoulder line, not the ankles: during a stride the ankles separate forward, which would turn the robot.
    names_all = [str(n) for n in kin["names"]]
    lateral = np.median(P[:, names_all.index("l_shoulder")] - P[:, names_all.index("r_shoulder")], axis=0)
    yaw = np.arctan2(lateral[1], lateral[0])
    c, s_ = np.cos(np.pi / 2 - yaw), np.sin(np.pi / 2 - yaw)
    R = np.array([[c, -s_, 0.0], [s_, c, 0.0], [0.0, 0.0, 1.0]])
    kp = {n: v @ R.T for n, v in kp.items()}
    # Each segment's up direction, from the person's own rotations; the same yaw as the keypoints.
    axes = {}
    if "axes" in kin.files:
        ax_names = [str(n) for n in kin["axis_names"]]
        A = kin["axes"].astype(np.float64)
        axes = {n: A[:, i, :] @ R.T for i, n in enumerate(ax_names)}

    # Pelvis-relative targets, placed on the G1's own pelvis at rest.
    pin.forwardKinematics(model, data, pin.neutral(model))
    pin.updateFramePlacements(model, data)
    pelvis_rest = data.oMf[model.getFrameId("pelvis")].translation.copy()
    # Stand the G1 on the floor: at rest its feet sit below the pelvis frame, so raise the target pelvis
    # by that clearance. Without it the solved robot stands with its feet 0.74 m under the floor.
    spheres = g1_ik.foot_spheres(urdf)
    side_frames = {"left": model.getFrameId("left_ankle_roll_link"), "right": model.getFrameId("right_ankle_roll_link")}
    pelvis_rest[2] -= g1_ik.sole_height(model, data, spheres, side_frames)
    targets ={n: pelvis_rest + k * (kp[n] - kp["pelvis"]) for n in IK_KEYPOINTS}
    # The person's path through the room, if the mocap gave one: move the targets along it (same turn, same scale).
    root_file = mocap_dir / "root.npz"
    if root_file.exists():
        path = np.load(root_file)["positions"].astype(np.float64) @ R.T
        path = k * (path - path[0])
        targets = {n: v + path for n, v in targets.items()}

    # The mocap keypoints jump between frames (4a9f81e7: an ankle moved 75 mm in one frame, about 2.3 m/s).
    # The robot follows them literally, so smooth the targets by one frame before solving.
    targets = {n: gaussian_filter1d(v, SMOOTH_SIGMA_FRAMES, axis=0, mode="nearest") for n, v in targets.items()}

    q_rest = pin.neutral(model)
    # Forearm: keep the human's elbow-to-wrist direction, at the G1's own forearm length.
    # The scaled human forearm is about 30% longer, so an unscaled wrist target is out of reach.
    for side in ("l", "r"):
        e, w = targets[f"{side}_elbow"], targets[f"{side}_wrist"]
        v = w - e
        g1_fore = float(np.linalg.norm(data.oMf[model.getFrameId(g1_ik.KEYPOINT_TO_LINK[f"{side}_wrist"])].translation
                                       - data.oMf[model.getFrameId(g1_ik.KEYPOINT_TO_LINK[f"{side}_elbow"])].translation))
        targets[f"{side}_wrist"] = e + v / np.linalg.norm(v, axis=1, keepdims=True) * g1_fore

    if free_root:
        joints, base = g1_ik.retarget(model, data, targets, q_rest, free_root=True, damping=FREE_ROOT_DAMPING,
                                      axes=axes)
    else:
        joints = g1_ik.retarget(model, data, targets, q_rest, axes=axes)  # (T, 29)
        base = np.tile(np.concatenate([pelvis_rest, [0, 0, 0, 1]]), (len(joints), 1))

    body_idx = [model.joints[model.getJointId(n)].idx_q for n in g1_ik.joint_names(model)]
    shift = np.zeros(len(joints))
    # Keep the feet on the floor in every frame: lift each frame's base so its lowest ankle sits at z = 0.
    # (The rest-pose clearance above only covers the starting pose.)
    for t in range(len(joints)):
        q = q_rest.copy()
        q[:7] = base[t]
        q[body_idx] = joints[t]
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        shift[t] = -g1_ik.sole_height(model, data, spheres, side_frames)
        base[t, 2] += shift[t]
    # The targets move by the same amount, so the error below measures the pose, not the height.
    targets = {n: v + np.column_stack([np.zeros(len(shift)), np.zeros(len(shift)), shift]) for n, v in targets.items()}

    # Keypoint error after the solve, per frame.
    body_idx = [model.joints[model.getJointId(n)].idx_q for n in g1_ik.joint_names(model)]
    errs = []
    for t in range(len(joints)):
        q = q_rest.copy()
        q[:7] = base[t]
        q[body_idx] = joints[t]
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        errs.append([np.linalg.norm(data.oMf[model.getFrameId(g1_ik.KEYPOINT_TO_LINK[n])].translation
                                    - targets[n][t]) for n in targets])
    errs = np.array(errs)
    frame_err = errs.max(axis=1)  # worst keypoint per frame
    median_err = float(np.median(frame_err))
    unreached = float((frame_err > 0.05).mean())
    mean_err = float(errs.mean())

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savetxt(out_dir / "motion.csv", np.hstack([base, joints]), delimiter=",", fmt="%.6f")

    passed = bool(np.isfinite(median_err) and median_err < MAX_MEDIAN_ERR_M and unreached < MAX_UNREACHED_FRAC)
    # Where the misses are: per keypoint, which frames miss, and how often a joint is at its limit.
    names_k = list(targets)
    bad = frame_err > 0.05
    lo = model.lowerPositionLimit[[model.joints[model.getJointId(n)].idx_q for n in g1_ik.joint_names(model)]]
    hi = model.upperPositionLimit[[model.joints[model.getJointId(n)].idx_q for n in g1_ik.joint_names(model)]]
    at_limit = ((joints - lo) < 0.05) | ((hi - joints) < 0.05)
    diag = {"unreached_by_keypoint": {n: int((errs[:, i] > 0.05).sum()) for i, n in enumerate(names_k)},
            "bad_frames": [int(t) for t in np.flatnonzero(bad)][:400],
            "frames_with_joint_at_limit": int(at_limit.any(axis=1).sum()),
            "bad_frames_with_joint_at_limit": int((bad & at_limit.any(axis=1)).sum())}
    # Heading check: the robot's travel direction against the direction it faces (+x in the aligned frame).
    moving = np.linalg.norm(np.diff(base[:, :2], axis=0), axis=1) > 0.005
    if moving.any():
        v = np.diff(base[:, :2], axis=0)[moving]
        off = np.abs(np.arctan2(v[:, 1], v[:, 0]))
        off = np.where(off > np.pi / 2, np.pi - off, off)  # walking backward counts as facing
        diag["travel_vs_facing_deg_median"] = float(np.degrees(np.median(off)))
    diag["floor_lift_m"] = [float(shift.min()), float(shift.max())]
    diag["base_z_max_step_m"] = float(np.abs(np.diff(base[:, 2])).max()) if len(base) > 1 else 0.0
    report = {"pass": passed, "median_frame_err_m": median_err, "unreached_frac": unreached, "diagnosis": diag,
              "frames": int(len(joints)), "fps": fps, "joints": g1_ik.joint_names(model),
              "scale_human_to_g1": k, "frame_yaw_deg": float(np.degrees(np.pi / 2 - yaw)), "g1_leg_m": g1_leg, "human_leg_m": human_leg,
              "mean_keypoint_err_m": mean_err, "max_keypoint_err_m": float(errs.max()),
              "note": ("free root" if free_root else "root fixed") + "; fingers not driven; torso not a target; "
                        "unreached frames are poses the G1 cannot make with a fixed torso (e.g. hands above the head)"}
    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report
