"""Accuracy gate for the SOMA -> G1 route: does the robot's motion follow the human's keypoints?

Callers: finale/retarget/soma_stage.py after the retargeter writes the G1 CSV.
Method: forward kinematics of the G1 CSV (base pose + joints, mapped by joint name), compared with the human
keypoints (mocap/keypoints.npz). Both are pelvis-relative, yaw-aligned by their ankle line, and the human is
scaled so its leg matches the G1's leg. The torso is left out, as in finale/retarget/stage.py.
Thresholds match that stage: median keypoint error < 3 cm, and at most 15% of frames with a keypoint > 5 cm off.
"""
import csv
from pathlib import Path

import numpy as np
import pinocchio as pin

from . import g1_ik
from .stage import DEFAULT_URDF, MAX_MEDIAN_ERR_M, MAX_UNREACHED_FRAC

GATE_KEYPOINTS = [k for k in g1_ik.KEYPOINT_TO_LINK if k != "torso"]


def _yaw_align(v: np.ndarray, lateral: np.ndarray) -> np.ndarray:
    """Rotate points (..., 3) about z so the lateral vector lies along +y."""
    yaw = np.arctan2(lateral[1], lateral[0])
    c, s = np.cos(np.pi / 2 - yaw), np.sin(np.pi / 2 - yaw)
    R = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])
    return v @ R.T


def run(clip_dir: Path, g1_csv: Path, names_csv: Path, out_json: Path, urdf: Path = DEFAULT_URDF) -> dict:
    kin = np.load(clip_dir / "mocap" / "keypoints.npz")
    hnames = [str(n) for n in kin["names"]]
    H = {n: kin["positions"][:, i, :].astype(float) for i, n in enumerate(hnames)}

    with open(names_csv) as f:
        header = next(csv.reader(f))
    joint_cols = header[7:]  # Frame, root xyz, root Euler, then joints
    data = np.loadtxt(g1_csv, delimiter=",")
    base, quat, joints = data[:, :3], data[:, 3:7], data[:, 7:]
    if joints.shape[1] != len(joint_cols):
        return {"pass": False, "error": f"CSV has {joints.shape[1]} joint columns, header has {len(joint_cols)}"}

    model, pdata = g1_ik.load_model(urdf)
    body_idx = {n: model.joints[model.getJointId(n)].idx_q for n in joint_cols}
    frames = {}
    G1_LINK = dict(g1_ik.KEYPOINT_TO_LINK, l_shoulder="left_shoulder_pitch_link", r_shoulder="right_shoulder_pitch_link")
    for n in GATE_KEYPOINTS + ["pelvis", "l_shoulder", "r_shoulder"]:
        frames[n] = model.getFrameId(G1_LINK[n] if n != "pelvis" else "pelvis")
    G = {n: [] for n in frames}
    for t in range(len(data)):
        q = pin.neutral(model)
        q[:3] = base[t]
        q[3:7] = quat[t]  # pinocchio free-flyer quaternion is xyzw, as written by the converter
        for j, name in enumerate(joint_cols):
            q[body_idx[name]] = joints[t, j]
        pin.forwardKinematics(model, pdata, q)
        pin.updateFramePlacements(model, pdata)
        for n, fid in frames.items():
            G[n].append(pdata.oMf[fid].translation.copy())
    G = {n: np.array(v) for n, v in G.items()}

    # Human: pelvis-relative, yaw-aligned to the ankle line, scaled to the G1 leg.
    hleg = float(np.median(H["pelvis"][:, 2] - np.minimum(H["l_ankle"][:, 2], H["r_ankle"][:, 2])))
    gleg = float(np.median(G["pelvis"][:, 2] - np.minimum(G["l_ankle"][:, 2], G["r_ankle"][:, 2])))
    k = gleg / hleg
    hlat = np.median(H["l_ankle"] - H["r_ankle"], axis=0)
    glat = np.median(G["l_ankle"] - G["r_ankle"], axis=0)
    # Pelvis-relative, yaw-aligned to the ankle line, as in stage.py: the same comparison the old IK gate used.
    hrel = {n: _yaw_align(k * (H[n] - H["pelvis"]), hlat) for n in GATE_KEYPOINTS}
    grel = {n: _yaw_align(G[n] - G["pelvis"], glat) for n in GATE_KEYPOINTS}
    # Each limb is placed at the G1's own length along the human's direction (as in stage.py): a G1 forearm is
    # shorter than a person's, so an unscaled wrist target is out of reach. The gate then tests the direction.
    for side in ("l", "r"):
        for child, parent in ((f"{side}_wrist", f"{side}_elbow"), (f"{side}_ankle", f"{side}_knee")):
            seg = float(np.median(np.linalg.norm(grel[child] - grel[parent], axis=1)))
            v = hrel[child] - hrel[parent]
            hrel[child] = hrel[parent] + v / np.linalg.norm(v, axis=1, keepdims=True) * seg
    err = np.stack([np.linalg.norm(grel[n] - hrel[n], axis=1) for n in GATE_KEYPOINTS], axis=1)  # (T, K)
    frame_err = err.max(axis=1)
    median_err = float(np.median(frame_err))
    unreached = float((frame_err > 0.05).mean())
    passed = bool(np.isfinite(median_err) and median_err < MAX_MEDIAN_ERR_M and unreached < MAX_UNREACHED_FRAC)
    report = {"pass": passed, "median_frame_err_m": median_err, "unreached_frac": unreached,
              "mean_err_m": float(err.mean()), "per_keypoint_median_m": {
                  n: float(np.median(err[:, i])) for i, n in enumerate(GATE_KEYPOINTS)},
              "leg_scale": k, "frames": int(len(data)),
              "note": "wrists and ankles are placed at the G1 segment length along the human direction"}
    out_json.write_text(__import__("json").dumps(report, indent=2))
    return report
