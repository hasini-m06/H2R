"""Retarget human 3D keypoints to Unitree G1 joint angles with damped-least-squares IK.

Callers: tests/test_g1_ik.py now; the retarget stage in finale/pipeline.py later.
No existing file does this. The G1 model is studio/web/assets/g1/g1.urdf in the H2R repo (the parent of this folder).

Input : {name: (T, 3) array of positions in metres} in the robot's world frame, Z up,
        with the pelvis already at the robot's pelvis height.
Output: (T, 29) joint angles in radians, in URDF order (see joint_names()).

Scope (v1): the root stays fixed in place, so this tracks pose only, not locomotion.
Hands are not solved; only the wrist positions are tracked.
"""
from pathlib import Path

import numpy as np
import pinocchio as pin

# Human keypoint name -> G1 link whose origin should sit on that keypoint.
KEYPOINT_TO_LINK = {
    "pelvis": "pelvis",
    "torso": "torso_link",
    "l_knee": "left_knee_link",
    "r_knee": "right_knee_link",
    "l_ankle": "left_ankle_roll_link",
    "r_ankle": "right_ankle_roll_link",
    "l_elbow": "left_elbow_link",
    "r_elbow": "right_elbow_link",
    "l_wrist": "left_wrist_yaw_link",
    "r_wrist": "right_wrist_yaw_link",
}


def load_model(urdf: Path):
    """Load the G1 with a free-flyer base. Returns (model, data)."""
    model = pin.buildModelFromUrdf(str(urdf), pin.JointModelFreeFlyer())
    return model, model.createData()


def joint_names(model) -> list[str]:
    """Names of the 29 body joints (no fingers), in the order retarget() returns them.

    The URDF also has finger joints, which this IK leaves at rest.
    """
    names = [model.names[i] for i in range(2, model.njoints)
             if model.joints[i].nq == 1]
    return [n for n in names if "hand" not in n]


def solve_frame(model, data, targets: dict[str, np.ndarray], q0: np.ndarray,
                iters: int = 100, damping: float = 1e-4, step: float = 1.0,
                free_root: bool = False, anchor: np.ndarray | None = None, w: float = 0.0,
                axis_targets: dict[str, tuple[np.ndarray, float]] | None = None) -> np.ndarray:
    # v1 accuracy: worst keypoint error 3-9 mm on random test poses. Clipping at joint limits
    # can stall DLS. shortcut: upgrade to a limit-aware QP solver (mink/pink), when we need <3 mm.
    """Solve one frame. targets: {link_name: (3,) world position}. Root is held fixed unless free_root.
    axis_targets: {link_name: ((3,) unit vector, weight)}; the link's local z axis is pulled toward the vector."""
    q = q0.copy()
    lo, hi = model.lowerPositionLimit, model.upperPositionLimit
    frame_ids = {name: model.getFrameId(name) for name in targets}
    axis_ids = {name: model.getFrameId(name) for name in (axis_targets or {})}
    for _ in range(iters):
        pin.forwardKinematics(model, data, q)
        pin.updateFramePlacements(model, data)
        J_rows, e_rows = [], []
        for name, target in targets.items():
            fid = frame_ids[name]
            J = pin.computeFrameJacobian(model, data, q, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
            J_rows.append(J[:3, :])
            e_rows.append(target - data.oMf[fid].translation)
        for name, (u_target, axis_w) in (axis_targets or {}).items():
            fid = axis_ids[name]
            Jw = pin.computeFrameJacobian(model, data, q, fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[3:6, :]
            u = data.oMf[fid].rotation[:, 2]
            ux = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
            J_rows.append(-axis_w * ux @ Jw)  # d(u)/dt = w x u
            e_rows.append(axis_w * (u_target - u))
        J = np.vstack(J_rows)
        e = np.concatenate(e_rows)
        if anchor is not None and w > 0:  # continuity: a small pull toward the previous frame's pose
            J = np.vstack([J, w * np.eye(model.nv)[6:]])
            e = np.concatenate([e, w * (anchor[7:] - q[7:])])
        if np.linalg.norm(e) < 1e-5:
            break
        # Damped least squares. With free_root the base's 6 velocities are solved too; otherwise they are dropped.
        cols = slice(0, None) if free_root else slice(6, None)
        JJ = J[:, cols]
        dq = np.zeros(model.nv)
        dq[cols] = JJ.T @ np.linalg.solve(JJ @ JJ.T + damping * np.eye(len(e)), e)
        q = pin.integrate(model, q, step * dq)
        q[7:] = np.clip(q[7:], lo[7:], hi[7:])  # keep joints inside the URDF limits
    return q


# The person's segment "up" directions (rgbmocap_keypoints writes them) -> the G1 link whose local z is up at rest.
AXIS_TO_LINK = {"pelvis": "pelvis", "spine3": "torso_link",
                "l_ankle": "left_ankle_roll_link", "r_ankle": "right_ankle_roll_link"}
DEFAULT_AXIS_W = {"pelvis": 0.3, "spine3": 0.3, "l_ankle": 0.1, "r_ankle": 0.1}


def retarget(model, data, keypoints: dict[str, np.ndarray], q_rest: np.ndarray,
             free_root: bool = False, damping: float = 1e-4, iters: int = 300, step: float = 0.5, w: float = 0.05,
             axes: dict[str, np.ndarray] | None = None, axis_w: dict[str, float] | None = None):
    """Retarget every frame, warm-starting each frame from the previous one.

    Returns joints (T, 29). With free_root=True, returns (joints, base) where base is (T, 7):
    xyz then quaternion xyzw, the Unitree CSV base layout.
    """
    T = len(next(iter(keypoints.values())))
    out = np.zeros((T, model.nq))
    q = q_rest.copy()
    # Orientation: each axis in `axes` (T, 3, unit, in the robot's frame) pulls the matching link's local z toward it.
    # The pelvis term only has effect with a free root. Weights in DEFAULT_AXIS_W; a weight of 0 turns a term off.
    weights = {**DEFAULT_AXIS_W, **(axis_w or {})}
    use = {k: v for k, v in (axes or {}).items() if weights.get(k, 0) > 0 and (k != "pelvis" or free_root)}
    for t in range(T):
        targets = {KEYPOINT_TO_LINK[k]: v[t] for k, v in keypoints.items()}
        axis_targets = {AXIS_TO_LINK[k]: (v[t], weights[k]) for k, v in use.items()}
        q = solve_frame(model, data, targets, q, iters=iters, step=step, free_root=free_root, damping=damping,
                        anchor=q.copy(), w=w, axis_targets=axis_targets)
        out[t] = q
    # q index of each body joint: names come from model.names, offset by the free-flyer's 7 values
    idx = [model.joints[model.getJointId(n)].idx_q for n in joint_names(model)]
    if free_root:
        return out[:, idx], out[:, :7]
    return out[:, idx]


def foot_spheres(urdf: Path) -> dict[str, list[tuple[np.ndarray, float]]]:
    """Each ankle's collision spheres: (centre in the ankle link frame, radius). The sole is their lowest point."""
    import xml.etree.ElementTree as ET
    root = ET.parse(urdf).getroot()
    out = {}
    for side in ("left", "right"):
        link = next(l for l in root.findall("link") if l.get("name") == f"{side}_ankle_roll_link")
        spheres = []
        for c in link.findall("collision"):
            g = c.find("geometry")
            if g is None or g.find("sphere") is None:
                continue
            o = c.find("origin")
            xyz = np.array(list(map(float, o.get("xyz").split()))) if o is not None else np.zeros(3)
            spheres.append((xyz, float(g.find("sphere").get("radius"))))
        out[side] = spheres
    return out


def sole_height(model, data, spheres: dict, side_frames: dict[str, int]) -> float:
    """Lowest point of both soles, in world z, for the current pose (call after updateFramePlacements)."""
    lows = []
    for side, fid in side_frames.items():
        M = data.oMf[fid]
        for p, r in spheres[side]:
            lows.append((M.rotation @ p + M.translation)[2] - r)
    return min(lows)

