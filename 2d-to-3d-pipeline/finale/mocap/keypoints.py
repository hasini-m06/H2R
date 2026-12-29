"""Map BVH joints to the robot keypoint names and put the motion in a Z-up frame, in metres.

Callers: finale/mocap/stage.py. Retarget (finale/retarget/g1_ik.py) reads the output.
Input : BVH positions (T, J, 3) in the file's own axes and units, plus joint names.
Output: {keypoint: (T, 3)} in metres, Z up, and the list of keypoints that were not found.
"""
import re

import numpy as np

# Keypoint -> candidate joint names, normalised (lower case, letters and digits only).
# Covers Mixamo-style names (LeftLeg, LeftFoot...) and SMPL-style names (left_knee, left_ankle...).
ALIASES = {
    "pelvis": ["hips", "pelvis"],
    "torso": ["spine1", "spine", "spine2", "chest"],
    "l_knee": ["leftleg", "leftknee", "lleg"],
    "r_knee": ["rightleg", "rightknee", "rleg"],
    "l_ankle": ["leftfoot", "leftankle", "lfoot"],
    "r_ankle": ["rightfoot", "rightankle", "rfoot"],
    "l_elbow": ["leftforearm", "leftelbow", "lforearm"],
    "r_elbow": ["rightforearm", "rightelbow", "rforearm"],
    "l_wrist": ["lefthand", "leftwrist", "lhand"],
    "r_wrist": ["righthand", "rightwrist", "rhand"],
}


def normalise(name: str) -> str:
    name = name.lower().split(":")[-1]  # drop a "mixamorig:" prefix
    return re.sub(r"[^a-z0-9]", "", name)


def find_joints(names: list[str], positions: np.ndarray) -> tuple[dict[str, np.ndarray], list[str]]:
    """Pick the BVH joint for each keypoint. Returns (keypoints, missing_keypoints)."""
    index = {normalise(n): i for i, n in enumerate(names)}
    out, missing = {}, []
    for key, candidates in ALIASES.items():
        hit = next((index[c] for c in candidates if c in index), None)
        if hit is None:
            missing.append(key)
        else:
            out[key] = positions[:, hit, :]
    return out, missing


def detect_up(kp: dict[str, np.ndarray]) -> tuple[int, int]:
    """Find the vertical axis and its sign from the pelvis-to-torso direction of an upright body.

    Returns (axis index 0/1/2, sign +1/-1). Needs both pelvis and torso.
    """
    if "pelvis" not in kp or "torso" not in kp:
        raise ValueError("need pelvis and torso to find the vertical axis")
    up = (kp["torso"] - kp["pelvis"]).mean(axis=0)
    axis = int(np.argmax(np.abs(up)))
    return axis, 1 if up[axis] >= 0 else -1


HIP_TO_HEIGHT = 0.53  # hip height above the floor is about 53% of standing height (anthropometric)


def estimate_height(kp_z: dict[str, np.ndarray]) -> float:
    """Standing height in the file's units, from the pelvis height above the lowest ankle.

    Needs a Z-up motion with pelvis and both ankles. Uses the median over frames, so one bad frame
    does not move the estimate.
    """
    if not all(k in kp_z for k in ("pelvis", "l_ankle", "r_ankle")):
        raise ValueError("need pelvis and both ankles to estimate height")
    floor = np.minimum(kp_z["l_ankle"][:, 2], kp_z["r_ankle"][:, 2])
    hip = kp_z["pelvis"][:, 2] - floor
    return float(np.median(hip) / HIP_TO_HEIGHT)


def to_zup(kp: dict[str, np.ndarray], axis: int, sign: int, scale: float = 1.0) -> dict[str, np.ndarray]:
    """Rotate so the detected vertical axis becomes +Z, and scale to metres.

    The new basis is built right-handed, so this is a rotation: left and right are kept.
    """
    others = [i for i in range(3) if i != axis]
    z = np.zeros(3)
    z[axis] = sign
    x = np.zeros(3)
    x[others[0]] = 1.0
    y = np.zeros(3)
    y[others[1]] = 1.0
    if np.dot(np.cross(x, y), z) < 0:  # flip x if the pair is left-handed
        x = -x
    basis = np.stack([x, y, z])  # rows: new x, new y, new z in the old axes
    return {key: (pts * scale) @ basis.T for key, pts in kp.items()}
