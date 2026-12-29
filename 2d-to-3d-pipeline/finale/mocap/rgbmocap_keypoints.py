"""Write the robot retarget's keypoints.npz from RGB MoCap's SMPL-X body.

Callers: finale/pipeline.py (RGB MoCap stage), before the retarget stage. Runs in the app env (numpy).
Reads: the world-frame body .npz from rgbmocap_extract.py (global_orient, body_pose, transl, betas, hands, fps).
Writes: keypoints.npz with names, positions (T,K,3) in metres, pelvis-relative, Z up, and fps,
        the same format finale/render/gemx_render.py writes for the GEM-X body.
"""
from pathlib import Path

import numpy as np

from ..render import smplx_mesh

# Names the retarget stage uses, and the SMPL-X joint each one comes from.
SMPLX_JOINTS = {"pelvis": 0, "torso": 9, "l_knee": 4, "r_knee": 5, "l_ankle": 7, "r_ankle": 8,
                "l_elbow": 18, "r_elbow": 19, "l_wrist": 20, "r_wrist": 21,
                "l_shoulder": 16, "r_shoulder": 17}


def world_joints(model: dict, d) -> np.ndarray:
    """Posed SMPL-X joints (T,55,3), y up, from the saved body parameters."""
    T = d["global_orient"].shape[0]
    V = smplx_mesh.forward(model, d["global_orient"], d["body_pose"].reshape(T, 21, 3), d["betas"][0],
                           d["transl"], left_hand=d["left_hand_pose"].reshape(T, 15, 3),
                           right_hand=d["right_hand_pose"].reshape(T, 15, 3))
    return np.einsum("jv,tvc->tjc", model["J_regressor"].astype(np.float64), V)


AXIS_JOINTS = {"pelvis": 0, "spine3": 9, "l_ankle": 7, "r_ankle": 8}  # SMPL-X joint indices


def write_keypoints(params: Path, model_path: Path, out_npz: Path) -> Path:
    model = smplx_mesh.load_model(model_path)
    d = np.load(params)
    J = world_joints(model, d)
    names = list(SMPLX_JOINTS)
    pts = np.stack([J[:, SMPLX_JOINTS[n]] for n in names], axis=1)
    pts = pts - J[:, [SMPLX_JOINTS["pelvis"]]]                      # pelvis-relative
    pts = np.stack([pts[..., 0], -pts[..., 2], pts[..., 1]], axis=-1)  # y up -> z up (a proper rotation)
    # Each segment's "up" direction (the joint's local +Y, which is world up at rest), y up -> z up like the points.
    Wr = smplx_mesh.world_rotations(model, d["global_orient"], d["body_pose"].reshape(-1, 21, 3))
    axis_names = list(AXIS_JOINTS)
    ups = np.stack([Wr[:, AXIS_JOINTS[n]] @ np.array([0.0, 1.0, 0.0]) for n in axis_names], axis=1)
    ups = np.stack([ups[..., 0], -ups[..., 2], ups[..., 1]], axis=-1)
    np.savez(out_npz, names=np.array(names), positions=pts.astype(np.float32), fps=np.array(float(d["fps"])),
             axis_names=np.array(axis_names), axes=ups.astype(np.float32))
    # The pelvis's path through the room (z up, metres, starting at the origin), so the robot can follow it.
    root = J[:, SMPLX_JOINTS["pelvis"]]
    root = np.stack([root[:, 0], -root[:, 2], root[:, 1]], axis=-1)
    np.savez(out_npz.with_name("root.npz"), positions=(root - root[0]).astype(np.float32),
             fps=np.array(float(d["fps"])))
    return out_npz


def _rest_pelvis(model, betas: np.ndarray) -> np.ndarray:
    """Pelvis (joint 0) of the rest body for these betas, in body coordinates."""
    S = model["shapedirs"][:, :, :betas.shape[0]].astype(np.float64)
    v = model["v_template"].astype(np.float64) + S @ betas.astype(np.float64)
    return (model["J_regressor"][0].astype(np.float64) @ v)


def fit_params_height(params: Path, model_path: Path, height_m: float) -> Path:
    """Scale the saved body to the entered height, keeping its projection into the camera unchanged.

    Scaling the body by s about the camera origin leaves every pixel where it was, so the translation is
    rewritten: transl' = s*(J0_raw + transl) - J0_fitted. Applies to the world and camera-frame sets alike.
    The raw body is kept beside it as *_raw.npz, always from this extraction.
    """
    from ..render import smplx_mesh as sm
    model = sm.load_model(model_path)
    d = dict(np.load(params))
    raw = params.with_name(params.stem + "_raw.npz")
    np.savez(raw, **d)
    b0 = d["betas"][0]
    b1 = sm.fit_height(model, b0, height_m)
    s = sm.standing_height(model, b1) / sm.standing_height(model, b0)
    j0_raw, j0_fit = _rest_pelvis(model, b0), _rest_pelvis(model, b1)
    for pre in ("", "incam_"):
        if pre + "betas" not in d:
            continue
        d[pre + "betas"] = np.tile(b1, (d[pre + "betas"].shape[0], 1))
        d[pre + "transl"] = (s * (j0_raw + d[pre + "transl"]) - j0_fit).astype(d[pre + "transl"].dtype)
    np.savez(params, **d)
    return params
