"""Render an RGB MoCap result (AMASS SMPL-X .npz) as a 3D body turntable video.

Callers: the RGB MoCap render step in finale/pipeline.py (not wired yet). Needs the SMPL-X neutral model.
Input: an AMASS .npz as written by ExMR's save_amass (z up): root_orient (L,3), pose_body (L,63),
  trans (L,3), betas (16, zero-padded), mocap_frame_rate.
Output: a turntable .mp4 of the posed SMPL-X mesh.
ExMR's export turns y up into z up with R = [[1,0,0],[0,0,-1],[0,1,0]]; load_amass undoes it.
"""
from pathlib import Path

import numpy as np

from . import mesh_video, smplx_mesh

Y_UP_TO_Z_UP = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])


def _matrix_to_axis_angle(R: np.ndarray) -> np.ndarray:
    """Rotation matrices (N,3,3) to axis-angle (N,3); the inverse of smplx_mesh._rodrigues."""
    cos = np.clip((np.trace(R, axis1=1, axis2=2) - 1) / 2, -1, 1)
    angle = np.arccos(cos)
    axis = np.stack([R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], axis=1)
    s = np.linalg.norm(axis, axis=1, keepdims=True)
    out = np.where(s > 1e-9, axis / np.maximum(s, 1e-12) * angle[:, None], 0.0)
    return out


def _rest_pelvis(model: dict, betas10: np.ndarray) -> np.ndarray:
    v = model["v_template"].astype(np.float64) + model["shapedirs"][:, :, :10] @ betas10
    return model["J_regressor"][0].astype(np.float64) @ v  # joint 0 (pelvis), y up


def load_amass(path: Path, model: dict) -> dict:
    d = np.load(path, allow_pickle=True)
    L = d["root_orient"].shape[0]
    betas10 = np.asarray(d["betas"], dtype=np.float64)[:10]
    # Export wrote root_orient = R @ Rg and trans = (p + t) @ R.T - p, with R = Y_UP_TO_Z_UP.
    root_z = smplx_mesh._rodrigues(np.asarray(d["root_orient"], dtype=np.float64))
    global_orient = _matrix_to_axis_angle(Y_UP_TO_Z_UP.T[None] @ root_z)
    p = _rest_pelvis(model, betas10)
    transl = (np.asarray(d["trans"], dtype=np.float64) + p) @ Y_UP_TO_Z_UP - p
    body_pose = np.asarray(d["pose_body"], dtype=np.float64).reshape(L, 21, 3)
    return {"global_orient": global_orient, "body_pose": body_pose, "betas": betas10,
            "transl": transl, "fps": float(d["mocap_frame_rate"])}


def render(amass: Path, model_path: Path, out_mp4: Path, size: int = 640) -> dict:
    model = smplx_mesh.load_model(model_path)
    p = load_amass(amass, model)
    return _turntable(model, p, out_mp4, size)


def render_global_npz(params: Path, model_path: Path, out_mp4: Path, size: int = 640) -> dict:
    """ExMR's world-frame body (y up) saved as npz: global_orient, body_pose (L,63), transl, betas (L,10), fps."""
    model = smplx_mesh.load_model(model_path)
    d = np.load(params)
    L = d["global_orient"].shape[0]
    p = {"global_orient": d["global_orient"], "body_pose": d["body_pose"].reshape(L, 21, 3),
         "betas": d["betas"][0], "transl": d["transl"], "fps": float(d["fps"])}
    if "left_hand_pose" in d.files:
        p["left_hand"] = d["left_hand_pose"].reshape(L, 15, 3)
        p["right_hand"] = d["right_hand_pose"].reshape(L, 15, 3)
    return _turntable(model, p, out_mp4, size)


def _turntable(model: dict, p: dict, out_mp4: Path, size: int) -> dict:
    V = smplx_mesh.forward(model, p["global_orient"], p["body_pose"], p["betas"], p["transl"],
                           left_hand=p.get("left_hand"), right_hand=p.get("right_hand"))
    # The turntable expects camera coordinates (y down). Negating y and z is a 180-degree turn
    # about x, so the body stays upright and is not mirrored.
    V = V * np.array([1.0, -1.0, -1.0])
    mesh_video.turntable(V, model["f"].astype(np.int64), out_mp4, size=size, fps=p["fps"])
    return {"frames": int(V.shape[0]), "fps": p["fps"], "vertices": int(V.shape[1])}


def render_overlay(params: Path, model_path: Path, source: Path, out_mp4: Path) -> dict:
    """The body drawn over the source video, from ExMR's camera-frame body (incam_* keys) and K."""
    model = smplx_mesh.load_model(model_path)
    d = np.load(params)
    L = d["incam_global_orient"].shape[0]
    V = smplx_mesh.forward(model, d["incam_global_orient"], d["incam_body_pose"].reshape(L, 21, 3),
                           d["incam_betas"][0], d["incam_transl"],
                           left_hand=d["incam_left_hand_pose"].reshape(L, 15, 3),
                           right_hand=d["incam_right_hand_pose"].reshape(L, 15, 3))
    K = np.repeat(d["K"][None], L, axis=0)  # the camera is static for the clip
    mesh_video.overlay(V, model["f"].astype(np.int64), K, source, out_mp4, out_fps=float(d["fps"]))
    return {"frames": int(L), "fps": float(d["fps"])}


if __name__ == "__main__":
    # Run in the GEM-X environment (it has OpenCV):
    #   python -m finale.render.rgbmocap_render turn PARAMS.npz MODEL.npz OUT.mp4
    #   python -m finale.render.rgbmocap_render overlay PARAMS.npz MODEL.npz SOURCE.mp4 OUT.mp4
    import json
    import sys

    mode = sys.argv[1]
    if mode == "turn":
        info = render_global_npz(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]))
    else:
        info = render_overlay(Path(sys.argv[2]), Path(sys.argv[3]), Path(sys.argv[4]), Path(sys.argv[5]))
    print(json.dumps(info))
