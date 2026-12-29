"""Check the 3D body against the video: do its joints land on the 2D keypoints the detector found?

Callers: finale/pipeline.py (RGB MoCap stage), after the height fit. Numpy only (app env).
Reads: exmr_global.npz (camera-frame body incam_*, K, kp = COCO-63 keypoints in source pixels).
Writes: quality.json next to it: median and p90 pixel error, and a flag the app shows.
"""
import json
from pathlib import Path

import numpy as np

from ..render import smplx_mesh

# COCO body keypoint index -> SMPL-X joint index (ears and nose approximated by the head joint)
COCO_TO_SMPLX = {0: 15, 1: 23, 2: 24, 3: 15, 4: 15, 5: 16, 6: 17, 7: 18, 8: 19, 9: 20, 10: 21,
                 11: 1, 12: 2, 13: 4, 14: 5, 15: 7, 16: 8}
# Error relative to the person's height in pixels. Test clips: good 1.4-1.9%, sideways person 10.6%.
REL_OK = 0.03    # above this the body is poor: warn
REL_FAIL = 0.05  # above this the body does not match the video: the stage fails


def _project(X: np.ndarray, K: np.ndarray) -> np.ndarray:
    uv = X[..., :2] / X[..., 2:3]
    return uv @ K[:2, :2].T + K[:2, 2]


def check(params: Path, model_path: Path, out_json: Path) -> dict:
    d = np.load(params)
    model = smplx_mesh.load_model(model_path)
    L = d["incam_transl"].shape[0]
    V = smplx_mesh.forward(model, d["incam_global_orient"], d["incam_body_pose"].reshape(L, 21, 3),
                           d["incam_betas"][0], d["incam_transl"],
                           left_hand=d["incam_left_hand_pose"].reshape(L, 15, 3),
                           right_hand=d["incam_right_hand_pose"].reshape(L, 15, 3))
    J = np.einsum("jv,tvc->tjc", model["J_regressor"].astype(np.float64), V)
    uv = _project(J, d["K"])
    kp = d["kp"]
    errs = [np.linalg.norm(uv[:, s] - kp[:, c, :2], axis=-1)[kp[:, c, 2] > 0.5] for c, s in COCO_TO_SMPLX.items()]
    e = np.concatenate(errs)
    # The person's height in pixels: the spread of their confident keypoints in each frame, then the median.
    heights = []
    for t in range(L):
        ys = kp[t][kp[t][:, 2] > 0.5][:, 1]
        if ys.size >= 4:
            heights.append(ys.max() - ys.min())
    h_px = float(np.median(heights)) if heights else float("nan")
    rel = float(np.median(e)) / h_px if h_px and np.isfinite(h_px) else float("nan")
    res = {"points": int(e.size), "frames": int(L), "median_px": round(float(np.median(e)), 2),
           "p90_px": round(float(np.percentile(e, 90)), 2), "person_height_px": round(h_px, 1),
           "median_relative": round(rel, 4), "ok": bool(rel <= REL_OK), "fails": bool(not rel <= REL_FAIL)}
    out_json.write_text(json.dumps(res, indent=1))
    return res
