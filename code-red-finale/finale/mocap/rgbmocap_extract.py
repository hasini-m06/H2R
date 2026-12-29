"""Turn RGB MoCap's ExMR results (exmr_results.pt) into a plain .npz of the world-frame SMPL-X body.

Callers: finale/mocap/rgbmocap.py (extract_global), run with RGB MoCap's own Python (it has torch).
Usage: python3 -I rgbmocap_extract.py RESULTS.pt OUT.npz
Keys written: global_orient (L,3), body_pose (L,63), transl (L,3), betas (L,10), fps.
"""
import sys
from pathlib import Path

import numpy as np
import torch


def main(results: str, out: str) -> None:
    r = torch.load(results, map_location="cpu", weights_only=False)
    g = r["smplx_global"]
    keys = ("global_orient", "body_pose", "transl", "betas", "left_hand_pose", "right_hand_pose")
    arrays = {k: g[k].detach().double().numpy() for k in keys}
    if not np.isfinite(np.concatenate([a.ravel() for a in arrays.values()])).all():
        raise ValueError("ExMR results contain non-finite values")
    # Camera-frame body (x right, y down, z forward), for drawing over the source video.
    inc = r["smplx_incam"]
    arrays.update({f"incam_{k}": inc[k].detach().double().numpy() for k in keys})
    # Intrinsics of the source video, from the project's camera file (next to the results).
    cam = torch.load(Path(results).parent / "camera.pt", map_location="cpu", weights_only=False)["K"]
    arrays["K"] = cam.detach().double().reshape(3, 3).numpy()
    # The 2D keypoints ExMR detected (COCO-63, pixels in the source video), to check the body against.
    kp = torch.load(Path(results).parent / "exmr_keypoints.pt", map_location="cpu", weights_only=False)
    arrays["kp"] = kp.detach().double().numpy()[..., :3] if torch.is_tensor(kp) else np.asarray(kp, dtype=np.float64)
    np.savez(out, fps=float(r["fps"]), **arrays)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
