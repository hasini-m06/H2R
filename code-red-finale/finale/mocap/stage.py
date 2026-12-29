"""Mocap stage: a BVH export in a clip's mocap/ folder becomes keypoints.npz plus report.json.

Callers: finale/pipeline.py (_run_stage 'mocap'). Reads bvh.py, keypoints.py, gates.py.
Input : mocap/*.bvh, metres or scaled with `scale` (BVH from RGB MoCap is assumed to be in metres).
Output: mocap/keypoints.npz (names, positions (T,K,3) Z-up, fps) and mocap/report.json.
Fails loudly: a missing required joint or an unreadable file raises, and the report says why.
"""
import json
from pathlib import Path

import numpy as np

from . import bvh, gates, keypoints


def run(mocap_dir: Path, height_m: float | None = None, limits: dict | None = None) -> dict:
    files = sorted(mocap_dir.glob("*.bvh"))
    if not files:
        raise FileNotFoundError(f"no .bvh in {mocap_dir}")
    src = files[0]
    motion = bvh.parse(src)
    kp, missing = keypoints.find_joints(motion.names, motion.positions)
    if missing:
        report = {"pass": False, "source": src.name,
                  "error": f"BVH has no joint for: {', '.join(missing)}",
                  "joints_in_file": motion.names}
        (mocap_dir / "report.json").write_text(json.dumps(report, indent=2))
        return report

    axis, sign = keypoints.detect_up(kp)
    kp_unit = keypoints.to_zup(kp, axis, sign, 1.0)
    # Adapt the scale to the person: the user's height if given, else the skeleton's own estimate.
    est = keypoints.estimate_height(kp_unit)
    scale = (height_m / est) if height_m else 1.0
    kp_z = {k: v * scale for k, v in kp_unit.items()}
    report = gates.evaluate(kp_z, motion.fps, limits)
    report.update({"source": src.name, "up_axis": "XYZ"[axis], "up_sign": sign,
                   "height_est_m_before_scale": est,
                   "height_m": height_m, "scale": scale})

    names = sorted(kp_z)
    stacked = np.stack([kp_z[k] for k in names], axis=1)
    np.savez(mocap_dir / "keypoints.npz", names=np.array(names), positions=stacked,
             fps=np.float64(motion.fps))
    (mocap_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report
