"""Retargeter CSV (Frame, root xyz, root Euler deg, 29 joints) -> mjlab/Unitree CSV (xyz, quat xyzw, 29 joints).

Callers: the retarget stage, before mjlab's csv_to_npz. Units: the retargeter writes degrees (root and joints);
mjlab reads radians and metres, so joints and root position are converted (the retargeter writes centimetres). Root Euler is roll, pitch, yaw composed as 'xyz' (extrinsic), as in
soma_retargeter/io/csv.py (quat_rpy, deg2rad on joints).
"""
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation as R


def convert(src: Path, dst: Path) -> int:
    data = np.atleast_2d(np.loadtxt(src, delimiter=",", skiprows=1))  # 1-row files load as 1-D
    if data.shape[1] != 1 + 6 + 29:
        raise ValueError(f"{src} has {data.shape[1]} columns, expected 36 (Frame, 6 root, 29 joints)")
    xyz = data[:, 1:4] / 100.0  # cm -> m
    quat = R.from_euler("xyz", data[:, 4:7], degrees=True).as_quat()  # xyzw
    joints = np.deg2rad(data[:, 7:])
    out = np.hstack([xyz, quat, joints])
    np.savetxt(dst, out, delimiter=",", fmt="%.8f")
    return out.shape[0]


if __name__ == "__main__":
    print(convert(Path(sys.argv[1]), Path(sys.argv[2])), "frames")
