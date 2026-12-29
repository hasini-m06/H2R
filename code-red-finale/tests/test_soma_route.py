"""SOMA route: unit conversion of the retargeter CSV, and the GEM-X joint-index fix."""
import json
from pathlib import Path

import numpy as np
import pytest

from finale.retarget import to_mjlab_csv

ROOT = Path(__file__).resolve().parents[1]


def test_csv_converts_cm_to_m_and_degrees_to_radians(tmp_path):
    src = tmp_path / "in.csv"
    row = [0, 100.0, 50.0, 80.0, 0.0, 0.0, 90.0] + [180.0] * 29  # 1 m, 0.5 m, 0.8 m; yaw 90 deg; joints 180 deg
    src.write_text("Frame,x,y,z,rx,ry,rz," + ",".join(f"j{i}" for i in range(29)) + "\n" + ",".join(map(str, row)) + "\n")
    dst = tmp_path / "out.csv"
    assert to_mjlab_csv.convert(src, dst) == 1
    out = np.atleast_2d(np.loadtxt(dst, delimiter=","))
    assert out.shape == (1, 36)
    np.testing.assert_allclose(out[0, :3], [1.0, 0.5, 0.8])
    np.testing.assert_allclose(np.linalg.norm(out[0, 3:7]), 1.0)  # unit quaternion, xyzw
    np.testing.assert_allclose(out[0, 7:], np.pi)                  # joints in radians


def test_soma_joint_list_has_root_and_77_body_joints():
    hier = ROOT / "data" / "gemx" / "soma77_hierarchy.json"
    if not hier.exists():
        pytest.skip("needs data/gemx/soma77_hierarchy.json from a GEM-X run (data/ is not in git)")
    names = json.loads(hier.read_text())["names"]
    assert names[0] == "Root" and len(names) == 78
    # The 77-joint GEM-X output has no Root, so Hips is index 0 there, not 1.
    assert names.index("Hips") - 1 == 0
