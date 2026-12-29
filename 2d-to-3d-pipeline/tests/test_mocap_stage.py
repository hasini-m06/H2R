"""Checks for the 2D→3D mocap stage on a synthetic full-body BVH with known geometry.

Behaviour under test: finale/mocap/stage.py, keypoints.py, gates.py.
No existing tests cover these yet. The synthetic body is Y-up, with the pelvis at y=1 m,
and both ankles on the ground at y=0.05 m. Nothing moves, so every gate should pass;
moving the whole body sideways at 0.5 m/s must fail the foot-skate gate.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finale.mocap import gates, keypoints, stage  # noqa: E402


def _joint(name, offset, children=None, end=False):
    body = f"JOINT {name}\n{{\n  OFFSET {offset}\n  CHANNELS 3 Zrotation Xrotation Yrotation\n"
    for c in children or []:
        body += c
    if end:
        body += "  End Site\n  {\n    OFFSET 0 0.1 0\n  }\n"
    return body + "}\n"


def make_bvh(frames=60, fps=30.0, root_speed_x=0.0, drop_joint=None) -> str:
    leg = lambda side, x: _joint(f"{side}UpLeg", f"{x} -0.05 0", [
        _joint(f"{side}Leg", "0 -0.45 0", [
            _joint(f"{side}Foot", "0 -0.45 0", end=True)])])
    arm = lambda side, x: _joint(f"{side}Arm", f"{x} 0.2 0", [
        _joint(f"{side}ForeArm", f"{x * 1.2} 0 0", [
            _joint(f"{side}Hand", f"{x * 1.2} 0 0", end=True)])])
    spine = _joint("Spine", "0 0.3 0", [arm("Left", 0.2), arm("Right", -0.2)], end=True)
    # Legs hang from the pelvis (the root), not from the spine.
    root_children = spine + leg("Left", 0.1) + leg("Right", -0.1)
    if drop_joint:
        root_children = root_children.replace(f"JOINT {drop_joint}\n", f"JOINT Dropped{drop_joint}\n")
    root = ("ROOT Hips\n{\n  OFFSET 0 1 0\n"
            "  CHANNELS 6 Xposition Yposition Zposition Zrotation Xrotation Yrotation\n"
            + root_children + "}\n")
    n_joints = root.count("CHANNELS")
    rows = []
    for t in range(frames):
        x = root_speed_x * t / fps
        rows.append(" ".join(str(v) for v in [x, 0, 0, 0, 0, 0] + [0] * 3 * (n_joints - 1)))
    return ("HIERARCHY\n" + root + "MOTION\n"
            f"Frames: {frames}\nFrame Time: {1 / fps}\n" + "\n".join(rows) + "\n")


def _write(tmp_path, text):
    d = tmp_path / "mocap"
    d.mkdir(exist_ok=True)
    (d / "clip.bvh").write_text(text)
    return d


def test_static_body_passes_all_gates(tmp_path):
    report = stage.run(_write(tmp_path, make_bvh()))
    assert report["pass"], report
    assert report["up_axis"] == "Y" and report["up_sign"] == 1
    data = np.load(tmp_path / "mocap" / "keypoints.npz")
    assert data["positions"].shape == (60, 10, 3)
    assert abs(float(data["fps"]) - 30.0) < 1e-9


def test_missing_joint_fails_loudly(tmp_path):
    report = stage.run(_write(tmp_path, make_bvh(drop_joint="LeftLeg")))
    assert not report["pass"]
    assert "l_knee" in report["error"]
    assert not (tmp_path / "mocap" / "keypoints.npz").exists()


def test_sliding_body_fails_foot_skate(tmp_path):
    report = stage.run(_write(tmp_path, make_bvh(root_speed_x=0.5)))
    assert not report["gates"]["foot_skate"]["pass"]
    assert report["gates"]["foot_skate"]["value"] > 0.4  # about 0.5 m/s


def test_zup_rotation_is_proper_and_maps_up_to_z():
    up = np.array([[0.0, 1.0, 0.0]])
    kp = {"a": up}
    rotated = keypoints.to_zup(kp, axis=1, sign=1)["a"][0]
    np.testing.assert_allclose(rotated, [0, 0, 1], atol=1e-12)
    # Determinant +1 means a rotation, so left and right are not swapped.
    basis = np.stack([np.eye(3)[i] for i in range(3)])
    axes = keypoints.to_zup({"a": basis}, axis=1, sign=1)["a"]
    assert abs(np.linalg.det(axes)) > 0.99
    assert np.isclose(np.linalg.det(axes), 1.0)


def test_gates_report_limits_used():
    kp = {"l_ankle": np.zeros((90, 3)), "r_ankle": np.zeros((90, 3))}
    r = gates.evaluate(kp, fps=30.0)
    assert r["limits"]["max_skate_mps"] == gates.DEFAULTS["max_skate_mps"]
    assert r["gates"]["foot_skate"]["pass"]


def test_height_scales_person_to_requested_size(tmp_path):
    # Synthetic body is about 1.79 m by estimate. Asking for 1.6 m must scale hip height to 0.53 * 1.6.
    report = stage.run(_write(tmp_path, make_bvh()), height_m=1.6)
    assert abs(report["scale"] - 1.6 / report["height_est_m_before_scale"]) < 1e-6
    data = np.load(tmp_path / "mocap" / "keypoints.npz")
    names = list(data["names"])
    pelvis = data["positions"][0, names.index("pelvis")]
    l_ankle = data["positions"][0, names.index("l_ankle")]
    r_ankle = data["positions"][0, names.index("r_ankle")]
    hip = pelvis[2] - min(l_ankle[2], r_ankle[2])
    assert abs(hip - 0.53 * 1.6) < 1e-6
