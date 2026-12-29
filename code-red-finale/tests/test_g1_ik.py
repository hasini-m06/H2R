"""Round-trip test for the G1 IK: known joint angles -> keypoints -> IK -> keypoints again.

Behaviour under test: finale/retarget/g1_ik.py. No existing tests cover it yet.
Pass criterion: every tracked keypoint lands within 10 mm of its target, and joints stay in limits.
10 mm is the v1 bar. The measured worst error is 3-9 mm, so this is a regression guard, not a spec.
The G1 URDF is H2R's studio/web/assets/g1/g1.urdf; override with CRV_G1_URDF if it moves.
"""
import os
import sys
from pathlib import Path

import numpy as np
import pinocchio as pin
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from finale.retarget import g1_ik  # noqa: E402

URDF = Path(os.environ.get(
    "CRV_G1_URDF",
    Path(__file__).resolve().parents[2] / "studio" / "web" / "assets" / "g1" / "g1.urdf",
))


def _keypoints_at(model, data, q_rest, body_joints):
    """World positions of every tracked link for the 29 body joints (fingers at rest)."""
    q = q_rest.copy()
    q[_body_idx(model)] = body_joints
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    return {k: data.oMf[model.getFrameId(link)].translation.copy()
            for k, link in g1_ik.KEYPOINT_TO_LINK.items()}


def _body_idx(model):
    """q indices of the 29 body joints, in the order the IK returns them."""
    return [model.joints[model.getJointId(n)].idx_q for n in g1_ik.joint_names(model)]


@pytest.mark.skipif(not URDF.exists(), reason="G1 URDF not found")
def test_round_trip_keypoints():
    model, data = g1_ik.load_model(URDF)
    rng = np.random.default_rng(0)

    # Standing root, 0.78 m up, identity orientation.
    q_rest = pin.neutral(model)
    q_rest[2] = 0.78

    # Ground-truth poses: random body joint angles inside the limits.
    T = 5
    idx = _body_idx(model)
    lo, hi = model.lowerPositionLimit[idx], model.upperPositionLimit[idx]
    truth = np.clip(rng.uniform(-0.3, 0.3, size=(T, len(idx))), lo, hi)
    targets = [_keypoints_at(model, data, q_rest, truth[t]) for t in range(T)]

    keypoints = {k: np.stack([targets[t][k] for t in range(T)]) for k in g1_ik.KEYPOINT_TO_LINK}
    out = g1_ik.retarget(model, data, keypoints, q_rest)
    assert out.shape == (T, 29)
    assert np.all(out >= lo - 1e-9) and np.all(out <= hi + 1e-9)

    # Judge the keypoints the IK reached, not the joint angles (the arms are redundant).
    worst = 0.0
    for t in range(T):
        got = _keypoints_at(model, data, q_rest, out[t])
        for k in g1_ik.KEYPOINT_TO_LINK:
            worst = max(worst, np.linalg.norm(got[k] - targets[t][k]))
    assert worst < 0.010, f"worst keypoint error {worst * 1000:.2f} mm"


def test_rest_pose_axes_are_vertical():
    # At rest every segment's local z is world up, so an upright person maps onto an upright G1.
    from finale.retarget import g1_ik, stage
    model, data = g1_ik.load_model(stage.DEFAULT_URDF)
    pin = g1_ik.pin
    pin.forwardKinematics(model, data, pin.neutral(model))
    pin.updateFramePlacements(model, data)
    for link in g1_ik.AXIS_TO_LINK.values():
        z = data.oMf[model.getFrameId(link)].rotation[:, 2]
        assert abs(z[2] - 1.0) < 1e-6, (link, z)
