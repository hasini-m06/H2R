"""Tests for framework.perception. The geometry/mock tests are numpy-only; the real-clip test
reads an .mcap and skips cleanly (data + mcap/cv2) when its inputs are absent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from framework.perception import (
    ArkitStreamSource,
    DepthFrame,
    Intrinsics,
    McapSpatialSource,
    MockDepthSource,
    deproject,
    identity_hand_eye,
    transform_to_base,
)


def test_deproject_hand_computed():
    # fx=fy=500, centre (320,240); pixel 100px right of centre at 2 m -> x = 100*2/500 = 0.4
    intr = Intrinsics(fx=500, fy=500, cx=320, cy=240)
    xyz = deproject(420, 240, 2.0, intr)
    assert np.allclose(xyz, [0.4, 0.0, 2.0])


def test_deproject_batch_shape():
    intr = Intrinsics(fx=500, fy=500, cx=320, cy=240)
    xyz = deproject([320, 420], [240, 240], [1.0, 2.0], intr)
    assert xyz.shape == (2, 3)
    assert np.allclose(xyz[0], [0.0, 0.0, 1.0])


def test_transform_identity_is_noop():
    p = np.array([0.4, -0.1, 2.0])
    assert np.allclose(transform_to_base(p, identity_hand_eye()), p)


def test_transform_rot90z_plus_translation():
    # 90 deg about z maps (x,y,z)->(-y,x,z); then translate by (1,2,3).
    T = np.array([
        [0.0, -1.0, 0.0, 1.0],
        [1.0,  0.0, 0.0, 2.0],
        [0.0,  0.0, 1.0, 3.0],
        [0.0,  0.0, 0.0, 1.0],
    ])
    out = transform_to_base([0.5, 0.0, 0.0], T)
    assert np.allclose(out, [1.0, 2.5, 3.0])  # (-0, 0.5, 0) + (1,2,3)


def test_transform_bad_shape_raises():
    with pytest.raises(ValueError):
        transform_to_base([0, 0, 0], np.eye(3))


def test_deproject_then_transform_recovers_known_point():
    # end-to-end with a non-identity transform, worked out by hand
    intr = Intrinsics(fx=500, fy=500, cx=320, cy=240)
    cam = deproject(420, 240, 2.0, intr)  # (0.4, 0, 2.0)
    T = np.eye(4)
    T[:3, 3] = [1.0, 1.0, 1.0]            # pure translation
    assert np.allclose(transform_to_base(cam, T), [1.4, 1.0, 3.0])


def test_mock_source_contract():
    src = MockDepthSource()
    f = src.read()
    assert isinstance(f, DepthFrame)
    assert f.rgb.dtype == np.uint8 and f.rgb.ndim == 3 and f.rgb.shape[2] == 3
    assert f.depth.dtype == np.float32 and f.depth.shape == f.rgb.shape[:2]
    assert (f.depth > 0).all()


def test_mock_source_deprojects_to_known_cube():
    # non-tautological: the mock placed the cube by PROJECTING cube_xyz_cam; deproject the depth
    # at that pixel and we must recover the original 3D point within ~1 cm.
    src = MockDepthSource()
    f = src.read()
    r, c = src.cube_pixel
    xyz = deproject(c, r, f.depth[r, c], f.intrinsics)
    assert np.linalg.norm(xyz - src.cube_xyz_cam) < 0.01


def test_arkit_stub_raises_notimplemented():
    with pytest.raises(NotImplementedError):
        ArkitStreamSource().read()


# Path to a real clip. Portrait: the mcap colour+depth are 192 wide x 256 tall (numpy (H,W)=(256,192)),
# NOT (192,256) -- the CameraInfo (width=192, height=256, cx~95, cy~128) confirms the orientation.
_CLIP = Path(__file__).resolve().parents[2] / "data/raw/GR00T/Front/File_005.zip"


@pytest.mark.skipif(not _CLIP.exists(), reason=f"real clip not present: {_CLIP}")
def test_mcap_spatial_reads_real_clip():
    pytest.importorskip("mcap_ros2")
    pytest.importorskip("cv2")
    src = McapSpatialSource(str(_CLIP))
    try:
        f = src.read()
    finally:
        src.close()
    assert isinstance(f, DepthFrame)
    assert f.rgb.shape == (256, 192, 3) and f.rgb.dtype == np.uint8
    assert f.depth.shape == (256, 192) and f.depth.dtype == np.float32
    # intrinsics valid for the (H,W) the frame is aligned to
    assert 0 < f.intrinsics.cx < 192 and 0 < f.intrinsics.cy < 256
    assert 0.3 < float(np.median(f.depth)) < 3.5
