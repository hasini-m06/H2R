"""Tests for the RGB MoCap 3D path: backend choice, AMASS round trip, SMPL-X forward pass.

Numpy only, so it runs in the app env. The SMPL-X model is needed for the last two; they skip without it.
"""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from finale import pipeline  # noqa: E402
from finale.render import rgbmocap_render as rr  # noqa: E402
from finale.render import smplx_mesh as sm  # noqa: E402

SMPLX = Path.home() / "Projects" / "_external" / "rgbmocap-linux" / "models" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"
needs_smplx = pytest.mark.skipif(not SMPLX.exists(), reason="SMPL-X neutral model not installed")


def test_backend_is_rgbmocap_when_install_present(tmp_path, monkeypatch):
    (tmp_path / "RGBMoCapCLI.sh").write_text("#!/bin/sh\n")
    monkeypatch.delenv("POSE_BACKEND", raising=False)
    monkeypatch.setenv("RGBMOCAP_DIR", str(tmp_path))
    assert pipeline._backend() == "rgbmocap"


def test_backend_falls_back_when_install_missing(tmp_path, monkeypatch):
    monkeypatch.delenv("POSE_BACKEND", raising=False)
    monkeypatch.setenv("RGBMOCAP_DIR", str(tmp_path / "missing"))
    assert pipeline._backend() != "rgbmocap"


def test_pose_backend_env_overrides_default(tmp_path, monkeypatch):
    (tmp_path / "RGBMoCapCLI.sh").write_text("#!/bin/sh\n")
    monkeypatch.setenv("RGBMOCAP_DIR", str(tmp_path))
    monkeypatch.setenv("POSE_BACKEND", "gemx")
    assert pipeline._backend() == "gemx"


def _export_like(go, betas10, tr, model):
    """ExMR's save_amass math, written out here so the round trip tests the inverse."""
    R = rr.Y_UP_TO_Z_UP
    root = rr._matrix_to_axis_angle(R[None] @ sm._rodrigues(go))
    p = rr._rest_pelvis(model, betas10)
    trans = (p + tr) @ R.T - p
    return root, trans


@needs_smplx
def test_amass_round_trip_is_exact(tmp_path):
    m = sm.load_model(SMPLX)
    rng = np.random.default_rng(0)
    L = 8
    go, bp = rng.normal(0, 0.4, (L, 3)), rng.normal(0, 0.3, (L, 21, 3))
    b, tr = rng.normal(0, 0.5, 10), rng.normal(0, 0.2, (L, 3))
    root, trans = _export_like(go, b, tr, m)
    f = tmp_path / "amass.npz"
    np.savez(f, root_orient=root, pose_body=bp.reshape(L, 63), trans=trans,
             betas=np.pad(b, (0, 6)), mocap_frame_rate=30.0)
    out = rr.load_amass(f, m)
    assert np.abs(out["global_orient"] - go).max() < 1e-9
    assert np.abs(out["transl"] - tr).max() < 1e-9
    assert np.abs(out["body_pose"] - bp).max() < 1e-12


@needs_smplx
def test_smplx_rest_pose_is_template_and_translation_is_exact():
    m = sm.load_model(SMPLX)
    z = np.zeros((2, 3))
    V = sm.forward(m, z, np.zeros((2, 21, 3)), np.zeros(10), z)
    assert np.abs(V[0] - m["v_template"]).max() < 1e-6
    t = np.tile([0.5, 0.0, 1.0], (2, 1))
    V2 = sm.forward(m, z, np.zeros((2, 21, 3)), np.zeros(10), t)
    assert np.abs(V2[0] - (m["v_template"] + [0.5, 0.0, 1.0])).max() < 1e-6
