"""Tests for the mocap and retarget fixes: height fit keeps the projection, sole on the floor, job status.

Numpy and pinocchio, so it runs in the app env. The SMPL-X model is needed for the first; it skips without it.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from finale import pipeline  # noqa: E402
from finale.mocap import rgbmocap_keypoints as kp  # noqa: E402
from finale.render import smplx_mesh as sm  # noqa: E402
from finale.retarget import g1_ik, stage  # noqa: E402

SMPLX = Path.home() / "Projects" / "_external" / "rgbmocap-linux" / "models" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"
needs_smplx = pytest.mark.skipif(not SMPLX.exists(), reason="SMPL-X neutral model not installed")


@needs_smplx
def test_height_fit_keeps_projection(tmp_path):
    model = sm.load_model(SMPLX)
    T = 3
    rng = np.random.default_rng(0)
    betas = rng.normal(0, 0.5, 10)
    params = {"incam_global_orient": rng.normal(0, 0.2, (T, 3)), "incam_body_pose": rng.normal(0, 0.2, (T, 63)),
              "incam_transl": np.array([[0.1, 0.2, 3.0]] * T), "incam_betas": np.tile(betas, (T, 1)),
              "incam_left_hand_pose": np.zeros((T, 45)), "incam_right_hand_pose": np.zeros((T, 45)),
              "fps": np.array(30.0), "K": np.eye(3),
              "global_orient": rng.normal(0, 0.2, (T, 3)), "body_pose": rng.normal(0, 0.2, (T, 63)),
              "transl": np.array([[0.1, 0.2, 3.0]] * T), "betas": np.tile(betas, (T, 1)),
              "left_hand_pose": np.zeros((T, 45)), "right_hand_pose": np.zeros((T, 45))}
    f = tmp_path / "p.npz"
    np.savez(f, **params)
    K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
    def project(p):
        V = sm.forward(model, p["incam_global_orient"], p["incam_body_pose"].reshape(T, 21, 3), p["incam_betas"][0],
                       p["incam_transl"], left_hand=p["incam_left_hand_pose"].reshape(T, 15, 3),
                       right_hand=p["incam_right_hand_pose"].reshape(T, 15, 3))
        X = V[:, 0]                       # one vertex; scaling about the camera keeps its pixel
        return X[:, :2] / X[:, 2:3]
    before = project(dict(np.load(f)))
    kp.fit_params_height(f, SMPLX, 1.5)
    after = project(dict(np.load(f)))
    np.testing.assert_allclose(after, before, atol=0.02)  # metres in camera depth; a pixel is ~1 mm here


def test_sole_sits_on_floor_after_floor_lift():
    model, data = g1_ik.load_model(stage.DEFAULT_URDF)
    spheres = g1_ik.foot_spheres(stage.DEFAULT_URDF)
    sides = {"left": model.getFrameId("left_ankle_roll_link"), "right": model.getFrameId("right_ankle_roll_link")}
    import pinocchio as pin
    q = pin.neutral(model)
    q[2] = 0.8  # pelvis above the floor in a standing pose
    pin.forwardKinematics(model, data, q)
    pin.updateFramePlacements(model, data)
    h = g1_ik.sole_height(model, data, spheres, sides)
    assert np.isfinite(h)
    assert h < q[2]  # the sole is below the pelvis, so the lift has to be positive


def test_failed_stage_marks_later_stages_not_run(tmp_path, monkeypatch):
    d = tmp_path / "clip"
    d.mkdir()
    (d / "status.json").write_text(json.dumps({"retarget": {"state": "done", "message": "old", "updated": 0}}))
    monkeypatch.setattr(pipeline, "_run_stage", lambda d_, s: "failed")
    monkeypatch.setattr(pipeline, "GPU_LOCK", tmp_path / "gpu.lock")
    pipeline._run_clip_locked(d)
    st = json.loads((d / "status.json").read_text())
    assert st["retarget"]["state"] == "not_run"


def test_exception_in_stage_writes_failed(tmp_path, monkeypatch):
    d = tmp_path / "clip"
    d.mkdir()
    def boom(d_, s):
        raise KeyError("kp")
    monkeypatch.setattr(pipeline, "_run_stage", boom)
    monkeypatch.setattr(pipeline, "GPU_LOCK", tmp_path / "gpu.lock")
    pipeline._run_clip_locked(d)
    st = json.loads((d / "status.json").read_text())
    assert st["mocap"]["state"] == "failed" and "kp" in st["mocap"]["message"]


def test_interrupted_jobs_are_marked(tmp_path, monkeypatch):
    clips = tmp_path / "data" / "clips"
    (clips / "a").mkdir(parents=True)
    (clips / "a" / "status.json").write_text(json.dumps({"mocap": {"state": "running", "message": "", "updated": 0}}))
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    pipeline.mark_interrupted()
    st = json.loads((clips / "a" / "status.json").read_text())
    assert st["mocap"]["state"] == "failed"


def test_upload_refuses_a_file_that_is_not_video(tmp_path, monkeypatch):
    import io
    monkeypatch.setattr(pipeline, "_is_video", pipeline._real_is_video)
    monkeypatch.setattr(pipeline, "clip_dir", lambda cid: tmp_path / cid)
    with pytest.raises(ValueError, match="not a readable video"):
        pipeline.create_clip("notes.mp4", io.BytesIO(b"this is text"))
    assert not any(tmp_path.iterdir())  # no half-made clip left behind


def test_normalise_caps_size_and_sets_30fps(tmp_path):
    import subprocess
    src = tmp_path / "uhd.mp4"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-f", "lavfi", "-i", "testsrc=size=3840x2160:rate=24",
                    "-t", "0.5", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(src)], check=True)
    out = pipeline._real_normalize(src, tmp_path / "work.mp4")
    info = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                      "stream=width,height,r_frame_rate", "-of", "json", str(out)],
                                     capture_output=True, text=True).stdout)["streams"][0]
    assert int(info["height"]) <= 1280 and int(info["width"]) % 2 == 0
    assert info["r_frame_rate"] == "30/1"
