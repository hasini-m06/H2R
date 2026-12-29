"""Checks for the RGB MoCap wrapper, using a fake RGBMoCapCLI.sh that writes a known BVH.

Behaviour under test: finale/mocap/rgbmocap.py and the RGBMOCAP_DIR branch in finale/pipeline.py.
The real tool is not run here; that check happens once its install finishes.
"""
import io
import os
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from finale import pipeline  # noqa: E402
from finale.mocap import rgbmocap  # noqa: E402
from test_mocap_stage import make_bvh  # noqa: E402

FAKE_CLI = """#!/bin/sh
# Fake RGBMoCapCLI.sh: reconstruct succeeds (or fails if FAKE_FAIL is set); export copies a BVH.
case "$1" in
  reconstruct)
    [ -n "$FAKE_FAIL" ] && { echo "model files missing" >&2; exit 3; }
    exit 0 ;;
  export)
    while [ $# -gt 0 ]; do
      if [ "$1" = "--output" ]; then cp "$FAKE_BVH" "$2"; fi
      shift
    done
    exit 0 ;;
esac
exit 2
"""


@pytest.fixture
def fake_install(tmp_path):
    install = tmp_path / "rgbmocap"
    install.mkdir()
    cli = install / "RGBMoCapCLI.sh"
    cli.write_text(FAKE_CLI)
    cli.chmod(0o755)
    bvh = tmp_path / "source.bvh"
    bvh.write_text(make_bvh())
    os.environ["FAKE_BVH"] = str(bvh)
    yield install
    os.environ.pop("FAKE_BVH", None)
    os.environ.pop("FAKE_FAIL", None)


def test_reconstruct_and_export_writes_bvh(fake_install, tmp_path):
    out = tmp_path / "out" / "clip.bvh"
    out.parent.mkdir()
    video = tmp_path / "a.mp4"
    video.write_bytes(b"v")
    rgbmocap.reconstruct_to_bvh(fake_install, video, out, tmp_path / "work")
    assert out.read_text() == make_bvh()


def test_tool_failure_is_reported_with_its_message(fake_install, tmp_path):
    os.environ["FAKE_FAIL"] = "1"
    video = tmp_path / "a.mp4"
    video.write_bytes(b"v")
    with pytest.raises(RuntimeError, match="exited 3.*model files missing"):
        rgbmocap.reconstruct_to_bvh(fake_install, video, tmp_path / "x.bvh", tmp_path / "work")


def test_missing_cli_is_a_clear_error(tmp_path):
    with pytest.raises(FileNotFoundError, match="RGBMoCapCLI.sh"):
        rgbmocap.cli_path(tmp_path)


def test_pipeline_runs_rgbmocap_when_configured(fake_install, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CLIPS", tmp_path / "clips")
    monkeypatch.setenv("RGBMOCAP_DIR", str(fake_install))
    monkeypatch.setenv("POSE_BACKEND", "off")  # these tests exercise the RGB MoCap path
    cid = pipeline.create_clip("walk.mp4", io.BytesIO(b"video"))
    pipeline.run_clip(cid)
    status = pipeline.read_status(cid)
    assert status["mocap"]["state"] == "done", status
    assert (tmp_path / "clips" / cid / "mocap" / "keypoints.npz").exists()


def test_pipeline_reports_rgbmocap_failure(fake_install, tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CLIPS", tmp_path / "clips")
    monkeypatch.setenv("RGBMOCAP_DIR", str(fake_install))
    monkeypatch.setenv("POSE_BACKEND", "off")  # these tests exercise the RGB MoCap path
    os.environ["FAKE_FAIL"] = "1"
    cid = pipeline.create_clip("walk.mp4", io.BytesIO(b"video"))
    pipeline.run_clip(cid)
    status = pipeline.read_status(cid)
    assert status["mocap"]["state"] == "failed"
    assert "model files missing" in status["mocap"]["message"]
