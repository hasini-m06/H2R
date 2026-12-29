"""Checks for the clip pipeline: upload, state, and the mocap import path.

Behaviour under test: finale/pipeline.py. No existing tests cover it yet.
Each test points the data folder at a temp dir so real clips are never touched.
"""
import io
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from finale import pipeline  # noqa: E402
from test_mocap_stage import make_bvh  # noqa: E402


@pytest.fixture(autouse=True)
def tmp_clips(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, "CLIPS", tmp_path / "clips")
    return tmp_path / "clips"


def test_rejects_non_video():
    with pytest.raises(ValueError):
        pipeline.create_clip("notes.txt", io.BytesIO(b"x"))


def test_rejects_path_like_clip_id():
    with pytest.raises(ValueError):
        pipeline.clip_dir("../etc")


def test_upload_saves_video_and_hash(tmp_clips):
    cid = pipeline.create_clip("Walk.MP4", io.BytesIO(b"abc"))
    meta = json.loads((tmp_clips / cid / "clip.json").read_text())
    assert meta["original_name"] == "Walk.MP4"
    assert meta["bytes"] == 3
    assert meta["sha256"] == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    assert (tmp_clips / cid / "input" / "source.mp4").read_bytes() == b"abc"


def test_run_waits_for_mocap_import(tmp_clips, monkeypatch):
    monkeypatch.setenv("POSE_BACKEND", "off")  # these tests expect the RGB MoCap path
    cid = pipeline.create_clip("a.mp4", io.BytesIO(b"v"))
    pipeline.run_clip(cid)
    status = pipeline.read_status(cid)
    assert status["ingest"]["state"] == "done"
    assert status["mocap"]["state"] == "waiting"
    assert status.get("retarget", {}).get("state") in (None, "not_run")  # stops at the first unfinished stage


def test_mocap_import_advances_pipeline(tmp_clips, tmp_path):
    cid = pipeline.create_clip("a.mp4", io.BytesIO(b"v"))
    export = tmp_path / "walk.bvh"
    export.write_text(make_bvh())  # a full, static body that passes every gate
    pipeline.import_mocap(cid, export)
    status = pipeline.read_status(cid)
    assert status["mocap"]["state"] == "done", status
    # Retarget now runs. The synthetic body is not a human shape, so it may fail the G1 tracking gate.
    assert status["retarget"]["state"] == "disabled", status  # off until its accuracy gate passes
    assert (tmp_clips / cid / "mocap" / "keypoints.npz").exists()


def test_broken_bvh_fails_the_stage(tmp_clips, tmp_path):
    cid = pipeline.create_clip("a.mp4", io.BytesIO(b"v"))
    export = tmp_path / "bad.bvh"
    export.write_text("HIERARCHY\n")  # not a real BVH
    pipeline.import_mocap(cid, export)
    status = pipeline.read_status(cid)
    assert status["mocap"]["state"] == "failed"
    assert status.get("retarget", {}).get("state") in (None, "not_run")  # the run stops at the failed stage
