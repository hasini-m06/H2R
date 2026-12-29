"""Track job: verdict rule, Train/Stop/Run-again guards, and restart handling. The trainer itself is not run here."""
import fcntl
import json
import os
import time

import pytest
from fastapi.testclient import TestClient

from finale import pipeline, server
from finale.track import train_job


def _rep(joint, root, completed=True, survival=2.66, motion=2.68, seed=0):
    return {"joint_err_rad_median": joint, "root_err_m_median": root, "completed": completed,
            "survival_s": survival, "motion_s": motion, "seed": seed}


def test_verdict_followed_needs_all_runs_and_small_errors():
    v = train_job._verdict([_rep(0.05, 0.05) for _ in range(10)], [_rep(0.2, 0.2)])
    assert v["verdict"] == "followed" and v["passed"]


def test_verdict_stayed_up_but_did_not_follow():
    v = train_job._verdict([_rep(0.2, 0.4) for _ in range(10)], [_rep(0.2, 0.2)])
    assert v["verdict"] == "stayed up but did not follow" and not v["passed"]


def test_verdict_fell_when_no_run_completed():
    v = train_job._verdict([_rep(0.2, 0.4, completed=False, survival=0.9) for _ in range(3)], [])
    assert v["verdict"] == "fell" and "fell in every run" in v["text"] and not v["passed"]


def test_train_refused_while_gpu_lock_is_held(tmp_path, monkeypatch):
    clip = tmp_path / "clip"
    (clip / "retarget").mkdir(parents=True)
    (clip / "retarget" / "report.json").write_text(json.dumps({"pass": True, "fps": 30.0}))
    monkeypatch.setattr(pipeline, "clip_dir", lambda cid: clip)
    holder = open(pipeline.GPU_LOCK, "w")
    fcntl.flock(holder, fcntl.LOCK_EX)
    try:
        r = TestClient(server.app).post("/clips/abc/train?iterations=201&save_every=100")
        assert r.status_code == 409 and "GPU is busy" in r.json()["detail"]
    finally:
        holder.close()


def test_train_rejects_iterations_that_do_not_end_on_a_save(tmp_path, monkeypatch):
    clip = tmp_path / "clip"
    clip.mkdir()
    monkeypatch.setattr(pipeline, "clip_dir", lambda cid: clip)
    r = TestClient(server.app).post("/clips/abc/train?iterations=250&save_every=100")
    assert r.status_code == 400


def test_run_again_and_stop_refused_while_training(tmp_path, monkeypatch):
    clip = tmp_path / "clip"
    (clip / "clip.json").parent.mkdir(parents=True, exist_ok=True)
    (clip / "clip.json").write_text("{}")
    monkeypatch.setattr(pipeline, "clip_dir", lambda cid: clip)
    monkeypatch.setattr(pipeline, "track_job_alive", lambda d: True)
    client = TestClient(server.app)
    assert client.post("/clips/abc/run").status_code == 409
    assert client.post("/clips/abc/train?iterations=201&save_every=100").status_code == 409


def test_restart_keeps_a_live_track_job(tmp_path, monkeypatch):
    clip = tmp_path / "data" / "clips" / "c1"
    (clip / "track").mkdir(parents=True)
    # this test process is alive and its command line is pytest, not train_job.py: not a live job
    (clip / "track" / "job.json").write_text(json.dumps({"pid": os.getpid(), "state": "running"}))
    (clip / "status.json").write_text(json.dumps({"sim_track": {"state": "running", "message": "x", "updated": 0}}))
    monkeypatch.setattr(pipeline, "ROOT", tmp_path)
    pipeline.mark_interrupted()
    assert json.loads((clip / "status.json").read_text())["sim_track"]["state"] == "failed"
    # a job whose pid is alive and runs train_job.py keeps its status
    (clip / "status.json").write_text(json.dumps({"sim_track": {"state": "running", "message": "x", "updated": 0}}))
    monkeypatch.setattr(pipeline, "track_job_alive", lambda d: True)
    pipeline.mark_interrupted()
    assert json.loads((clip / "status.json").read_text())["sim_track"]["state"] == "running"


def test_retarget_change_moves_track_aside(tmp_path):
    d = tmp_path / "clip"
    (d / "track" / "ckpt").mkdir(parents=True)
    (d / "track" / "ckpt" / "it_00100").mkdir()
    pipeline._clear_outputs(d, "retarget")
    assert not (d / "track").exists()
    moved = list(d.glob("track_stale_*"))
    assert len(moved) == 1 and (moved[0] / "ckpt" / "it_00100").exists()
