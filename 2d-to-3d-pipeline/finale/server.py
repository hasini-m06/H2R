"""Local web app: upload a video of a person, watch the clip move through the stages, see the 3D result.

Run: python -m finale.server   (binds to 127.0.0.1 only)
Pages and assets live in finale/web/. Clips live in data/clips/ (git-ignored).
"""
import fcntl
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from . import pipeline

WEB = Path(__file__).resolve().parent / "web"
app = FastAPI(title="2D to 3D Pipeline")

@app.middleware("http")
async def no_cache_page(request, call_next):
    """The page and its script change often; a browser must not keep an old copy and show stale stages."""
    response = await call_next(request)
    if request.url.path == "/" or request.url.path.startswith("/static/"):
        response.headers["Cache-Control"] = "no-store"
    return response


app.mount("/static", StaticFiles(directory=WEB), name="static")


def _clip(clip_id: str) -> Path:
    try:
        d = pipeline.clip_dir(clip_id)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    if not d.exists():
        raise HTTPException(status_code=404, detail="no such clip")
    return d


@app.get("/", response_class=HTMLResponse)
def index() -> FileResponse:
    return FileResponse(WEB / "index.html")


@app.post("/clips/{clip_id}/run")
def rerun(clip_id: str) -> dict:
    """Run the stages again from the start, with the clip's current settings."""
    d = _clip(clip_id)
    if not (d / "clip.json").exists():
        raise HTTPException(status_code=404, detail="no such clip")
    if pipeline.track_job_alive(d):
        raise HTTPException(status_code=409, detail="training is running for this clip; stop it first")
    pipeline.queue_clip(_clip(clip_id))
    threading.Thread(target=pipeline.run_clip, args=(clip_id,), daemon=True).start()
    return {"clip_id": clip_id, "status": pipeline.read_status(clip_id)}


TRAIN_JOB = Path(__file__).resolve().parent / "track" / "train_job.py"
CR_PY = sys.executable


@app.post("/clips/{clip_id}/train")
def train(clip_id: str, iterations: int = 1001, save_every: int = 100) -> dict:
    """Start the Track job: train, score, render. The job takes the GPU lock and keeps it, detached from this server."""
    d = _clip(clip_id)
    if pipeline.track_job_alive(d):
        raise HTTPException(status_code=409, detail="training is already running for this clip")
    if not (1 <= save_every <= iterations and (iterations - 1) % save_every == 0 and iterations <= 100000):
        raise HTTPException(status_code=400, detail="iterations must be k*save_every + 1, with save_every >= 1")
    try:
        report = json.loads((d / "retarget" / "report.json").read_text())
    except (OSError, ValueError):
        report = {}
    if not report.get("pass"):
        raise HTTPException(status_code=409, detail="the retarget did not pass its gate; training needs a good reference")
    pipeline.GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(pipeline.GPU_LOCK, os.O_RDWR | os.O_CREAT)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        os.close(fd)
        raise HTTPException(status_code=409, detail="the GPU is busy: another clip or a training run is using it")
    (d / "track").mkdir(exist_ok=True)
    log = open(d / "track" / "job.log", "a")
    proc = subprocess.Popen([CR_PY, "-I", str(TRAIN_JOB), str(d), str(iterations), str(save_every), str(fd)],
                            pass_fds=(fd,), start_new_session=True, stdout=log, stderr=subprocess.STDOUT,
                            cwd=str(pipeline.ROOT))
    os.close(fd)  # the job holds the lock now; this process must not
    log.close()
    (d / "track" / "job.json").write_text(json.dumps({"pid": proc.pid, "state": "running", "phase": "starting",
                                                     "iterations": iterations, "save_every": save_every,
                                                     "started": time.time()}, indent=2))
    pipeline._write_status(d, "sim_track", "running", "starting the training job")
    return {"clip_id": clip_id, "pid": proc.pid, "iterations": iterations, "save_every": save_every}


@app.post("/clips/{clip_id}/stop")
def stop_training(clip_id: str) -> dict:
    """Ask the job to end training early. It still scores the saved checkpoints and renders the demo."""
    d = _clip(clip_id)
    if not pipeline.track_job_alive(d):
        raise HTTPException(status_code=409, detail="no training is running for this clip")
    (d / "track" / "stop").write_text("stop requested\n")
    return {"clip_id": clip_id, "stopping": True}


@app.get("/clips/{clip_id}/track/{name}")
def get_track(clip_id: str, name: str) -> FileResponse:
    files = {"verdict.json": "verdict.json", "physics_demo.mp4": "demo/physics_demo.mp4", "job.json": "job.json"}
    if name not in files:
        raise HTTPException(status_code=404, detail="no such track output")
    f = _clip(clip_id) / "track" / files[name]
    if not f.exists():
        raise HTTPException(status_code=404, detail="not run yet")
    return FileResponse(f, media_type="video/mp4" if name.endswith(".mp4") else "application/json")


@app.post("/clips")
async def upload(video: UploadFile = File(...), height_m: float | None = Form(None)) -> dict:
    try:
        clip_id = pipeline.create_clip(video.filename or "", video.file, height_m)
    except ValueError as err:
        raise HTTPException(status_code=400, detail=str(err))
    # Stages can take a long time, so run them off the request.
    pipeline.queue_clip(_clip(clip_id))
    threading.Thread(target=pipeline.run_clip, args=(clip_id,), daemon=True).start()
    return {"clip_id": clip_id, "status": pipeline.read_status(clip_id)}


@app.get("/build")
def build_id() -> dict:
    """Newest modification time of the page's files; the page reloads when it changes."""
    return {"build": max(p.stat().st_mtime for p in WEB.rglob("*") if p.is_file())}


@app.get("/clips")
def list_clips() -> list[dict]:
    if not pipeline.CLIPS.exists():
        return []
    out = []
    for d in pipeline.CLIPS.iterdir():
        meta = d / "clip.json"
        if meta.exists():
            out.append({**json.loads(meta.read_text()), "status": pipeline.read_status(d.name)})
    return sorted(out, key=lambda c: c.get("created", 0), reverse=True)  # newest first, by upload time


@app.get("/clips/{clip_id}")
def get_clip(clip_id: str) -> dict:
    d = _clip(clip_id)
    return {**json.loads((d / "clip.json").read_text()), "status": pipeline.read_status(clip_id)}


@app.get("/clips/{clip_id}/video")
def get_video(clip_id: str) -> FileResponse:
    d = _clip(clip_id)
    work = d / "input" / "work.mp4"  # browsers play the H.264 working copy; the original may be HEVC or WebM
    src = work if work.exists() else next((d / "input").glob("source.*"), None)
    if src is None:
        raise HTTPException(status_code=404, detail="no video")
    return FileResponse(src, media_type="video/mp4" if src == work else None)


@app.get("/clips/{clip_id}/render/{name}")
def get_render(clip_id: str, name: str) -> FileResponse:
    if name not in ("skeleton.mp4", "check.mp4"):
        raise HTTPException(status_code=404, detail="no such render")
    f = _clip(clip_id) / "render" / name
    if not f.exists():
        raise HTTPException(status_code=404, detail="not rendered yet")
    return FileResponse(f, media_type="video/mp4")


@app.get("/clips/{clip_id}/gemx/{name}")
def get_gemx(clip_id: str, name: str) -> FileResponse:
    if name not in ("mesh_overlay.mp4", "mesh_turntable.mp4", "mesh_textured.mp4", "overlay.mp4", "side.mp4", "metrics.json"):
        raise HTTPException(status_code=404, detail="no such GEM-X output")
    f = _clip(clip_id) / "mocap" / "gemx" / name
    if not f.exists():
        raise HTTPException(status_code=404, detail="not run yet")
    return FileResponse(f, media_type="application/json" if name.endswith(".json") else "video/mp4")


@app.get("/clips/{clip_id}/rgbmocap/{name}")
def get_rgbmocap(clip_id: str, name: str) -> FileResponse:
    if name not in ("mesh_turntable.mp4", "mesh_overlay.mp4", "body.glb"):
        raise HTTPException(status_code=404, detail="no such RGB MoCap output")
    f = _clip(clip_id) / "mocap" / "rgbmocap" / name
    if not f.exists():
        raise HTTPException(status_code=404, detail="not run yet")
    return FileResponse(f, media_type="model/gltf-binary" if name.endswith(".glb") else "video/mp4")


@app.get("/clips/{clip_id}/robot/{name}")
def get_robot(clip_id: str, name: str) -> FileResponse:
    if name != "robot_demo.mp4":
        raise HTTPException(status_code=404, detail="no such robot output")
    f = _clip(clip_id) / "retarget" / name
    if not f.exists():
        raise HTTPException(status_code=404, detail="not run yet")
    return FileResponse(f, media_type="video/mp4")


OUTPUT_FILES = {  # route name the page uses -> file inside the clip folder
    "render/skeleton.mp4": "render/skeleton.mp4", "render/check.mp4": "render/check.mp4",
    "gemx/mesh_overlay.mp4": "mocap/gemx/mesh_overlay.mp4", "gemx/mesh_turntable.mp4": "mocap/gemx/mesh_turntable.mp4",
    "gemx/mesh_textured.mp4": "mocap/gemx/mesh_textured.mp4", "gemx/metrics.json": "mocap/gemx/metrics.json",
    "rgbmocap/mesh_overlay.mp4": "mocap/rgbmocap/mesh_overlay.mp4",
    "rgbmocap/mesh_turntable.mp4": "mocap/rgbmocap/mesh_turntable.mp4",
    "robot/robot_demo.mp4": "retarget/robot_demo.mp4",
    "rgbmocap/body.glb": "mocap/rgbmocap/body.glb",
    "track/physics_demo.mp4": "track/demo/physics_demo.mp4",
    "track/verdict.json": "track/verdict.json",
}


@app.get("/clips/{clip_id}/outputs")
def get_outputs(clip_id: str) -> dict:
    """Which outputs exist now, so the page shows only the panels that have a file."""
    d = _clip(clip_id)
    return {name: (d / rel).exists() for name, rel in OUTPUT_FILES.items()}


@app.get("/clips/{clip_id}/report")
def get_report(clip_id: str) -> dict:
    path = _clip(clip_id) / "mocap" / "report.json"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no report yet")
    return json.loads(path.read_text())


@app.get("/clips/{clip_id}/keypoints")
def get_keypoints(clip_id: str) -> dict:
    path = _clip(clip_id) / "mocap" / "keypoints.npz"
    if not path.exists():
        raise HTTPException(status_code=404, detail="no 3D motion yet")
    data = np.load(path)
    return {"names": [str(n) for n in data["names"]], "fps": float(data["fps"]),
            "frames": data["positions"].round(4).tolist()}


def main() -> None:
    import uvicorn

    pipeline.mark_interrupted()  # a job cut off by the last restart must not look like it is still running
    uvicorn.run(app, host="127.0.0.1", port=8765)


if __name__ == "__main__":
    main()
