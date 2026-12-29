"""Clip pipeline: ingest a video, then run stages in order and record each state.

Each clip lives in data/clips/<clip_id>/. Stage states are written to status.json
so the web page and CLI can show progress without holding anything in memory.
"""
import fcntl
import hashlib
import json
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path

from .mocap import gemx, pose, reprojection, rgbmocap, rgbmocap_keypoints, stage as mocap_stage
from .render import clip_render, gemx_render, glb_export
from .retarget import soma_stage, stage as retarget_stage

ROOT = Path(__file__).resolve().parent.parent
CLIPS = ROOT / "data" / "clips"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}

# Only "ingest" and "mocap" (waiting for an import) are real today; the rest report honestly.
STAGES = ["ingest", "mocap", "retarget", "sim_track", "export"]


def clip_dir(clip_id: str) -> Path:
    # Reject anything that isn't a plain id before it becomes a path.
    if not clip_id.isalnum():
        raise ValueError("bad clip id")
    return CLIPS / clip_id


def _write_status(d: Path, stage: str, state: str, message: str) -> None:
    path = d / "status.json"
    status = json.loads(path.read_text()) if path.exists() else {}
    status[stage] = {"state": state, "message": message, "updated": time.time()}
    tmp = path.with_suffix(".tmp")  # write whole, then swap, so a reader never sees half a file
    tmp.write_text(json.dumps(status, indent=2))
    os.replace(tmp, path)


def queue_clip(d: Path) -> None:
    """Show the clip as queued at once, before its worker thread starts, so the page never sees nothing."""
    _write_status(d, "ingest", "running", "converting the video to a working copy")
    for later in STAGES[1:]:
        _write_status(d, later, "queued", "waiting for the earlier stages")


def read_status(clip_id: str) -> dict:
    path = clip_dir(clip_id) / "status.json"
    return json.loads(path.read_text()) if path.exists() else {}


def create_clip(filename: str, src, height_m: float | None = None) -> str:
    """Save an uploaded binary file object as a new clip and return its id."""
    ext = Path(filename).suffix.lower()
    if ext not in VIDEO_EXTS:
        raise ValueError(f"unsupported file type {ext or '(none)'}; use one of {sorted(VIDEO_EXTS)}")
    if height_m is not None and not (1.0 <= height_m <= 2.5):
        raise ValueError("height must be between 1.0 and 2.5 metres")
    clip_id = uuid.uuid4().hex
    d = clip_dir(clip_id)
    (d / "input").mkdir(parents=True)
    video = d / "input" / f"source{ext}"
    digest = hashlib.sha256()
    with video.open("wb") as out:
        for chunk in iter(lambda: src.read(1 << 20), b""):
            digest.update(chunk)
            out.write(chunk)
    if not _is_video(video):  # refuse now, with a reason, rather than failing later in mocap
        shutil.rmtree(d, ignore_errors=True)
        raise ValueError("this file is not a readable video; re-export it as mp4 and try again")
    (d / "clip.json").write_text(json.dumps({
        "clip_id": clip_id,
        "original_name": Path(filename).name,
        "sha256": digest.hexdigest(),
        "bytes": video.stat().st_size,
        "height_m": height_m,
        "created": time.time(),
    }, indent=2))
    return clip_id


def _is_video(path: Path) -> bool:
    """True when ffprobe finds at least one video stream with a size and a duration."""
    proc = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                           "stream=width,height:format=duration", "-of", "json", str(path)],
                          capture_output=True, text=True, timeout=60)
    if proc.returncode != 0:
        return False
    info = json.loads(proc.stdout or "{}")
    streams = info.get("streams") or []
    if not (streams and streams[0].get("width")):
        return False
    if float(info.get("format", {}).get("duration") or 0) > 0:
        return True
    # Browser-recorded WebM often has no duration in its header: decode one frame to be sure.
    one = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-frames:v", "1", "-f", "null", "-"],
                         capture_output=True, timeout=60)
    return one.returncode == 0


def _normalize(src: Path, out: Path) -> Path:
    """Make the working copy every stage reads: 30 fps, even size, height at most 1280, no audio, SDR.

    The original stays as input/source.*; ffmpeg applies the file's rotation when it decodes.
    """
    probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                            "stream=color_transfer", "-of", "json", str(src)],
                           capture_output=True, text=True, timeout=60)
    hdr = any(t in probe.stdout for t in ("smpte2084", "arib-std-b67"))
    chain = "fps=30,scale=-2:'min(1280,ih)'"
    if hdr:  # HDR to SDR, so colours look right and the pose model sees ordinary video
        chain = ("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable,"
                 "zscale=t=bt709:m=bt709:r=tv,format=yuv420p," + chain)
    proc = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(src), "-vf", chain, "-an",
                           "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "veryfast",
                           str(out)], capture_output=True, text=True, timeout=1800)
    if proc.returncode != 0 or not out.exists():
        raise ValueError("could not read this video: " + (proc.stderr.strip().splitlines() or ["ffmpeg failed"])[-1])
    return out


def _web_mp4(path: Path) -> None:
    """Re-encode a rendered video as H.264 with the index at the front, so a browser can play it at once."""
    if not path.exists():
        return
    tmp = path.with_name(path.stem + ".web.mp4")
    proc = subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(path), "-an", "-c:v", "libx264",
                           "-pix_fmt", "yuv420p", "-movflags", "+faststart", "-crf", "20", str(tmp)],
                          capture_output=True, text=True, timeout=900)
    if proc.returncode != 0:
        raise RuntimeError("could not encode " + path.name + ": " + proc.stderr.strip()[-200:])
    tmp.replace(path)


def _working_video(d: Path) -> Path | None:
    """The normalised copy if it exists, otherwise the original upload."""
    work = d / "input" / "work.mp4"
    return work if work.exists() else next((d / "input").glob("source.*"), None)


GPU_LOCK = Path(__file__).resolve().parent.parent / "data" / ".gpu.lock"


def _gpu_busy_message() -> str:
    """What a queued clip says while it waits: training shows its progress, so the user knows it is not stuck."""
    for path in (ROOT / "data" / "clips").glob("*/track/job.json"):
        if track_job_alive(path.parent.parent):
            try:
                info = json.loads(path.read_text())
            except (OSError, ValueError):
                info = {}
            it = info.get("progress_iteration", "?")
            return f"queued: training is using the GPU (iteration {it} of {info.get('iterations', '?')}); press Stop to end it early"
    return "queued: waiting for the GPU, another clip is using it"


def run_clip(clip_id: str) -> None:
    """Run stages in order, one clip at a time (the GPU and RGB MoCap take one job). Stops at the first failure."""
    d = clip_dir(clip_id)
    try:
        _normalize(next((d / "input").glob("source.*")), d / "input" / "work.mp4")
    except (ValueError, subprocess.TimeoutExpired, OSError) as err:
        _write_status(d, "ingest", "failed", str(err))
        for later in STAGES[1:]:
            _write_status(d, later, "not_run", "not run: the video could not be read")
        return
    _write_status(d, "ingest", "done", "video saved, read and converted to a 30 fps working copy")
    GPU_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with open(GPU_LOCK, "w") as lock:
        _write_status(d, "mocap", "queued", _gpu_busy_message())
        fcntl.flock(lock, fcntl.LOCK_EX)  # blocks until the other clip finishes
        _run_clip_locked(d)


def track_job_alive(d: Path) -> bool:
    """True while a Track job (finale/track/train_job.py) for this clip is still running."""
    try:
        info = json.loads((d / "track" / "job.json").read_text())
    except (OSError, ValueError):
        return False
    pid = info.get("pid")
    if info.get("state") != "running" or not pid:
        return False
    try:
        cmd = Path(f"/proc/{pid}/cmdline").read_bytes().decode(errors="ignore")
    except OSError:
        return False
    return "train_job.py" in cmd


def _clear_outputs(d: Path, stage: str) -> None:
    """Delete a stage's rendered outputs before it reruns. The RGB MoCap ExMR cache (work/) is kept."""
    if stage == "mocap":
        if _backend() == "rgbmocap":  # GEM-X outputs from an earlier run must not show beside the RGB ones
            shutil.rmtree(d / "mocap" / "gemx", ignore_errors=True)
            shutil.rmtree(d / "render", ignore_errors=True)
            (d / "mocap" / "rgbmocap" / "body.glb").unlink(missing_ok=True)
            (d / "mocap" / "report.json").unlink(missing_ok=True)
        for f in (d / "mocap" / "rgbmocap").glob("*.mp4"):
            f.unlink()
        for name in ("exmr_global.npz", "exmr_global_raw.npz", "quality.json"):
            (d / "mocap" / "rgbmocap" / name).unlink(missing_ok=True)
        (d / "mocap" / "keypoints.npz").unlink(missing_ok=True)
        (d / "mocap" / "root.npz").unlink(missing_ok=True)
    if stage == "retarget":
        shutil.rmtree(d / "retarget", ignore_errors=True)
        if (d / "track").exists():  # a new reference makes the old policies stale; keep them, out of the way
            (d / "track").rename(d / f"track_stale_{int(time.time())}")
    if stage == "sim_track" and not track_job_alive(d):  # training is never started by Run again
        shutil.rmtree(d / "track" / "demo", ignore_errors=True)
        shutil.rmtree(d / "track" / "eval", ignore_errors=True)
        shutil.rmtree(d / "track" / "eval2", ignore_errors=True)
        (d / "track" / "verdict.json").unlink(missing_ok=True)


def mark_interrupted() -> None:
    """At server start: a job still marked running or queued was cut off by a restart."""
    for path in (ROOT / "data" / "clips").glob("*/status.json"):
        status = json.loads(path.read_text())
        if track_job_alive(path.parent):  # a Track job started with the server's lock keeps running across restarts
            continue
        for stage, v in status.items():
            if v["state"] in ("running", "queued"):
                status[stage] = {"state": "failed", "message": "interrupted by a server restart; run it again",
                                 "updated": time.time()}
        path.write_text(json.dumps(status, indent=2))


def _run_clip_locked(d: Path) -> None:
    for stage in STAGES[1:]:  # a run starts from scratch: no stage may show an output from an earlier run
        _clear_outputs(d, stage)
    for stage in STAGES[1:]:
        _clear_outputs(d, stage)  # old renders must not be served as this run's result
        _write_status(d, stage, "running", f"{stage} started")
        try:
            outcome = _run_stage(d, stage)
        except Exception as err:  # an unexpected crash must leave a failed status, not a stale one
            _write_status(d, stage, "failed", f"{type(err).__name__}: {err}")
            break
        if outcome != "done":
            # Later stages were built from the previous run's output: mark them as not run, not as done.
            after = STAGES[STAGES.index(stage) + 1:]
            for later in after:
                _write_status(d, later, "not_run", f"not run: {stage} did not finish")
            break


RGBMOCAP_DEFAULT = Path.home() / "Projects" / "_external" / "rgbmocap-linux"


def rgbmocap_dir() -> Path | None:
    """RGBMOCAP_DIR if set, else the default install, if it exists."""
    install = Path(os.environ["RGBMOCAP_DIR"]) if os.environ.get("RGBMOCAP_DIR") else RGBMOCAP_DEFAULT
    return install if (install / "RGBMoCapCLI.sh").exists() else None


def _backend() -> str:
    """POSE_BACKEND if set (rgbmocap, gemx, mediapipe, off). Default: RGB MoCap when installed, then GEM-X."""
    if os.environ.get("POSE_BACKEND"):
        return os.environ["POSE_BACKEND"]
    if rgbmocap_dir():
        return "rgbmocap"
    return "gemx" if (Path.home() / "envs" / "gemx" / "bin" / "python").exists() else "mediapipe"


def _rgbmocap_stage(d: Path, stage: str, video: Path | None) -> str:
    """RGB MoCap (ExMR): reconstruct the video, save the world-frame body, render a 3D turntable."""
    install_p = rgbmocap_dir()
    if install_p is None:
        _write_status(d, stage, "failed", "RGB MoCap not found: set RGBMOCAP_DIR to its install folder")
        return "failed"
    if video is None:
        _write_status(d, stage, "failed", "no source video found in input/")
        return "failed"
    out = d / "mocap" / "rgbmocap"
    out.mkdir(parents=True, exist_ok=True)
    try:
        results = rgbmocap.reconstruct_results(install_p, video, out / "work")
        params = rgbmocap.extract_global(install_p, results, out / "exmr_global.npz")
        model = install_p / "models" / "body_models" / "smplx" / "SMPLX_NEUTRAL.npz"
        height = json.loads((d / "clip.json").read_text()).get("height_m")
        if height:  # scale the body to the height the user entered
            rgbmocap_keypoints.fit_params_height(params, model, float(height))
        py = Path.home() / "envs" / "gemx" / "bin" / "python"  # needs OpenCV for the video
        env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "HOME": str(Path.home())}
        jobs = [["turn", str(params), str(model), str(out / "mesh_turntable.mp4")],
                ["overlay", str(params), str(model), str(video), str(out / "mesh_overlay.mp4")]]
        for args in jobs:
            proc = subprocess.run([str(py), "-m", "finale.render.rgbmocap_render", *args], capture_output=True,
                                  text=True, timeout=900, cwd=str(ROOT), env=env)
            if proc.returncode != 0:
                raise RuntimeError(" | ".join((proc.stderr or proc.stdout).strip().splitlines()[-2:]))
            info = json.loads(proc.stdout.strip().splitlines()[-1])
        for mp4 in (out / "mesh_turntable.mp4", out / "mesh_overlay.mp4"):
            _web_mp4(mp4)  # the renderer writes MPEG-4 Part 2, which browsers do not play
        glb_export.export(params, model, out / "body.glb")  # the 3D model the page shows and downloads
        rgbmocap_keypoints.write_keypoints(params, model, d / "mocap" / "keypoints.npz")
        q = reprojection.check(params, model, out / "quality.json")
    except Exception as err:  # any failure must show as failed, never as a stale "done"
        text = str(err)
        if "No actor was found" in text:
            msg = "No person found in this video. Choose a video with a visible full body."
        else:
            msg = f"RGB MoCap 3D failed: {type(err).__name__}: {text}"
        _write_status(d, stage, "failed", msg)
        return "failed"
    if q["fails"]:  # the body is wrong relative to the person's size in the frame, not just imprecise
        _write_status(d, stage, "failed", f"The 3D body does not fit the video (median {q['median_px']} px, "
                      f"{q['median_relative'] * 100:.1f}% of the person's {q['person_height_px']:.0f} px height). "
                      "The person may be sideways, cut off, or hidden. Try an upright, full-body clip.")
        return "failed"
    (d / "mocap" / "report.json").write_text(json.dumps({
        "backend": "RGB MoCap (ExMR), SMPL-X body", "frames": info["frames"], "body_fit": q,
        "scale_applied": "fitted to the entered height" if height else "none (no height entered)"}, indent=2))
    fit = f"; body matches video: median {q['median_px']} px ({'good' if q['ok'] else 'POOR, check this clip'})"
    _write_status(d, stage, "done", f"RGB MoCap 3D body: {info['frames']} frames, 3D video ready{fit}")
    return "done"


def _run_stage(d: Path, stage: str) -> str:
    if stage == "sim_track":  # Track is started by the Train button, never by a pipeline run
        report = d / "retarget" / "report.json"
        passed = report.exists() and json.loads(report.read_text()).get("pass")
        if not passed:
            _write_status(d, stage, "not_run", "not run: the retarget did not pass")
            return "not_run"
        _write_status(d, stage, "ready", "ready: press Train to train and test the policy")
        return "ready"
    if stage == "export":  # the Demo verdict is written by the Track job
        if (d / "track" / "verdict.json").exists():
            _write_status(d, stage, "done", "physics demo ready")
            return "done"
        _write_status(d, stage, "not_run", "not run: press Train first")
        return "not_run"
    if stage == "mocap":
        # Runs RGB MoCap if RGBMOCAP_DIR is set, or the MediaPipe backend if POSE_BACKEND=mediapipe.
        # Otherwise waits for a BVH placed in mocap/ by hand.
        (d / "mocap").mkdir(exist_ok=True)
        height = json.loads((d / "clip.json").read_text()).get("height_m")
        video = _working_video(d)
        # POSE_BACKEND=off skips the pose backend.
        if _backend() == "rgbmocap" and not sorted((d / "mocap").glob("*.bvh")):
            return _rgbmocap_stage(d, stage, video)
        if _backend() == "gemx" and not sorted((d / "mocap").glob("*.bvh")):
            if video is None:
                _write_status(d, stage, "failed", "no source video found in input/")
                return "failed"
            try:
                gemx.run(d, video)
                gemx_render.render_gemx(d, video)
                clip_render.render_clip(d, video, include_check=False)
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as err:
                _write_status(d, stage, "failed", f"GEM-X failed: {err}")
                return "failed"
            metrics = json.loads((d / "mocap" / "gemx" / "metrics.json").read_text())
            _write_status(d, stage, "done", f"GEM-X body: {metrics['frames']} frames, reprojection "
                                            f"{metrics['reproj_px_median']:.1f} px median")
            return "done"
        if _backend() == "mediapipe" and not sorted((d / "mocap").glob("*.bvh")):
            if video is None:
                _write_status(d, stage, "failed", "no source video found in input/")
                return "failed"
            try:
                report = pose.run(d / "mocap", video, height_m=height)
            except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired) as err:
                _write_status(d, stage, "failed", f"pose backend failed: {err}")
                return "failed"
            if not report["pass"]:
                failed = report.get("error") or ", ".join(
                    k for k, g in report["gates"].items() if not g["pass"])
                _write_status(d, stage, "failed", f"quality gates failed: {failed}")
                return "failed"
            try:
                clip_render.render_clip(d, video)
            except (RuntimeError, subprocess.TimeoutExpired, OSError) as err:
                _write_status(d, stage, "failed", f"reconstructed, but the 3D video failed: {err}")
                return "failed"
            _write_status(d, stage, "done", f"{report['frames']} frames, pose backend, scale {report['scale']:.3f}, 3D video ready")
            return "done"
        if not sorted((d / "mocap").glob("*.bvh")):
            install = os.environ.get("RGBMOCAP_DIR")
            if not install:
                _write_status(d, stage, "waiting", "put the RGB MoCap export (.bvh) in mocap/, "
                                                   "or set RGBMOCAP_DIR to run it here")
                return "waiting"
            video = _working_video(d)
            if video is None:
                _write_status(d, stage, "failed", "no source video found in input/")
                return "failed"
            try:
                rgbmocap.reconstruct_to_bvh(Path(install), video, d / "mocap" / "export.bvh",
                                            d / "mocap" / "work")
            except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired) as err:
                _write_status(d, stage, "failed", f"RGB MoCap failed: {err}")
                return "failed"
        height = json.loads((d / "clip.json").read_text()).get("height_m")
        try:
            report = mocap_stage.run(d / "mocap", height_m=height)
        except (ValueError, IndexError, OSError) as err:
            _write_status(d, stage, "failed", f"could not read the BVH: {err}")
            return "failed"
        if not report["pass"]:
            failed = report.get("error") or ", ".join(
                k for k, g in report["gates"].items() if not g["pass"])
            _write_status(d, stage, "failed", f"quality gates failed: {failed}")
            return "failed"
        _write_status(d, stage, "done", f"{report['frames']} frames at {report['fps']:.0f} fps, gates pass")
        return "done"
    if stage == "retarget":
        # Off until the G1 accuracy gate passes (see docs). RETARGET_ENABLED=1 turns it on.
        # RGB MoCap clips run it by default: its gate passes on the test clip. Others stay off.
        rgb_clip = (d / "mocap" / "rgbmocap" / "exmr_global.npz").exists()
        if os.environ.get("RETARGET_ENABLED") != "1" and not rgb_clip:
            _write_status(d, stage, "disabled", "retarget is off until its accuracy gate passes")
            return "disabled"
        if not rgb_clip and (d / "mocap" / "gemx" / "motion.pt").exists():
            try:
                report = soma_stage.run(d)
            except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired, OSError, ValueError) as err:
                _write_status(d, stage, "failed", f"SOMA retarget failed: {err}")
                return "failed"
            gate = report["gate"]
            if not report["pass"]:
                _write_status(d, stage, "failed", f"G1 tracking too far off: median {gate['median_frame_err_m'] * 1000:.0f} mm, "
                                                  f"{gate['unreached_frac'] * 100:.0f}% of frames unreached")
                return "failed"
            _write_status(d, stage, "done", f"{report['frames_50fps']}, G1 median error {gate['median_frame_err_m'] * 1000:.0f} mm")
            return "done"
        if not (d / "mocap" / "keypoints.npz").exists():
            _write_status(d, stage, "waiting", "mocap has not produced keypoints yet")
            return "waiting"
        try:
            report = retarget_stage.run(d / "mocap", d / "retarget")
        except (FileNotFoundError, RuntimeError, ValueError) as err:
            _write_status(d, stage, "failed", f"retarget failed: {err}")
            return "failed"
        if not report["pass"]:
            _write_status(d, stage, "failed", report.get("error") or
                          f"G1 tracking too far off: median {report['median_frame_err_m'] * 1000:.0f} mm, "
                          f"{report['unreached_frac'] * 100:.0f}% of frames unreached")
            return "failed"
        # Demo video: the G1 playing the motion in MuJoCo (runs in the SuperMimic venv, which has mujoco).
        venv_py = Path.home() / "Projects" / "_external" / "supermimic" / ".venv" / "bin" / "python"
        robot = Path(os.environ.get("CRV_G1_URDF", ROOT.parent / "studio" / "web" / "assets" / "g1" / "g1.urdf"))
        try:
            proc = subprocess.run([str(venv_py), "-I", str(ROOT / "finale" / "render" / "robot_demo.py"),
                                   str(d / "retarget" / "motion.csv"), str(d / "retarget" / "report.json"),
                                   str(robot), str(d / "retarget" / "robot_demo.mp4")],
                                  capture_output=True, text=True, timeout=900)
            if proc.returncode != 0:
                raise RuntimeError(" | ".join((proc.stderr or proc.stdout).strip().splitlines()[-2:]))
        except (FileNotFoundError, RuntimeError, subprocess.TimeoutExpired, OSError) as err:
            _write_status(d, stage, "failed", f"robot demo failed: {err}")
            return "failed"
        _write_status(d, stage, "done", f"{report['frames']} frames to G1, median error "
                                        f"{report['median_frame_err_m'] * 1000:.0f} mm, demo video ready")
        return "done"
    _write_status(d, stage, "not_implemented", f"{stage} is not built yet")
    return "not_implemented"


def import_mocap(clip_id: str, src_file: Path) -> None:
    """Copy a finished RGB MoCap export into the clip and re-run the stages."""
    d = clip_dir(clip_id)
    (d / "mocap").mkdir(exist_ok=True)
    shutil.copy2(src_file, d / "mocap" / src_file.name)
    run_clip(clip_id)
