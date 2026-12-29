"""Detached Track job: convert the reference, train, score the checkpoints, render the physics demo.

Started by finale/server.py with the GPU lock's file descriptor passed in, so the lock is held for as long as this
process (and the trainer it starts) lives. A server restart does not stop it.
  python -I train_job.py CLIP_DIR ITERATIONS SAVE_EVERY LOCK_FD

Writes (under CLIP_DIR/track/): job.json (pid, phase, progress), train.log, ckpt/it_<N>/, stop (written by Stop),
  verdict.json, demo/physics_demo.mp4. Statuses go to CLIP_DIR/status.json through pipeline._write_status.
"""
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
SUPER = HOME / "Projects" / "_external" / "supermimic"
SUPER_PY = SUPER / ".venv" / "bin" / "python"
TRAIN_PY = SUPER / "src" / "supermimic" / "scripts" / "train.py"
TASK = "SuperMimic-GenCoord-G1"
ROLL_PY = ROOT / "finale" / "track" / "physics_rollout.py"
DEMO_PY = ROOT / "finale" / "render" / "robot_demo.py"
SCORE_SEEDS = [0, 1, 2, 3, 4]     # every checkpoint
FINALIST_SEEDS = list(range(10))  # the best two, re-scored
FOLLOW_JOINT_RAD = 0.10           # "followed": median joint error at most this
FOLLOW_ROOT_M = 0.15              # and median root error at most this


def _status(clip: Path, stage: str, state: str, message: str) -> None:
    sys.path.insert(0, str(ROOT))
    from finale.pipeline import _write_status  # imported here: the pipeline module is heavy and not needed to parse args
    _write_status(clip, stage, state, message)


def _status_msg(clip: Path, message: str) -> None:
    _status(clip, "sim_track", "running", message)


def _job(track: Path, **kw) -> None:
    info = json.loads((track / "job.json").read_text()) if (track / "job.json").exists() else {}
    info.update(kw, updated=time.time())
    (track / "job.json").write_text(json.dumps(info, indent=2))


def _run(cmd: list[str], **kw) -> subprocess.CompletedProcess:
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


def _convert(clip: Path, track: Path) -> Path:
    report = json.loads((clip / "retarget" / "report.json").read_text())
    if not report.get("pass"):
        raise RuntimeError("the retarget did not pass its gate; fix the reference before training")
    fps = float(report["fps"])
    out = track / "motion.npz"
    r = _run([str(SUPER_PY), "-I", "-c",
              f"import sys; sys.path.insert(0, {str(ROOT)!r}); from pathlib import Path; "
              f"from finale.retarget import to_npz; to_npz.convert(Path({str(clip / 'retarget' / 'motion.csv')!r}), "
              f"Path({str(out)!r}), input_fps={fps}, output_fps=50.0, device='cuda:0')"])
    if r.returncode or not out.exists():
        raise RuntimeError("could not build the training reference: " + (r.stderr or r.stdout)[-300:])
    import numpy as np
    z0 = float(np.load(out)["root_pos_w"][0, 2])
    if z0 <= 0.5:
        raise RuntimeError(f"training reference starts at z={z0:.2f} m; expected a standing person (> 0.5 m)")
    return out


def _train(track: Path, motion: Path, iterations: int, save_every: int, stop_file: Path, log: Path) -> Path:
    max_it = iterations  # the runner saves on step % save_every == 0, so iterations = k*save_every + 1 keeps the last save
    run = "track_run"
    env = dict(os.environ, WANDB_MODE="offline")
    runs_root = track / "logs" / TASK
    before = set(runs_root.glob("*")) if runs_root.exists() else set()
    with open(log, "a") as f:
        proc = subprocess.Popen([str(SUPER_PY), "-u", "-I", str(TRAIN_PY), TASK, "--motion-file", str(motion),
                                 "--runner.run-name", run, "--runner.max-iterations", str(max_it),
                                 "--runner.save-interval", str(save_every)],
                                cwd=str(track), env=env, stdout=f, stderr=subprocess.STDOUT,
                                start_new_session=True)
    _job(track, trainer_pid=proc.pid, phase="training", iterations=iterations, save_every=save_every)
    # The run folder is the one this trainer created. Never watch an older run's files: they would be mislabelled.
    run_dir = None
    t0 = time.time()
    while run_dir is None and proc.poll() is None and time.time() - t0 < 180:
        new = [p for p in runs_root.glob("*") if p.is_dir() and p not in before] if runs_root.exists() else []
        if new:
            run_dir = sorted(new)[-1]
        else:
            time.sleep(1)
    if run_dir is None:
        proc.kill()
        raise RuntimeError("the trainer did not create a run folder")
    copied, seen, seen_it = [], None, -1
    ckpt = track / "ckpt"
    ckpt.mkdir(exist_ok=True)
    while proc.poll() is None:
        if stop_file.exists() and proc.poll() is None:
            proc.send_signal(signal.SIGTERM)  # Stop: end the trainer, then still score and render what was saved
            _job(track, stop_requested=True)
            break
        actor = run_dir / "actor.pt"
        if actor.exists():
            mtime = actor.stat().st_mtime
            ready = (run_dir / "critic.pt").exists() and time.time() - mtime > 5
            if ready and mtime != seen:
                seen = mtime
                n = len(copied)
                dst = ckpt / f"it_{n * save_every:05d}"
                dst.mkdir(exist_ok=True)
                shutil.copy2(run_dir / "actor.pt", dst / "actor.pt")
                shutil.copy2(run_dir / "world_model.pt", dst / "world_model.pt")
                copied.append(dst)
                _job(track, checkpoints=[p.name for p in copied])
        text = log.read_text(errors="ignore") if log.exists() else ""
        hits = re.findall(r"Learning iteration (\d+)/(\d+)", re.sub(r"\x1b\[[0-9;]*m", "", text))
        if hits:  # the trainer logs one line per 10 iterations
            it = int(hits[-1][0]) * 10
            if it != seen_it:
                seen_it = it
                _job(track, progress_iteration=it)
                _status_msg(track.parent, f"training: iteration {it} of {max_it}, {len(copied)} checkpoint(s) saved")
        time.sleep(5)
    try:
        proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()
    # the last save may land after the loop ends: copy it too
    actor = run_dir / "actor.pt"
    if actor.exists() and (run_dir / "critic.pt").exists() and actor.stat().st_mtime != seen:
        dst = ckpt / f"it_{len(copied) * save_every:05d}"
        dst.mkdir(exist_ok=True)
        shutil.copy2(actor, dst / "actor.pt")
        shutil.copy2(run_dir / "world_model.pt", dst / "world_model.pt")
        copied.append(dst)
    return ckpt


def _score(motion: Path, ckpt_dir: Path, retarget_report: Path, out: Path, seeds: list[int]) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    args = [str(SUPER_PY), "-I", str(ROLL_PY), str(motion), str(ckpt_dir) if ckpt_dir else "x", str(retarget_report),
            str(out), "--seeds", ",".join(str(s) for s in seeds)]
    if ckpt_dir is None:
        args.append("--zero")
    r = _run(args, cwd=str(SUPER))
    if r.returncode:
        raise RuntimeError("rollout failed: " + (r.stderr or r.stdout)[-300:])
    return json.loads((out / "summary.json").read_text())


def _median(xs: list[float]) -> float:
    xs = sorted(xs)
    return xs[len(xs) // 2] if xs else float("inf")


def _reports(out: Path) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted(out.glob("seed_*/report.json"))]


def _verdict(reports: list[dict], zero: list[dict]) -> dict:
    done = [r for r in reports if r["completed"]]
    if not done:
        falls = sorted(r["survival_s"] for r in reports)
        return {"verdict": "fell", "text": f"fell in every run (median {falls[len(falls) // 2]:.2f} s of "
                f"{reports[0]['motion_s']:.2f} s)", "passed": False}
    jm = sorted(r["joint_err_rad_median"] for r in done)[len(done) // 2]
    rm = sorted(r["root_err_m_median"] for r in done)[len(done) // 2]
    base = sorted(r["joint_err_rad_median"] for r in zero)[len(zero) // 2] if zero else None
    ok = jm <= FOLLOW_JOINT_RAD and rm <= FOLLOW_ROOT_M
    if ok and len(done) == len(reports):
        word = "followed"
    else:
        word = "stayed up but did not follow"
    text = (f"{word}: stayed up for the whole motion in {len(done)} of {len(reports)} runs; "
            f"joint error {jm:.2f} rad (zero-action baseline {base:.2f} rad); root error {rm:.2f} m")
    return {"verdict": word, "text": text, "passed": bool(ok and len(done) == len(reports)),
            "joint_err_rad_median": jm, "root_err_m_median": rm, "baseline_joint_err_rad": base,
            "completed": len(done), "runs": len(reports)}


def main() -> None:
    clip, iterations, save_every, lock_fd = Path(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4])
    track = clip / "track"
    track.mkdir(exist_ok=True)
    stop_file = track / "stop"
    stop_file.unlink(missing_ok=True)
    # A new run must not rank the last run's checkpoints or show its demo: move those aside, keep them.
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for name in ("ckpt", "eval", "eval2", "demo"):
        if (track / name).exists():
            (track / name).rename(track / f"{name}_before_{stamp}")
    (track / "verdict.json").unlink(missing_ok=True)
    log = track / "train.log"
    _job(track, pid=os.getpid(), state="running", phase="convert", started=time.time())
    _status(clip, "sim_track", "running", "converting the reference for training")
    try:
        motion = _convert(clip, track)
        _status(clip, "sim_track", "running", f"training: {iterations} iterations, a checkpoint every {save_every}")
        ckpt_dir = _train(track, motion, iterations, save_every, stop_file, log)
        # it_00000 is saved before any update, so it is the untrained policy: never a candidate.
        cks = sorted(p for p in ckpt_dir.glob("it_*") if (p / "actor.pt").exists() and p.name != "it_00000")
        if not cks:
            raise RuntimeError("training saved no checkpoint")
        _job(track, phase="scoring", checkpoints=[p.name for p in cks])
        _status(clip, "sim_track", "running", f"scoring {len(cks)} checkpoints in the physics simulator")
        retarget_report = clip / "retarget" / "report.json"
        zero = _score(motion, None, retarget_report, track / "eval" / "zero", SCORE_SEEDS)
        scores = []
        for c in cks:
            s = _score(motion, c, retarget_report, track / "eval" / c.name, SCORE_SEEDS)
            rs = _reports(track / "eval" / c.name)
            scores.append((-sum(r["completed"] for r in rs), -_median([r["survival_s"] for r in rs]),
                           _median([r["joint_err_rad_median"] for r in rs]), c))
        scores.sort(key=lambda x: x[:3])
        finalists = [x[3] for x in scores[:2]]
        _job(track, phase="rescoring", finalists=[c.name for c in finalists])
        best, best_reports = None, []
        for c in finalists:
            _score(motion, c, retarget_report, track / "eval2" / c.name, FINALIST_SEEDS)
            rs = _reports(track / "eval2" / c.name)
            key = (-sum(r["completed"] for r in rs), -_median([r["survival_s"] for r in rs]),
                   _median([r["joint_err_rad_median"] for r in rs]))
            if best is None or key < best[0]:
                best, best_reports = (key, c), rs
        best_ckpt = best[1]
        verdict = _verdict(best_reports, _reports(track / "eval" / "zero"))
        if stop_file.exists():
            verdict["text"] = f"training was stopped early; {verdict['text']}"
        verdict.update(checkpoint=best_ckpt.name, stopped_early=stop_file.exists(),
                       note="ranking uses the same reference the policy trained on, so this is tracking of that clip")
        (track / "verdict.json").write_text(json.dumps(verdict, indent=2))
        demo_dir = track / "demo"
        demo_dir.mkdir(exist_ok=True)
        shown = max(best_reports, key=lambda r: (r["completed"], -r["joint_err_rad_median"]))
        seed_dir = track / "eval2" / best_ckpt.name / f"seed_{shown['seed']}"
        r = _run([str(SUPER_PY), "-I", str(DEMO_PY), str(seed_dir / "motion.csv"), str(seed_dir / "report.json"),
                  str(clip / "retarget" / "g1_mujoco.urdf"), str(demo_dir / "physics_demo.mp4")])
        if r.returncode:
            raise RuntimeError("could not render the physics demo: " + (r.stderr or r.stdout)[-300:])
        _status(clip, "sim_track", "done", verdict["text"])
        _status(clip, "export", "done", verdict["verdict"] + ": " + verdict["text"])
        _job(track, phase="done", state="done", finished=time.time())
    except Exception as err:  # every failure ends in a status the page shows
        _status(clip, "sim_track", "failed", f"{type(err).__name__}: {err}")
        _job(track, phase="failed", state="failed", error=str(err))
    finally:
        os.close(lock_fd)  # releases the GPU lock


if __name__ == "__main__":
    main()
