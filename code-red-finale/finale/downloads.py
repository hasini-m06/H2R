"""Download queue: jobs run one at a time, in order, and survive restarts.

Queue file: data/downloads/queue.json (one entry per job).
Each job: id, title, cwd, argv (command), check (path that proves it is done), state, message.
States: pending, running, done, failed. A done job is skipped. A failed or interrupted job is
retried on the next run, and resumable downloads (hf) continue from the partial file.

CLI:
  python -m finale.downloads list
  python -m finale.downloads run          # runs pending jobs, then exits
  python -m finale.downloads retry ID     # set a failed job back to pending
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
QUEUE = ROOT / "data" / "downloads" / "queue.json"
GEMX = Path.home() / "Projects" / "_external" / "gem-x"
GEMX_BIN = Path.home() / "envs" / "gemx" / "bin"

JOBS = [
    {"id": "soma-body", "title": "SOMA-X body rig, shape and correctives (v0.3.3)", "cwd": str(GEMX),
     "argv": ["hf", "download", "nvidia/SOMA-X", "SOMA_neutral.npz", "SOMA_template_rig.usda",
              "SOMA_procedural_transforms.json", "correctives_model.pt",
              "--revision", "v0.3.3", "--local-dir", "assets/soma"],
     "check": str(GEMX / "assets" / "soma" / "SOMA_neutral.npz")},
    {"id": "soma-retargeter", "title": "NVIDIA SOMA Retargeter (SOMA to Unitree G1)", "cwd": str(ROOT / "data" / "downloads"),
     "argv": ["git", "clone", "--depth", "1", "https://github.com/NVIDIA/soma-retargeter", "soma-retargeter"],
     "check": str(ROOT / "data" / "downloads" / "soma-retargeter" / ".git")},
]


def load() -> list[dict]:
    if QUEUE.exists():
        return json.loads(QUEUE.read_text())
    jobs = [dict(j, state="pending", message="") for j in JOBS]
    save(jobs)
    return jobs


def save(jobs: list[dict]) -> None:
    QUEUE.parent.mkdir(parents=True, exist_ok=True)
    QUEUE.write_text(json.dumps(jobs, indent=2))


def _env() -> dict:
    env = dict(os.environ)
    env["PATH"] = f"{GEMX_BIN}:{env.get('PATH', '')}"
    return env


def run_pending() -> None:
    jobs = load()
    for job in jobs:
        if job["state"] == "done" or (job.get("check") and Path(job["check"]).exists()):
            job["state"] = "done"
            continue
        if job["state"] not in ("pending", "failed", "running"):
            continue
        job["state"], job["message"] = "running", "started " + time.strftime("%H:%M:%S")
        save(jobs)
        log = QUEUE.parent / f"{job['id']}.log"
        with log.open("a") as fh:
            proc = subprocess.run(job["argv"], cwd=job["cwd"], stdout=fh, stderr=subprocess.STDOUT, env=_env())
        ok = proc.returncode == 0 and (not job.get("check") or Path(job["check"]).exists())
        job["state"] = "done" if ok else "failed"
        job["message"] = "finished " + time.strftime("%H:%M:%S") if ok else f"exit {proc.returncode}, see {log.name}"
        save(jobs)


def main(argv: list[str]) -> int:
    cmd = argv[0] if argv else "list"
    if cmd == "list":
        for j in load():
            print(f"{j['state']:8s} {j['id']:18s} {j['title']}  {j.get('message', '')}")
    elif cmd == "run":
        run_pending()
    elif cmd == "retry" and len(argv) == 2:
        jobs = load()
        for j in jobs:
            if j["id"] == argv[1]:
                j["state"] = "pending"
        save(jobs)
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
