"""GEM-X body -> SOMA BVH -> NVIDIA SOMA Retargeter (G1 CSV) -> mjlab NPZ, for one clip.

Callers: finale/pipeline.py (retarget stage) when the clip has mocap/gemx/motion.pt.
Each step runs in its own environment, because each tool pins its own dependencies.
Writes clip/retarget/: walk.bvh, export/<stem>.csv, g1_mjlab.csv, motion.npz, report.json.
The G1 motion is accepted only if soma_gate passes (same thresholds as the old IK stage).
"""
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HOME = Path.home()
GEMX_PY = HOME / "envs" / "gemx" / "bin" / "python"
RETARGETER = ROOT / "data" / "downloads" / "soma-retargeter"
MJLAB_PY = HOME / "Projects" / "_external" / "supermimic" / ".venv" / "bin" / "python"
ASSETS = HOME / "Projects" / "_external" / "gem-x" / "assets" / "soma"


def _run(cmd, cwd=None, env=None, timeout=1800):
    proc = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True, timeout=timeout)
    if proc.returncode != 0:
        tail = " | ".join((proc.stderr or proc.stdout).strip().splitlines()[-3:])
        raise RuntimeError(f"{Path(cmd[0]).name} failed: {tail}")
    return proc.stdout


def run(clip_dir: Path) -> dict:
    clip_dir = Path(clip_dir).resolve()  # the retargeter runs in its own folder
    motion = clip_dir / "mocap" / "gemx" / "motion.pt"
    if not motion.exists():
        raise FileNotFoundError("no GEM-X motion for this clip (mocap/gemx/motion.pt)")
    out = clip_dir / "retarget"
    out.mkdir(parents=True, exist_ok=True)
    bvh = out / "motion.bvh"
    _run([str(GEMX_PY), "-m", "finale.retarget.soma_bvh", str(motion), str(bvh)],
         cwd=str(ROOT), env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "HOME": str(HOME)})

    # The retargeter reads a folder of BVH files and writes one CSV per file.
    inp, exp = out / "bvh_in", out / "export"
    inp.mkdir(exist_ok=True)
    exp.mkdir(exist_ok=True)
    (inp / "motion.bvh").write_bytes(bvh.read_bytes())
    cfg = out / "retarget_config.json"
    cfg.write_text(json.dumps({
        "import_folder": str(inp), "export_folder": str(exp), "batch_size": 100, "retargeter": "Newton",
        "retarget_source": "soma", "retarget_target": "unitree_g1",
        "retarget_source_facing_direction": "Mujoco", "extra_robot_paths": ["assets/robotics"]}))
    _run([str(HOME / ".local" / "bin" / "uv"), "run", "python", "app/bvh_to_csv_converter.py", "--config", str(cfg)],
         cwd=str(RETARGETER), timeout=1800)
    csv = exp / "motion.csv"
    if not csv.exists():
        raise RuntimeError("retargeter wrote no CSV")

    _run([str(GEMX_PY), "-m", "finale.retarget.to_mjlab_csv", str(csv), str(out / "g1_mjlab.csv")],
         cwd=str(ROOT), env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "HOME": str(HOME)})
    log = _run([str(MJLAB_PY), "-m", "finale.retarget.to_npz", str(out / "g1_mjlab.csv"), str(out / "motion.npz")],
               cwd=str(ROOT), env={"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin", "HOME": str(HOME),
                                   "MUJOCO_GL": "egl"})
    frames = log.strip().splitlines()[-1]  # last line: "N frames at 50 fps"
    from . import soma_gate  # pinocchio runs in this env
    gate = soma_gate.run(clip_dir, out / "g1_mjlab.csv", csv, out / "gate.json")
    report = {"pass": gate["pass"], "frames_50fps": frames, "gate": gate}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report
