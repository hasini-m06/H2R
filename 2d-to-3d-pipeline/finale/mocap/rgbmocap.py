"""Run RGB MoCap's command-line tool on a video and export a BVH.

Callers: finale/pipeline.py (mocap stage) when RGBMOCAP_DIR is set. Tests fake the subprocess.
Commands follow docs/CLI.md in toyxyz/toyxyz_RGBMocap (branch linux_support):
    RGBMoCapCLI.sh reconstruct VIDEO --model exmr --project PROJECT
    RGBMoCapCLI.sh export PROJECT --model exmr --format bvh --output OUT.bvh
Model files must already be downloaded in RGB MoCap's Model Manager; this does not fetch them.
"""
import os
import subprocess
from pathlib import Path


def cli_path(install_dir: Path) -> Path:
    cli = install_dir / "RGBMoCapCLI.sh"
    if not cli.exists():
        raise FileNotFoundError(f"RGBMoCapCLI.sh not found in {install_dir}")
    return cli


def _run(cmd: list[str], timeout_s: int) -> str:
    # Keep the caller's environment; only stop the user's site-packages leaking into the tool.
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s,
                          env={**os.environ, "PYTHONNOUSERSITE": "1"})
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-5:]
        raise RuntimeError(f"RGB MoCap exited {proc.returncode}: {' | '.join(tail)}")
    return proc.stdout


def reconstruct_to_bvh(install_dir: Path, video: Path, out_bvh: Path, work_dir: Path,
                       model: str = "exmr", timeout_s: int = 3600) -> Path:
    """Reconstruct one video with `model`, then export a BVH to out_bvh."""
    cli = str(cli_path(install_dir))
    project = work_dir / "project"
    project.mkdir(parents=True, exist_ok=True)
    _run([cli, "reconstruct", str(video), "--model", model, "--project", str(project)], timeout_s)
    _run([cli, "export", str(project), "--model", model, "--format", "bvh",
          "--output", str(out_bvh)], timeout_s)
    if not out_bvh.exists():
        raise RuntimeError("RGB MoCap reported success but wrote no BVH")
    return out_bvh


def reconstruct_results(install_dir: Path, video: Path, work_dir: Path, model: str = "exmr",
                        timeout_s: int = 3600) -> Path:
    """Reconstruct one video with `model` and return the path to its exmr_results.pt."""
    cli = str(cli_path(install_dir))
    project = work_dir / "project"
    project.mkdir(parents=True, exist_ok=True)
    _run([cli, "reconstruct", str(video), "--model", model, "--project", str(project)], timeout_s)
    results = project / model / "exmr_results.pt"
    if not results.exists():
        raise RuntimeError("RGB MoCap reported success but wrote no exmr_results.pt")
    return results


def extract_global(install_dir: Path, results: Path, out_npz: Path, timeout_s: int = 300) -> Path:
    """Save the world-frame SMPL-X body from exmr_results.pt, using RGB MoCap's own Python (it has torch)."""
    py = install_dir / "runtime_exmr" / "bin" / "python3"
    script = Path(__file__).with_name("rgbmocap_extract.py")
    _run([str(py), "-I", str(script), str(results), str(out_npz)], timeout_s)
    if not out_npz.exists():
        raise RuntimeError("extraction wrote no file")
    return out_npz
