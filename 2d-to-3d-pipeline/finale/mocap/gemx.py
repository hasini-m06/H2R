"""GEM-X backend: runs upstream gem-infer (motion-video) on a clip and saves its SOMA predictions.

Callers: finale/pipeline.py (mocap stage, when POSE_BACKEND=gemx).
Needs: the GEM-X checkout at ~/Projects/_external/gem-x with weights/ and the gemx env (~/envs/gemx).
Output: mocap/gemx/motion.pt (SOMA body parameters per frame, camera and world coordinates).
Joint positions come from SOMA forward kinematics, which needs the SOMA assets (see finale/downloads.py).
"""
import subprocess
from pathlib import Path

GEMX = Path.home() / "Projects" / "_external" / "gem-x"
GEMX_BIN = Path.home() / "envs" / "gemx" / "bin"


def run(clip_dir: Path, video: Path, device: str = "cuda", timeout_s: int = 1800) -> Path:
    out = clip_dir / "mocap" / "gemx"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "motion.pt"
    cmd = [str(GEMX_BIN / "gem-infer"), "motion-video", "--task", "body", "--input", str(video),
           "--config", str(GEMX / "weights" / "body_video_native77.yaml"), "--device", device,
           "--output", str(target)]
    proc = subprocess.run(cmd, cwd=GEMX, capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0 or not target.exists():
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-2:]
        raise RuntimeError(f"gem-infer failed: {' | '.join(tail)}")
    return target
