"""Render a clip's 3D outputs: skeleton.mp4 (3D alone) and check.mp4 (source | 2D detections | 3D).

Callers: finale/pipeline.py after a successful mocap stage.
Runs the renderers in the pose env (cv2, numpy), since the app env has no cv2.
"""
import subprocess
from pathlib import Path

from ..mocap import pose

ROOT = Path(__file__).resolve().parents[2]


def render_clip(clip_dir: Path, source: Path, python: Path = pose.DEFAULT_PYTHON, timeout_s: int = 900,
                include_check: bool = True) -> None:
    out = clip_dir / "render"
    out.mkdir(exist_ok=True)
    mocap = clip_dir / "mocap"
    env = {"PYTHONPATH": str(ROOT), "PATH": "/usr/bin:/bin"}
    steps = [[str(python), "-m", "finale.render.skeleton_video", str(mocap / "keypoints.npz"), str(out / "skeleton.mp4")]]
    if include_check:  # check.mp4 compares MediaPipe's 2D detections, so GEM-X clips skip it
        steps.append([str(python), "-m", "finale.render.check_video", str(mocap), str(source), str(out / "check.mp4")])
    for cmd in steps:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_s, cwd=ROOT, env=env)
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-2:]
            raise RuntimeError(f"render failed: {' | '.join(tail)}")
