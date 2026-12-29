"""Pose backend: video -> MediaPipe world landmarks -> the same keypoints.npz and report.json as the BVH path.

Callers: finale/pipeline.py (mocap stage, when POSE_BACKEND=mediapipe).
Limit: MediaPipe world landmarks are centred on the hips every frame, so the body's travel across the
floor is not reconstructed. The foot-skate gate is therefore not applied to this backend.
"""
import json
import subprocess
from pathlib import Path

import numpy as np

from . import gates, keypoints

WORKER = Path(__file__).resolve().parent / "pose_worker.py"
DEFAULT_PYTHON = Path.home() / "envs" / "finale-pose" / "bin" / "python"
# lite is 3.5x faster than heavy with equal or better 2D fidelity on the test clips
DEFAULT_MODEL = Path(__file__).resolve().parents[2] / "models" / "pose_landmarker_lite.task"

# MediaPipe pose landmark index -> our keypoint name. Indices are from MediaPipe's pose topology.
MP_INDEX = {"l_elbow": 13, "r_elbow": 14, "l_wrist": 15, "r_wrist": 16,
            "l_knee": 25, "r_knee": 26, "l_ankle": 27, "r_ankle": 28}


def to_keypoints(world: np.ndarray) -> dict[str, np.ndarray]:
    """(T, 33, 3) MediaPipe world landmarks -> {keypoint: (T, 3)}. Pelvis and torso are midpoints."""
    kp = {k: world[:, i, :] for k, i in MP_INDEX.items()}
    kp["pelvis"] = (world[:, 23, :] + world[:, 24, :]) / 2   # hip midpoint
    kp["torso"] = (world[:, 11, :] + world[:, 12, :]) / 2    # shoulder midpoint
    return kp


# Limb pairs (parent, child) by MediaPipe index. A limb whose length strays from the clip median
# is a detection error (e.g. a wrist jumping to 1 m above the hip), so its child point is rejected.
LIMBS = [(11, 13), (13, 15), (12, 14), (14, 16), (23, 25), (25, 27), (24, 26), (26, 28)]


def reject_outliers(world: np.ndarray, tol: float = 0.3) -> tuple[np.ndarray, int]:
    """Set child points of implausible limbs to NaN, then interpolate over them. Returns (world, count)."""
    world = world.copy()
    bad_frames = 0
    for parent, child in LIMBS:
        length = np.linalg.norm(world[:, child] - world[:, parent], axis=1)
        med = np.nanmedian(length)
        bad = np.abs(length - med) > tol * med
        bad_frames += int(bad.sum())
        world[bad, child] = np.nan
    n = len(world)
    for j in range(world.shape[1]):
        for c in range(3):
            v = world[:, j, c]
            ok = ~np.isnan(v)
            if ok.sum() >= 2 and not ok.all():
                world[:, j, c] = np.interp(np.arange(n), np.where(ok)[0], v[ok])
    return world, bad_frames


def smooth(world: np.ndarray, sigma_frames: float = 2.0) -> np.ndarray:
    """Gaussian smoothing over time for each landmark coordinate. Edge frames are repeated, not padded."""
    radius = int(np.ceil(3 * sigma_frames))
    x = np.arange(-radius, radius + 1)
    k = np.exp(-0.5 * (x / sigma_frames) ** 2)
    k /= k.sum()
    padded = np.concatenate([np.repeat(world[:1], radius, axis=0), world,
                             np.repeat(world[-1:], radius, axis=0)], axis=0)
    out = np.empty_like(world)
    for j in range(world.shape[1]):
        for c in range(3):
            out[:, j, c] = np.convolve(padded[:, j, c], k, mode="valid")
    return out


def fidelity_2d(world: np.ndarray, image: np.ndarray) -> dict:
    """Mean 2D distance between the 3D points (x, y) and the video's 2D detections, in torso lengths.

    Both are normalised by the torso length and centred on the hips. Mirroring x makes this ~3x worse,
    so a low value means the 3D motion matches the video's left-right and up-down.
    """
    def nrm(p):
        hip = (p[:, 23] + p[:, 24]) / 2
        torso = np.linalg.norm((p[:, 11] + p[:, 12]) / 2 - hip, axis=1)
        return (p[:, :, :2] - hip[:, None, :2]) / torso[:, None, None]
    ok = ~np.isnan(world).any(axis=(1, 2)) & ~np.isnan(image).any(axis=(1, 2))
    e = np.linalg.norm(nrm(world)[ok] - nrm(image)[ok], axis=2)
    return {"all": float(e.mean()), "wrists": float(e[:, [15, 16]].mean()),
            "elbows": float(e[:, [13, 14]].mean()), "frames": int(ok.sum())}


def run(mocap_dir: Path, video: Path, height_m: float | None = None,
        python: Path = DEFAULT_PYTHON, model: Path = DEFAULT_MODEL, timeout_s: int = 1800) -> dict:
    if not python.exists():
        raise FileNotFoundError(f"pose python not found: {python}")
    if not model.exists():
        raise FileNotFoundError(f"pose model not found: {model}")
    raw = mocap_dir / "pose_world.npz"
    proc = subprocess.run([str(python), str(WORKER), str(video), str(model), str(raw)],
                          capture_output=True, text=True, timeout=timeout_s)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-3:]
        raise RuntimeError(f"pose worker failed: {' | '.join(tail)}")

    data = np.load(raw)
    world, fps = data["positions"], float(data["fps"])
    img2d = data["image"]
    np.savez(mocap_dir / "pose_image.npz", image=img2d, fps=np.float64(fps))  # 2D, normalised, for checks
    if np.isnan(world).all(axis=(1, 2)).any():
        # Interpolate over frames where no person was found, so the gates see a continuous motion.
        bad = np.isnan(world).all(axis=(1, 2))
        good_idx = np.where(~bad)[0]
        if good_idx.size < 2:
            report = {"pass": False, "source": video.name, "error": "no person detected in the video"}
            (mocap_dir / "report.json").write_text(json.dumps(report, indent=2))
            return report
        for j in range(world.shape[1]):
            for c in range(3):
                world[:, j, c] = np.interp(np.arange(len(world)), good_idx, world[good_idx, j, c])

    world, rejected = reject_outliers(world)
    kp = to_keypoints(world)
    axis, sign = keypoints.detect_up(kp)            # MediaPipe world y points down, so sign is -1
    raw_unit = keypoints.to_zup(kp, axis, sign, 1.0)
    raw_jitter = gates.evaluate(raw_unit, fps, check_skate=False)["gates"]["jitter"]["value"]
    kp_unit = keypoints.to_zup(to_keypoints(smooth(world)), axis, sign, 1.0)
    est = keypoints.estimate_height(kp_unit)
    scale = (height_m / est) if height_m else 1.0
    kp_z = {k: v * scale for k, v in kp_unit.items()}
    report = gates.evaluate(kp_z, fps, check_skate=False)
    report.update({"fidelity_2d_torso_units": fidelity_2d(world, img2d),
                   "source": video.name, "backend": "mediapipe", "up_axis": "XYZ"[axis],
                   "up_sign": sign, "height_est_m_before_scale": est,
                   "height_m": height_m, "scale": scale,
                   "raw_jitter_mm": raw_jitter, "smoothing_sigma_frames": 2.0,
                   "rejected_limb_points": rejected,
                   "note": "root travel across the floor is not reconstructed; foot-skate gate not applied"})

    names = sorted(kp_z)
    stacked = np.stack([kp_z[k] for k in names], axis=1)
    np.savez(mocap_dir / "keypoints.npz", names=np.array(names), positions=stacked, fps=np.float64(fps))
    (mocap_dir / "report.json").write_text(json.dumps(report, indent=2))
    return report
