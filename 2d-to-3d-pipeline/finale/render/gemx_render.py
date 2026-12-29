"""GEM-X output -> joints, reprojection check, and videos (overlay on source, and side view).

Callers: finale/mocap/gemx.py output, run manually or from the pipeline.
Runs in the GEM-X env (~/envs/gemx): needs torch, the SOMA runtime, cv2 and the GEM-X checkout.
Writes into the clip's mocap/gemx folder: joints.npz, metrics.json, overlay.mp4, side.mp4.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

GEMX = Path.home() / "Projects" / "_external" / "gem-x"
ROOT_OF_APP = Path(__file__).resolve().parents[2]
GEMX_NAMES = ROOT_OF_APP / "data" / "gemx" / "soma77_hierarchy.json"  # SOMA joint names, saved from the runtime


def soma_outputs(motion_pt: Path, assets: Path):
    sys.path.insert(0, str(GEMX))
    from gem.common.soma.body import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
    d = torch.load(motion_pt, map_location="cpu", weights_only=False)
    p = d["pred_soma_params_incam"]
    ad = SomaFixedGs1BodyAdapter(SomaRuntimeConfig(data_root=str(assets), lod="mid", device="cuda",
                                                   apply_correctives=False)).cuda()
    with torch.no_grad():
        out = ad(global_orient=p["global_orient"].cuda(), body_pose=p["body_pose"].cuda(),
                 identity_coeffs=p["identity_coeffs"].cuda(), scale_params=p["scale_params"].cuda(),
                 transl=p["transl"].cuda(), return_joints_only=False)
    return d, out["joints"][0].cpu().numpy(), out["vertices"][0].cpu().numpy()


def project(X, K):
    fx, fy, cx, cy = K[:, 0, 0][:, None], K[:, 1, 1][:, None], K[:, 0, 2][:, None], K[:, 1, 2][:, None]
    return np.stack([fx * X[..., 0] / X[..., 2] + cx, fy * X[..., 1] / X[..., 2] + cy], -1)


def render_gemx(clip_dir: Path, source: Path) -> None:
    """Render a clip's GEM-X outputs. Called from the app env, so it runs the renderer in the gemx env."""
    import subprocess
    py = Path.home() / "envs" / "gemx" / "bin" / "python"
    proc = subprocess.run([str(py), "-m", "finale.render.gemx_render", str(clip_dir / "mocap" / "gemx" / "motion.pt"),
                           str(source), str(clip_dir / "mocap" / "gemx")],
                          capture_output=True, text=True, timeout=900, cwd=str(ROOT_OF_APP), env={"PYTHONPATH": str(ROOT_OF_APP), "PATH": "/usr/bin:/bin", "HOME": str(Path.home())})
    if proc.returncode != 0:
        raise RuntimeError("gemx render failed: " + " | ".join((proc.stderr or proc.stdout).strip().splitlines()[-2:]))


def render(motion_pt: Path, source: Path, out_dir: Path, assets: Path = GEMX / "assets" / "soma") -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    d, J, V = soma_outputs(motion_pt, assets)
    c = d["conditions"]
    kp = c["kp2d_native77"][0].numpy()
    K = c["K_fullimg"][0].numpy()
    proj = project(J, K)
    ok = kp[..., 2] > 0.5
    err = np.linalg.norm(proj - kp[..., :2], axis=-1)
    metrics = {"frames": int(len(J)), "confident_points": int(ok.sum()),
               "reproj_px_median": float(np.median(err[ok])), "reproj_px_p90": float(np.percentile(err[ok], 90)),
               "mirror_check_px_median": float(np.median(np.linalg.norm(
                   np.stack([2 * K[:, 0, 2][:, None] - proj[..., 0], proj[..., 1]], -1) - kp[..., :2], axis=-1)[ok])),
               "joint_count": int(J.shape[1]), "vertex_count": int(V.shape[1])}
    np.savez(out_dir / "joints.npz", joints_incam=J, vertices_sample=V[::5])
    # The body mesh itself: a turntable, and the mesh drawn over the source video with the camera's intrinsics.
    from . import mesh_video
    faces = np.load(ROOT_OF_APP / "data" / "gemx" / "soma_faces.npy")
    mesh_video.turntable(V, faces, out_dir / "mesh_turntable.mp4")
    mesh_video.overlay(V, faces, K, source, out_dir / "mesh_overlay.mp4")
    # The person's own pixels mapped onto the body surface (only the faces the camera saw, the rest neutral grey).
    from . import texture_mesh
    colours, coverage = texture_mesh.face_colours(V, faces, K, source)
    texture_mesh.turntable(V, faces, colours, out_dir / "mesh_textured.mp4")
    metrics_extra = {"texture_face_coverage": float(coverage)}
    # The viewer and skeleton renderer read the 10-point format: pelvis-relative metres, y down (camera frame).
    SOMA = {"pelvis": "Hips", "torso": "Chest", "l_knee": "LeftShin", "l_ankle": "LeftFoot",
            "r_knee": "RightShin", "r_ankle": "RightFoot", "l_elbow": "LeftForeArm", "l_wrist": "LeftHand",
            "r_elbow": "RightForeArm", "r_wrist": "RightHand", "l_shoulder": "LeftArm", "r_shoulder": "RightArm"}
    # The name list has Root first; the 77-joint output does not, so every index is one less.
    names = [str(n) for n in json.loads(GEMX_NAMES.read_text())["names"]]
    assert names[0] == "Root" and len(names) == J.shape[1] + 1, "unexpected SOMA joint list"
    j77 = {n: i - 1 for i, n in enumerate(names)}
    pts = np.stack([J[:, j77[SOMA[k]]] for k in SOMA], axis=1)
    pts = pts - J[:, j77["Hips"]][:, None, :]
    # Camera frame (x right, y down, z forward) -> Z-up, as skeleton_video expects.
    pts = np.stack([pts[..., 0], pts[..., 2], -pts[..., 1]], axis=-1)
    (out_dir.parent / "report.json").write_text(json.dumps({
        "backend": "GEM-X (SOMA body)", "gates": {}, "scale": None, "height_est_m_before_scale": None,
        "note": (f"GEM-X body: 3D joints reproject {metrics['reproj_px_median']:.1f} px median "
                 f"(p90 {metrics['reproj_px_p90']:.1f} px) from its own 2D detections. "
                 "Depth and robot accuracy are not checked here.")}, indent=2))
    np.savez(out_dir.parent / "keypoints.npz", names=np.array(list(SOMA)), positions=pts.astype(np.float32),
             fps=np.array(30.0))
    metrics.update(metrics_extra)
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    # Overlay on the source video: 77 joints (dots) and the bones of the reprojected skeleton.
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    wr = cv2.VideoWriter(str(out_dir / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
    # Source frames come at ~60 fps; GEM-X output is at 30 fps. Pair each output frame with a source frame.
    src_step = fps / 30.0
    for t in range(len(J)):
        target = int(round(t * src_step))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target)
        ok_read, frame = cap.read()
        if not ok_read:
            break
        for i in range(proj.shape[1]):
            x, y = proj[t, i]
            cv2.circle(frame, (int(x), int(y)), 3, (126, 226, 126), -1)
        wr.write(frame)
    wr.release()

    # Side view of the mesh, in the camera frame (x right, y down, z forward), seen from the side.
    # The floor is the lowest foot point over the clip, so a foot that floats or sinks shows up.
    side = out_dir / "side.mp4"
    sw = cv2.VideoWriter(str(side), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (512, 512))
    zc = float(np.median(V[..., 2]))
    ground_y = float(np.percentile(V[..., 1], 99.5))  # lowest body point (y points down)
    for t in range(len(V)):
        img = np.zeros((512, 512, 3), np.uint8)
        pts = V[t]
        px = (256 + (pts[:, 2] - zc) * 180).astype(int)
        py = (420 - (ground_y - pts[:, 1]) * 180).astype(int)
        keep = (px >= 0) & (px < 512) & (py >= 0) & (py < 512)
        img[py[keep], px[keep]] = (240, 240, 240)
        cv2.line(img, (20, 420), (492, 420), (60, 60, 60), 1)
        cv2.putText(img, f"{t / 30:4.2f}s", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (140, 140, 147), 1)
        sw.write(img)
    sw.release()
    return metrics


if __name__ == "__main__":
    print(json.dumps(render(Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])), indent=2))
