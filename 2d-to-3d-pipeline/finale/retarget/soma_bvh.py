"""GEM-X SOMA motion -> SOMA-base BVH (the input the NVIDIA SOMA Retargeter reads).

Callers: manual use now; later the retarget stage. Runs in the GEM-X env (~/envs/gemx): needs torch and the SOMA runtime.
Units: centimetres and Y up, as in the retargeter's bundled BVH files. Rotation order ZYX, as there too.
Input: a GEM-X motion.pt (uses pred_soma_params_global, so the root travels through the world).
Output: a BVH with the SOMA 78-joint hierarchy (Root, Hips, ...), Y-up, metres, 30 fps.
Rotations: local = parent_world^T * world, written as ZXY Euler degrees (BVH default for this writer).
Offsets: the median of the joint's position relative to its parent over the clip (constant bone lengths).
"""
import sys
from pathlib import Path

import numpy as np
import torch
from scipy.spatial.transform import Rotation as R

GEMX = Path.home() / "Projects" / "_external" / "gem-x"


def soma_transforms(motion_pt: Path, assets: Path):
    sys.path.insert(0, str(GEMX))
    from gem.common.soma.body import SomaFixedGs1BodyAdapter, SomaRuntimeConfig
    import gem.common.soma.body as B
    layer = B._build_official_soma_runtime(SomaRuntimeConfig(data_root=str(assets), lod="mid", device="cuda",
                                                            apply_correctives=False))
    d = torch.load(motion_pt, map_location="cpu", weights_only=False)
    p = d["pred_soma_params_global"]
    ad = SomaFixedGs1BodyAdapter(SomaRuntimeConfig(data_root=str(assets), lod="mid", device="cuda",
                                                   apply_correctives=False)).cuda()
    with torch.no_grad():
        out = ad(global_orient=p["global_orient"].cuda(), body_pose=p["body_pose"].cuda(),
                 identity_coeffs=p["identity_coeffs"].cuda(), scale_params=p["scale_params"].cuda(),
                 transl=p["transl"].cuda(), return_joints_only=False)
    names = [str(n) for n in layer.public_joint_names]
    parents = [int(x) for x in layer.public_joint_parent_ids]
    return names, parents, out["transforms"][0].cpu().numpy()  # (T, J, 4, 4)


def write_bvh(names, parents, T: np.ndarray, out_path: Path, fps: float = 30.0, unit: float = 100.0) -> None:
    Tn, J = T.shape[0], T.shape[1]
    Rw = T[..., :3, :3]
    # GEM-X's global pose puts the pelvis at the origin with the feet about 0.85 m below it. Lift the whole body
    # so the lowest foot point over the clip sits on the floor (y = 0), as the retargeter expects.
    feet = [j for j, nm in enumerate(names) if nm in ("LeftFoot", "RightFoot", "LeftToeBase", "RightToeBase")]
    lift = -float(T[:, feet, 1, 3].min())
    Pw = T[..., :3, 3].copy()
    roots = [j for j in range(J) if parents[j] == j]
    Pw[:, [j for j in range(J) if j not in roots]] += np.array([0.0, lift, 0.0])  # Root stays at the origin
    Pw = Pw * unit  # metres -> centimetres
    # Offsets: median child position relative to its parent (rest-like, constant bones).
    # In the parent's frame, so the offset stays constant when the parent rotates.
    offs = np.zeros((J, 3))
    for j in range(J):
        pj = parents[j]
        if pj == j or names[j] == "Hips":  # Hips position comes from its channels, not from an offset
            continue
        local = np.einsum("tji,tj->ti", Rw[:, pj], Pw[:, j] - Pw[:, pj])  # R_parent^T (p_j - p_parent)
        offs[j] = np.median(local, axis=0)  # already in cm, since Pw is scaled above
    # Local rotations: parent_world^T @ world (for the root, the world rotation itself).
    Rl = np.zeros_like(Rw)
    for j in range(J):
        pj = parents[j]
        Rl[:, j] = Rw[:, j] if pj == j else np.einsum("tji,tjk->tik", Rw[:, pj], Rw[:, j])
    children = {j: [c for c in range(J) if parents[c] == j and c != j] for j in range(J)}

    lines = ["HIERARCHY"]

    def emit(j: int, depth: int) -> None:
        ind = "  " * depth
        tag = "ROOT" if parents[j] == j else "JOINT"
        lines.append(f"{ind}{tag} {names[j]}")
        lines.append(f"{ind}{{")
        lines.append(f"{ind}  OFFSET {offs[j,0]:.6f} {offs[j,1]:.6f} {offs[j,2]:.6f}")
        # Root and Hips carry translation (as the bundled files do); every joint carries rotation in Z, Y, X order.
        ch = ("Xposition Yposition Zposition Zrotation Yrotation Xrotation"
              if parents[j] == j or names[j] == "Hips" else "Zrotation Yrotation Xrotation")
        lines.append(f"{ind}  CHANNELS {len(ch.split())} {ch}")
        kids = children[j]
        for c in kids:
            emit(c, depth + 1)
        lines.append(f"{ind}}}")

    roots = [j for j in range(J) if parents[j] == j]
    for r in roots:
        emit(r, 0)
    lines.append("MOTION")
    lines.append(f"Frames: {Tn}")
    lines.append(f"Frame Time: {1.0 / fps:.8f}")

    def euler_zyx(mat):
        return R.from_matrix(mat).as_euler("ZYX", degrees=True)

    rows = []
    for t in range(Tn):
        row = []
        for j in range(J):
            if parents[j] == j or names[j] == "Hips":
                row += list(Pw[t, j])
            row += list(euler_zyx(Rl[t, j]))
        rows.append(row)
    body = []
    for row in rows:
        body.append(" ".join(f"{v:.6f}" for v in row))
    out_path.write_text("\n".join(lines + body) + "\n")


if __name__ == "__main__":
    # python -m finale.retarget.soma_bvh MOTION_PT OUT_BVH  (runs in the GEM-X env)
    motion, out = Path(sys.argv[1]), Path(sys.argv[2])
    names, parents, T = soma_transforms(motion, GEMX / "assets" / "soma")
    write_bvh(names, parents, T, out)
    print("bvh", out, T.shape[0], "frames")
