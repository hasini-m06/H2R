"""Export the SMPL-X body as an animated, skinned glTF (GLB) file.

Callers: finale/pipeline.py (after the RGB MoCap stage). Numpy only, app env.
Reads: exmr_global.npz (world-frame body: global_orient, body_pose, transl, betas, hands, fps) and the SMPL-X model.
Writes: a .glb with one mesh, 55 joints, inverse bind matrices, top-4 weights, and one rotation track per joint.
Limit: pose blend shapes are not in the file (glTF skinning has none); the viewer's body differs from
forward() by the pose-corrective term only. verify_glb() checks the file against forward() with posedirs zeroed.
"""
import json
import struct
from pathlib import Path

import numpy as np

from . import smplx_mesh as sm


def _quat_from_matrix(R: np.ndarray) -> np.ndarray:
    """Rotation matrices (T,3,3) to unit quaternions (T,4), xyzw order."""
    T = R.shape[0]
    q = np.zeros((T, 4))
    tr = R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2]
    for t in range(T):
        m = R[t]
        if tr[t] > 0:
            s = np.sqrt(tr[t] + 1.0) * 2
            q[t] = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
        elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
            s = np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2
            q[t] = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
        elif m[1, 1] > m[2, 2]:
            s = np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2
            q[t] = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
        else:
            s = np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2
            q[t] = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    return q / np.linalg.norm(q, axis=1, keepdims=True)


def _rest(model: dict, betas: np.ndarray):
    S = model["shapedirs"][:, :, :betas.shape[0]].astype(np.float64)
    v = model["v_template"].astype(np.float64) + S @ betas.astype(np.float64)
    J = model["J_regressor"].astype(np.float64) @ v
    return v, J


def _normals(V: np.ndarray, F: np.ndarray) -> np.ndarray:
    n = np.zeros_like(V)
    fn = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
    for k in range(3):
        np.add.at(n, F[:, k], fn)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def export(params: Path, model_path: Path, out: Path) -> Path:
    model = sm.load_model(model_path)
    d = np.load(params)
    T = d["global_orient"].shape[0]
    fps = float(d["fps"])
    betas = d["betas"][0]
    v, J = _rest(model, betas)
    F = model["f"].astype(np.int64)
    parents = model["kintree_table"][0].astype(np.int64).copy()
    parents[0] = -1
    # Skinning: top-8 influences per vertex (two glTF attribute sets), renormalised.
    W = model["weights"].astype(np.float64)
    order = np.argsort(-W, axis=1)[:, :8]
    w8 = np.take_along_axis(W, order, axis=1)
    w8 = w8 / np.maximum(w8.sum(axis=1, keepdims=True), 1e-12)
    # Per-frame local rotation of every joint, from the same pose the forward pass uses.
    pose = np.zeros((T, 55, 3))
    pose[:, 0] = d["global_orient"]
    pose[:, 1:22] = d["body_pose"].reshape(T, 21, 3)
    pose[:, 25:40] = d["left_hand_pose"].reshape(T, 15, 3)
    pose[:, 40:55] = d["right_hand_pose"].reshape(T, 15, 3)
    R = sm._rodrigues(pose.reshape(-1, 3)).reshape(T, 55, 3, 3)
    quats = np.stack([_quat_from_matrix(R[:, j]) for j in range(55)], axis=1)  # (T,55,4)

    # Binary buffer.
    buf = bytearray()
    views, accs = [], []

    def add(arr: np.ndarray, ctype: int, typ: str, target=None) -> int:
        while len(buf) % 4:
            buf.append(0)
        off = len(buf)
        data = np.ascontiguousarray(arr).tobytes()
        buf.extend(data)
        vi = len(views)
        views.append({"buffer": 0, "byteOffset": off, "byteLength": len(data), **({"target": target} if target else {})})
        acc = {"bufferView": vi, "componentType": ctype, "count": int(arr.shape[0]), "type": typ}
        if typ == "VEC3":
            acc["min"] = arr.min(axis=0).tolist(); acc["max"] = arr.max(axis=0).tolist()
        accs.append(acc)
        return len(accs) - 1

    FLOAT, U16, U32 = 5126, 5123, 5125
    pos = add(v.astype(np.float32), FLOAT, "VEC3", 34962)
    nrm = add(_normals(v, F).astype(np.float32), FLOAT, "VEC3", 34962)
    jnt = add(order[:, :4].astype(np.uint16), U16, "VEC4", 34962)
    wgt = add(w8[:, :4].astype(np.float32), FLOAT, "VEC4", 34962)
    jnt1 = add(order[:, 4:].astype(np.uint16), U16, "VEC4", 34962)
    wgt1 = add(w8[:, 4:].astype(np.float32), FLOAT, "VEC4", 34962)
    idx = add(F.reshape(-1).astype(np.uint32), U32, "SCALAR", 34963)
    ibm_mats = np.tile(np.eye(4), (55, 1, 1))
    ibm_mats[:, :3, 3] = -J
    ibm = add(np.transpose(ibm_mats, (0, 2, 1)).astype(np.float32).reshape(55, 16), FLOAT, "MAT4")  # column-major
    times = np.arange(T, dtype=np.float32) / fps
    t_in = add(times, FLOAT, "SCALAR")
    rot_out = [add(quats[:, j].astype(np.float32), FLOAT, "VEC4") for j in range(55)]
    root_t = (J[0][None] + d["transl"]).astype(np.float32)
    root_out = add(root_t, FLOAT, "VEC3")

    # Joint nodes: rest offsets from the parent; root carries the body's translation.
    nodes = []
    for j in range(55):
        local = J[0] if parents[j] < 0 else J[j] - J[parents[j]]
        nodes.append({"name": f"joint_{j}", "translation": [float(x) for x in local],
                      "children": [int(c) for c in range(55) if parents[c] == j]})
    nodes.append({"name": "body", "mesh": 0, "skin": 0})
    animation = {"name": "motion", "samplers": [], "channels": []}
    for j in range(55):
        animation["samplers"].append({"input": t_in, "output": rot_out[j], "interpolation": "LINEAR"})
        animation["channels"].append({"sampler": len(animation["samplers"]) - 1,
                                      "target": {"node": j, "path": "rotation"}})
    animation["samplers"].append({"input": t_in, "output": root_out, "interpolation": "LINEAR"})
    animation["channels"].append({"sampler": len(animation["samplers"]) - 1, "target": {"node": 0, "path": "translation"}})

    gltf = {
        "asset": {"version": "2.0", "generator": "2D to 3D Pipeline (SMPL-X skinned export)"},
        "scene": 0, "scenes": [{"nodes": [0, 55]}], "nodes": nodes,
        "meshes": [{"primitives": [{"attributes": {"POSITION": pos, "NORMAL": nrm, "JOINTS_0": jnt, "WEIGHTS_0": wgt,
                                                  "JOINTS_1": jnt1, "WEIGHTS_1": wgt1},
                                    "indices": idx, "material": 0}]}],
        "materials": [{"name": "body", "pbrMetallicRoughness": {"baseColorFactor": [0.78, 0.8, 0.84, 1.0],
                                                             "metallicFactor": 0.0, "roughnessFactor": 0.7},
                       "doubleSided": True}],
        "skins": [{"joints": list(range(55)), "skeleton": 0, "inverseBindMatrices": ibm}],
        "animations": [animation], "accessors": accs, "bufferViews": views,
        "buffers": [{"byteLength": len(buf)}],
    }
    js = json.dumps(gltf, separators=(",", ":")).encode()
    js += b" " * ((4 - len(js) % 4) % 4)
    bin_ = bytes(buf) + b"\0" * ((4 - len(buf) % 4) % 4)
    out.write_bytes(struct.pack("<III", 0x46546C67, 2, 12 + 8 + len(js) + 8 + len(bin_))
                    + struct.pack("<II", len(js), 0x4E4F534A) + js
                    + struct.pack("<II", len(bin_), 0x004E4942) + bin_)
    return out
