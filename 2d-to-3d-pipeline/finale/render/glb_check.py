"""Read a skinned GLB back and evaluate its skinning, to check it against the SMPL-X forward pass.

Callers: tests, and finale/pipeline.py after export. Numpy only.
The comparison model has posedirs zeroed, because glTF skinning has no pose blend shapes.
"""
import json
import struct
from pathlib import Path

import numpy as np

from . import smplx_mesh as sm


def _read(path: Path):
    data = path.read_bytes()
    jl, _ = struct.unpack("<II", data[12:20])
    gltf = json.loads(data[20:20 + jl])
    bl = struct.unpack("<I", data[20 + jl:24 + jl])[0]
    binary = data[28 + jl:28 + jl + bl]
    return gltf, binary


def _acc(gltf, binary, i):
    a = gltf["accessors"][i]
    v = gltf["bufferViews"][a["bufferView"]]
    dt = {5126: np.float32, 5123: np.uint16, 5125: np.uint32}[a["componentType"]]
    n = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}[a["type"]]
    arr = np.frombuffer(binary, dtype=dt, count=a["count"] * n, offset=v["byteOffset"])
    return arr.reshape(a["count"], n) if n > 1 else arr


def _quat_to_mat(q):  # xyzw, (T,4) -> (T,3,3)
    x, y, z, w = q.T
    return np.stack([np.stack([1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)], -1),
                     np.stack([2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)], -1),
                     np.stack([2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)], -1)], 1)


def skin_frames(path: Path, frames: list[int]) -> np.ndarray:
    """Vertices (len(frames), V, 3) from the file's skin, evaluated like a viewer does."""
    gltf, binary = _read(path)
    pos = _acc(gltf, binary, gltf["meshes"][0]["primitives"][0]["attributes"]["POSITION"]).astype(np.float64)
    jnt = _acc(gltf, binary, gltf["meshes"][0]["primitives"][0]["attributes"]["JOINTS_0"]).astype(np.int64)
    wgt = _acc(gltf, binary, gltf["meshes"][0]["primitives"][0]["attributes"]["WEIGHTS_0"]).astype(np.float64)
    attrs = gltf["meshes"][0]["primitives"][0]["attributes"]
    if "JOINTS_1" in attrs:  # second set of four influences
        jnt = np.concatenate([jnt, _acc(gltf, binary, attrs["JOINTS_1"]).astype(np.int64)], 1)
        wgt = np.concatenate([wgt, _acc(gltf, binary, attrs["WEIGHTS_1"]).astype(np.float64)], 1)
    ibm = _acc(gltf, binary, gltf["skins"][0]["inverseBindMatrices"]).reshape(-1, 4, 4).transpose(0, 2, 1)
    nodes = gltf["nodes"]
    parent = {c: i for i, n in enumerate(nodes) for c in n.get("children", [])}
    anim = gltf["animations"][0]
    chan = {(c["target"]["node"], c["target"]["path"]): anim["samplers"][c["sampler"]] for c in anim["channels"]}
    out = []
    for t in frames:
        local = {}
        for j, n in enumerate(nodes[:55]):
            M = np.eye(4)
            if (j, "rotation") in chan:
                q = _acc(gltf, binary, chan[(j, "rotation")]["output"])[t].astype(np.float64)
                M[:3, :3] = _quat_to_mat(q[None])[0]
            if j == 0:
                M[:3, 3] = _acc(gltf, binary, chan[(0, "translation")]["output"])[t]
            else:
                M[:3, 3] = n["translation"]
            local[j] = M
        glob = {}
        def g(j):
            if j not in glob:
                glob[j] = local[j] if j not in parent else g(parent[j]) @ local[j]
            return glob[j]
        J = np.stack([g(j) @ ibm[j] for j in range(55)])          # (55,4,4) skin matrices
        Wm = np.einsum("vk,vkab->vab", wgt, J[jnt])               # (V,4,4) per vertex
        v = np.concatenate([pos, np.ones((pos.shape[0], 1))], 1)
        out.append(np.einsum("vab,vb->va", Wm, v)[:, :3])
    return np.stack(out)


def forward_no_posedirs(model_path: Path, params: Path, frames: list[int]) -> np.ndarray:
    model = sm.load_model(model_path)
    model = dict(model, posedirs=np.zeros_like(model["posedirs"]))
    d = np.load(params)
    T = d["global_orient"].shape[0]
    V = sm.forward(model, d["global_orient"], d["body_pose"].reshape(T, 21, 3), d["betas"][0], d["transl"],
                   left_hand=d["left_hand_pose"].reshape(T, 15, 3), right_hand=d["right_hand_pose"].reshape(T, 15, 3))
    return V[frames]
