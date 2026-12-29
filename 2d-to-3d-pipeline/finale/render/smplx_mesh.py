"""SMPL-X forward pass: pose and shape in, posed body mesh out (numpy only).

Callers: the RGB MoCap render step (not written yet). Needs the SMPL-X neutral model (.npz).
Input: global_orient (T,3), body_pose (T,21,3) axis-angle, betas (10,), transl (T,3) metres.
Output: vertices (T,10475,3) metres in SMPL-X convention (Y up).
Linear blend skinning with pose-dependent blend shapes, as in the SMPL-X reference code.
"""
from pathlib import Path

import numpy as np

PARENTS_ROOT = -1


def load_model(path: Path) -> dict:
    d = np.load(path, allow_pickle=True)
    keys = ["v_template", "shapedirs", "posedirs", "J_regressor", "kintree_table", "weights", "f"]
    return {k: np.asarray(d[k]) for k in keys}


def _rodrigues(aa: np.ndarray) -> np.ndarray:
    """Axis-angle (N,3) to rotation matrices (N,3,3)."""
    angle = np.linalg.norm(aa, axis=-1, keepdims=True)
    axis = aa / np.maximum(angle, 1e-12)
    x, y, z = axis[:, 0], axis[:, 1], axis[:, 2]
    zero = np.zeros_like(x)
    K = np.stack([zero, -z, y, z, zero, -x, -y, x, zero], axis=-1).reshape(-1, 3, 3)
    a = angle[:, :, None]
    return np.eye(3)[None] + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def world_rotations(model: dict, global_orient: np.ndarray, body_pose: np.ndarray) -> np.ndarray:
    """World rotation of every joint (T, 55, 3, 3), without the translation: the chain of local rotations."""
    T = global_orient.shape[0]
    parents = model["kintree_table"][0].astype(np.int64).copy()
    parents[0] = PARENTS_ROOT
    pose = np.zeros((T, 55, 3))
    pose[:, 0] = global_orient
    pose[:, 1:22] = body_pose
    R = _rodrigues(pose.reshape(-1, 3)).reshape(T, 55, 3, 3)
    W = np.zeros_like(R)
    for j in range(55):
        W[:, j] = R[:, j] if parents[j] == PARENTS_ROOT else W[:, parents[j]] @ R[:, j]
    return W


def forward(model: dict, global_orient: np.ndarray, body_pose: np.ndarray,
            betas: np.ndarray, transl: np.ndarray, left_hand: np.ndarray | None = None,
            right_hand: np.ndarray | None = None) -> np.ndarray:
    """left_hand, right_hand: (T,15,3) axis-angle for SMPL-X joints 25-39 and 40-54; zeros if None."""
    T = global_orient.shape[0]
    assert body_pose.shape == (T, 21, 3), body_pose.shape
    assert transl.shape == (T, 3), transl.shape
    parents = model["kintree_table"][0].astype(np.int64).copy()
    parents[0] = PARENTS_ROOT

    S = model["shapedirs"][:, :, :betas.shape[0]].astype(np.float64)
    v_shaped = model["v_template"].astype(np.float64) + S @ betas.astype(np.float64)
    J = model["J_regressor"].astype(np.float64) @ v_shaped          # (55, 3) rest joints

    pose = np.zeros((T, 55, 3))
    pose[:, 0] = global_orient
    pose[:, 1:22] = body_pose
    if left_hand is not None:
        pose[:, 25:40] = left_hand
    if right_hand is not None:
        pose[:, 40:55] = right_hand
    R = _rodrigues(pose.reshape(-1, 3)).reshape(T, 55, 3, 3)

    # Pose blend shapes: rotations of every joint except the root, flattened to 486 values.
    feat = (R[:, 1:] - np.eye(3)).reshape(T, -1)
    v_rest = v_shaped[None] + np.einsum("vcp,tp->tvc", model["posedirs"].astype(np.float64), feat)

    # World transform of each joint, rooted at the body's translation.
    G = np.zeros((T, 55, 4, 4))
    for j in range(55):
        local = np.zeros((T, 4, 4))
        local[:, :3, :3] = R[:, j]
        local[:, 3, 3] = 1
        if parents[j] == PARENTS_ROOT:
            local[:, :3, 3] = J[0] + transl
            G[:, j] = local
        else:
            local[:, :3, 3] = J[j] - J[parents[j]]
            G[:, j] = G[:, parents[j]] @ local

    # Skinning transform: posed world transform times the inverse of the rest translation.
    rest_inv = np.tile(np.eye(4), (55, 1, 1))
    rest_inv[:, :3, 3] = -J
    A = G @ rest_inv[None]                                          # (T, 55, 4, 4)

    W = model["weights"].astype(np.float64)                         # (V, 55)
    T_v = np.einsum("vj,tjab->tvab", W, A)                          # (T, V, 4, 4)
    v_h = np.concatenate([v_rest, np.ones(v_rest.shape[:2] + (1,))], axis=-1)
    return np.einsum("tvab,tvb->tva", T_v, v_h)[..., :3]


def standing_height(model: dict, betas: np.ndarray) -> float:
    """Height in metres of the body standing straight, with these shape values."""
    z = np.zeros((1, 3))
    V = forward(model, z, np.zeros((1, 21, 3)), betas, z)[0]
    return float(V[:, 1].max() - V[:, 1].min())


def fit_height(model: dict, betas: np.ndarray, target_m: float) -> np.ndarray:
    """Scale the body to target_m by changing only the first shape value (the one that sets height).

    Secant search on betas[0]; the other shape values stay as ExMR estimated them.
    """
    b = betas.astype(np.float64).copy()
    f = lambda x: standing_height(model, np.concatenate([[x], b[1:]])) - target_m
    x0, x1 = float(b[0]), float(b[0]) + 0.5
    f0, f1 = f(x0), f(x1)
    for _ in range(30):
        if abs(f1) < 1e-4 or f1 == f0:
            break
        x0, x1, f0 = x1, x1 - f1 * (x1 - x0) / (f1 - f0), f1
        f1 = f(x1)
    b[0] = x1
    return b
