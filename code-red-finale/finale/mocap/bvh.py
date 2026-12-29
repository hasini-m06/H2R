"""Read a BVH motion file and compute each joint's world position per frame.

Callers: finale/mocap/stage.py. No existing BVH reader in this repo.
Input : a .bvh file (HIERARCHY + MOTION sections).
Output: BVH(names, positions) where positions is (T, J, 3) in the file's own units and axes.
Convention: channels are applied in the order listed, so R = Rc1 @ Rc2 @ Rc3 (standard BVH).
"""
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class BVH:
    names: list[str]          # joint names, in file order (End Sites excluded)
    positions: np.ndarray     # (T, J, 3) world position of each joint's origin
    fps: float


def _rot(axis: str, deg: np.ndarray) -> np.ndarray:
    """(T,4,4) rotation about one axis for T angles given in degrees."""
    r = np.deg2rad(deg)
    c, s = np.cos(r), np.sin(r)
    T = len(deg)
    M = np.tile(np.eye(4), (T, 1, 1))
    if axis == "X":
        M[:, 1, 1], M[:, 1, 2], M[:, 2, 1], M[:, 2, 2] = c, -s, s, c
    elif axis == "Y":
        M[:, 0, 0], M[:, 0, 2], M[:, 2, 0], M[:, 2, 2] = c, s, -s, c
    elif axis == "Z":
        M[:, 0, 0], M[:, 0, 1], M[:, 1, 0], M[:, 1, 1] = c, -s, s, c
    else:
        raise ValueError(f"bad rotation axis {axis}")
    return M


def _translate(offset: np.ndarray, T: int) -> np.ndarray:
    M = np.tile(np.eye(4), (T, 1, 1))
    M[:, :3, 3] = offset
    return M


def parse(path: Path) -> BVH:
    tokens = path.read_text().split()
    pos = 0

    def take() -> str:
        nonlocal pos
        tok = tokens[pos]
        pos += 1
        return tok

    joints = []  # dicts: name, parent index, offset, channels
    stack: list[int] = []
    pending_parent = None
    while True:
        tok = take()
        if tok == "MOTION":
            break
        if tok in ("ROOT", "JOINT"):
            name = take()
            parent = stack[-1] if stack else -1
            joints.append({"name": name, "parent": parent, "offset": None, "channels": []})
            pending_parent = len(joints) - 1
        elif tok == "End":
            take()  # the word "Site"
            joints.append({"name": None, "parent": stack[-1], "offset": None, "channels": []})
            pending_parent = len(joints) - 1
        elif tok == "{":
            stack.append(pending_parent)
        elif tok == "}":
            stack.pop()
        elif tok == "OFFSET":
            joints[stack[-1]]["offset"] = np.array([float(take()) for _ in range(3)])
        elif tok == "CHANNELS":
            n = int(take())
            joints[stack[-1]]["channels"] = [take() for _ in range(n)]
        elif tok == "HIERARCHY":
            pass
        else:
            raise ValueError(f"unexpected token {tok!r} in BVH hierarchy")

    if take() != "Frames:":
        raise ValueError("expected Frames: after MOTION")
    n_frames = int(take())
    if take() != "Frame" or take() != "Time:":
        raise ValueError("expected Frame Time: in MOTION")
    frame_time = float(take())
    n_values = sum(len(j["channels"]) for j in joints)
    data = np.array(tokens[pos:], dtype=float)
    if data.size != n_frames * n_values:
        raise ValueError(f"expected {n_frames * n_values} motion values, found {data.size}")
    data = data.reshape(n_frames, n_values)

    # Forward kinematics, vectorised over frames.
    world: list[np.ndarray] = []
    names, positions = [], []
    col = 0
    for j in joints:
        T = n_frames
        local = _translate(j["offset"], T) if j["offset"] is not None else np.tile(np.eye(4), (T, 1, 1))
        for ch in j["channels"]:
            vals = data[:, col]
            col += 1
            if ch.endswith("position"):
                step = np.zeros((T, 3))
                step[:, "XYZ".index(ch[0])] = vals
                t = np.tile(np.eye(4), (T, 1, 1))
                t[:, :3, 3] = step
                local = local @ t
            else:
                local = local @ _rot(ch[0], vals)
        parent = world[j["parent"]] if j["parent"] >= 0 else np.tile(np.eye(4), (n_frames, 1, 1))
        glob = parent @ local
        world.append(glob)
        if j["name"] is not None:  # skip End Sites
            names.append(j["name"])
            positions.append(glob[:, :3, 3])
    return BVH(names=names, positions=np.stack(positions, axis=1), fps=1.0 / frame_time)
