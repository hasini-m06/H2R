"""pytest tests for ScriptedPickPlace (numpy-only, cr env): run via `pytest framework`.

Proves: it registers and builds from a TaskSpec; chunks are (horizon, 38) float32; the commanded active
wrist moves toward the phase target; the phase machine runs the full pick-place sequence for all cubes and
reports done; and a text check that the constants copied from the sim expert have not drifted.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import framework  # noqa: F401  (registers bundled models)
from framework.models.scripted_pickplace import OFF, PHASES, QUAT, ScriptedPickPlace
from framework.registry import get_model, list_models
from framework.runtime.types import Observation

ROOT = Path(__file__).resolve().parents[1] / "isaac"
_BINS = {"cube_red": (-0.16, 0.37), "cube_blue": (0.0, 0.37), "cube_yellow": (0.16, 0.37)}
_START = {"cube_red": (0.07, 0.25, 1.005), "cube_blue": (-0.17, 0.22, 1.005),
          "cube_yellow": (-0.07, 0.20, 1.005)}


def _obs() -> Observation:
    state = np.zeros(38, dtype=np.float32)
    state[0:3] = (-0.1487, 0.2038, 1.0952)
    state[7:10] = (0.1487, 0.2038, 1.0952)
    return Observation(state=state, frames={"ego_view": np.zeros((256, 256, 3), np.uint8)},
                       instruction="sort each cube into the bin of its colour")


def test_registered():
    assert "scripted_pickplace" in list_models()
    assert get_model("scripted_pickplace").__name__ == "ScriptedPickPlace"


def test_chunk_shape_and_dtype():
    policy = ScriptedPickPlace(object_positions=dict(_START), bin_targets=_BINS)
    policy.load()
    chunk = policy.predict(_obs())
    assert chunk.actions.shape == (16, 38) and chunk.actions.dtype == np.float32
    # wrist quats are the base QUAT on both hands
    assert np.allclose(chunk.actions[0, 3:7], QUAT) and np.allclose(chunk.actions[0, 10:14], QUAT)


def test_needs_object_positions():
    policy = ScriptedPickPlace()
    policy.load()
    try:
        policy.predict(_obs())
        raise AssertionError("expected RuntimeError without object_positions")
    except RuntimeError as e:
        assert "object_positions" in str(e)


def test_wrist_moves_toward_target():
    # cube_red is on the left (x>0 is right; 0.07>0 -> right hand). Pick a left-side cube to use left wrist.
    policy = ScriptedPickPlace(object_positions=dict(_START), bin_targets=_BINS)
    policy.load()
    chunk = policy.predict(_obs())
    job = policy._job
    hand = job["hand"]
    sl = slice(0, 3) if hand == 0 else slice(7, 10)
    target = policy._r1[hand]
    first, last = chunk.actions[0, sl], chunk.actions[-1, sl]
    assert np.linalg.norm(last - target) < np.linalg.norm(first - target), "active wrist must approach target"
    # idle (other) hand should barely move
    other = slice(7, 10) if hand == 0 else slice(0, 3)
    assert np.linalg.norm(chunk.actions[-1, other] - chunk.actions[0, other]) < 0.05


def test_full_pickplace_completes_all_cubes():
    """Success path: a fake that places the active cube in its bin once 'open' finishes drives the machine
    through every cube until it reports done."""
    pos = {k: np.array(v, dtype=np.float32) for k, v in _START.items()}
    placed = set()

    policy = ScriptedPickPlace(object_positions=lambda: pos, bin_targets=_BINS, horizon=16)
    policy.load()

    phases_seen = set()
    for _ in range(400):  # generous cap; full 3-cube run is well under this
        prev_cube = policy._job["cube"] if policy._job else None
        policy.predict(_obs())
        if policy._phase:
            phases_seen.add(policy._phase)
        # emulate a successful grasp: after the open phase completes for a cube, move it into its bin
        if prev_cube and prev_cube not in placed and policy._phase in ("up", "home"):
            bx, by = _BINS[prev_cube]
            pos[prev_cube] = np.array([bx, by, 1.01], dtype=np.float32)
            placed.add(prev_cube)
        if policy.done:
            break

    assert policy.done, f"machine did not finish; placed={placed}"
    assert placed == set(_BINS), f"not all cubes placed: {placed}"
    # it actually ran the whole sequence, not a shortcut
    assert {p for p, _ in PHASES} <= phases_seen, phases_seen


def test_constants_match_sim_source():
    common = (ROOT / "sim" / "common.py").read_text()
    expert = (ROOT / "sim" / "expert.py").read_text()
    scene = (ROOT / "sim" / "scene.py").read_text()
    assert "QUAT = (0.0, 0.0, 0.707, 0.707)" in common
    assert "IDLE_L, IDLE_R = (-0.1487, 0.2038, 1.0952), (0.1487, 0.2038, 1.0952)" in common
    assert "L_HAND = [0, 1, 2, 3, 4, 10, 11, 12, 13, 14, 20, 22]" in common
    assert "OFF = (0.042, 0.17, -0.02)" in expert
    assert "TOP = 0.98" in scene
    assert QUAT == (0.0, 0.0, 0.707, 0.707) and OFF == (0.042, 0.17, -0.02)


def test_demo_live_supplies_positions_from_the_robot():
    from framework.demo_live import main
    args = ["--model", "scripted_pickplace", "--steps", "2", "--rate", "0"]
    assert main(args) == 0
    assert main(args + ["--robot", "mock_so101"]) == 2  # 6-D arm: refused, not a crash mid-run
