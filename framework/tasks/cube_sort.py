"""The existing red/blue/yellow -> coloured-bin sort task, expressed as a robot-agnostic `TaskSpec`.

Layout data is read directly from ``isaac/sim/layouts.json`` (not duplicated). The few scalar constants
(table top, instruction strings, bin/cube dims) are copied with a source-line comment, because the files
that define them (``scene.py``/``expert.py``) do ``from common import *`` and run on import, so they
cannot be imported in plain python. ``selftest.py`` re-checks these copies against the source files by
text (mirroring ``policy_client.self_test``), so drift is caught.

Web->Isaac frame mapping is ``(x, z) -> (-x, z)`` (scene.py docstring, applied at scene.py:20,25).
The success predicate ports the sort check from ``expert.py:130``.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from framework.registry import register_task
from framework.tasks.base import TaskObject, TaskSpec, TargetZone

_LAYOUTS = Path(__file__).resolve().parents[2] / "isaac" / "sim" / "layouts.json"

# Copied constants (each with its source), re-checked against the sim files by selftest.py.
TOP = 0.98          # scene.py:8 (web table top 0.75 + 0.23 robot stands higher)
CUBE = 0.05         # layouts.json "cube"
BIN_INNER = 0.05    # layouts.json "bin"."inner"  (== expert.py half)
BIN_FLOOR = 0.008   # layouts.json "bin"."floor"
ORDER = ("red", "blue", "yellow")  # expert.py:38
INSTRUCTIONS = {
    "sort": "sort each cube into the bin of its colour",   # expert.py:343, policy_client.py:44
    "stack": "stack the red, blue and yellow cubes",       # expert.py:343, policy_client.py:44
}


def _sort_success(object_positions: np.ndarray, target_zones: np.ndarray | None) -> list[bool]:
    """Per cube: is it inside its bin's xy footprint and resting at bin-floor height? (expert.py:130)."""
    if target_zones is None:
        raise ValueError("sort needs target_zones (one xy per cube)")
    pos, zones = np.asarray(object_positions), np.asarray(target_zones)
    out = []
    for k in range(len(pos)):
        q = pos[k]
        in_xy = bool(np.all(np.abs(q[:2] - zones[k]) < BIN_INNER))
        on_floor = bool(TOP + 0.02 < q[2] < TOP + BIN_FLOOR + CUBE)
        out.append(in_xy and on_floor)
    return out


def cube_sort_task(seed: int = 1000) -> TaskSpec:
    """Build the sort TaskSpec for one layout seed from layouts.json (web coords -> env frame)."""
    layouts = json.loads(_LAYOUTS.read_text())["layouts"]
    lay = layouts[str(seed)]
    by_colour_cube = {c: (-x, z) for c, x, z in lay["cubes"]}   # (x,z)->(-x,z)
    by_colour_bin = {c: (-x, z) for c, x, z in lay["bins"]}
    objects = tuple(TaskObject(name=f"cube_{c}", colour=c, start_xy=by_colour_cube[c]) for c in ORDER)
    targets = tuple(TargetZone(name=f"bin_{c}", xy=by_colour_bin[c], half_extent=BIN_INNER) for c in ORDER)
    return TaskSpec(name="cube_sort", objects=objects, targets=targets,
                    instructions=dict(INSTRUCTIONS), success=_sort_success)


# Register a concrete default so the task is discoverable by name.
register_task("cube_sort")(cube_sort_task(1000))
