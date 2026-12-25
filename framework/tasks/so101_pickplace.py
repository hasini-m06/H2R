"""SO-101: put the red cube in the blue bin. Constants copied from so101_pickplace/pickplace_env_cfg.py."""

from __future__ import annotations

import numpy as np

from framework.registry import register_task
from framework.tasks.base import TargetZone, TaskObject, TaskSpec

BIN_XY = (0.20, -0.10)
BIN_HALF_XY = (0.054, 0.056)
# cube centre rests at z ~0.019 in the bin. Lower than the env's rim test (0.05) because positions alone cannot
# show the gripper released, so a cube still held just under the rim must not count.
RESTING_Z = 0.03
INSTRUCTION = "Pick up the red cube and place it in the blue bin"  # so101_to_lerobot.TASK


def _success(object_positions, target_zones) -> list[bool]:
    return [bool(np.all(np.abs(q[:2] - z) < BIN_HALF_XY) and -0.01 < q[2] < RESTING_Z)
            for q, z in zip(np.asarray(object_positions), np.asarray(target_zones))]


register_task("so101_pickplace")(TaskSpec(
    name="so101_pickplace",
    objects=(TaskObject(name="cube_red", colour="red"),),
    targets=(TargetZone(name="bin_blue", xy=BIN_XY, half_extent=BIN_HALF_XY[0]),),
    instructions={"sort": INSTRUCTION},  # "sort" is LiveController's default key
    success=_success,
))
