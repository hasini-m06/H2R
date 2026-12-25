"""The task extension point: a `TaskSpec` describes what to do and how to score it, robot-agnostically.

A task names the objects, the target zones, the language instruction(s), and a success predicate. The
predicate's signature is fixed below; a concrete task supplies the function.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

# predicate(object_positions, target_zones) -> list[bool], one per object.
#   object_positions : (num_objects, 3) env-frame xyz
#   target_zones     : (num_objects, 2) env-frame xy of each object's target (or None if N/A)
SuccessPredicate = Callable[[np.ndarray, "np.ndarray | None"], "list[bool]"]


@dataclass(frozen=True)
class TargetZone:
    """A named place an object should end up: env-frame xy centre and a half-extent tolerance."""

    name: str
    xy: tuple[float, float]
    half_extent: float


@dataclass(frozen=True)
class TaskObject:
    """An object to manipulate: a name, a colour label, and its start env-frame xy (if fixed by a seed)."""

    name: str
    colour: str
    start_xy: tuple[float, float] | None = None


@dataclass(frozen=True)
class TaskSpec:
    """A pick-and-place task, independent of any robot.

    ``instructions`` maps a variant key (e.g. "sort") to its natural-language string.
    ``success`` returns one bool per object given current object positions and target zones.
    """

    name: str
    objects: tuple[TaskObject, ...]
    targets: tuple[TargetZone, ...]
    instructions: dict[str, str]
    success: SuccessPredicate = field(repr=False)
