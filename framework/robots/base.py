"""The robot extension point: a `RobotAdapter` wraps one embodiment in one simulator or on hardware.

To add a robot, subclass `RobotAdapter`, implement the methods against your backend, and register it
with `@register_robot("name")`. The runtime only ever talks to this interface, so any robot that
produces a flat state vector + named camera frames and consumes flat action rows can be swapped in.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy as np

# Re-exported so robot code imports its spec types from one place.
from framework.runtime.types import CameraSpec, EmbodimentSpec

__all__ = ["RobotAdapter", "EmbodimentSpec", "CameraSpec"]


class RobotAdapter(ABC):
    """Uniform handle on a robot embodiment. State/action are flat float32 vectors in the robot's frame."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short id used by the registry, e.g. ``"g1_inspire"``."""

    @property
    @abstractmethod
    def spec(self) -> EmbodimentSpec:
        """The static EmbodimentSpec (dims, rate, slices, cameras)."""

    @property
    def state_dim(self) -> int:
        return self.spec.state_dim

    @property
    def action_dim(self) -> int:
        return self.spec.action_dim

    @property
    def action_hz(self) -> float:
        return self.spec.action_hz

    @property
    def camera_names(self) -> list[str]:
        return [c.name for c in self.spec.cameras]

    def action_chunk_layout(self) -> dict[str, tuple[int, int]]:
        """Named ``(start, end)`` slices of one action row (the SLICES of the action space)."""
        return dict(self.spec.action_slices)

    @abstractmethod
    def reset(self, seed: int | None = None) -> None:
        """Reset the embodiment / scene to the start of an episode."""

    @abstractmethod
    def read_state(self) -> np.ndarray:
        """Current measured state, shape (state_dim,) float32, env-frame."""

    @abstractmethod
    def read_cameras(self) -> dict[str, np.ndarray]:
        """Current frames, {camera_name: (H, W, 3) uint8}, keyed by this robot's camera names."""

    @abstractmethod
    def apply_action(self, action_row: np.ndarray) -> None:
        """Apply one (action_dim,) absolute action row (one step at the control rate)."""

    def read_object_positions(self) -> dict[str, np.ndarray]:
        """OPTIONAL: current env-frame xyz of each manipulable object, ``{object_name: (3,) float32}``.

        Needed to evaluate a TaskSpec's success predicate in the loop. Robots that cannot observe
        object state need not implement it; the runtime only calls it when asked to stop on success.
        """
        raise NotImplementedError(f"{type(self).__name__} does not expose object positions")
