"""Shared, GPU-free dataclasses that tie robots, models and tasks together.

Everything here imports with plain `python` (numpy only, no torch, no Isaac). The
shapes come straight from the existing code and are the contract every adapter
must satisfy:

  * robot/model state and action are 38-D, laid out exactly like
    ``isaac/sim/common.py`` ``read_state``/``action`` (common.py:117-133):
        L wrist pos  0:3
        L wrist quat 3:7    (xyzw)
        R wrist pos  7:10
        R wrist quat 10:14  (xyzw)
        24 hand dofs 14:38
  * the GR00T action chunk is (HORIZON, 38) at 20 Hz
    (``isaac/groot/policy_client.py`` docstring + validate_dataset HORIZON/FPS).
  * the camera frame is uint8 (256, 256, 3), modality key ``ego_view``
    (policy_client.py:45,58).

The 42-D rot6d ``SLICES`` in ``validate_dataset.py`` is the *model/dataset* space
produced by ``pack42``; it is NOT the robot action space and lives only inside
``GrootN16Policy``.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass(frozen=True)
class CameraSpec:
    """One camera the robot exposes. ``name`` is also the key in an Observation's frames dict."""

    name: str
    height: int
    width: int
    channels: int = 3

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.height, self.width, self.channels)


@dataclass(frozen=True)
class EmbodimentSpec:
    """Static description of a robot embodiment: dimensions, control rate, named slices and cameras.

    ``state_slices`` / ``action_slices`` map a semantic name to a ``(start, end)`` half-open
    range into the flat state/action vector. They must tile ``0..state_dim`` / ``0..action_dim``
    with no gaps or overlaps (the self-test checks this).
    """

    name: str
    state_dim: int
    action_dim: int
    action_hz: float
    cameras: tuple[CameraSpec, ...]
    state_slices: dict[str, tuple[int, int]] = field(default_factory=dict)
    action_slices: dict[str, tuple[int, int]] = field(default_factory=dict)


@dataclass
class Observation:
    """A single timestep handed to a policy.

    ``state``        : (state_dim,) float32, env-frame, layout per EmbodimentSpec.
    ``frames``       : {camera_name: (H, W, 3) uint8}, keys match the robot's CameraSpec names.
    ``instruction``  : natural-language task string (e.g. INSTRUCTIONS["sort"]).
    """

    state: np.ndarray
    frames: dict[str, np.ndarray]
    instruction: str


@dataclass
class ActionChunk:
    """A policy's output: ``actions`` is (horizon, action_dim) float32, absolute env-frame rows.

    Rows are applied in order at the embodiment's control rate, then the policy is queried again.
    """

    actions: np.ndarray

    @property
    def horizon(self) -> int:
        return int(self.actions.shape[0])

    @property
    def action_dim(self) -> int:
        return int(self.actions.shape[1])
