"""`MockRobotAdapter` — a no-hardware, no-Isaac robot so the live runtime runs on numpy alone.

It holds a flat state vector, serves frames from a ``CameraSource``, and integrates ``apply_action`` by
moving the held state toward each absolute action row (so the loop visibly drives something). Defaults to
the g1_inspire embodiment (38-D, 256x256 ego_view) but takes any ``EmbodimentSpec``, so "any robot" is
demonstrable.

Registered as ``mock`` on import of THIS module only — not via ``framework/__init__``, so
``import framework`` keeps ``list_robots() == ["g1_inspire"]`` (the architect's selftest invariant).
Import ``framework.robots.mock`` explicitly (demo_live / test_runtime do) to make ``get_robot("mock")`` work.
"""

from __future__ import annotations

import numpy as np

from framework.registry import register_robot
from framework.robots.base import EmbodimentSpec, RobotAdapter
from framework.robots.g1_inspire import G1_INSPIRE_SPEC
from framework.robots.so101 import SO101_SPEC
from framework.runtime.camera import CameraSource, MockCameraSource


def _identity_state(spec: EmbodimentSpec) -> np.ndarray:
    """A valid, non-degenerate start state: zeros, with any ``*_quat_xyzw`` slice set to identity (0,0,0,1)."""
    state = np.zeros(spec.state_dim, dtype=np.float32)
    for name, (a, b) in spec.state_slices.items():
        if "quat" in name and b - a == 4:
            state[b - 1] = 1.0  # xyzw identity
    return state


@register_robot("mock")
class MockRobotAdapter(RobotAdapter):
    """A fake embodiment with an internal state vector and a pluggable camera. No GPU, no Isaac, no hardware."""

    def __init__(self, spec: EmbodimentSpec | None = None, camera: CameraSource | None = None,
                 alpha: float = 0.5, carry: dict[str, str] | None = None):
        self._spec = spec or G1_INSPIRE_SPEC
        first, *rest = self._spec.cameras
        self._cameras = {first.name: camera or MockCameraSource(first),  # `camera` feeds the first one only
                         **{c.name: MockCameraSource(c) for c in rest}}
        self._alpha = float(alpha)  # how far to move toward each commanded row, per applied row
        self._state = _identity_state(self._spec)
        # Synthetic objects "held" at a named state slice, so they track the wrist the policy drives
        # (a grasp in this mock). Defaults to one cube on the left wrist when that slice exists.
        if carry is None:
            carry = {"cube_red": "left_wrist_pos"} if "left_wrist_pos" in self._spec.state_slices else {}
        for obj, slc in carry.items():
            if slc not in self._spec.state_slices:
                raise ValueError(f"carry object {obj!r} references unknown state slice {slc!r}")
        self._carry = dict(carry)

    @property
    def name(self) -> str:
        return "mock"

    @property
    def spec(self) -> EmbodimentSpec:
        return self._spec

    def reset(self, seed: int | None = None) -> None:
        self._state = _identity_state(self._spec)

    def read_state(self) -> np.ndarray:
        return self._state.copy()

    def read_cameras(self) -> dict[str, np.ndarray]:
        return {name: cam.read() for name, cam in self._cameras.items()}

    def read_object_positions(self) -> dict[str, np.ndarray]:
        """Each carried object's env-frame xyz == the state slice it rides (reset with the state)."""
        out = {}
        for obj, slc in self._carry.items():
            a, b = self._spec.state_slices[slc]
            out[obj] = self._state[a:a + 3].copy()  # xyz (slice is a 3-vector position)
        return out

    def apply_action(self, action_row: np.ndarray) -> None:
        row = np.asarray(action_row, dtype=np.float32)
        if row.shape != (self._spec.action_dim,):
            raise ValueError(f"action row {row.shape} != ({self._spec.action_dim},)")
        # integrate: move the held state a fraction toward the absolute commanded row, clipped sane
        self._state = np.clip(self._state + self._alpha * (row - self._state), -100.0, 100.0).astype(np.float32)


@register_robot("mock_so101")
class MockSo101Adapter(MockRobotAdapter):
    """The mock with the SO-101 spec (6 joints, front + wrist), for driving a real SO-101 policy server."""

    def __init__(self, **kwargs):
        super().__init__(spec=SO101_SPEC, **kwargs)
