"""`So101Adapter`: the SO-101 follower (5 arm joints + gripper) in the Isaac Lab pick-and-place env.

State and action rows are 6 absolute joint values in RADIANS (the sim's unit), 30 Hz, cameras ``front`` and
``wrist``. Build the env as ``isaac/groot/so101_eval.py`` does (joint-position actions, ``success`` and the
``success``, ``time_out`` and ``cube_dropped`` terminations set to None, or it auto-resets mid-loop).

Real hardware: write another RobotAdapter with this same spec. The framework stays in radians, so a LeRobot
driver converts degrees inside its adapter with ``so101_units.to_rad`` / ``from_rad``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from framework.registry import register_robot
from framework.robots.base import CameraSpec, EmbodimentSpec, RobotAdapter

sys.path.append(str(Path(__file__).resolve().parents[2] / "isaac" / "groot"))
from so101_units import LOWER, UPPER, to_rad  # noqa: E402  (numpy only)

_SLICES = {"single_arm": (0, 5), "gripper": (5, 6)}
SO101_SPEC = EmbodimentSpec(
    name="so101", state_dim=6, action_dim=6, action_hz=30.0,  # pickplace_env_cfg: dt 1/120 x decimation 4
    cameras=(CameraSpec("front", 480, 640), CameraSpec("wrist", 480, 640)),
    state_slices=_SLICES, action_slices=_SLICES,
)


@register_robot("so101")
class So101Adapter(RobotAdapter):
    """One env row of an already-built env. UNVERIFIED in sim: tested only against a fake env."""

    def __init__(self, env=None):
        self._env = env
        self._obs = None

    @property
    def name(self) -> str:
        return "so101"

    @property
    def spec(self) -> EmbodimentSpec:
        return SO101_SPEC

    def _require_env(self):
        if self._env is None:
            raise RuntimeError("So101Adapter has no env; build one as isaac/groot/so101_live.py does")
        # shortcut: single env only, env.step advances every row at once
        assert self._env.num_envs == 1, "build the env with num_envs=1"
        return self._env

    def reset(self, seed: int | None = None) -> None:
        self._obs, _ = self._require_env().reset()

    def _policy_obs(self, key: str) -> np.ndarray:
        if self._obs is None:
            raise RuntimeError("call reset() before reading")
        return self._obs["policy"][key][0].cpu().numpy()

    def read_state(self) -> np.ndarray:
        return self._policy_obs("joint_pos").astype(np.float32)

    def read_cameras(self) -> dict[str, np.ndarray]:
        return {c: self._policy_obs(c).astype(np.uint8) for c in ("front", "wrist")}

    def read_object_positions(self) -> dict[str, np.ndarray]:
        return {"cube_red": self._policy_obs("cube_pos").astype(np.float32)}

    def apply_action(self, action_row: np.ndarray) -> None:
        env = self._require_env()
        import torch  # noqa: PLC0415 (deferred)

        row = np.clip(to_rad(action_row, "rad"), LOWER, UPPER).astype(np.float32)  # raises on NaN / wrong unit
        if row.shape != (6,):
            raise ValueError(f"action row {row.shape} != (6,)")
        self._obs, *_ = env.step(torch.from_numpy(row[None]).to(env.device))
