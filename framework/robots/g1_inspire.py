"""`G1InspireAdapter` — the Unitree G1 + Inspire hands in Isaac Sim, wrapping `isaac/sim`.

This is a THIN wrapper over existing, working code. It reimplements nothing:

  * state   -> ``isaac/sim/common.py`` ``read_state(env)`` (common.py:123-133), 38-D env-frame.
  * action  -> ``env.step(a)`` with a 38-D row, same layout as read_state (common.py:116-120, 312-318).
  * cameras -> the ``CameraCfg`` named ``camera`` recorded in ``isaac/sim/expert.py`` (expert.py:71-73,
               100-104): 256x256 rgb, pose from CAMERA_EYE/TARGET.
  * scene   -> ``isaac/sim/scene.py`` ``scene_cfg(seed)`` + ``common.make_env`` (scene.py:12-34).

Isaac Sim modules only import inside a running Kit app, so all isaaclab/torch imports are deferred into
methods. The adapter does NOT launch Kit: the caller passes an ``env`` already built after
``AppLauncher(...).app`` (as every script under isaac/ does), the camera sensor key, and the env row index.

Camera naming: the frames key is ``"ego_view"`` so it matches GR00T's modality key with no remapping
(policy_client.py:64, g1_sort_config KEYS/video).
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from framework.registry import register_robot
from framework.robots.base import CameraSpec, EmbodimentSpec, RobotAdapter

# 38-D layout, copied from common.py read_state/action (common.py:117-133). Single source: EmbodimentSpec.
_ISAAC_SIM = Path(__file__).resolve().parents[2] / "isaac" / "sim"
_ISAAC_GROOT = Path(__file__).resolve().parents[2] / "isaac" / "groot"

G1_INSPIRE_SPEC = EmbodimentSpec(
    name="g1_inspire",
    state_dim=38,
    action_dim=38,
    action_hz=20.0,  # validate_dataset.FPS; decimation 6 * dt 1/120 = 20 Hz
    cameras=(CameraSpec(name="ego_view", height=256, width=256),),  # policy_client CAMERA_SIZE
    state_slices={"left_wrist_pos": (0, 3), "left_wrist_quat_xyzw": (3, 7),
                  "right_wrist_pos": (7, 10), "right_wrist_quat_xyzw": (10, 14),
                  "hands": (14, 38)},
    action_slices={"left_wrist_pos": (0, 3), "left_wrist_quat_xyzw": (3, 7),
                   "right_wrist_pos": (7, 10), "right_wrist_quat_xyzw": (10, 14),
                   "hands": (14, 38)},
)


@register_robot("g1_inspire")
class G1InspireAdapter(RobotAdapter):
    """Wraps one env row of an already-built Isaac Lab G1 env. Build the env with Kit running first.

    Parameters
    ----------
    env : ManagerBasedRLEnv built via ``common.make_env`` / ``scene.scene_cfg``.
    env_index : which env row this adapter drives (default 0).
    camera_key : sensor key in ``env.scene.sensors`` (default "camera", as in expert.py).
    """

    def __init__(self, env=None, env_index: int = 0, camera_key: str = "camera"):
        self._env = env
        self._i = env_index
        self._camera_key = camera_key

    @property
    def name(self) -> str:
        return "g1_inspire"

    @property
    def spec(self) -> EmbodimentSpec:
        return G1_INSPIRE_SPEC

    @staticmethod
    def build_env(seed: int, enable_camera: bool = True, viewer=None):
        """Build the Isaac env with a 256x256 ego-view camera posed as in expert.py.

        STUB BY DESIGN (see framework/README.md "Stub vs implemented"). ``scene.scene_cfg`` cannot be
        reused as-is: GR00T was trained on expert.py's scene (kinematic bins teleported per episode +
        the dataset camera, expert.py:63-73,280-281), which differs from scene.py's static bins and has
        no camera, and expert.py runs its whole script on import so that exact scene can't be imported.
        Unblocking it is a refactor of isaac/ (NOT a one-liner): lift expert.py's scene+camera build
        (lines 45-73) and the camera pose (line 100) into a function in scene.py, e.g.
        ``expert_scene_cfg(num_envs, with_camera)``, and call it from both. That edit is out of scope here
        (isaac/ is read-only), so for now construct the env in an Isaac script and pass it in.
        """
        raise NotImplementedError(
            "build_env is a stub by design: GR00T's trained scene lives in expert.py (runs its whole "
            "script on import), so it cannot be rebuilt through an import without refactoring isaac/. "
            "Construct the env in your Isaac script and pass it to G1InspireAdapter(env=...). "
            "See the build_env docstring and framework/README.md for the exact isaac/ change that finishes it."
        )

    def _require_env(self):
        if self._env is None:
            raise RuntimeError("G1InspireAdapter has no env; pass a prebuilt Isaac env (see build_env docstring).")
        for p in (str(_ISAAC_SIM), str(_ISAAC_GROOT)):
            if p not in sys.path:
                sys.path.append(p)  # deferred: these dirs only import inside a running Kit app
        return self._env

    def reset(self, seed: int | None = None) -> None:
        # Partial: delegates to env.reset(). Per-seed cube/bin placement is expert.py episode()
        # (expert.py:272-281) and is the caller's build step; `seed` is accepted but not applied here.
        self._require_env().reset()

    def read_state(self) -> np.ndarray:
        env = self._require_env()
        from common import read_state  # noqa: PLC0415 (deferred Isaac import)

        return read_state(env)[self._i].cpu().numpy().astype(np.float32)

    def read_cameras(self) -> dict[str, np.ndarray]:
        env = self._require_env()
        cam = env.scene.sensors[self._camera_key]  # expert.py:98 uses env.scene.sensors["camera"]
        rgb = cam.data.output["rgb"].torch[self._i, ..., :3].cpu().numpy().astype(np.uint8)
        return {"ego_view": rgb}

    def read_object_positions(self) -> dict[str, np.ndarray]:
        """Env-frame xyz of each ``cube_*`` rigid object (mirrors expert.py:117 cube_positions).

        UNVERIFIED on CPU: needs a running Isaac env, so it is exercised only in sim. Keys are the scene
        object names (e.g. ``cube_red``), matching ``cube_sort``'s TaskObject names.
        """
        env = self._require_env()
        out = {}
        origins = env.scene.env_origins
        for name, obj in env.scene.rigid_objects.items():
            if name.startswith("cube_"):
                xyz = (obj.data.root_pos_w.torch[self._i] - origins[self._i]).cpu().numpy().astype(np.float32)
                out[name] = xyz
        return out

    def apply_action(self, action_row: np.ndarray) -> None:
        env = self._require_env()
        import torch  # noqa: PLC0415 (deferred Isaac import)

        # shortcut: single-env only, since env.step advances every env row at once; upgrade to batch all
        # adapters' rows together when driving num_envs > 1.
        assert env.num_envs == 1, "apply_action drives one env; build the env with num_envs=1"
        a = torch.as_tensor(np.asarray(action_row, dtype=np.float32))[None].to(env.device)
        env.step(a)  # expert.py:318 applies the 38-D row with env.step
