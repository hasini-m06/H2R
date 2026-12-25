"""`GrootSO101Policy`: the trained SO-101 GR00T model behind a policy server (same wire use as so101_eval.py).

The framework side is radians. ``units`` is what the served model was TRAINED in; "deg" requires the training
``dataset`` dir, whose recorded unit is checked, because a radian model served as degrees cannot be detected.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from framework.models.base import ActionChunk, Observation, PolicyAdapter
from framework.registry import register_model

_ISAAC_GROOT = Path(__file__).resolve().parents[2] / "isaac" / "groot"
sys.path.append(str(_ISAAC_GROOT))
from so101_units import check_units, from_rad, to_rad  # noqa: E402  (numpy only)

LANGUAGE_KEY = "annotation.human.task_description"
CAMERAS = ["front", "wrist"]


@register_model("groot_so101")
class GrootSO101Policy(PolicyAdapter):
    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_ms: int = 60000, units: str = "rad",
                 dataset: str | None = None, horizon: int = 8, client=None):
        if dataset:
            check_units(dataset, units)
        elif units != "rad":
            raise ValueError("units='deg' needs dataset=<training dataset dir>")
        self._host, self._port, self._timeout_ms = host, port, timeout_ms
        self.units, self.horizon = units, horizon  # execute 8 of the 16 predicted rows, as so101_eval.py does
        self._client = client  # anything with _request(endpoint, data); None -> ZMQ PolicyClient

    @property
    def name(self) -> str:
        return "groot_so101"

    def _connect(self):
        from policy_client import PolicyClient, zmq  # noqa: PLC0415 (deferred: zmq/msgpack)

        class Client(PolicyClient):
            def __init__(c):  # PolicyClient's own init only accepts the G1 checkpoint
                c.address, c.timeout_ms = f"tcp://{self._host}:{self._port}", self._timeout_ms
                c.context = zmq.Context()

        return Client()

    def load(self) -> None:
        """Connect (once), refuse a server that is not serving an SO-101 checkpoint, reset it."""
        if self._client is None:
            self._client = self._connect()
        keys = self._client._request("get_modality_config")["video"]["modality_keys"]
        if keys != CAMERAS:
            raise RuntimeError(f"server is not serving an SO-101 checkpoint: video keys {keys}")
        self._client._request("reset", {"options": None})

    def predict(self, observation: Observation) -> ActionChunk:
        if self._client is None:
            raise RuntimeError("call load() before predict()")
        video = {}
        for cam in CAMERAS:
            frame = observation.frames[cam]
            if frame.shape != (480, 640, 3) or frame.dtype != np.uint8:
                raise ValueError(f"{cam} frame must be uint8 (480,640,3), got {frame.dtype} {frame.shape}")
            video[cam] = frame[None, None]
        state = from_rad(observation.state, self.units)
        data = {"video": video,
                "state": {"single_arm": state[None, None, :5], "gripper": state[None, None, 5:]},
                "language": {LANGUAGE_KEY: [[observation.instruction]]}}
        action, _info = self._client._request("get_action", {"observation": data, "options": None})
        chunk = np.concatenate([action["single_arm"][0], action["gripper"][0]], axis=1)
        if chunk.ndim != 2 or chunk.shape[1] != 6 or not np.isfinite(chunk).all():
            raise ValueError(f"bad action from server: {chunk.shape}")
        return ActionChunk(actions=to_rad(chunk[: self.horizon], self.units))
