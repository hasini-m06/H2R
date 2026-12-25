"""`GrootN16Policy` — wraps `isaac/groot/policy_client.PolicyClient` (GR00T N1.6 over ZMQ).

Thin wrapper. The 38-D<->42-D rot6d conversion, the observation builder and all validation already
live in ``policy_client.py`` (``to_observation``/``from_action``, policy_client.py:50-81); this class
just adapts our Observation/ActionChunk to its ``get_action(state38, frame, instruction)`` call
(policy_client.py:131-134), which returns the (16, 38) chunk at 20 Hz; only the first ``horizon`` (8) rows are returned.

``policy_client`` imports zmq/msgpack (and scipy via validate_dataset) at module top, so the import is
deferred into ``load()`` / ``predict()`` to keep this module importable in plain python.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

from framework.models.base import ActionChunk, Observation, PolicyAdapter
from framework.registry import register_model

_ISAAC_GROOT = Path(__file__).resolve().parents[2] / "isaac" / "groot"


@register_model("groot_n16")
class GrootN16Policy(PolicyAdapter):
    """GR00T N1.6 served by the Isaac-GR00T inference server. One request per predict()."""

    def __init__(self, host: str = "127.0.0.1", port: int = 5555, timeout_ms: int = 60000,
                 horizon: int = 8, client=None):
        self._host, self._port, self._timeout_ms = host, port, timeout_ms
        self.horizon = horizon  # execute 8 of the 16 predicted rows, as isaac/sim/record_front.py does
        self._client = client  # anything with get_action() and _request(); None -> ZMQ PolicyClient

    @property
    def name(self) -> str:
        return "groot_n16"

    def _policy_client_module(self):
        if str(_ISAAC_GROOT) not in sys.path:
            sys.path.append(str(_ISAAC_GROOT))
        import policy_client  # noqa: PLC0415 (deferred: imports zmq/msgpack/scipy)

        return policy_client

    def load(self) -> None:
        """Connect (once) and reset the server, as the evaluated sim path does before an episode."""
        if self._client is None:
            pc = self._policy_client_module()
            self._client = pc.PolicyClient(host=self._host, port=self._port, timeout_ms=self._timeout_ms)
        self._client._request("reset", {"options": None})

    def predict(self, observation: Observation) -> ActionChunk:
        if self._client is None:
            raise RuntimeError("call load() before predict()")
        frame = observation.frames["ego_view"]  # (256,256,3) uint8; to_observation validates
        chunk = self._client.get_action(observation.state, frame, observation.instruction)  # -> (16,38)
        return ActionChunk(actions=np.asarray(chunk[: self.horizon], dtype=np.float32))
