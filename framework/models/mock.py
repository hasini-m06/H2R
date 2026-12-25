"""`MockPolicy` — a GPU-free, model-free policy for wiring up and testing the runtime.

It returns a "hold" chunk: every row equals the current state. Because state and action share the same
absolute env-frame layout (common.py read_state/action), holding is a valid, non-degenerate action — a
zero row would have zero quaternions and ``from_action`` rejects degenerate rot6d (policy_client.py:78-80).
"""

from __future__ import annotations

import numpy as np

from framework.models.base import ActionChunk, Observation, PolicyAdapter
from framework.registry import register_model


@register_model("mock")
class MockPolicy(PolicyAdapter):
    """Repeats the current state for ``horizon`` rows. No GPU, no model, no network."""

    def __init__(self, horizon: int = 16):
        self._horizon = horizon

    @property
    def name(self) -> str:
        return "mock"

    def load(self) -> None:
        pass

    def predict(self, observation: Observation) -> ActionChunk:
        state = np.asarray(observation.state, dtype=np.float32)
        return ActionChunk(actions=np.tile(state, (self._horizon, 1)))
