"""`ScriptedReach` — a TEST-ONLY policy that drives one state slice to a fixed target.

This is NOT a learned policy and NOT registered (so it never appears in ``list_models()``; the selftest
asserts the registered set). Its only job is to exercise the success path end-to-end on CPU: paired with
``MockRobotAdapter`` (which "carries" a synthetic object at a state slice), it steers that object into a
target zone so a TaskSpec success predicate can fire in the live loop with no GPU, model or Isaac.

Each row is the current state with the ``slice`` columns overwritten by ``target``; ``MockRobotAdapter``
then integrates the held state a fraction toward that row, so the object converges on the target.
"""

from __future__ import annotations

import numpy as np

from framework.models.base import ActionChunk, Observation, PolicyAdapter


class ScriptedReach(PolicyAdapter):
    """TEST policy: hold the state but command one slice toward ``target``. No GPU, no model, no network."""

    def __init__(self, target: np.ndarray, slice_: tuple[int, int] = (0, 3), horizon: int = 16):
        self._target = np.asarray(target, dtype=np.float32)
        self._slice = slice_
        self._horizon = horizon

    @property
    def name(self) -> str:
        return "scripted_reach"

    def load(self) -> None:
        pass

    def predict(self, observation: Observation) -> ActionChunk:
        state = np.asarray(observation.state, dtype=np.float32)
        row = state.copy()
        a, b = self._slice
        row[a:b] = self._target
        return ActionChunk(actions=np.tile(row, (self._horizon, 1)))
