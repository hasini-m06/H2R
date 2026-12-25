"""The model extension point: a `PolicyAdapter` wraps any vision-language-action policy.

To add a model, subclass `PolicyAdapter`, implement `load()` and `predict()`, and register it with
`@register_model("name")`. The runtime hands the policy an `Observation` and expects an `ActionChunk`
whose rows match the robot's action layout and rate.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

# Re-exported so model code imports its I/O types from one place.
from framework.runtime.types import ActionChunk, Observation

__all__ = ["PolicyAdapter", "Observation", "ActionChunk"]


class PolicyAdapter(ABC):
    """Uniform handle on a policy. Maps one Observation to one ActionChunk (horizon, action_dim)."""

    @property
    @abstractmethod
    def name(self) -> str:
        """Short id used by the registry, e.g. ``"groot_n16"``."""

    @abstractmethod
    def load(self) -> None:
        """Connect to / load the model. Separate from __init__ so construction is cheap and GPU-free."""

    @abstractmethod
    def predict(self, observation: Observation) -> ActionChunk:
        """Return an ActionChunk of absolute action rows for the given observation."""
