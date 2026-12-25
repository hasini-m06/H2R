"""A robot- and model-agnostic pick-and-place framework around the CODE RED G1/GR00T pipeline.

Three extension points, each discoverable by name via ``framework.registry``:
  * robots  (RobotAdapter)  -- an embodiment in a sim or on hardware
  * models  (PolicyAdapter) -- any vision-language-action policy
  * tasks   (TaskSpec)      -- what to do and how to score it

Importing this package registers the bundled concrete classes. All heavy/Isaac imports inside those
modules are deferred, so ``import framework`` works in plain python with only numpy present.
"""

from __future__ import annotations

from framework import registry  # noqa: F401

# Import concrete implementations so they self-register. Each keeps Isaac/torch/zmq imports deferred.
from framework.models import groot_n16, groot_so101, mock, scripted_pickplace  # noqa: F401
from framework.robots import g1_inspire, so101  # noqa: F401
from framework.tasks import cube_sort, so101_pickplace  # noqa: F401

__all__ = ["registry"]
