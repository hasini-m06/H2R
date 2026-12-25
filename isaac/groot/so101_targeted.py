"""MimicGen --external_callback: generate wide-task demos around the positions the last evaluation failed at.

env: SO101_TARGETS (JSON list of cube [x, y]), SO101_GEN_SEED (without a new one every run repeats the same demos).
"""

import json
import os
import random

SPREAD = 0.015  # [m] half width of the box around each failed position


def box(targets, rng=random):
    """pose_range x/y of a small box around one of the failed positions."""
    x, y = rng.choice(targets)
    return {"x": (x - SPREAD, x + SPREAD), "y": (y - SPREAD, y + SPREAD)}


def cube_near_failures(env, env_ids, targets, pose_range, asset_cfgs):
    from isaaclab_tasks.contrib.stack.mdp import stack_events

    for env_id in env_ids.tolist():
        stack_events.randomize_object_pose(env, env_ids.new_tensor([env_id]), asset_cfgs,
                                           pose_range={**pose_range, **box(targets)})


def register():
    from pathlib import Path

    import so101_pickplace  # noqa: F401
    from so101_pickplace.wide_env_cfg import SO101PickPlaceWideMimicEnvCfg as Cfg

    targets = json.loads(Path(os.environ["SO101_TARGETS"]).read_text())
    seed, init = int(os.environ["SO101_GEN_SEED"]), Cfg.__post_init__

    def __post_init__(self):
        init(self)
        self.datagen_config.seed = seed
        term = self.events.randomize_cube_pose
        term.func, term.params = cube_near_failures, {**term.params, "targets": targets}

    Cfg.__post_init__ = __post_init__
