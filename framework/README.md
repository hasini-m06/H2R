# framework — any robot, any VLA model, any pick-and-place task

A thin, GPU-free skeleton that wraps the existing CODE RED G1/GR00T pipeline (`isaac/`) behind three
swappable interfaces, so a different robot, a different vision-language-action model, or a different
pick-and-place task can be dropped in by name — in sim today, from a live camera later.

Nothing under `isaac/` or `studio/` is modified. These packages only *import* and *delegate to* that code,
and all Isaac/torch/zmq imports are deferred into methods, so every file here imports with plain `python`
(numpy only) — no Kit app, no GPU.

## The three extension points

| Interface | File | Role |
|-----------|------|------|
| `RobotAdapter` | `robots/base.py` | an embodiment: read state + cameras, apply action rows |
| `PolicyAdapter` | `models/base.py` | a policy: `Observation` -> `ActionChunk` |
| `TaskSpec` | `tasks/base.py` | objects, target zones, instructions, success predicate |

Shared dataclasses (`Observation`, `ActionChunk`, `EmbodimentSpec`, `CameraSpec`) live in
`runtime/types.py`. Implementations register themselves by name in `registry.py` (imported via
`framework/__init__.py`); look them up with `get_robot/get_model/get_task`. `runtime/live.py` defines the
`LiveController` that ties one of each together and drives the closed loop (apply all chunk rows open-loop
at the robot's rate, then re-query).

## Interface -> existing code it wraps

| Framework piece | Wraps / anchored to | Key lines |
|-----------------|---------------------|-----------|
| 38-D state/action layout, 20 Hz, slices | `isaac/sim/common.py` `read_state`/`action` | common.py:116-133 |
| `G1InspireAdapter.read_state` | `common.read_state(env)[i]` | common.py:123 |
| `G1InspireAdapter.apply_action` | `env.step(row)` | expert.py:318 |
| `G1InspireAdapter.read_cameras` | `env.scene.sensors["camera"]`, 256x256 rgb | expert.py:71-73,98-104 |
| `GrootN16Policy` | `isaac/groot/policy_client.PolicyClient.get_action` | policy_client.py:131-134 |
| 42-D rot6d `STATE_SLICES`, 8-value `ACTION_SLICES`, `pack42` (model space) | `isaac/groot/validate_dataset.py` | validate_dataset.py:18-42 |
| `cube_sort` layout | `isaac/sim/layouts.json` (read directly) | scene.py:12-34 |
| `cube_sort` success predicate | `expert.py` `correct()` sort branch | expert.py:130 |
| camera/instruction constants | `policy_client.py` / `expert.py` | policy_client.py:44-46 |

## Add a new robot (10 lines)

```python
from framework.robots.base import RobotAdapter, EmbodimentSpec, CameraSpec
from framework.registry import register_robot

@register_robot("my_arm")
class MyArm(RobotAdapter):
    @property
    def name(self): return "my_arm"
    @property
    def spec(self): return EmbodimentSpec("my_arm", state_dim=7, action_dim=7, action_hz=10.0,
                                          cameras=(CameraSpec("ego_view", 256, 256),),
                                          state_slices={"joints": (0, 7)}, action_slices={"joints": (0, 7)})
    def reset(self, seed=None): ...
    def read_state(self): ...        # -> (7,) float32
    def read_cameras(self): ...      # -> {"ego_view": (256,256,3) uint8}
    def apply_action(self, row): ... # one (7,) row
```
Then import the module (or add it to `framework/__init__.py`) so it registers.

## Add a new model (10 lines)

```python
from framework.models.base import PolicyAdapter, Observation, ActionChunk
from framework.registry import register_model
import numpy as np

@register_model("my_vla")
class MyVLA(PolicyAdapter):
    @property
    def name(self): return "my_vla"
    def load(self): self.net = ...                 # load weights / connect
    def predict(self, obs: Observation) -> ActionChunk:
        rows = self.net(obs.state, obs.frames["ego_view"], obs.instruction)  # (horizon, action_dim)
        return ActionChunk(np.asarray(rows, np.float32))
```

## Success detection (object positions + stop-on-success)

Tasks carry a `success(object_positions, target_zones)` predicate, but a robot has to report where the
objects are for it to be evaluated in the loop.

- `RobotAdapter.read_object_positions() -> {name: (3,) float32 xyz}` is an **optional** method (default
  raises `NotImplementedError`). `MockRobotAdapter` implements it: each synthetic object is "held" at a
  named state slice (default `{"cube_red": "left_wrist_pos"}`), so it tracks the wrist the policy drives
  and resets with the state. `G1InspireAdapter.read_object_positions` reads every `cube_*` rigid object
  (mirrors `expert.py` `cube_positions`, expert.py:117) — **unverified** here, it needs a running env.
- `LiveController.run(..., stop_on_success=False)` is backward-compatible: with the flag off, nothing
  changes. With it **on**, after each chunk it builds `(N,3)` positions (in `task.objects` order) and
  `(N,2)` target zones and stops the moment `all(task.success(...))`, setting `self.succeeded`. It is
  fail-loud: if the robot can't report an object the task needs, it raises `ValueError` rather than
  silently never stopping.
- `models/scripted.py` `ScriptedReach` is a **TEST-ONLY** policy (not registered, absent from
  `list_models()`): it commands one state slice toward a fixed target so a success can actually fire on
  CPU. `test_success.py` uses it to drive the mock cube into `bin_red` and stop early, with a hold-policy
  negative control.

## Stub vs implemented

- **Implemented (delegate to real code):** `G1InspireAdapter.read_state/read_cameras`
  (wrap `common.read_state`/the camera sensor; any `env_index`), `GrootN16Policy.load/predict`
  (wrap `PolicyClient`), `MockPolicy` (hold chunk), `MockRobotAdapter.read_object_positions`,
  `cube_sort` TaskSpec + success predicate, `LiveController.observe/step/run` (incl. `stop_on_success`),
  the registry, all dataclasses.
- **Partial:**
  - `G1InspireAdapter.apply_action` — wraps `env.step`, but `env.step` advances *every* env row, so it
    asserts `num_envs == 1`. Batch all adapters' rows together to drive `num_envs > 1`.
  - `G1InspireAdapter.reset` — calls `env.reset()`; per-seed cube/bin placement (expert.py `episode()`,
    lines 272-281) is the caller's build step and is not applied from `seed`.
- **Stub (raise `NotImplementedError`, by design):**
  - `G1InspireAdapter.build_env` — not merely a missing camera: GR00T was trained on `expert.py`'s exact
    scene (kinematic `RigidObjectCfg` bins teleported per episode, expert.py:63-70,280-281, plus the
    dataset camera at expert.py:71-73,100), which differs from `scene.py`'s static `AssetBaseCfg` bins and
    table and has no camera. `expert.py` also runs its whole script on import, so that scene cannot be
    reused through an import. Building from `scene.scene_cfg` would give the model a *different* scene, so
    this is left a stub on purpose.

    **The exact isaac/ change that would finish it** (out of scope here — `isaac/` is read-only, and it is
    NOT a one-liner): lift `expert.py`'s scene + camera build (expert.py:45-73) and the camera pose
    (expert.py:100) into a function in `scene.py`, e.g. `expert_scene_cfg(num_envs, with_camera)`, and call
    it from both `expert.py` and a new importable `build_g1_env()`. Then `build_env` can delegate to it
    (all Isaac imports deferred). Until then, construct the env in an Isaac script and pass it to
    `G1InspireAdapter(env=...)`.

## SO-101

Robot `so101` (or `mock_so101`), model `groot_so101`, task `so101_pickplace`. Framework units are radians; a model
trained in degrees needs `units="deg"` and its `dataset` dir. Assist: `models/assisted_so101.py` (retract to the
start pose and retry; it does not pick by itself).

    conda run -n gr00t python framework/demo_live.py --robot mock_so101 --model groot_so101 --task so101_pickplace --port 5555
    python isaac/groot/so101_live.py        # isaac62 with GROOT_PYLIBS=data/so101/pylibs, sim; never run yet

Real arm: add a `RobotAdapter` with `SO101_SPEC` (or its own spec) and convert to radians inside it.
