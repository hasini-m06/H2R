"""GPU-free, Isaac-free self-test. Run: python framework/selftest.py (needs only numpy).

Proves the interfaces import, the registry works, an Observation of the right shapes flows through
MockPolicy, and that no Isaac/torch/zmq module was dragged in by importing the framework.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # so `import framework` works when run directly

import numpy as np

import framework  # noqa: F401  (registers the bundled implementations)
from framework.models.base import ActionChunk
from framework.registry import get_model, get_robot, get_task, list_models, list_robots, list_tasks
from framework.robots.g1_inspire import G1_INSPIRE_SPEC
from framework.runtime.types import Observation


def main() -> None:
    # 1. Deferred imports really are deferred: importing framework must not load Isaac/torch/zmq.
    for mod in ("isaaclab", "torch", "zmq"):
        assert mod not in sys.modules, f"{mod} was imported at framework import time"
    print("PASS no isaaclab/torch/zmq imported by `import framework`")

    # 2. Registry lookups.
    assert list_robots() == ["g1_inspire", "so101"], list_robots()
    assert "mock" in list_models() and "groot_n16" in list_models(), list_models()
    assert "scripted_pickplace" in list_models(), list_models()
    assert list_tasks() == ["cube_sort", "so101_pickplace"], list_tasks()
    assert "groot_so101" in list_models(), list_models()
    assert get_robot("g1_inspire").__name__ == "G1InspireAdapter"
    assert get_model("groot_n16").__name__ == "GrootN16Policy"
    task = get_task("cube_sort")
    assert task.name == "cube_sort" and len(task.objects) == 3 and len(task.targets) == 3
    print("PASS registry: robots", list_robots(), "models", list_models(), "tasks", list_tasks())

    # 3. Spec slices tile the action/state dims exactly.
    spec = G1_INSPIRE_SPEC
    for which, slices, dim in (("state", spec.state_slices, spec.state_dim),
                               ("action", spec.action_slices, spec.action_dim)):
        covered = np.zeros(dim, dtype=int)
        for a, b in slices.values():
            covered[a:b] += 1
        assert (covered == 1).all(), f"{which} slices do not tile 0..{dim}: {slices}"
    assert spec.state_dim == 38 and spec.action_dim == 38 and spec.action_hz == 20.0
    print("PASS EmbodimentSpec: 38-D state/action tiled, 20 Hz, camera", spec.cameras[0].shape)

    # 4. Task success predicate ports expert.py:130.
    bins = np.array([t.xy for t in task.targets], dtype=np.float32)
    good = np.column_stack([bins, np.full(3, 1.01, dtype=np.float32)])  # inside bins, in floor-height band
    assert task.success(good, bins) == [True, True, True]
    far = good.copy()
    far[0, 0] += 1.0
    assert task.success(far, bins) == [False, True, True]
    print("PASS cube_sort success predicate")

    # 5. Observation of the right shapes flows through MockPolicy -> (16, 38) hold chunk.
    rng = np.random.default_rng(0)
    state = rng.standard_normal(38).astype(np.float32)
    obs = Observation(state=state,
                      frames={"ego_view": np.zeros((256, 256, 3), np.uint8)},
                      instruction=task.instructions["sort"])
    policy = get_model("mock")()
    policy.load()
    chunk = policy.predict(obs)
    assert isinstance(chunk, ActionChunk)
    assert chunk.actions.shape == (16, 38) and chunk.actions.dtype == np.float32
    assert np.allclose(chunk.actions, state), "mock should hold the current state"
    print("PASS MockPolicy hold chunk", chunk.actions.shape)

    # 6. The constants cube_sort copied are still in sync with the sim source files (text check).
    from framework.tasks import cube_sort as cs

    root = Path(__file__).resolve().parents[1] / "isaac"
    scene_txt = (root / "sim" / "scene.py").read_text()
    expert_txt = (root / "sim" / "expert.py").read_text()
    client_txt = (root / "groot" / "policy_client.py").read_text()
    layouts = json.loads((root / "sim" / "layouts.json").read_text())
    assert "TOP = 0.98" in scene_txt, "TOP drifted from scene.py"
    assert 'ORDER = ("red", "blue", "yellow")' in expert_txt, "ORDER drifted from expert.py"
    for text in cs.INSTRUCTIONS.values():
        assert f'"{text}"' in expert_txt and f'"{text}"' in client_txt, f"instruction drifted: {text}"
    assert cs.CUBE == layouts["cube"], "CUBE drifted from layouts.json"
    assert cs.BIN_INNER == layouts["bin"]["inner"] and cs.BIN_FLOOR == layouts["bin"]["floor"]
    print("PASS cube_sort constants match scene.py/expert.py/policy_client.py/layouts.json")

    from framework.tasks import so101_pickplace as so

    assert f'TASK = "{so.INSTRUCTION}"' in (root / "groot" / "so101_to_lerobot.py").read_text(), "SO-101 task drifted"
    print("PASS so101_pickplace instruction matches so101_to_lerobot.py")

    print("self-test OK")


if __name__ == "__main__":
    main()
