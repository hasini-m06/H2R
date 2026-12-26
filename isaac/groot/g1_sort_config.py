"""new_embodiment modality config for G1 + Inspire sort3 (DATA_CONTRACT.md section 5)."""

from gr00t.configs.data.embodiment_configs import register_modality_config
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.types import ActionConfig, ActionFormat, ActionRepresentation, ActionType, ModalityConfig

STATE_KEYS = ["left_wrist_pos", "left_wrist_rot", "right_wrist_pos", "right_wrist_rot", "hands"]
ACTION_KEYS = ["left_wrist_pos", "right_wrist_pos", "left_grip", "right_grip"]


def action(rep):
    return ActionConfig(rep=rep, type=ActionType.NON_EEF, format=ActionFormat.DEFAULT)


# wrist moves relative to the measured wrist: a range of centimetres, so the same model error is centimetres smaller
MOVE, GRIP = action(ActionRepresentation.RELATIVE), action(ActionRepresentation.ABSOLUTE)

g1_inspire_sort3 = {
    "video": ModalityConfig(delta_indices=[0], modality_keys=["ego_view"]),
    "state": ModalityConfig(delta_indices=[0], modality_keys=STATE_KEYS, sin_cos_embedding_keys=["hands"]),
    "action": ModalityConfig(delta_indices=list(range(16)), modality_keys=ACTION_KEYS, action_configs=[MOVE, MOVE, GRIP, GRIP]),
    "language": ModalityConfig(delta_indices=[0], modality_keys=["annotation.human.task_description"]),
}
register_modality_config(g1_inspire_sort3, embodiment_tag=EmbodimentTag.NEW_EMBODIMENT)


def self_test():
    """Our wrist moves through GR00T's own normaliser and back, against a reference the state gives."""
    import numpy as np
    from gr00t.data.state_action.state_action_processor import StateActionProcessor

    rng, dims = np.random.default_rng(0), {"left_wrist_pos": 3, "right_wrist_pos": 3, "left_grip": 1, "right_grip": 1}
    state = {k: rng.normal(size=(1, {"hands": 24}.get(k, 6 if k.endswith("rot") else 3))) for k in STATE_KEYS}
    act = {k: rng.uniform(0, 1, (16, d)) for k, d in dims.items()}

    def stats(lo, hi, shape):
        return {n: np.full(shape, v).tolist() for n, v in
                (("min", lo), ("max", hi), ("q01", lo), ("q99", hi), ("mean", (lo + hi) / 2), ("std", 1.0))}

    tag = EmbodimentTag.NEW_EMBODIMENT.value
    both = {"state": {k: stats(-9.0, 9.0, v.shape[1]) for k, v in state.items()},
            "action": {k: stats(-9.0, 9.0, d) for k, d in dims.items()},
            "relative_action": {k: stats(-5.0, 5.0, (16, 3)) for k in ACTION_KEYS[:2]}}
    p = StateActionProcessor(modality_configs={tag: g1_inspire_sort3}, statistics={tag: both}, use_relative_action=True)
    coded = p.apply_action({k: v.copy() for k, v in act.items()}, tag, state=state)
    want = (act["left_wrist_pos"] - state["left_wrist_pos"]) / 5
    assert np.allclose(coded["left_wrist_pos"], want, atol=1e-6), "wrist is not relative to the measured wrist"
    back = p.unapply_action(coded, tag, state=state)
    for k in ACTION_KEYS:
        assert np.allclose(back[k], act[k], atol=1e-5), k
    print("self-test OK")


def trim_stats(dataset):
    """Write the dataset's GR00T statistics, with q01/q99 as the bounds of the relative wrist moves. A few fast returns
    to idle stretch min/max to 2-5 times that; GR00T's use_percentiles does not reach relative keys."""
    import json
    from pathlib import Path

    from gr00t.data.stats import main

    main(dataset, EmbodimentTag.NEW_EMBODIMENT)
    path = Path(dataset) / "meta/relative_stats.json"
    stats = json.loads(path.read_text())
    for s in stats.values():
        s["min"], s["max"] = s["q01"], s["q99"]
    path.write_text(json.dumps(stats, indent=4))
    print("bounds of the first relative step:", {k: (s["min"][0], s["max"][0]) for k, s in stats.items()})


def same_actions(checkpoint):
    import json
    from pathlib import Path

    saved = json.loads((Path(checkpoint) / "processor_config.json").read_text())["processor_kwargs"]["modality_configs"]
    saved = saved["new_embodiment"]["action"]
    want = [(k, c.rep.name) for k, c in zip(ACTION_KEYS, g1_inspire_sort3["action"].action_configs)]
    return [(k, c["rep"]) for k, c in zip(saved["modality_keys"], saved["action_configs"])] == want


if __name__ == "__main__":
    import sys

    if sys.argv[1:] == ["--self-test"]:
        self_test()
    elif sys.argv[1:2] == ["--trim-stats"] and len(sys.argv) == 3:
        trim_stats(sys.argv[2])
    elif sys.argv[1:2] == ["--same-actions"] and len(sys.argv) == 3:
        sys.exit(not same_actions(sys.argv[2]))
    else:
        sys.exit(__doc__)
