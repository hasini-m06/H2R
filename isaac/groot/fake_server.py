"""Test stand-in for the model: GR00T N1.6's own server and validators, echoing the state as the action.

Run with the N1.6 venv and PYTHONPATH=Isaac-GR00T: fake_server.py PORT [so101]
The instructions "nan" and "fail" produce broken replies for policy_client.py --self-test.
"""

import sys

import numpy as np

from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.policy.gr00t_policy import Gr00tPolicy
from gr00t.policy.policy import BasePolicy
from gr00t.policy.server_client import PolicyServer

SO101 = sys.argv[2:] == ["so101"]
if SO101:
    import so101_config  # noqa: F401  (registers new_embodiment)
else:
    import g1_sort_config  # noqa: F401  (registers new_embodiment)


class FakePolicy(BasePolicy):
    check_observation = Gr00tPolicy.check_observation
    check_action = Gr00tPolicy.check_action

    def __init__(self):
        super().__init__(strict=True)
        self.modality_configs = MODALITY_CONFIGS["new_embodiment"]

    def _get_action(self, observation, options=None):
        text = observation["language"]["annotation.human.task_description"][0][0]
        assert text != "fail", "requested failure"
        state = observation["state"]
        out = {k: np.repeat(v, 16, axis=1) for k, v in state.items() if k in self.modality_configs["action"].modality_keys}
        if SO101:
            out["single_arm"][0, :, 0] += 0.01 * np.arange(16, dtype=np.float32)  # marks the step order
            return out, {}
        out["left_grip"], out["right_grip"] = (np.repeat(state["hands"][..., i:i + 1], 16, axis=1) for i in (0, 5))
        out["left_wrist_pos"][0, :, 0] += np.arange(16, dtype=np.float32)  # marks the step order
        if text == "nan":
            out["left_wrist_pos"][0, 5, 1] = np.nan
        return out, {}

    def get_modality_config(self):
        return self.modality_configs

    def reset(self, options=None):
        return {}


if __name__ == "__main__":
    PolicyServer(FakePolicy(), host="127.0.0.1", port=int(sys.argv[1])).run()
