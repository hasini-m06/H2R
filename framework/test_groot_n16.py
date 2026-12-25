"""GrootN16Policy against a fake client: what the live loop sends and executes (no server, no GPU)."""
import numpy as np

from framework.models.groot_n16 import GrootN16Policy
from framework.runtime.types import Observation


class Client:
    def __init__(self):
        self.sent = []

    def _request(self, endpoint, data=None):
        self.sent.append(endpoint)

    def get_action(self, state38, frame, instruction):
        return np.tile(np.arange(16, dtype=np.float32)[:, None], (1, 38))


def test_resets_on_every_load_and_returns_only_the_executed_rows():
    client = Client()
    policy = GrootN16Policy(client=client)
    policy.load()
    policy.load()  # LiveController.run loads once per episode
    assert client.sent == ["reset", "reset"]
    obs = Observation(np.zeros(38), {"ego_view": np.zeros((256, 256, 3), np.uint8)}, "x")
    actions = policy.predict(obs).actions
    assert actions.shape == (8, 38) and np.array_equal(actions[:, 0], np.arange(8))
