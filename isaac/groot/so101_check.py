"""Write stats.json / relative_stats.json for SO-101 LeRobot splits and load one episode with GR00T's own loader.

gr00t env:  python so101_check.py DATASET_DIR [DATASET_DIR ...]
"""

import sys

import so101_config  # noqa: F401  (registers NEW_EMBODIMENT)
from gr00t.configs.data.embodiment_configs import MODALITY_CONFIGS
from gr00t.data.dataset.lerobot_episode_loader import LeRobotEpisodeLoader
from gr00t.data.embodiment_tags import EmbodimentTag
from gr00t.data.stats import generate_rel_stats, generate_stats

for path in sys.argv[1:]:
    generate_stats(path)
    generate_rel_stats(path, EmbodimentTag.NEW_EMBODIMENT)
    loader = LeRobotEpisodeLoader(path, MODALITY_CONFIGS[EmbodimentTag.NEW_EMBODIMENT.value])
    episode = loader[len(loader) - 1]
    n = len(episode)
    for key, dim in (("single_arm", 5), ("gripper", 1)):
        for kind in ("state", "action"):
            assert episode[f"{kind}.{key}"].iloc[0].shape == (dim,), (kind, key)
    for cam in ("front", "wrist"):
        assert episode[f"video.{cam}"].iloc[n - 1].shape == (480, 640, 3), cam
    stats = loader.get_dataset_statistics()
    assert set(stats["action"]) == {"single_arm", "gripper"} and "relative_action" in stats
    print(f"LOAD OK {path}: {len(loader)} episodes, last one {n} steps, task "
          f"{episode['language.annotation.human.task_description'].iloc[0]!r}")
