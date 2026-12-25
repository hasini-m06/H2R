"""launch_finetune.py with two changes for a 16 GB card, without editing Isaac-GR00T:
tune_top_llm_layers=0 and the frozen DiT cast to bf16. Takes the same CLI arguments.

GROOT_OVERRIDE_STATS=1: when continuing from a fine-tuned checkpoint on new data, replace its normalization
statistics with the new dataset's. GR00T otherwise keeps the old ones and clips anything outside them.
"""

import os
import runpy
import sys
from pathlib import Path

import torch

from gr00t.model.gr00t_n1d6.gr00t_n1d6 import Gr00tN1d6
from gr00t.model.gr00t_n1d6.setup import Gr00tN1d6Pipeline

# GROOT_REPO overrides the Isaac-GR00T checkout; default is ../robotics/Isaac-GR00T next to this project's parent.
GROOT_REPO = Path(os.environ.get("GROOT_REPO", Path(__file__).resolve().parents[2] / "robotics/Isaac-GR00T"))
LAUNCHER = GROOT_REPO / "gr00t/experiment/launch_finetune.py"


def patch():
    init, create = Gr00tN1d6.__init__, Gr00tN1d6Pipeline._create_model

    def __init__(self, config, *args, **kwargs):
        config.tune_top_llm_layers = 0  # the checkpoint says 4; no CLI flag exists
        init(self, config, *args, **kwargs)

    def _create_model(self):
        model = create(self)
        dit = model.action_head.model
        trainable = [n for n, p in model.backbone.named_parameters() if p.requires_grad]
        trainable += [n for n, p in dit.named_parameters() if p.requires_grad]
        if trainable:
            raise RuntimeError(f"backbone and DiT must be frozen (pass --no-tune-diffusion-model): {trainable[:3]}")
        dit.to(torch.bfloat16)  # lossless: the checkpoint stores bf16
        blocks = int(os.environ.get("GROOT_DIT_BLOCKS", "0"))
        if blocks:  # fp32 master weights: bf16 would round small Adam updates away; serving casts back to bf16
            tail = dit.transformer_blocks[-blocks:]
            tail.float().requires_grad_(True)
            print(f"training the last {blocks} DiT blocks")
        print("DiT cast to bf16; trainable parameters:",
              f"{sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
        return model

    Gr00tN1d6.__init__, Gr00tN1d6Pipeline._create_model = __init__, _create_model

    if os.environ.get("GROOT_OVERRIDE_STATS") == "1":
        dataset = Gr00tN1d6Pipeline._create_dataset

        def _create_dataset(self, save_cfg_dir):
            self.config.data.override_pretraining_statistics = True
            return dataset(self, save_cfg_dir)

        Gr00tN1d6Pipeline._create_dataset = _create_dataset


if __name__ == "__main__":
    if not LAUNCHER.is_file():
        sys.exit(f"train_lowmem: launch_finetune.py not found: {LAUNCHER}\nSet GROOT_REPO to your Isaac-GR00T checkout.")
    patch()
    sys.argv[0] = str(LAUNCHER)
    runpy.run_path(str(LAUNCHER), run_name="__main__")
