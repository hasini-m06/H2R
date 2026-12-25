# Model card: G1 H2R-Sort (GR00T N1.6 post-trained)

**Status: not trained yet.** This card lists what will be filled in. No checkpoint is published.

| Field | Value |
|---|---|
| Base model | GR00T N1.6 (`versions.toml` → `[groot]`) |
| Embodiment | `new_embodiment`: Unitree G1 + Inspire hands, config `isaac/groot/g1_sort_config.py` |
| Inputs | camera `observation.images.ego_view`, 42-D proprioception; no simulator state |
| Outputs | 42-D action chunk (two wrists xyz + rot6d, 24 hand joints) |
| Training data | `docs/DATASET_CARD.md`, planned release |
| Recipe | `isaac/groot/train.sh` (or `train_lowmem.py`) |
| Compute | not measured |
| Training log | to be linked (loss curve, parameter updates) |
| Evaluation | `docs/EVALUATION.md`: 30 held-out episodes, ablation vs base and vs no-human-data |
| Results | not measured |
| Limits | simulation only; the 24 independent sim hand joints are not the real Inspire actuator set |
