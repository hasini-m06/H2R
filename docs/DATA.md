# Data & artifacts manifest

What is committed to git, and what is kept outside it (too large or regenerable).

## In git
- `docs/videos/<robot>/` — demo videos, per robot.
- `docs/evidence/<robot>/` — logs, charts, sample frames for every run (passed and failed).
- All code: `framework/`, `isaac/`, `studio/`.

## NOT in git (gitignored — big and/or regenerable)
Everything below lives in the **workspace** dir `code-red-vortex/robotics/` (created by the
install scripts; see the repo README). It is gitignored. During development it also exists at
`~/robotics/`.

| Artifact | Size | Origin / how to regenerate |
|---|---|---|
| `models/GR00T-N1.6-3B/` | 6.2 GB | `huggingface-cli download nvidia/GR00T-N1.6-3B` (done by `isaac/groot/setup.sh`) |
| `Isaac-GR00T/` | 3.3 GB | NVIDIA repo, pinned in `versions.toml` (cloned by `isaac/groot/setup.sh`) |
| `IsaacLab/` | 272 MB | pinned commit in `versions.toml` (installed by `isaac/setup.sh`) |
| `groot-n16-venv/` | 8.7 GB | `uv sync` per `isaac/groot/INSTALL.md` (done by `isaac/groot/setup.sh`) |
| `ft_trials/fit_bs4_ga8/checkpoint-40` | 20 GB | a 40-step smoke checkpoint; regenerate with `isaac/groot/train.sh` |
| SO-101 HDF5 (`scripted_demos`, `_annotated`, `mimic_generated`) | 2.2 GB | pre-pivot SO-101 data; regenerate from the SO-101 scene package |

## Rule of thumb
Never commit `*.safetensors`, `*.pt`, `*.parquet`, `*.hdf5`, checkpoints, model weights, or
datasets. Commit the **evidence** of a run (logs, stats, charts), not its heavy output.
Use the regeneration commands above, or a cloud bucket, for the heavy artifacts.
