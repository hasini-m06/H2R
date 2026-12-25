# Contributing

## Set up
- Windows: `codered`. Linux: `./codered.sh studio` (or `./codered.sh` with an NVIDIA GPU for Isaac).
- Or open the repository in a dev container / GitHub Codespaces (`.devcontainer/`).
- Once: `pip install pre-commit && pre-commit install` (lint, large-file and secret checks before each commit).

## Run the checks
| Part | Command |
|---|---|
| Studio tests | `cd studio && npm test` |
| Studio lint | `cd studio && npm run lint` |
| Studio coverage | `cd studio && npm run coverage` |
| Dataset export | `cd studio && python -m pytest tools/groot_export` (needs `tools/groot_export/requirements.txt`), or without setting up an env: `uv run --no-project --python 3.12 --with-requirements tools/groot_export/requirements.txt python -m pytest tools/groot_export` (both need node) |
| Isaac tools (CPU) | `python isaac/tests/run.py` |
| Python lint | `ruff check isaac studio/tools` |
| Isaac Sim (GPU) | `isaac/run.sh sort 9000 9002`, or the "GPU smoke test" workflow |

CI runs all of the CPU checks on every push and pull request.

## Rules
- Branch from `main`, open a pull request, keep CI green.
- Commit messages: `type: description` (`feat`, `fix`, `docs`, `test`, `refactor`, `chore`, `ci`, `perf`).
- Every reported number names its seeds and the command that produced it. Write "not measured" rather than leave a gap.
- Never put Studio-simulator numbers and Isaac Sim numbers in the same table without saying which is which.
- Seeds 9000–9029 never go into training data.
- Large files (datasets, checkpoints, videos) go to a release or Hugging Face, not into git.
