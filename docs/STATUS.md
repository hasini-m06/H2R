# Status (20 December 2026: health check on b9a2c05, fixes on top of 7dc18ad)

All runs: `CUDA_VISIBLE_DEVICES=""` (the only GPU was busy with other work), Isaac Sim not started. Nothing installed into existing envs; the export tests' packages were fetched by uv into its own cache.
Studio tests, the machine check and the mock-model live loop rows date from b9a2c05 and were not rerun.
`cr`, `isaac62`, `gr00t` are conda envs on the dev machine.

## Works (run today)

| What | Command | Result |
|---|---|---|
| Framework + isaac + tools tests | `cr`: `python -m pytest framework isaac tools` | 118 passed, 6 skipped (studio `node --test`: 80 passed) |
| Isaac tests with all self-tests on | `cr`: `GROOT_PYTHON=<gr00t python> GROOT_REPO=~/robotics/Isaac-GR00T CODERED_PYTHON=<isaac62 python> python -m pytest isaac/tests` | 39 passed, 0 skipped (on b9a2c05, not rerun since) |
| Isaac runner | `isaac62`: `python isaac/tests/run.py` | 33 run, OK, 4 skipped |
| Framework self-test | `cr`: `python -m framework.selftest` | 5 PASS, "self-test OK" |
| Live loop, mock robot and model | `cr`: `framework/demo_live.py --robot mock --model mock --camera mock --steps 5` | 5 chunks, 80 rows, 19.99 Hz |
| Scripted pick-and-place on the mock | `cr`: `framework/demo_live.py --model scripted_pickplace --steps 5` | exit 0, 80 rows, 19.98 Hz. Plumbing only: the mock reports one cube that rides the left wrist and has no physics, so nothing gets sorted |
| Studio tests | `studio/`: `node --test` | 75 pass, 0 fail |
| Dataset export tests | `studio/`: `uv run --no-project --python 3.12 --with-requirements tools/groot_export/requirements.txt python -m pytest tools/groot_export` (needs uv and node; first run downloads the packages into uv's cache) | 5 passed |
| GR00T setup check | `isaac/groot/setup.sh --check`, run from a scratch copy of the scripts with `robotics -> ~/robotics` as in the main checkout | picks the conda env `gr00t`: `import gr00t : OK`, Isaac-GR00T and base model present |
| Machine check | `./codered.sh check` | exit 0, Isaac "Machine checks passed" (GR00T part: see below) |

## Broken or misleading

| What | Error / detail | State |
|---|---|---|
| `isaac/tests/run.py` under `isaac62` | `ModuleNotFoundError: No module named 'pytest'` from `test_so101_units.py` | fixed: the file is now skipped without pytest (it passes, 9 tests, under `cr`) |
| Export tests on this machine | no single env had all requirements: `cr` fails with `No module named 'pandas'`, `gr00t` with `No module named 'h5py'` | fixed: one `uv run` command (above) |
| `demo_live.py --model scripted_pickplace --robot mock` | exit 2: `ScriptedPickPlace needs object_positions (a provider or dict); got None` | fixed: the demo reads positions from the robot (mock limits above) |
| `setup.sh --check` with only the conda env `gr00t` | `venv python : MISSING`, `import gr00t : not importable` | fixed: falls back to the conda env when the venv is absent |
| `isaac/groot/serve.sh` with the conda env `gr00t` | used to fail with `CUDA_HOME does not exist` | fixed: it sets `CUDA_HOME` from the env. Checked with the GPU hidden: the deepspeed call raises without it and returns CUDA 12.8 with it. Server start NOT verified: on CPU it stops at `Flash Attention 2 is not available on CPU` |
| `setup.sh --check` from a git worktree | Isaac-GR00T and base model MISSING: `robotics/` is resolved inside the checkout and is not part of a worktree | expected; set `GROOT_REPO` for `serve.sh` |
| `so101_eval.py` | ran on the step 5,000 model: in 3/10, wide 0/10, out 0/10; writes `data/so101/eval_results.jsonl` | run |

## Skipped in the default run

- `test_perception.py`: real clip not present in this checkout (`data/raw/GR00T/Front/File_005.zip`).
- 4 isaac self-tests (converters, validator, policy client): need the env variables above. Their defaults look in `<checkout>/robotics/`, which this worktree lacks.

## Never run today

- Anything that needs the GPU or Isaac Sim: `isaac/run.sh`, `demo.sh`, `sim/expert.py`, `sim/record_front.py`, `groot/train.sh` (still defaults to the venv; pass `GROOT_PYTHON` and `CUDA_HOME`), `serve.sh` up to a listening server, `g1_pipeline.sh`.
- Studio app (`npm start`) and `npm run lint`: `node_modules` not installed.
- Live webcam (`--camera webcam`), video-file camera, `--view`.
- `framework/perception/video_task.py` (its saved outputs were read, not regenerated).
- Install scripts, Docker, Windows scripts, `ruff` (not installed).
- The only policy success rate so far is SO-101 in sim at step 5,000: in 3/10, wide 0/10, out 0/10. There is none for the G1.
