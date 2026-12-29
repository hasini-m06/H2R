# 2D to 3D Pipeline: 2D video → 3D motion → Unitree G1

Takes an ordinary RGB video of a person and turns it into a 3D human motion, retargets that motion to the Unitree G1, and (optionally) trains a SuperMimic tracking policy on it and plays it back in physics.

This folder is part of the H2R repo. It reuses the Studio, Isaac and framework code in the repo root (`../studio/`, `../isaac/`, `../framework/`) by path and does not copy it. The G1 model is `../studio/web/assets/g1/g1.urdf`.

- Architecture: [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- Build plan and phase checks: [`docs/PLAN.md`](docs/PLAN.md)
- Licences of bundled and external parts: [`../THIRD_PARTY.md`](../THIRD_PARTY.md)

## What runs today

| Stage | What it does | State |
|---|---|---|
| `ingest` | Saves the upload, converts it to a 30 fps working copy with ffmpeg | Works; covered by tests |
| `mocap` | Video → 3D keypoints (`keypoints.npz`) and a `report.json` with checks. Three backends: RGB MoCap (ExMR → BVH), GEM-X, and MediaPipe pose (bundled models) | Code runs. Needs an external install for RGB MoCap and GEM-X. Quality numbers are per clip in `report.json` |
| `retarget` | Human keypoints → G1 joint angles (damped least-squares IK) → Unitree-convention CSV | Code and tests exist. Off unless `RETARGET_ENABLED=1` or the clip is RGB MoCap. The IK error is measured on synthetic poses (3–9 mm); real-clip error is in `retarget/report.json` |
| `sim_track` | Trains a SuperMimic tracking policy on the retargeted motion (Train button starts a detached job) and renders a MuJoCo physics rollout | Code exists. Needs the external SuperMimic environment. Not yet run end to end on a real clip from this repo |
| `export` | Demo verdict, written by the track job | Placeholder. There is no Isaac Sim video step yet (see PLAN §3b) |

Nothing here is claimed as finished. Each stage writes its own state into the clip's `status`, and the web page shows it.

## Run the app

Python 3.11, with `fastapi`, `uvicorn`, `numpy`, `scipy`, `opencv-python`, and `pinocchio` installed, and `ffmpeg` and `ffprobe` on `PATH`.

```bash
cd 2d-to-3d-pipeline
python -m finale.server        # serves http://127.0.0.1:8765
```

Upload a video on the page. Clips and their outputs go under `data/clips/` (created at runtime, not in git).

## Tests

```bash
cd 2d-to-3d-pipeline
python -m pytest
```

Current result in this repo (no `data/` folder): 42 passed, 1 skipped. The skipped test (`test_soma_joint_list_has_root_and_77_body_joints`) needs `data/gemx/soma77_hierarchy.json` from a GEM-X run. The test suite is kept separate from the H2R root `tests/` on purpose: its `conftest.py` stubs the upload probe for this folder only.

## Prerequisites that are not in git

| Item | Default location | Used by | Notes |
|---|---|---|---|
| RGB MoCap Linux install | `~/Projects/_external/rgbmocap-linux` | `mocap` (RGB MoCap backend), `retarget` tests | Model files are downloaded by hand through its Model Manager |
| SMPL-X body model | `…/rgbmocap-linux/models/body_models/smplx/SMPLX_NEUTRAL.npz` | two tests and the mesh renders | Licence-restricted. Not included here. Tests skip if missing |
| GEM-X checkout and weights | `~/Projects/_external/gem-x` | `mocap` (GEM-X), SOMA retarget | |
| GEM-X environment | `~/envs/gemx` | GEM-X mocap and renders | Separate Python environment |
| MediaPipe worker environment | `~/envs/finale-pose` | `mocap` (pose backend) | Separate environment, so the app env stays small |
| SuperMimic checkout and `.venv` (Python 3.13, mjlab) | `~/Projects/_external/supermimic` | `sim_track` training and rollout | Needs a sibling `mjlab_research` clone |
| G1 URDF | `../studio/web/assets/g1/g1.urdf` (in this repo) | `retarget`, tests | Override with `CRV_G1_URDF=/path/to/g1.urdf` |

Every path above is a default that the code builds from `Path.home()`. Set the matching env var or move the folder to change it.

## Layout

```
finale/
  server.py          web app (FastAPI) on port 8765
  pipeline.py        clip pipeline: runs stages in order, records state
  downloads.py       queue of jobs, one at a time, survives restarts
  mocap/             video → keypoints (RGB MoCap, GEM-X, MediaPipe, BVH)
  retarget/          keypoints → G1 joints → Unitree CSV → mjlab NPZ
  track/             SuperMimic train job and physics rollout
  render/            videos and GLB exports of each stage's output
  web/               upload and clip page, three.js viewer (vendored, MIT)
models/              MediaPipe pose landmarker models (Apache-2.0)
tests/               pytest suite for this folder
docs/                architecture and plan
```
