# CODE RED VORTEX

[![CI](https://github.com/tharunpista/code-red-vortex/actions/workflows/ci.yml/badge.svg)](https://github.com/tharunpista/code-red-vortex/actions/workflows/ci.yml)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Release](https://img.shields.io/github/v/release/tharunpista/code-red-vortex)](https://github.com/tharunpista/code-red-vortex/releases)
![Isaac Sim 6.2](https://img.shields.io/badge/Isaac%20Sim-6.2-76B900)
![GR00T N1.6](https://img.shields.io/badge/GR00T-N1.6-76B900)
![Node 20+](https://img.shields.io/badge/node-%3E%3D20-339933)
![Python 3.12](https://img.shields.io/badge/python-3.12-3776AB)

**Human video → humanoid skill, for the XP Robotics PS-02 brief (CODE RED '26, Track 4).**
A Unitree G1 with Inspire hands learns to sort red, blue and yellow cubes into matching bins from human demonstrations.
Human clips are turned into metric 3D task structure, retargeted into feasible robot supervision, checked by quality gates,
and packaged as GR00T N1.6 (LeRobot v2.1) and Isaac Lab (HDF5) datasets. The G1 runs in NVIDIA Isaac Sim 6.2.

```
human video ─► calibrate ─► 2D→3D ─► phases ─► retarget (IK) ─► quality gates ─► GR00T / Isaac Lab dataset ─► post-train ─► Isaac Sim rollout
   studio/       studio/      studio/   studio/      studio/            studio/             studio/ + isaac/groot/       isaac/groot/      isaac/sim/
```

## Install (paste one line)

**Windows** (PowerShell):

```powershell
irm https://raw.githubusercontent.com/tharunpista/code-red-vortex/main/install.ps1 | iex
```

**Linux** (terminal):

```bash
curl -fsSL https://raw.githubusercontent.com/tharunpista/code-red-vortex/main/install.sh | bash
```

Each line installs git if it is missing, downloads the latest release into `code-red-vortex/` in the current folder
(or updates it if it is already there), sets everything up and opens the app. Paste it again later to update.
Set `CODERED_REF=main` first to get the latest unreleased code instead.

**Docker** (Linux, NVIDIA Container Toolkit for Isaac): `docker compose run --rm studio` runs the tests,
`docker compose run --rm studio export` builds the dataset, `docker compose run --rm isaac` opens the Isaac Sim demo.
**Dev container / Codespaces:** open the repository; `.devcontainer/` installs everything.

## Quick start (one command, from inside the repository)

| Platform | Command | What it does |
|---|---|---|
| Windows | `codered` | Installs Node.js and Python with winget if missing, sets up the Studio on first run, opens it |
| Linux + NVIDIA GPU | `./codered.sh` | Installs Isaac Lab + Isaac Sim 6.2 on first run (~40 GB, asks you to accept NVIDIA's licence), opens the live G1 demo |
| Linux, no GPU | `./codered.sh studio` | The Studio desktop app |
| Any | `codered check` / `./codered.sh check` | Checks GPU, driver, disk and tools for the Isaac part without installing anything |

In the live Isaac demo, type `red`, `blue` or `yellow` and press Enter: that cube moves and the G1 picks it up again.

**Setup (Linux + NVIDIA).** `./codered.sh isaac` installs Isaac Lab + Isaac Sim 6.2; `./codered.sh groot`
now installs GR00T N1.6 alongside it (Isaac-GR00T + its venv + the base model, ~18 GB). `./codered.sh check`
verifies both parts — GPU, driver, disk and tools — without installing anything.

## Framework (any robot / any model / live camera)

[`framework/`](framework/) is the embodiment- and model-agnostic runtime: a robot and a model are
chosen from a registry and driven from a live camera, so the same loop runs the G1, an SO-101 arm, or a
mock. Try it with no hardware or GPU:

```bash
python framework/demo_live.py --robot mock --model mock --camera mock
```

Recorded runs are under [`docs/videos/`](docs/videos/) and the per-robot proof (logs, charts, sample
frames, data-contract validation) under [`docs/evidence/`](docs/evidence/).

## What is in this repository

| Folder | What it is |
|---|---|
| [`studio/`](studio/) | Desktop app (Electron, Three.js). The human-video pipeline, live webcam mocap, teach-by-demonstration, whole-arm teleoperation, and the GR00T / Isaac Lab dataset export. Its own README has every measurement. |
| [`isaac/`](isaac/) | The G1 in NVIDIA Isaac Sim 6.2 + Isaac Lab (Pink IK): scene, seeded layouts, a scripted expert for sort and stack, per-episode video recording, failure-stage analysis, and the GR00T N1.6 tooling (data contract, converter, validator, train / serve scripts, policy client). |

## The pipeline, stage by stage

| # | Stage | Where | Notes |
|---|---|---|---|
| 01 | Capture | `studio/web/core/human-demo.js`, webcam / video upload | Third-person clips; demo videos stay on the machine |
| 02 | Calibrate | `studio/web/core/` | Four table fiducials → homography → camera pose. Click-4-points fallback for unmarked video |
| 03 | 2D → 3D | `studio/web/core/` | Cubes and hand lifted onto metric table planes; height priors where one camera cannot see depth |
| 04 | Phases | `studio/web/core/` | Approach / grasp / lift / transfer / release, from cube displacement and the hand |
| 05 | Retarget | `studio/web/core/g1.js` | Object-relative pick / place targets solved by the G1's 7-DoF arm IK. Wrist motion is **never** copied into joints |
| 06 | Quality gates | `studio/web/core/` | Reprojection, occlusion, drop / wrong bin, IK residual, physics replay, schema. Reason codes: `LOW_CONFIDENCE OCCLUSION IK_FAIL DROP OBJECT_DRIFT INVALID_SCHEMA` |
| 07 | Package | `studio/tools/export-dataset.js`, `studio/tools/groot_export/` | GR00T LeRobot v2.1 (parquet + mp4 + `modality.json` + `stats.json`) and Isaac Lab HDF5, with clip → episode lineage |
| 08 | Validate | `studio/tools/groot_export/`, `isaac/groot/validate_dataset.py` | 982 structural checks against NVIDIA's `cube_to_bowl_5` reference sample |
| 09 | Isaac rollout | `isaac/sim/` | G1 + Inspire hands in Isaac Sim, 38-D action, 20 Hz, per-episode labelled videos |
| 10 | Post-train | `isaac/groot/` | GR00T N1.6 `new_embodiment` config, converter, train / serve scripts, policy client |

## What is real, and what is not yet

Reviewers should be able to trust every number here, so each part says where it comes from.

| Part | Status |
|---|---|
| Isaac Sim scene, G1 + Inspire hands, sort and stack | **Real Isaac Sim 6.2 + Isaac Lab** (`isaac/`) |
| Robot motion in Isaac today | A scripted expert that reads cube positions from the simulator. Not a learned policy |
| GR00T N1.6 | Installed, data contract written and checked against the GR00T source. **Fine-tuned, but it does not sort yet:** 0 of 30 full sorts in Isaac Sim for all four models, at best 2 of 90 cubes (`docs/JOURNEY.md`). Those runs were partly scored from wrong start poses, because the robot was not reset between batches; a fix and a retrain are in progress |
| Dataset files | Real GR00T LeRobot v2.1 and Isaac Lab HDF5 **formats**, validated against NVIDIA's reference. The current episodes come from the Studio's own simulator and synthetic human clips, not from Isaac Sim |
| Human-video pipeline | Runs end to end. Webcam hand and body tracking is real (MediaPipe). The 30 benchmark clips are synthetic and marked so on every frame |
| Studio simulator results | Measured in the Studio's own rigid-body simulator, **not** Isaac Sim. Reported separately from Isaac results |

## Added for PS-02

| Part | Where | State |
|---|---|---|
| Human video to cube layouts and pick order | `framework/perception/video_task.py` | run on 18 iPhone clips, 9 accepted; motion is scripted |
| G1 record, train, test | `isaac/groot/g1_pipeline.sh` | 0/30 full sorts for four models, see `docs/JOURNEY.md` |
| SO-101 sim training and improvement loop | `isaac/groot/so101_*.sh` | model at step 5,000: 3/10, 0/10, 0/10 |
| Camera-and-script picking, optional recording | `framework/pickplace.py`, [docs/NEW_ARM.md](docs/NEW_ARM.md) | mock arm only |
| Results page | `studio/web/results.html` | opens in the app (Ctrl+8) |

Slides and demo script: `docs/slides/presentation.html`, `docs/DEMO_SCRIPT.md`.

## Results

**Isaac Sim, scripted expert, sort, seeds 9000-9015** (from [`isaac/STATS.md`](isaac/STATS.md)): 6/16 full successes, 32/48 cubes.
These seeds were used while tuning the script, so this is not a held-out score. Failures are broken down by stage in the same file.

**Studio pipeline** (from [`studio/README.md`](studio/README.md)): rest poses recovered within 1.5 mm on 24 clean clips; demonstrated
order recovered in 30/30 clips; all 6 injected defects rejected by the gates with the right reason code; all clean clips accepted.

## Roadmap to the full PS-02 deliverables

1. Record real human demonstrations: 30-60 clips across at least 10 table layouts.
2. Turn them into Isaac Sim episodes (`isaac/sim/expert.py --record`), keeping clip → episode lineage.
3. Convert and validate: `isaac/groot/to_lerobot.py` → `isaac/groot/validate_dataset.py`.
4. Fine-tune GR00T N1.6 (`isaac/groot/train.sh`), keeping the loss curve and exact revisions.
5. Closed-loop rollout from cameras and proprioception only (no simulator state given to the policy).
6. Evaluate 30 held-out episodes: cubes /90, full successes /30, falls, drops, retries, time, and changed-appearance scenes;
   ablation of base vs adapted vs no-human-data on at least 10 matched seeds, in percentage points.

## Platforms

- **Studio:** Windows (tested), Linux and macOS through `npm start`.
- **Isaac:** Linux x86_64 with an NVIDIA GPU and about 40 GB free disk. Not supported on Windows yet: Isaac Lab's Pink IK needs
  Pinocchio, which has no Windows wheel. Details and a possible route are in [`isaac/README.md`](isaac/README.md#windows).

## Documentation

| Document | What it covers |
|---|---|
| [Architecture](docs/ARCHITECTURE.md) | block diagram, data flow, action and state layouts (43-D, 38-D, 42-D), coordinate frames |
| [Evaluation](docs/EVALUATION.md) | seeds, PS-02 metrics, how to reproduce every number, lineage format |
| [Troubleshooting](docs/TROUBLESHOOTING.md) | install, GPU, licence, webcam and memory problems |
| [Design decisions](docs/decisions/) | G1 + Inspire hands, table fiducials, object-relative retargeting, Pink IK |
| [Dataset card](docs/DATASET_CARD.md) / [Model card](docs/MODEL_CARD.md) | contents, splits, limits, status |
| [Pinned versions](versions.toml) | Isaac Sim, Isaac Lab commit, GR00T commit, Node, Python, Electron |
| [Contributing](CONTRIBUTING.md) · [Changelog](CHANGELOG.md) · [Security](SECURITY.md) | how to work on it, what changed, how to report issues |
| [Studio README](studio/README.md) · [Isaac README](isaac/README.md) | full detail and every measurement for each half |

## Licence

Apache-2.0, see [`LICENSE`](LICENSE). Third-party components keep their own licences: [`THIRD_PARTY.md`](THIRD_PARTY.md).

## Credits

Unitree G1 URDF and meshes (BSD-3-Clause, `studio/web/assets/g1/LICENSE`); NVIDIA Isaac Sim, Isaac Lab and GR00T;
Google MediaPipe (Apache-2.0); JHU CoSTAR Block Stacking Dataset (CC BY 4.0). Full list: [`THIRD_PARTY.md`](THIRD_PARTY.md).
