# Architecture

## Current system (20 December 2026)

One data path for every robot: demos, LeRobot dataset, per-robot config, GR00T fine-tune, sim test. The G1 test loop runs inside `isaac/sim/record_front.py`; SO-101 is wired to `framework/` (control loop and assist). The G1 loop can use the assist layer (`--assist`, tested only on a fake world) but not `framework/`'s control loop.
Solid arrows exist in code. Dotted arrows are not connected or not yet run.

```mermaid
flowchart TD
  H[Human LiDAR clips] --> V[video_task.py: starts, targets, order]
  V -.-> E[G1 expert in Isaac Sim]
  E --> R[record_front.py] --> C1[to_lerobot.py]
  S[3 scripted SO-101 demos] --> M[MimicGen] --> C2[so101_to_lerobot.py]
  C1 -.-> T[GR00T N1.6 fine-tune, partial: most of the network frozen]
  C2 --> T
  T -.-> P[GR00T policy server]
  P -.-> A[assisted.py: detect failure, recover, log]
  A -.-> L[live.py control loop]
  L -.-> B[Robot adapter: sim or hardware]
  B -.-> Ev[Evaluation: assisted and unassisted reported separately]
```

| Layer | Job | Code | Per robot? |
|---|---|---|---|
| Perception | Frames and depth to task facts | `framework/perception/` | No |
| Demonstration | Produce robot motion | `isaac/sim/`, MimicGen | Yes |
| Dataset | One training format | `isaac/groot/*to_lerobot.py`, `so101_units.py` | Config only |
| Policy | Camera and joint state to actions | GR00T N1.6 | One fine-tune each |
| Safety and assist | Block bad actions, recover, log | `framework/models/assisted.py` | G1 and SO-101; only SO-101 is wired to the control loop |
| Runtime | Control loop and adapters | `framework/runtime/`, `framework/robots/` | One adapter each |

Rules: convert units explicitly, never report assisted success as learned, keep recordings out of git.

Gaps: no driver for a real arm (`framework/pickplace.py` is a camera-and-script route, tested on a mock arm only), the G1 assist option (`record_front.py --assist`) has only run in a fake sim, the SO-101 runtime has only run against mocks, and there is no G1 model yet.

The diagram below is the earlier Studio route. Its exporter renders synthetic clips and is not used for GR00T training.

## Block diagram

```
                ┌────────────────────────────── studio/ (Electron + Node) ──────────────────────────────┐
 human video ──►│ capture ─► calibrate ─► 2D→3D lift ─► phase segmentation ─► retarget (G1 IK) ─► gates │──► staged episodes
 (file/webcam)  │  human-demo.js   homography   lift3d.js        h2r.js                 g1.js     h2r.js │    data/staging/
                └──────────────────────────────────────────────────────────────────────────────────────┘
                                                                                     │
                       tools/export-dataset.js (stage 1)  ─►  tools/groot_export/export.py (stage 2)
                                                                                     ▼
                                         data/export/: GR00T LeRobot v2.1  +  Isaac Lab HDF5  +  validation/
                                                                                     │
                ┌──────────────────────────────── isaac/ (Isaac Sim 6.2 + Isaac Lab) ──────────────────┐
                │ sim/scene.py + layouts.json ─► sim/expert.py (scripted) ─► sim/recorder.py (videos, .npz)│
                │ groot/to_lerobot.py ─► groot/validate_dataset.py ─► groot/train.sh ─► groot/serve.sh     │
                │                                         groot/policy_client.py ◄── rollout (to be written)│
                └──────────────────────────────────────────────────────────────────────────────────────┘
```

## Data flow and formats

| Step | Producer | Output | Format |
|---|---|---|---|
| Human clip | camera / `human-demo.js` | `raw/human_demos/clip_NNN/video.mp4` | 10 fps, 320×240 (synthetic) or any video |
| Reconstruction | `lift3d.js`, `h2r.js` | `processed/human_demos/clip_NNN/{track.parquet, reconstruction.json}` | metric table frame, metres |
| Robot supervision | `g1.js` IK, runner | 20 Hz rows | `observation.state` 8-D, `action` 43-D |
| GR00T dataset | `export.py` | `processed/groot_lerobot/` | LeRobot v2.1 + `meta/modality.json` + `stats.json` |
| Isaac Lab dataset | `export.py` | `processed/isaaclab/dataset.hdf5` | `HDF5DatasetFileHandler` layout, `format_version=1` |
| Isaac episode | `expert.py --record` | `.npz` + `videos/<task>/<success|failure>/seed_XXXX.mp4` | 38-D state and action, 20 Hz |
| GR00T training data | `to_lerobot.py` | LeRobot v2.1 | 42-D (see below) |

## Action and state layouts

**Studio, 43-D action (G1 joint space):** legs `0–11`, waist `12–14`, left arm `15–21`, right arm `22–28`,
left hand `29–35`, right hand `36–42`. Legs and waist are constant on the fixed base, so `modality.json` declares only arms and hands.

**Isaac, 38-D action and state** (`isaac/sim/common.py`): left wrist pose 7 (xyz + quaternion **xyzw**), right wrist pose 7,
24 Inspire hand joints. Wrist poses are in the env frame (world minus `env_origins`). Driven by Isaac Lab's Pink IK.

**GR00T, 42-D** (`isaac/groot/DATA_CONTRACT.md`): GR00T's EEF type takes no quaternions, so each wrist is stored as xyz + rot6d (9-D):
`0:9` left wrist, `9:18` right wrist, `18:42` hands. Convert with `pack42` / `unpack42` in `isaac/groot/validate_dataset.py`.

## Coordinate frames

| Frame | Where | Convention |
|---|---|---|
| Camera | Studio pipeline | pinhole; pose recovered from four table fiducials (homography + intrinsics) |
| Table | Studio pipeline | metric plane, origin at the table, scale from fiducials |
| Studio world | `studio/web/core/` | robot faces +z, its left arm at +x, shoulder 1.06 m high |
| Isaac env | `isaac/sim/` | world minus `env_origins`; quaternions xyzw (GR00T defaults to wxyz: always convert explicitly) |

## Process boundaries

- The Studio's Electron main process (`app/main.js`) serves pages over a private `app://` scheme with `contextIsolation`, `sandbox`
  and no `nodeIntegration`. The dataset export runs in the main process and talks to the page only through `app/preload.js`.
- Isaac Sim runs as its own Python process per seed; seeds run in parallel.
- GR00T serves the policy as a separate process (`serve.sh`); the simulator calls it through `policy_client.py`.

## Design decisions

See [`decisions/`](decisions/).
