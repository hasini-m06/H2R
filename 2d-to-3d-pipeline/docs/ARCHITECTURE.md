# 2D to 3D Pipeline — system architecture

Status: **plan, not built.** Decisions marked *(decide)* need the owner's sign-off.

## 1. Goal

One pipeline that turns 2D RGB human video into physically valid 3D motion, then uses that motion for two things:

1. **Robot training:** demonstration datasets for GR00T N1.6 (LeRobot v2.1) and Isaac Lab (HDF5), for a Unitree G1 with Inspire hands in Isaac Sim 6.2.
2. **Game physics:** NPC motion clips (BVH / FBX / GLB) and, optionally, a tracking policy exported to ONNX for live physics.

Scope for the finale (28–29 Dec 2026): the PS-02 sorting task (red/blue/yellow cubes into bins) end to end, with the two outputs above. The NPC path is a stretch goal after the robot path works.

## 2. Constraints that shape the design

| Constraint | Consequence |
|---|---|
| Isaac Sim 6.2 and GR00T each have their own Python env (`isaac62`, `gr00t`) | The app never imports Isaac. Every heavy stage runs as a **separate process** in its own env. |
| One GPU (RTX 5060 Ti 16 GB locally). Isaac Sim and training can't share it. | A single GPU job queue. Only one GPU-heavy stage runs at a time. |
| PS-02 brief: human video demos, not arm teleop; "relabelling human wrist motion as humanoid joint actions is not valid" | Retarget goes through IK with joint limits, then physics gates. Never copy human joint angles straight across. |
| Mocap models and the SMPL body model have licences | Check each licence before any game use. Record it in each run's manifest. |
| Pinned stack in `../versions.toml` (H2R repo root) (Isaac 6.2, IsaacLab commit, GR00T commit, torch 2.7.1+cu128) | Use the same pins. Record the versions in every manifest. |
| Existing work in the H2R repo root (`../studio/`, `../isaac/`, `../framework/`, `../backend/`) | Reuse it, don't rewrite it. This repo calls into it. |

## 3. Components

| # | Component | Responsibility | Runs in | GPU |
|---|---|---|---|---|
| C1 | **Studio** (Electron app) | Submit jobs, watch progress, review results and videos | Node, desktop | no |
| C2 | **Job runner** (`finale/runner`) | Turn a job spec into stage runs, write `status.json`, enforce the GPU queue | Python 3.12, base env | no |
| C3 | **Mocap stage** (`finale/mocap`) | Video → per-frame 2D pose → 3D body (SMPL/SMPL-X), foot contacts, root trajectory | `mocap` venv | light |
| C4 | **Retarget stage** (`finale/retarget`) | SMPL → G1 joint trajectories via IK with joint limits; smoothing; ground contact | base env | no |
| C5 | **Sim stage** (`isaac/`, existing) | Replay the retargeted motion in Isaac Sim; run the motion-tracking policy; record rollouts | `isaac62` | yes |
| C6 | **Gates** (`finale/gates`) | Reject bad clips: reprojection error, IK residual, physics replay (falls, penetration, tracking error), schema integrity | base env (reads C5 output) | no |
| C7 | **Dataset export** (`finale/export`) | Write GR00T LeRobot v2.1 and Isaac Lab HDF5 from accepted rollouts | `gr00t` / `isaac62` | no |
| C8 | **Post-train and eval** (existing `isaac/groot/`) | Fine-tune GR00T; held-out evaluation in Isaac | `gr00t` / `isaac62` | yes |
| C9 | **Game export** (`finale/game`) | Accepted motion → BVH / FBX / GLB; optional policy → ONNX | base env | no |
| C10 | **Robot/model registry** (existing `framework/`) | Choose robot and model by name (G1, SO-101; GR00T, scripted) | base env | no |

The **mocap stage (C3)** is the only stage that needs a new model stack. Everything after it reuses existing code.

## 4. Data flow

```
video ─► C3 mocap ─► C4 retarget ─► C5 Isaac replay/track ─► C6 gates ─┬─► C7 dataset ─► C8 post-train / eval
                                                                       └─► C9 game export
```

Each stage reads one directory and writes one directory. Nothing passes between stages in memory.

Per clip, on disk:

```
data/clips/<clip_id>/
  input/        original video, untouched (never edited)
  mocap/        2D keypoints, SMPL params, contacts        + manifest.json
  retarget/     G1 joint trajectories, root pose           + manifest.json
  sim/          replay video, tracking metrics, rollouts   + manifest.json
  gates/        pass/fail per gate with reason codes       + manifest.json
  export/       dataset rows, BVH/FBX/GLB, ONNX            + manifest.json
```

Every `manifest.json` records: input hash, stage parameters, tool and library versions, git commit, licence of each model used, and timestamps. A result can then be traced back to its video.

## 5. How the app integrates with Isaac and the mocap stack

The Studio never calls Isaac or the mocap models directly. It goes through the job runner.

1. **Studio writes a job spec** (`jobs/<job_id>.json`): clip id, stages to run, parameters.
2. **Job runner** reads the spec, checks the GPU queue, and starts each stage as a **subprocess in the right env** (`mocap`, `isaac62`, `gr00t`). Environments stay separate and a crash in one doesn't take down the others.
3. **Each stage** writes progress to `status.json` (state, percent, message) and writes its outputs and `manifest.json` when it finishes.
4. **Studio polls** `status.json` and shows progress. When a job finishes, it reads the manifests and videos to show results.

Why files and subprocesses, not an in-process API: the envs can't share one Python, crashes stay isolated, and the GPU queue is easy to enforce in one place.

**Live camera (later, not v1):** a local service in the `isaac62` env, fed by the webcam, with the same stage code behind it. Not built until offline clips work end to end.

## 6. Repository layout (proposed)

```
2d-to-3d-pipeline/
  docs/ARCHITECTURE.md      this file
  finale/
    runner/                 job spec, queue, status.json
    mocap/                  C3
    retarget/               C4
    gates/                  C6
    export/                 C7
    game/                   C9
  envs/                     env setup notes and lock pins per stage
  jobs/                     job specs (examples committed, real runs not)
  data/                     clips and outputs (git-ignored)
  config.toml               paths to the H2R repo root, env locations, GPU id
```

Existing code is in the H2R repo root (`../studio/`, `../isaac/`, `../framework/`). This folder calls into it by path and does not copy it.

## 7. Build order (milestones)

| Milestone | Done when |
|---|---|
| **M0** skeleton | Job spec → runner → `status.json` and a manifest work on a fake stage. Unit tests pass. |
| **M1** mocap | One of your own videos gives SMPL output, checked visually in Studio. |
| **M2** retarget + replay | That clip is retargeted to G1 and plays in Isaac Sim without the robot falling apart. |
| **M3** track | A tracking policy follows that one clip. Tracking error, foot slip and falls are reported. |
| **M4** data | 10+ clips pass the gates. GR00T LeRobot and Isaac HDF5 exports validate. |
| **M5** game | At least one clip exports to BVH/FBX/GLB and plays in a viewer. Policy export is optional. |

Each milestone has a check before the next one starts.

## 8. Risks

- **Monocular scale and depth:** height is not observable from one camera. Use a known person height or a depth model, and report the uncertainty.
- **Licences:** SMPL and some lifter repos restrict commercial use. Confirm before any game release.
- **GPU contention:** the queue is the only fix. Don't run Isaac and training together.
- **Duplicate work:** the H2R repo root already has the Studio, Isaac demo, and gates for the cube task. Reuse them; don't rebuild.
- **Unfound repo:** the "rgb mocap" git repo has not been located yet. If it already covers C3, it replaces the mocap stage design, not the rest.

## 9. Open questions (owner)

1. Where is the "rgb mocap" repo (URL or folder)? It decides how much of C3 is reused.
2. Will the finale run on local hardware or a rented GPU (planned: 2× RTX 6000 Ada)? This changes the GPU queue limits.
3. Game target: which engine, and do NPCs need live physics or pre-baked clips?
4. ~~Vendor or link~~ Settled: the Studio, Isaac and framework code is in the H2R repo root, and this folder links to it by path.
