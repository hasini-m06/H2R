# Build plan: video → RGB MoCap → SuperMimic → Isaac Sim demo

Revision 2 (2026-12-28). Rev 1 planned around NVIDIA's SONIC. The owner corrected this to **SuperMimic**.
Companion to [`ARCHITECTURE.md`](ARCHITECTURE.md), which says what the system is. This file says what to build, in what order, and what has to be true first.

Status: stages ingest, mocap, retarget and track have code and tests; `README.md` lists what runs end to end. The Isaac Sim demo (§3b) and the export stage are not built yet.

## 0. What "done" means

Video in through the upload page. Out comes:
1. A **BVH/FBX mocap file** from RGB MoCap, checked visually.
2. A **G1 motion** in mjlab's format, with measured retargeting error.
3. A **SuperMimic tracking policy** trained or evaluated on that motion.
4. An **Isaac Sim video** of the G1 doing the motion, next to the source video.
5. A **report** with numbers: per-joint error, foot slip, falls, success rate.

## 1. Facts the plan rests on

| Fact | Source | Consequence |
|---|---|---|
| SuperMimic is by UC Berkeley's HybridRobotics lab (Sreenath, Abbeel, Horowitz and others). The paper lists no NVIDIA authors. | arXiv 2610.28480 author list | It is not an NVIDIA project. Say so in any write-up. |
| Code: Apache-2.0, `HybridRobotics/supermimic`. Needs Python 3.13 and a sibling clone of `HybridRobotics/mjlab_research`. | repo `pyproject.toml`, README | Two repos, one Python 3.13 env. |
| SuperMimic trains on **mjlab**, which uses MuJoCo Warp, not Isaac Lab. | `pyproject.toml` dependency on `mjlab` | **Isaac Sim is not in SuperMimic's training loop.** The Isaac demo needs a bridge (§2, Phase 3). This is the largest gap. |
| mjlab takes retargeted **CSV** in Unitree's convention: base position, base quaternion (xyzw), joint angles. `csv_to_npz` turns it into NPZ at 50 fps. | mjlab motion imitation guide | Our IK writes that CSV directly. No SONIC-style format work. |
| `csv_to_npz` uploads to a Weights & Biases registry by default. `train.py` also accepts a local `--motion-file`. | mjlab guide; `train.py` | Local training may avoid W&B. Check in Phase 0. |
| SuperMimic's claim: 3 hours on one GPU surpasses a baseline trained 7 days on 128 GPUs; world model stays stable from 1 to 264 hours of motion. | arXiv abstract | One 16 GB card is the target, not a rented cluster. Verify on our data. |
| Local GPU: RTX 5060 Ti 16 GB. Isaac Sim and training can't share it. | `nvidia-smi` | One GPU job at a time. |
| Disk: 60 GB free. RGB MoCap Linux needs about 40 GB. | `df` | Phase 0 checks disk before every download. |

## 2. Phases

Each phase ends with a check. The next phase does not start until its check passes.

### Phase 0 — Environment
- **Build:** a Python 3.13 env with `uv`, the `supermimic` and `mjlab_research` repos as siblings, and a run of SuperMimic's own tests on this GPU. Confirm `train.py` runs with a local motion file, no W&B. Confirm RGB MoCap runs one sample video.
- **Check:** tests pass; one short training run starts and writes a checkpoint; the RGB MoCap sample exports a BVH.
- **Decision:** none. If the local-file path needs W&B, we use a free W&B account (owner) or patch the converter (I can do that).

### Phase 1 — Mocap in RGB MoCap
- **Build:** a wrapper that runs `RGBMoCapCLI.sh reconstruct` with ExMR on an uploaded video and exports BVH at 30 fps into the clip's `mocap/` folder. Model files come from Model Manager, by hand.
- **Check:** three of your videos give a BVH that looks right in RGB MoCap's preview: no foot sliding, no jitter. Log frame count, duration, and dropped frames.

### Phase 2 — Retarget to the G1 in mjlab's CSV format
- **Build:**
  1. BVH → keypoints in metres, Z up, pelvis at robot height.
  2. Keypoints → G1 joints with `finale/retarget/g1_ik.py`.
  3. Write the Unitree-convention CSV: base position, base quaternion (xyzw), joint angles in the **mjlab G1 joint order**. Read that order from mjlab's G1 asset, not from the URDF.
  4. Run `csv_to_npz` at 50 fps.
- **Check:** round trip on real clips: retarget → CSV → NPZ → replay in mjlab, keypoint error reported in mm. Goal: under 10 mm (current IK v1 is 3–9 mm on synthetic poses). The limit-aware solver (`mink`/`pink`) is the upgrade if this fails.

### Phase 3 — Demonstration
- **3a. MuJoCo demo (cheap, first):** SuperMimic's own `play.py` on a trained policy, rendered to MP4. Shows the chain works end to end.
- **3b. Isaac Sim demo (what the owner asked for):** the mjlab tracking task has the same structure as Isaac Lab's manager API. Options, for the owner to choose:
  - **A. Port the tracking env to Isaac Lab.** The policy and rewards are reused; the physics engine changes. Medium work. The honest result is a new environment, so its numbers must be measured again.
  - **B. Export the trained policy to ONNX and run it in Isaac Lab** with the same observation and action definitions. Needs a check that observations match exactly. Small code, but a silent mismatch would make the demo wrong, so the check is mandatory.
  - **C. Keep the demo in MuJoCo** and say so.
- **Check (3b):** the G1 in Isaac Sim completes the motion; the report gives tracking error and falls as numbers.

### Phase 4 — Training
- **Build:** train SuperMimic on our motions. Start small: 3 clips, then 10+. Record VRAM, step time, and hours per run.
- **Check:** held-out clips, same metrics as Phase 3. Before and after training on the same clips. If the number does not improve, the report says so.
- **Scope note:** the paper's data is ~264 hours of motion. Ours is a few minutes. Expect our training to adapt a policy to our motions, not to learn general tracking from scratch. Report it that way.

### Phase 5 — Pipeline integration
- **Build:** wire phases 1–4 into the job runner in `finale/pipeline.py`, with each stage writing `manifest.json` (versions, licences, parameters). The upload page shows status and the final Isaac video.
- **Check:** one video, uploaded, reaches the Isaac demo with no manual step except the RGB MoCap model download.

## 3. Risks

| Risk | Likelihood | Mitigation |
|---|---|---|
| Isaac Sim demo needs a port or a policy bridge (§2 Phase 3b) | High | Owner chooses A, B, or C. B needs a mandatory observation check. |
| SuperMimic needs W&B for local motions | Medium | Phase 0 check. |
| Python 3.13 env conflicts with the Isaac 6.2 env (Python 3.12) | Medium | Separate envs. The Isaac demo runs in `isaac62`; training runs in the 3.13 env. The bridge is files, not imports. |
| RGB MoCap install or model download fails | Medium | Installer is running. Fallback: a Windows machine. |
| Disk fills (60 GB free) | High | Each phase checks disk before it downloads. |
| Training on a few minutes of motion overfits | High | Held-out clips; report the result honestly. |
| Licence of SMPL body data for a public demo | Low now, higher for games | Check before publishing. |

## 4. Decisions needed from you

1. **Isaac demo (Phase 3b):** A (port the env to Isaac Lab), B (ONNX policy in Isaac Lab), or C (MuJoCo demo for now)? I recommend B first, because it is the smallest, and fall back to A if the observation check fails.
2. **Training scale (Phase 4):** a small local run on our clips only, or rented GPUs later?
3. **W&B:** may I create a free W&B account (or use yours) for the motion registry, or should I patch the converter to save a local NPZ?
4. **Disk:** may I delete the duplicate SONIC clones (about 1.8 GB)? See the list in the chat.

## 5. Next step

When the RGB MoCap install finishes: Phase 0 (SuperMimic tests on the GPU, a short training run, the RGB MoCap sample). Phases 0 and 1 need no decision from you.

Ponytail note: I won't claim Isaac Sim training. SuperMimic trains in MuJoCo, so the Isaac demo is a bridge, and the bridge is where this can go wrong quietly. The observation check in 3b is what keeps the demo honest.
