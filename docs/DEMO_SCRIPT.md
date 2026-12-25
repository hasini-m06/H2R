# Demo script (5-minute talk)

Slides: `docs/slides/presentation.html` (arrow keys, space or page keys). No faces or people on screen: do not open `data/` recordings or video-task previews.

## Before you start

- Fill the G1 blanks by editing the slides HTML (search for `class=blank`). There are two models, `control` and `human`.
- Cubes and full sorts: `data/g1/run1/eval/<model>/eval-*.log`, lines starting with `EXPERT` (here they score the model). They are printed per batch, so add up all of them and check `episodes=` totals 30 (16 + 14) per model. If unsure, sum the per-seed rows in that folder's `front_sort_*.json`.
- DiT blocks: `data/g1/run1/ckpt/dit_blocks`. Final loss: `data/g1/run1/logs/train-control.log` and `train-human.log`.
- Open the slides and the videos below in advance.
- Run the two commands below once, with the `cr` conda env active.

## Talk

| Time | Slide | Say |
|---|---|---|
| 0:00 | 1 Title | Our goal: a G1 sorts red, blue and yellow cubes in sim, using layouts people set up on a table. No real robot yet. |
| 0:25 | 2 Video | Videos give layout and pick order only. The motion is scripted. Lime is ignored. 9 of 18 clips passed. |
| 1:00 | 3 Pipeline | Solid steps have run for the G1. Dashed ones have not yet. |
| 1:35 | 4 Training | GR00T N1.6 on 16 GB. SO-101 loss fell from 1.34 to 0.03, stopped at step 5,000. |
| 2:10 | 5 Sorting | SO-101: 3/10, 0/10, 0/10. G1: read the numbers, or say they are pending. |
| 2:50 | 6 Robustness | It does not generalise yet. Assist is tested on mocks only. |
| 3:20 | 7 Reproducibility | Pinned versions, tests, one script for the G1 chain. |
| 3:50 | Videos | Play 30 seconds of the files below. |
| 4:30 | 8 Honest status | What is missing, then questions. |

## Videos (all simulation or charts, no people)

| File | What it is. Say this |
|---|---|
| `docs/videos/so101_arm/03_scripted_pickplace_front_wrist.mp4` | Scripted pick-and-place replay. Not a trained model |
| `docs/videos/so101_arm/04_mimicgen_generated.mp4` | MimicGen-generated training episodes. Not a trained model |
| `docs/videos/framework_mock/live_camera_loop_demo.mp4` | Control loop on a mock robot and mock model |
| G1 policy rollout: `data/g1/run1/eval/human/videos/groot_sort/failure/seed_9000.mp4` (reaches and picks up cubes, never drops one into a bin; every trained-model run failed) | Trained model. Show a failure too |

## Live commands (CPU only)

The mock commands show plumbing. Nothing gets sorted.

```bash
CUDA_VISIBLE_DEVICES="" python -m framework.selftest
CUDA_VISIBLE_DEVICES="" python framework/demo_live.py --robot mock --model mock --camera mock --steps 5
```

If a command fails, say so and play the video instead. Do not start Isaac Sim or a model server during the talk.

## Questions

See `docs/JUDGE_QA.md`.
