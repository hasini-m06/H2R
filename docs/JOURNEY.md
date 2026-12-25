# Vortex build journey (PS-02)

Status words: **verified** = we ran it and saw it. **unverified** = built or reported, not proven in sim or hardware.

## Success path so far (20 December 2026)

| Step | Result | Status |
|---|---|---|
| Code audit | `framework/` and `studio/` had no dead code; minor leftovers in `isaac/` | audit report |
| Human demos collected | 18 iPhone LiDAR clips (about 1.2 GB), 34 videos, 1 photo | verified |
| Depth and 3D geometry (`framework/perception`) | pixel + depth to 3D point | unit tests |
| LiDAR clip reader (ROS2 MCAP) | RGB, metric depth, intrinsics, pose | verified on one clip |
| Video to sim task extraction | 9 of 18 clips accepted, 9 rejected with reason codes | checked on preview images, no ground truth |
| Assist layer (catches model mistakes) | merged; used by the SO-101 control loop, not by the G1 | mock tests only |
| G1 scripted expert recording | running; first 4 control seeds gave 2 of 4 full sorts, 9 of 12 cubes | verified, scripted expert, not a policy |
| SO-101 demo generation (MimicGen) | 160 of 160 succeeded; 150 train and 10 test episodes in LeRobot format | verified |
| GR00T fine-tune (SO-101) | projector only; stopped at step 5,000 of 10,000; loss fell from 1.34 to about 0.03 | verified |
| SO-101 sim evaluation, step 5,000 | familiar positions 3/10, wider 0/10, outside 0/10 | verified, 30 episodes |
| GR00T fine-tune (G1) | not started when this was written | pending |

## Failures and what we learned

| What went wrong | What we did | Lesson |
|---|---|---|
| Built a depth reader for Record3D before seeing a file | Opened a real clip, found ROS2 MCAP, replaced the reader | Inspect the data first |
| Drive connector refused files over 10 MB; automated browser download crashed | Downloaded by hand | |
| Studio's "human demo" exporter renders synthetic clips and writes 8 values per step; the trainer needs 42 | Took it off the training path | Check formats end to end |
| An analysis said the repo had no sim recorder | It does: `isaac/sim/record_front.py` | Verify reports against code |
| Early sim expert: 3 of 6 cubes, 0 of 2 full sorts | The recorder now runs and keeps only full sorts; many seeds still fail | The expert limits how much training data we get |
| 16-seed recording gave no result in about 25 minutes | Stopped it; cause unknown. Later recording runs finish | |
| Videos show four colours; the task has three | Treat orange-yellow as yellow, ignore lime | |
| The SO-101 model fails away from familiar positions | Reported as measured | 3/10 in, 0/10 wider, 0/10 outside |

An older run in `isaac/STATS.md` shows 6 of 16 full sorts and 32 of 48 cubes.

## Training evidence

- Earlier memory-fit trials on a 16 GB card: `docs/evidence/g1_humanoid/training/`.
- New fine-tune runs: add date, data used, episodes, steps, hours, final loss, checkpoint path.
- G1 run: DiT blocks trained 4 (file `data/g1/run1/ckpt/dit_blocks`), episodes per model 43, 6,000 steps each, final loss (last logged): control 0.0116, human 0.0102. No overfitting: action error on never-trained episodes stayed within 0.93-1.17x the trained-episode error at steps 4,000-6,000 (`data/g1/overfit.log`; open-loop, 5 unseen video-derived episodes from one clip). Rescue: the human model continued 4,000 steps on both datasets (86 episodes). Retrain: continued from the rescue model for 4,000 steps on 158 full episodes plus 491 carry-and-drop clips.

## Results (fill in only from real runs)

G1 test: seeds 9000-9015 and 22000-22013, 30 episodes, 90 cubes.

| Arm of the experiment | Cubes sorted / 90 | Full sorts / 30 |
|---|---|---|
| Scripted control, model alone | 0 | 0 |
| Human-derived, model alone | 0 | 0 |
| Rescue model (both datasets), model alone | 2 | 0 |
| Retrained (more data + carry-and-drop clips), model alone | 1 | 0 |
| Assisted (scripted takeover; NOT the model alone), 4 layouts only | rescue model 1 of 4 full sorts; retrained model 0 of 4 | see `data/g1/RESULTS.md` |

## Evidence files

- `docs/evidence/journey/`: sim expert logs from 20 December.
- `data/` (kept out of git): recordings. They show faces, so get consent before showing them.
