# Evaluation

How every number in this repository is measured, and how to reproduce it.

## Seeds

| Use | Seeds | Source |
|---|---|---|
| Studio human-demo layouts (training) | 5000–5009, 3 takes each = 30 clips | `studio/web/core/human-demo.js` |
| Held-out evaluation (both halves) | 9000–9029 | never used for training data; `isaac/sim/bc.py` refuses them |
| Isaac recording, sort | 1000–1199 | `isaac/README.md` |
| Isaac recording, stack | 1200–1399 | `isaac/README.md` |

Seeds 9000–9015 were used while tuning the Isaac scripted expert, so they are not held out **for the script**. They stay held out for any learned policy.

## Metrics (PS-02)

| Metric | Definition |
|---|---|
| Correct cubes | cubes resting inside the bin of their colour at episode end, out of 90 (30 episodes × 3) |
| Full successes | episodes with all three cubes correct, out of 30 |
| Falls | episodes where the robot falls (N/A on the fixed base; reported as 0 with that note) |
| Drops | cubes released or slipped outside a bin |
| Retries | extra pick attempts beyond one per cube |
| Completion time | seconds to the last correct placement, successful episodes only |
| Changed-appearance success | full-success fraction on scenes with changed lighting, textures and cube shades |
| Ablation | base vs adapted vs no-human-data on ≥ 10 matched held-out seeds, absolute percentage points with paired 95% CIs |

## Reproduce

| Number | Command |
|---|---|
| Studio pipeline accuracy, gates, mock post-train | `cd studio && npm test` (the assertions are the numbers in `studio/README.md`) |
| Dataset validation (982 checks) | `cd studio && node tools/export-dataset.js && python tools/groot_export/export.py --overwrite` → `data/export/validation/report.json` |
| Isaac scripted sort / stack | `isaac/run.sh sort 9000 9029`, `isaac/run.sh stack 9000 9029` → `isaac/sim/expert_<task>_9000.json` |
| Isaac failure stages | `cd isaac/sim && python analyse.py expert_sort_9000.json` |

## Lineage

Every training row must be traceable to the human clip it came from. One JSON line per Isaac episode, in `lineage.jsonl`:

```json
{"clip_id": "clip_007", "layout_seed": 5002, "reconstruction": "processed/human_demos/clip_007/reconstruction.json",
 "gates": "pass", "isaac_seed": 1012, "isaac_episode": "episode_000012", "retarget_config": "isaac/sim/common.py@<commit>",
 "training_run": "<run id>"}
```

The Studio export writes per-episode lineage (clip, frames, calibration). The Isaac recorder stores source clip and seed for video-derived episodes (`meta/episodes.jsonl`), not the `lineage.jsonl` format above.

## Status

| Result | State |
|---|---|
| Studio pipeline (own simulator) | measured, see `studio/README.md` |
| Isaac scripted sort, seeds 9000–9015 | 6/16 full, 32/48 cubes, older script; see `isaac/STATS.md` |
| Isaac, 30 held-out episodes | not measured |
| GR00T base vs adapted vs no-human-data | not measured: no G1 fine-tune yet (only an SO-101 one) |
| Changed-appearance scenes | not measured |
