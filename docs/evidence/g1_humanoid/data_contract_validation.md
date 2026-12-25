# G1 + GR00T N1.6 — data-contract validation (CPU, GPU-free)

`isaac/groot/validate_dataset.py` checks that a dataset matches
[`isaac/groot/DATA_CONTRACT.md`](../../../isaac/groot/DATA_CONTRACT.md) before it is ever
fed to GR00T. It is pure `numpy` / `scipy` / `pandas` plus `ffprobe`, reads only, and never
touches the GPU. Everything below was run with `CUDA_VISIBLE_DEVICES=""` and the conda
`gr00t` interpreter (`~/miniconda3/envs/gr00t/bin/python`).

## What the validator checks

Per dataset (`meta/` + each episode), against the G1 sort3 contract — FPS 20, 42-D state and
action, action horizon 16:

- **meta files present:** `info.json`, `episodes.jsonl`, `tasks.jsonl`, `modality.json`.
- **info.json:** `fps == 20`; `observation.state` and `action` are float with shape `[42]`.
- **modality.json slices** equal `{left_wrist_eef_9d: 0–9, right_wrist_eef_9d: 9–18, hands: 18–42}`
  for both state and action; `video.ego_view → observation.images.ego_view`;
  `annotation.human.task_description → task_index`.
- **episodes:** `episode_index` is `0..N-1` in order; every episode has a **unique integer seed**;
  train/test seeds must not overlap.
- **per-episode parquet:** required columns present; row count matches `episodes.jsonl`; length ≥ horizon 16;
  `frame_index == 0..len-1`; `task_index` in `tasks.jsonl`; timestamps finite, strictly increasing,
  spaced `1/20 s`; `observation.state`/`action` cells are 42-D `ndarray`s (the GR00T loader silently
  skips slicing otherwise), finite, and the two rot6d blocks (`3:9`, `12:18`) are orthonormal.
- **stats freshness:** `meta/stats.json` / `relative_stats.json` must not be older than the data
  (GR00T will not recompute them).
- **video (ffprobe):** present; frame count matches rows; codec `h264`, pixel format `yuv420p`;
  size and fps agree with the contract.

## Self-test — PASS

The validator carries its own self-test: it builds tiny synthetic datasets with `ffmpeg`, asserts a
clean one passes, a seed-overlapping pair is rejected, and eight specific corruptions
(non-increasing time, NaN/Inf, wrong dimension, non-orthonormal rot6d, video/row mismatch, too-short
episode, stale stats, wrong slices) are each caught. `to_lerobot.py` (the converter) has its own
self-test too.

```
$ CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/gr00t/bin/python isaac/groot/validate_dataset.py --self-test
self-test OK          # exit 0

$ CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/gr00t/bin/python isaac/groot/to_lerobot.py --self-test
self-test OK          # exit 0
```

## Against NVIDIA's bundled reference sample — correctly REJECTED

`robotics/Isaac-GR00T/demo_data/cube_to_bowl_5` is a **different embodiment** (single arm + gripper,
FPS 30, 6-D state/action, `observation.images.wrist|front`), not the G1 sort3 contract, so the
validator is expected to reject it — and does, with precise reasons:

```
$ CUDA_VISIBLE_DEVICES="" ~/miniconda3/envs/gr00t/bin/python \
    isaac/groot/validate_dataset.py robotics/Isaac-GR00T/demo_data/cube_to_bowl_5
cube_to_bowl_5: info.json fps must be 20
cube_to_bowl_5: info.json observation.state must be float with shape [42]
cube_to_bowl_5: info.json action must be float with shape [42]
cube_to_bowl_5: modality.json state slices {'single_arm': (0, 5), 'gripper': (5, 6)} != {...}
cube_to_bowl_5: modality.json video.ego_view must map to observation.images.ego_view
cube_to_bowl_5: every episode needs a unique integer seed
cube_to_bowl_5 ep 0: timestamp spacing is not 1/20 s
cube_to_bowl_5 ep 0: observation.state cells must be 42-D arrays
cube_to_bowl_5 ep 0: missing video
...
# exit 1
```

This is a passing result: the validator ran GPU-free and distinguished a non-conforming dataset
from the contract, item by item.

## What is NOT yet validated, and the exact blocker

There is **no G1 sort3 dataset on disk to validate green GPU-free.** The converter
`to_lerobot.py` consumes `RAW/{train,test}/episode_XXXX.npz` (38-D state/action + `uint8` camera
frames) recorded from Isaac Sim by `isaac/sim/expert.py --record`, which **requires the GPU**. A
search for raw episodes found none (the only `.npz` under `robotics/` are segmentation masks in
`cube_to_bowl_5_with_mask`, not raw episodes). So:

- **GPU-free, verified now:** the validator logic (self-test PASS), the converter logic (self-test
  PASS), and that the validator correctly rejects a non-conforming real dataset.
- **Needs the GPU:** recording Isaac episodes → `to_lerobot.py` → a green
  `validate_dataset.py OUT/train --test OUT/test` on real G1 data.
