# Evidence — simulation, training and evaluation runs

Every process run so far, organized **per robot**. Small artifacts (logs, charts, sample
frames) are committed here. Large artifacts (checkpoints, datasets) are **not** in git —
see [`DATA.md`](../DATA.md) for where they live and how to regenerate them.

```
docs/evidence/
  g1_humanoid/        # the PS-02 target: Unitree G1 + GR00T N1.6
    training/         # GR00T fine-tune VRAM trials (passed + failed)
    eval/             # open-loop eval + inference server
  so101_arm/          # pre-pivot reference (SO-101 arm, not PS-02)
    scene_samples/    # rendered camera frames
```

## G1 + GR00T N1.6 — fine-tune VRAM trials (16 GB card)

Goal: find a config that fits a full GR00T N1.6 fine-tune on an RTX 5060 Ti (16 GB).
Each `.log` in `g1_humanoid/training/gr00t_vram_trials/` ends with its peak GPU memory.

| Trial log | Config | Trainable | Batch | Result |
|---|---|---|---|---|
| `finetune_a_bs32.log` | default (DiT + top-4 LLM trainable) | 1.62B | 32 | **FAIL — OOM** |
| `finetune_c_bs16.log` | default | 1.62B | 16×8 | **FAIL — OOM** |
| `finetune_c_bs8.log` | default | 1.62B | 8 | **FAIL — OOM** |
| `finetune_b_noDiT_bs32.log` | DiT frozen | 528M | 32 | **FAIL — OOM** |
| `finetune_b_noDiT_bs16.log` | DiT frozen | 528M | 16 | **FAIL — OOM** |
| `finetune_b_noDiT_bs8.log` | DiT frozen | 528M | 8 | **FAIL — OOM** |
| `finetune_d_noDiT_llmtop0_bs16.log` | DiT frozen + LLM top-0 | 327M | 16 | **FAIL — OOM** |
| `finetune_d_noDiT_llmtop0_bs8.log` | DiT frozen + LLM top-0 | 327M | 8 | **PASS** — 14.7 GB, 0.53 s/step |
| `finetune_fit_bs4_ga8.log` | DiT frozen + LLM top-0 | 327M | 4×accum8 (eff. 32) | **PASS** — 15.8 GB, 1.95 s/step |
| `finetune_fit_bs4_ga8.contended_oom.log` | same, GPU shared with Isaac Sim | 327M | 4×accum8 | **FAIL — OOM (invalid: GPU not free)** |

`training/vram_and_loss.png` charts peak VRAM per trial (fits vs OOM) and the loss of the fitting run.

**Takeaway:** only a projector-only fine-tune (DiT frozen, LLM top-0) fits in 16 GB, and only
with the GPU fully free. A full fine-tune needs a 40 GB+ card (the planned 2× RTX 6000 Ada).
15K steps ≈ 8 h on 16 GB.

## G1 + GR00T N1.6 — eval

- `eval/inference_server.log` — GR00T server loaded a checkpoint on port 5555; client ping OK.
- `eval/open_loop_eval.log` + `open_loop_eval_traj0_ckpt40.jpeg` — open-loop prediction vs
  ground truth on a 40-step smoke checkpoint. Note: MSE here is on **unnormalized degrees**,
  so the raw number is not the PS-02 quality signal; a real eval uses a trained checkpoint.

## SO-101 arm (pre-pivot reference, not PS-02)

- `scene_samples/front_reset{0,1}.png`, `wrist_reset{0,1}.png` — two resets of the SO-101
  cube+bin scene showing randomization (cube pose, lighting, background). This was the
  physical-arm (PS-01-style) direction before the project was confirmed as PS-02 (G1 humanoid).

## Not in git (see ../DATA.md)

- `fit_bs4_ga8/checkpoint-40` (20 GB) — the smoke-test checkpoint.
- SO-101 HDF5 datasets (scripted, annotated, MimicGen — 2.2 GB).
These are regenerable; the manifest records their origin and size.
