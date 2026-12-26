#!/usr/bin/env bash
# Projector-only GR00T N1.6 fine-tune for a 16 GB card. Close Isaac Sim first (it holds GPU memory).
# Usage: ./train.sh [extra launch_finetune args]
# env: DATA, OUT, BATCH, ACCUM, MAX_STEPS, GROOT_REPO (Isaac-GR00T checkout), GROOT_PYTHON (N1.6 venv python),
#      BASE_MODEL (GR00T-N1.6-3B snapshot dir; default: the Hugging Face cache entry for that model)
# Defaults: ../robotics/Isaac-GR00T and ../robotics/groot-n16-venv/bin/python, where ../ is the parent of this project.
# Re-running with the same OUT resumes from its last checkpoint.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
WORKSPACE="$(dirname "$(dirname "$HERE")")/robotics"
GROOT_REPO="${GROOT_REPO:-$WORKSPACE/Isaac-GR00T}"
PY="${GROOT_PYTHON:-$WORKSPACE/groot-n16-venv/bin/python}"
BASE_MODEL="${BASE_MODEL:-$HOME/.cache/huggingface/hub/models--nvidia--GR00T-N1.6-3B/snapshots/d0814e7ecb19202e7c8468b46098b0b7ef3a6d61}"
DATA="$(realpath -m "${DATA:-$HERE/data}")"
OUT="$(realpath -m "${OUT:-$HERE/outputs/sort3}")"

die() { echo "train.sh: $*" >&2; exit 1; }
export GROOT_REPO  # train_lowmem.py has its own default
[ -d "$GROOT_REPO" ] || die "Isaac-GR00T checkout not found: $GROOT_REPO (set GROOT_REPO)"
[ -x "$PY" ] || die "GR00T python not found or not executable: $PY (set GROOT_PYTHON)"
[ -d "$BASE_MODEL" ] || die "base model not found: $BASE_MODEL (set BASE_MODEL to a GR00T-N1.6-3B snapshot)"

export PYTHONPATH="$GROOT_REPO" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# never `uv run` here: it would sync Isaac-GR00T/.venv
"$PY" "$HERE/validate_dataset.py" "$DATA/train" --test "$DATA/test"

(cd "$HERE" && "$PY" g1_sort_config.py --trim-stats "$DATA/train")

# DIT_BLOCKS: DiT blocks to train as well (accuracy). Probed once and stored beside OUT, so every model
# of a run uses the same recipe; falls back to 0 (projector only) only if 20 steps run out of GPU memory.
recipe="$(dirname "$OUT")/dit_blocks"
if [ ! -f "$recipe" ]; then
  want="${DIT_BLOCKS:-4}"
  log="$(dirname "$OUT")/probe-dit.log"
  mkdir -p "$(dirname "$OUT")"
  if [ "$want" != 0 ] && ! GROOT_DIT_BLOCKS="$want" "$PY" "$HERE/train_lowmem.py" \
      --base-model-path "$BASE_MODEL" --dataset-path "$DATA/train" --embodiment-tag NEW_EMBODIMENT \
      --modality-config-path "$HERE/g1_sort_config.py" --output-dir "$(dirname "$OUT")/probe-dit" \
      --no-tune-diffusion-model --global-batch-size "${BATCH:-4}" \
      --gradient-accumulation-steps "${ACCUM:-8}" --max-steps 20 2>&1 | tee "$log"; then
    grep -qE 'CUDA out of memory|CUDA error: out of memory|OutOfMemoryError|CUDA_ERROR_OUT_OF_MEMORY' "$log" \
      || die "the DiT probe failed, and not for lack of GPU memory; see $log"
    echo "train.sh: $want DiT blocks do not fit on the GPU, using projector only" >&2
    want=0
  fi
  echo "$want" > "$recipe"
fi
export GROOT_DIT_BLOCKS="$(cat "$recipe")"
echo "train.sh: DiT blocks trained: $GROOT_DIT_BLOCKS"

# resuming writes today's config beside weights trained for another action layout, and the client cannot tell
last="$(ls -d "$OUT"/checkpoint-* 2>/dev/null | sort -V | tail -n 1 || true)"
if [ -n "$last" ]; then
  (cd "$HERE" && "$PY" g1_sort_config.py --same-actions "$last") || die "$last was trained with another action layout; use a new OUT"
fi

mkdir -p "$OUT"
git -C "$GROOT_REPO" rev-parse HEAD > "$OUT/gr00t_ref.txt"

# global_batch_size is the per-step batch; accumulation multiplies it (4 x 8 = 32 effective)
exec "$PY" "$HERE/train_lowmem.py" \
  --base-model-path "$BASE_MODEL" \
  --dataset-path "$DATA/train" \
  --embodiment-tag NEW_EMBODIMENT \
  --modality-config-path "$HERE/g1_sort_config.py" \
  --output-dir "$OUT" \
  --no-tune-diffusion-model \
  --global-batch-size "${BATCH:-4}" \
  --gradient-accumulation-steps "${ACCUM:-8}" \
  --learning-rate 1e-4 \
  --max-steps "${MAX_STEPS:-10000}" \
  --save-steps 1000 \
  --save-total-limit 3 \
  --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 \
  --dataloader-num-workers "${WORKERS:-4}" \
  "$@"
