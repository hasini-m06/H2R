#!/usr/bin/env bash
# Wider-variety SO-101 data -> continued fine-tune -> split evaluation. Run the steps in order, one at a time,
# only when the GPU is free. Times are ESTIMATES from the first run's logs, not measurements of this one.
#
#   0  DSET=$DATA/lerobot/train so101_wide.sh smoke   FIRST: proves the old checkpoint loads  est. 5-10 min
#   1  so101_wide.sh sources    40 varied scripted demos + annotation     est. 20-30 min
#   2  so101_wide.sh generate   320 MimicGen demos, ~70 GB                est. 1-1.5 h
#   3  so101_wide.sh convert    old 160 + new -> LeRobot + stats          est. 30-45 min
#   4  so101_wide.sh smoke      10 training steps from the old checkpoint est. 5-10 min
#   5  so101_wide.sh train      5000 steps (~1.9 s/step)                  est. 2.7 h
#   6  so101_wide.sh serve CKPT  (terminal A)                             est. 1-2 min to load
#      so101_wide.sh eval LABEL  (terminal B; 30 episodes)                est. 15-30 min
#      Run step 6 once for the old checkpoint and once for the new one.
# Env overrides: DSET (training set), DATA, SIM, CKPT (start checkpoint), STEPS, NSRC, NDEMOS, NENVS, GROOT_REPO.
# For so101_loop.sh (unattended): W, GEN_OUT, GEN_CALLBACK, TRAIN_OUT, KEEP_OUT, SEED, RESULTS, VIDEOS, PORT, EPISODES.
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
DATA="${DATA:-$HOME/Projects/code-red-vortex/data/so101}"
SIM="${SIM:-$HOME/robotics/so101_pickplace}"
MIMIC="$HOME/robotics/IsaacLab/scripts/imitation_learning/isaaclab_mimic"
W="${W:-$DATA/wide}"
DSET="${DSET:-$W/lerobot/train}"
export GROOT_OVERRIDE_STATS=1  # see train_lowmem.py
export GROOT_REPO="${GROOT_REPO:-$HOME/robotics/Isaac-GR00T}"
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
TASK=SO101-PickPlace-Bin-Wide-IK-Abs
isaac() { conda run --no-capture-output -n isaac62 python "$@"; }
gr00t() { conda run --no-capture-output -n gr00t python "$@"; }
die() { echo "so101_wide.sh: $*" >&2; exit 1; }
new() { [ ! -e "$1" ] || die "$1 exists; move it away first"; }

train() {  # OUT STEPS SAVE_EVERY
  local ckpt="${CKPT:-$(ls -d "$DATA"/ckpt/checkpoint-* 2>/dev/null | sort -V | tail -n 1)}"
  [ -d "$ckpt" ] || die "no start checkpoint (set CKPT)"
  mkdir -p "$1"
  git -C "$GROOT_REPO" rev-parse HEAD > "$1/gr00t_ref.txt"  # serve.sh requires it
  echo "starting from $ckpt"
  # a new output dir gives a fresh LR schedule; re-running with the same one resumes its newest checkpoint
  gr00t "$HERE/train_lowmem.py" --base-model-path "$ckpt" --dataset-path "$DSET" \
    --embodiment-tag NEW_EMBODIMENT --modality-config-path "$HERE/so101_config.py" --output-dir "$1" \
    --no-tune-diffusion-model --global-batch-size 4 --gradient-accumulation-steps 8 --learning-rate 1e-4 \
    --max-steps "$2" --save-steps "$3" --save-total-limit 5 \
    --color-jitter-params brightness 0.3 contrast 0.4 saturation 0.5 hue 0.08 --dataloader-num-workers 2
}

case "${1:-}" in
sources)
  mkdir -p "$W"; new "$W/scripted.hdf5"; new "$W/scripted_annotated.hdf5"
  cd "$SIM"
  isaac scripts/scripted_demos.py --task "$TASK-v0" --vary --seed 7 --num_episodes "${NSRC:-40}" \
    --dataset_file "$W/scripted.hdf5"  # check the "SCRIPTED SUCCESS n/40" line: under ~20 means fix the script
  isaac "$MIMIC/annotate_demos.py" --task "$TASK-Mimic-v0" --external_callback so101_pickplace.register \
    --auto --enable_cameras --input_file "$W/scripted.hdf5" --output_file "$W/scripted_annotated.hdf5"
  ;;
generate)
  GEN_OUT="${GEN_OUT:-$W/mimic_wide.hdf5}"
  new "$GEN_OUT"; mkdir -p "$(dirname "$GEN_OUT")"; cd "$SIM"
  isaac "$MIMIC/generate_dataset.py" --task "$TASK-Mimic-v0" --external_callback "${GEN_CALLBACK:-so101_pickplace.register}" \
    --input_file "$W/scripted_annotated.hdf5" --output_file "$GEN_OUT" \
    --generation_num_trials "${NDEMOS:-320}" --num_envs "${NENVS:-8}"
  ;;
convert)  # [OUT_DIR IN.hdf5...]: no test split; default: the two original files with 20 held out
  if [ -n "${2:-}" ]; then
    out="$2"; shift 2; new "$out"
    isaac "$HERE/so101_to_lerobot.py" "$@" "$out" ${KEEP_OUT:+--keep-out "$KEEP_OUT"}
    cd "$HERE" && gr00t so101_check.py "$out/train"
  else
    new "$W/lerobot"
    isaac "$HERE/so101_to_lerobot.py" "$DATA/mimic160.hdf5" "$W/mimic_wide.hdf5" "$W/lerobot" --test 20
    cd "$HERE" && gr00t so101_check.py "$W/lerobot/train" "$W/lerobot/test"
  fi
  ;;
smoke)
  new "$W/ckpt_smoke"; train "$W/ckpt_smoke" 10 10
  gr00t - "$W/ckpt_smoke/checkpoint-10/statistics.json" "$DSET/meta/stats.json" <<'PY'
import json, sys
ckpt, data = (json.load(open(p)) for p in sys.argv[1:])
for kind, key in (("state", "observation.state"), ("action", "action")):
    for bound in ("min", "max"):
        got, want = ckpt["new_embodiment"][kind]["single_arm"][bound], data[key][bound][:5]
        assert max(abs(a - b) for a, b in zip(got, want)) < 1e-4, f"checkpoint kept old {kind} {bound}: {got} != {want}"
print("SMOKE OK: checkpoint uses this dataset's statistics")
PY
  ;;
train) train "${TRAIN_OUT:-$DATA/ckpt_wide}" "${STEPS:-5000}" 1000 ;;
serve)
  [ -n "${2:-}" ] || die "give a checkpoint directory"
  GROOT_PYTHON="$(conda run -n gr00t which python)" exec "$HERE/serve.sh" "$2"  # exec: the caller's kill reaches it
  ;;
eval)
  [ -n "${2:-}" ] || die "give a label naming the served checkpoint"
  cd "$SIM"
  GROOT_PYLIBS="$DATA/pylibs" isaac "$HERE/so101_eval.py" --label "$2" --episodes "${EPISODES:-10}" --max_steps 600 \
    --results "${RESULTS:-$DATA/eval_results.jsonl}" --seed "${SEED:-1000}" --port "${PORT:-5555}" \
    ${VIDEOS:+--videos "$VIDEOS"}
  ;;
*) sed -n '2,16p' "$0"; exit 1 ;;
esac
