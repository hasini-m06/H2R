#!/usr/bin/env bash
# Unattended SO-101 loop: wait for the GPU -> evaluate -> wider data -> train an increment -> evaluate -> repeat.
#   so101_loop.sh [--until "2026-12-21 08:00"] [--check]     re-run the same command to resume
# Stops: 10/10 on in, wide and out | two rounds without a better total | --until. Then the best checkpoint is
# evaluated once on a seed never used for tuning (RUN/rounds.csv, rows "final*"): that is the number to report.
# Nothing is deleted: a half-written output is renamed *.partial-<time> (watch the disk).
# env: DATA, RUN, CKPT0, STEPS (per round, 2000), NDEMOS (wide, 320), NTARGET (per round, 80), MIN_FREE_GB (50),
#      TARGET_OUT (1; 0 keeps "out" positions out of the training data), PORT (5557), GPU_MAX_USED (MiB, 3000),
#      FINAL_SEED (7777), WAIT_S (60), WAIT_PATTERN (the G1 pipeline), SO101_WIDE (stage script)
set -Eeuo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
export DATA="${DATA:-$HOME/Projects/code-red-vortex/data/so101}"
RUN="$(realpath -m "${RUN:-$DATA/loop}")"
WIDE_SH="${SO101_WIDE:-$HERE/so101_wide.sh}"
export PATH="$PATH:$HOME/miniconda3/condabin"
export GROOT_REPO="${GROOT_REPO:-$HOME/robotics/Isaac-GR00T}" PYTHONDONTWRITEBYTECODE=1
export W="$RUN/wide" PORT="${PORT:-5557}" EPISODES="${EPISODES:-10}"
CKPT0="${CKPT0:-$DATA/ckpt/checkpoint-5000}"
STEPS="${STEPS:-2000}" NDEMOS_WIDE="${NDEMOS:-320}" NTARGET="${NTARGET:-80}" FINAL_SEED="${FINAL_SEED:-7777}"
TUNE_SEED=1000 MIN_FREE_GB="${MIN_FREE_GB:-50}" WAIT_S="${WAIT_S:-60}"
UNTIL="2026-12-21 08:00" CHECK=""
while [ $# -gt 0 ]; do
  case "$1" in
    --until) UNTIL="$2"; shift 2 ;;
    --check) CHECK=1; shift ;;
    *) sed -n '2,11p' "$0"; exit 1 ;;
  esac
done
END=$(date -d "$UNTIL" +%s)

say() { echo "LOOP [$(date '+%F %T')] $*"; }
die() { say "STOPPED: $*"; exit 1; }
rounds() { python3 "$HERE/so101_rounds.py" "$@"; }

[ -x "$WIDE_SH" ] && [ -d "$CKPT0" ] && [ -f "$DATA/mimic160.hdf5" ] || die "missing $WIDE_SH, $CKPT0 or $DATA/mimic160.hdf5"
for tool in conda nvidia-smi ffmpeg python3; do command -v "$tool" >/dev/null || die "$tool not on PATH"; done
[ -z "$CHECK" ] || { say "check OK: run dir $RUN, until $UNTIL"; exit 0; }
mkdir -p "$RUN/done" "$RUN/logs" "$W"
exec 9>"$RUN/lock"; flock -n 9 || die "another loop already runs on $RUN"
exec > >(tee -a "$RUN/loop.log") 2>&1
echo $$ >"$RUN/pid"
COMMIT="$(git -C "$HERE" rev-parse --short HEAD 2>/dev/null || echo unknown)"
STAGE=start SERVER=""
stop_server() { [ -z "$SERVER" ] || { kill "$SERVER" 2>/dev/null || true; wait "$SERVER" 2>/dev/null || true; SERVER=""; }; }
trap stop_server EXIT
trap 'say "STOPPED: stage $STAGE failed. Read $RUN/logs/$STAGE.log, fix, then re-run the same command."' ERR
trap 'exit 130' INT TERM

wait_gpu() {  # three quiet checks in a row, so a gap between two G1 pipeline steps is not taken for the end
  local quiet=0 used
  while [ "$quiet" -lt 3 ]; do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
    if pgrep -f "${WAIT_PATTERN:-(^|/)bash [^ ]*g1_pipeline\.sh}" >/dev/null || [ "$used" -gt "${GPU_MAX_USED:-3000}" ]; then
      quiet=0
      say "waiting: G1 pipeline running or GPU busy (${used} MiB used)"
    else
      quiet=$((quiet + 1))
    fi
    [ "$quiet" -ge 3 ] || sleep "$WAIT_S"
  done
}
disk() {  # NEEDED_GB
  local free
  free=$(df -BG --output=avail "$RUN" | tail -1 | tr -dc 0-9)
  [ "$free" -ge $((MIN_FREE_GB + $1)) ] || die "${free} GB free, need $1 GB on top of the ${MIN_FREE_GB} GB reserve"
}
aside() { if [ -e "$1" ]; then mv "$1" "$1.partial-$(date +%s%N)"; fi; }
stage() {  # NAME TIMEOUT CHECK CMD...: skipped once done; CHECK must pass (Isaac can exit 0 after a crash)
  local name=$1 limit=$2 check=$3; shift 3
  [ -f "$RUN/done/$name" ] && return 0
  STAGE=$name
  [ -n "$SERVER" ] || wait_gpu  # our own server holds the GPU during an evaluation
  say "stage $name started"
  timeout -k 60 "$limit" "$@" </dev/null 2>&1 | tee "$RUN/logs/$name.log"
  eval "$check" || { say "STOPPED: stage $name ran but '$check' is false; read $RUN/logs/$name.log"; exit 1; }
  touch "$RUN/done/$name"
  say "stage $name done"
}

evaluate() {  # LABEL CKPT SEED
  local label=$1 ckpt=$2 seed=$3 dir="$RUN/eval/$1"
  [ -f "$RUN/done/eval-$label" ] && return 0
  STAGE="eval-$label"
  wait_gpu
  disk 2
  aside "$dir"; mkdir -p "$dir/videos"
  ! (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null || die "port $PORT is already in use (set PORT)"
  say "serving $ckpt"
  CUDA_HOME="${CUDA_HOME:-$HOME/miniconda3/envs/gr00t}" "$WIDE_SH" serve "$ckpt" </dev/null >"$dir/server.log" 2>&1 9>&- &
  SERVER=$!
  local waited=0
  until (exec 3<>"/dev/tcp/127.0.0.1/$PORT") 2>/dev/null; do
    kill -0 "$SERVER" 2>/dev/null || die "policy server exited, see $dir/server.log"
    [ $((waited += 5)) -le 900 ] || die "policy server not listening after 15 min, see $dir/server.log"
    sleep 5
  done
  RESULTS="$dir/results.jsonl" VIDEOS="$dir/videos" SEED="$seed" \
    stage "eval-$label" 2h "[ \$(wc -l <'$dir/results.jsonl') -eq $((EPISODES * 3)) ]" "$WIDE_SH" eval "$label"
  stop_server
}
score() {  # ROUND CKPT STEPS DEMOS
  rounds record "$RUN" "$1" "$2" "$3" "$4" "$RUN/eval/r$1/results.jsonl" "$COMMIT" | sed "s/^/LOOP scores /"
}
finish() {  # REASON: report the best checkpoint on a seed no decision has seen
  local n=0 best
  say "stopping: $1"
  while [ -f "$RUN/done/eval-rfinal$n" ]; do n=$((n + 1)); done
  best=$(rounds best "$RUN")
  evaluate "rfinal$n" "$best" $((FINAL_SEED + n))
  score "final$n" "$best" "$(cat "$best/../loop_steps" 2>/dev/null || echo 5000)" \
    "$(cat "$best/../loop_demos" 2>/dev/null || echo 150)"
  say "FINISHED ($1). Table: $RUN/rounds.csv  videos: $RUN/eval/*/videos"
  exit 0
}

say "start: until $UNTIL, commit $COMMIT, run dir $RUN"
disk 0
evaluate r0 "$CKPT0" "$TUNE_SEED"
score 0 "$CKPT0" 5000 150

# cube positions no training demo may start on: the tuning seed and the next final-report seeds
python3 "$HERE/so101_eval.py" --layouts "$TUNE_SEED" $(seq "$FINAL_SEED" $((FINAL_SEED + 4))) >"$RUN/keep_out.json"
export KEEP_OUT="$RUN/keep_out.json"
HDF=("$DATA/mimic160.hdf5" "$W/mimic_wide.hdf5")
steps=5000
for ((r = 1; ; r++)); do
  verdict=$(rounds decide "$RUN")
  # a finished round is replayed from its markers, so only a new one can end the loop
  if [ ! -f "$RUN/done/eval-r$r" ]; then
    [ "$verdict" = continue ] || finish "$verdict"
    [ "$(date +%s)" -lt "$END" ] || finish "time limit $UNTIL"
  fi

  if [ ! -f "$RUN/done/sources" ]; then aside "$W/scripted.hdf5"; aside "$W/scripted_annotated.hdf5"; fi
  stage sources 2h "[ -s '$W/scripted_annotated.hdf5' ] && [ \$(sed -n 's/^SCRIPTED SUCCESS \([0-9]*\)\/.*/\1/p' '$RUN/logs/sources.log') -ge 20 ]" \
    "$WIDE_SH" sources
  if [ ! -f "$RUN/done/generate" ]; then disk 75; aside "$W/mimic_wide.hdf5"; fi
  NDEMOS="$NDEMOS_WIDE" stage generate 5h "[ -s '$W/mimic_wide.hdf5' ]" "$WIDE_SH" generate

  if [ "$r" -gt 1 ]; then
    gen="$W/targeted_r$r.hdf5"
    if [ ! -f "$RUN/done/generate-r$r" ]; then
      aside "$gen"
      n=$(rounds targets "$RUN" "$RUN/targets_r$r.json")
      say "round $r: $n failed positions to add data around"
      if [ "$n" -gt 0 ]; then
        disk 25
        SO101_TARGETS="$RUN/targets_r$r.json" SO101_GEN_SEED=$((100 + r)) PYTHONPATH="$HERE" NDEMOS="$NTARGET" \
          GEN_OUT="$gen" GEN_CALLBACK=so101_targeted.register \
          stage "generate-r$r" 3h "[ -s '$gen' ]" "$WIDE_SH" generate
      else
        touch "$RUN/done/generate-r$r"
      fi
    fi
    [ ! -s "$gen" ] || HDF+=("$gen")
  fi

  set_="$RUN/lerobot_r$r" out="$RUN/ckpt_r$r"
  if [ ! -f "$RUN/done/convert-r$r" ]; then disk 10; aside "$set_"; fi
  stage "convert-r$r" 4h "[ -f '$set_/train/meta/relative_stats.json' ]" "$WIDE_SH" convert "$set_" "${HDF[@]}"
  export DSET="$set_/train"
  CKPT="$(rounds best "$RUN")"; export CKPT
  if [ ! -f "$RUN/done/smoke" ]; then disk 10; aside "$W/ckpt_smoke"; fi
  stage smoke 1h "grep -q 'SMOKE OK' '$RUN/logs/smoke.log'" "$WIDE_SH" smoke

  steps=$((steps + STEPS))
  if [ ! -f "$RUN/done/train-r$r" ]; then
    # ~1.9 s/step plus evaluation: do not start an increment that cannot be scored in time
    [ $(($(date +%s) + STEPS * 2 + 1500)) -lt "$END" ] || finish "not enough time before $UNTIL for another increment"
    disk 25
  fi
  # an interrupted increment resumes from its own newest checkpoint, so the start checkpoint is pinned
  [ -f "$out.start" ] || echo "$CKPT" >"$out.start"
  CKPT="$(cat "$out.start")" TRAIN_OUT="$out" STEPS="$STEPS" \
    stage "train-r$r" 8h "[ -d '$out/checkpoint-$STEPS' ]" "$WIDE_SH" train
  demos=$(wc -l <"$set_/train/meta/episodes.jsonl")
  echo "$steps" >"$out/loop_steps"; echo "$demos" >"$out/loop_demos"
  evaluate "r$r" "$out/checkpoint-$STEPS" "$TUNE_SEED"
  score "$r" "$out/checkpoint-$STEPS" "$steps" "$demos"
done
