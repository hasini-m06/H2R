#!/usr/bin/env bash
# G1 cube sort: timing check -> record -> LeRobot + validate -> GR00T N1.6 fine-tune.
#   ./g1_pipeline.sh --check          only check files and pythons (seconds, no GPU)
#   ./g1_pipeline.sh                  the whole chain; waits for a free GPU first. Re-run to resume.
#   ./g1_pipeline.sh --eval           closed loop: serve each trained model in turn and let it drive the sim
# env: RUN (output dir, default data/g1/run2), TRAIN_ON ("human control", in that order), MAX_STEPS (6000, each),
#      GPU_MAX_USED (MiB, 3000), TRAIN_LAST (last control training seed, 1179), PORT (5556), ASSIST=1 (assisted eval)
# Two models, equal episode counts and steps:
#   control  train 1000-1179 (the first 24 also check the first-try rate), test 1180-1195 (layouts.json)
#   human    train 20000-20006 (video clips) + 21000-21195 (jittered), test 20007-20008 + 22000-22013 (held-out clips)
# Both are evaluated on 9000-9015 (never recorded) and 22000-22013 (held-out clips, never trained on).
set -euo pipefail

HERE="$(cd "$(dirname "$(readlink -f "$0")")" && pwd)"
SIM="$HERE/../sim"
# data/ and robotics/ are untracked, so they live in the main checkout even when this runs from a git worktree
MAIN="$(dirname "$(git -C "$HERE" rev-parse --path-format=absolute --git-common-dir)")"
ISAAC_PY="${ISAAC_PY:-$HOME/miniconda3/envs/isaac62/bin/python}"
export GROOT_PYTHON="${GROOT_PYTHON:-$HOME/miniconda3/envs/gr00t/bin/python}"
export GROOT_REPO="${GROOT_REPO:-$HOME/robotics/Isaac-GR00T}"
export BASE_MODEL="${BASE_MODEL:-$HOME/robotics/models/GR00T-N1.6-3B}"
export DEMO_LAYOUTS="${DEMO_LAYOUTS:-$MAIN/data/processed/video_task/demo_layouts.json}"
export GROOT_PYLIBS="${GROOT_PYLIBS:-$MAIN/data/so101/pylibs}"  # zmq/msgpack for isaac62, read only
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
RUN="$(realpath -m "${RUN:-$MAIN/data/g1/run2}")"
TRAIN_ON="${TRAIN_ON:-human control}"

die() { echo "g1_pipeline: $*" >&2; exit 1; }
say() { echo "g1_pipeline [$(date +%T)]: $*"; }

check() {
  local f
  for f in "$ISAAC_PY" "$GROOT_PYTHON"; do [ -x "$f" ] || die "python not found: $f"; done
  [ -d "$GROOT_REPO" ] || die "no Isaac-GR00T checkout: $GROOT_REPO"
  [ -f "$BASE_MODEL/config.json" ] || die "no base model: $BASE_MODEL"
  [ -f "$DEMO_LAYOUTS" ] || die "no demo layouts: $DEMO_LAYOUTS"
  command -v ffmpeg >/dev/null && command -v ffprobe >/dev/null || die "ffmpeg/ffprobe not on PATH"
  CUDA_VISIBLE_DEVICES="" PYTHONPATH="$GROOT_REPO" "$GROOT_PYTHON" -c 'import gr00t, pandas, pyarrow, scipy, zmq, msgpack' \
    || die "GR00T python cannot import gr00t/pandas/zmq"
  "$ISAAC_PY" -c "import sys; sys.path.append('$GROOT_PYLIBS'); import zmq, msgpack" \
    || die "isaac62 cannot import zmq/msgpack from GROOT_PYLIBS=$GROOT_PYLIBS (needed for --eval)"
  (cd "$HERE" && "$ISAAC_PY" -c "import sys; sys.path.append('$GROOT_PYLIBS'); import policy_client") \
    || die "isaac62 cannot import policy_client (needed for --eval)"
  [ -f "$GROOT_REPO/gr00t/eval/run_gr00t_server.py" ] || die "no run_gr00t_server.py in $GROOT_REPO (needed for --eval)"
  say "check OK; output goes to $RUN"
}

wait_gpu() {
  local used
  while used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1); [ "$used" -gt "${GPU_MAX_USED:-3000}" ]; do
    say "GPU busy (${used} MiB used), waiting 60 s"; sleep 60
  done
}

count() { find "$1" -maxdepth 1 -name 'episode_*.npz' 2>/dev/null | wc -l; }

# record NAME SPLIT FIRST LAST [record_front options]. A batch is recorded once its result JSON exists; a re-run
# starts at the first batch without one. NAME.done marks a finished set, but the JSONs decide.
# shortcut: batches after a gap are recorded again; skip them one by one if gaps ever happen
record() {
  local name=$1 split=$2 first=$3 last=$4; shift 4
  local done_mark="$RUN/logs/$name-$split-$first.done" dir="$RUN/raw/$name/$split" log
  local batch=$((last - first + 1)) s=$first prev="" arg
  for arg in "$@"; do [ "$prev" != --batch ] || batch=$arg; prev=$arg; done
  while [ "$s" -le "$last" ] && [ -f "$RUN/logs/front_sort_${s}_$name-$split.json" ]; do s=$((s + batch)); done
  if [ "$s" -gt "$last" ]; then touch "$done_mark"; say "$name $split $first-$last already recorded"; return 0; fi
  wait_gpu
  say "recording $name $split seeds $s-$last -> $dir"
  log="$RUN/logs/$name-$split-$s.log"
  # record_front writes one result JSON per batch into the current directory
  if (cd "$RUN/logs" && "$ISAAC_PY" -u "$SIM/record_front.py" --task sort --seeds "$s" "$last" --record "$dir" \
        --tag "$name-$split" "$@" </dev/null 2>&1 | tee "$log") \
      && [ -f "$RUN/logs/front_sort_$((last - batch + 1))_$name-$split.json" ]; then
    complete "$log" $(((last - s + batch) / batch)) EXPERT
    touch "$done_mark"
  else
    die "recording $name $split did not finish; $(count "$dir") episodes are on disk. Re-run to continue"
  fi
}

# the same number of training episodes for both sets: the first N of each, as links
convert() {
  local set n=0 have dir f
  for set in control human; do
    [ "$(count "$RUN/raw/$set/test")" -gt 0 ] || die "$set: no successful test episode"
    have=$(count "$RUN/raw/$set/train")
    if [ "$n" = 0 ] || [ "$have" -lt "$n" ]; then n=$have; fi
  done
  [ "$n" -gt 0 ] || die "a training set has no successful episode"
  say "training episodes per model: $n"
  for set in control human; do
    dir="$RUN/balanced-$n/$set"
    mkdir -p "$dir/train"
    find "$dir/train" -type l -delete  # links from an earlier run, so exactly n remain
    ln -sfn "$RUN/raw/$set/test" "$dir/test"
    while read -r f; do ln -sfn "$f" "$dir/train/"; done < <(find "$RUN/raw/$set/train" -name 'episode_*.npz' | sort | head -n "$n")
    if [ -f "$RUN/lerobot-$n/$set/test/meta/episodes.jsonl" ]; then say "$set already converted"
    else
      local out="$RUN/lerobot-$n/$set"
      [ ! -e "$out" ] || mv -T "$out" "$out.partial-$(date +%s%N)"  # a crashed conversion: set aside, not deleted
      "$GROOT_PYTHON" "$HERE/to_lerobot.py" "$dir" "$out"  # also validates train against test
    fi
    ln -sfn "$RUN/lerobot-$n/$set" "$RUN/lerobot-$set"
  done
}

# record_front prints one mode label per batch; the exact expected label is required.
complete() {  # LOG BATCHES EXPERT|MODEL|ASSISTED
  local expected=$3
  local got
  case "$expected" in EXPERT|MODEL|ASSISTED) ;; *) die "invalid expected result mode: $expected" ;; esac
  got=$(grep -cE "^$expected " "$1") || true
  [ "$got" = "$2" ] || die "incomplete $expected results ($got of $2 batches), see $1"
}

evaluate() {  # SET (control|human)
  local set=$1 port="${PORT:-5556}" server range expected=MODEL assist_args=()
  if [ "${ASSIST:-0}" = "1" ]; then expected=ASSISTED; assist_args=(--assist); fi
  wait_gpu
  mkdir -p "$RUN/eval/$set"
  (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null && die "port $port is already in use (set PORT)"
  CUDA_HOME="$(dirname "$(dirname "$GROOT_PYTHON")")" OUT="$RUN/ckpt/$set" PORT="$port" bash "$HERE/serve.sh" >"$RUN/eval/$set/server.log" 2>&1 &
  server=$!
  trap "kill $server 2>/dev/null || true" EXIT
  say "waiting for the $set policy server (log: $RUN/eval/$set/server.log)"
  until (exec 3<>"/dev/tcp/127.0.0.1/$port") 2>/dev/null; do
    kill -0 "$server" 2>/dev/null || die "server exited, see $RUN/eval/$set/server.log"
    sleep 5
  done
  for range in "9000 9015 4" "22000 22013 ${BATCH22:-7}"; do
    read -r first last batch <<<"$range"
    [ -z "${ONLY:-}" ] || [ "$first" = "$ONLY" ] || continue  # ONLY=22000 reruns just that range
    (cd "$RUN/eval/$set" && CODERED_VIDEOS="$RUN/eval/$set/videos" "$ISAAC_PY" -u "$SIM/record_front.py" --task sort \
       --seeds "$first" "$last" --batch "$batch" --groot "127.0.0.1:$port" "${assist_args[@]}" </dev/null 2>&1 | tee "eval-$first.log")
    complete "$RUN/eval/$set/eval-$first.log" $(((last - first + 1) / batch)) "$expected"
  done
  kill "$server"; wait "$server" 2>/dev/null || true
  trap - EXIT
}

[ "${BASH_SOURCE[0]}" = "$0" ] || return 0  # sourced by the tests: functions only

case "${1:-}" in
  --check) check; exit 0 ;;
  --eval)
    check
    for set in $TRAIN_ON; do
      if [ -d "$RUN/ckpt/$set" ]; then evaluate "$set"; else say "no $set model yet, skipped"; fi
    done
    grep -HE '^(MODEL|ASSISTED) ' "$RUN"/eval/*/eval-*.log || die "no results"
    exit 0 ;;
  "") ;;
  *) die "usage: ./g1_pipeline.sh [--check | --eval]" ;;
esac

check
mkdir -p "$RUN/logs"
git -C "$HERE" rev-parse HEAD >"$RUN/logs/code_ref.txt"
git -C "$HERE" diff HEAD >"$RUN/logs/code.diff"

# 1. check time and first-try rate on the first 24 training seeds (kept, so no time is wasted)
wait_gpu
start=$SECONDS
record control train 1000 1023 --no-video --batch 8
took=$((SECONDS - start)); got=$(count "$RUN/raw/control/train")
[ "$got" -ge "${MIN_CLEAN:-8}" ] || die "only $got of 24 seeds were sorted without a miss (MIN_CLEAN ${MIN_CLEAN:-8}); fix the grasp in record_front.py first"
say "timing check: $got successful episodes on disk, 24 seeds took ${took} s (includes simulator start)"
control=$((${TRAIN_LAST:-1179} - 1023 + 16))
say "about $((took / 24)) s per seed at most; $((219 + control)) more seeds follow (human 219, control $control)"

# 2. bulk recording, human-derived first
record human train 20000 20006 --no-video --batch 7
record human train 21000 21097 --no-video --batch 7
record human test 20007 20008 --no-video
record human test 22000 22013 --no-video --batch 7
record human train 21098 21195 --no-video --batch 7
record control train 1024 "${TRAIN_LAST:-1179}" --no-video --batch 8
record control test 1180 1195 --no-video --batch 8

# 3. equal-sized sets -> LeRobot + validation
convert

# 4. training, one model per set, same steps (train.sh validates again; a re-run resumes from the last checkpoint)
for set in $TRAIN_ON; do
  wait_gpu
  say "training the $set model -> $RUN/ckpt/$set"
  DATA="$RUN/lerobot-$set" OUT="$RUN/ckpt/$set" MAX_STEPS="${MAX_STEPS:-6000}" \
    conda run --no-capture-output -n gr00t bash "$HERE/train.sh" 2>&1 | tee -a "$RUN/logs/train-$set.log"
done
say "done. Evaluate with: $HERE/g1_pipeline.sh --eval"
