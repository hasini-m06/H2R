#!/usr/bin/env bash
# CODE RED VORTEX, one command on Linux.
#   ./codered.sh                 Isaac Sim live demo if an NVIDIA GPU is present, otherwise the Studio app
#   ./codered.sh isaac [seed]    set up Isaac Sim + Isaac Lab on first run (~40 GB), then the live G1 demo
#   ./codered.sh groot           set up GR00T N1.6 (Isaac-GR00T + venv + base model, ~18 GB)
#   ./codered.sh studio          the Studio desktop app (human-video pipeline, dataset export)
#   ./codered.sh check           check this machine for the Isaac Sim + GR00T parts
set -e
ROOT=$(dirname "$(readlink -f "$0")")
cmd=${1:-}
[ -z "$cmd" ] && { command -v nvidia-smi >/dev/null && cmd=isaac || cmd=studio; }
[ $# -gt 0 ] && shift

case "$cmd" in
  isaac) exec "$ROOT/isaac/codered.sh" "$@" ;;
  groot) exec "$ROOT/isaac/groot/setup.sh" "$@" ;;
  check) "$ROOT/isaac/setup.sh" --check; echo; exec "$ROOT/isaac/groot/setup.sh" --check ;;
  studio)
    cd "$ROOT/studio"
    command -v npm >/dev/null || { echo "Install Node.js 20+ (https://nodejs.org) and run again." >&2; exit 1; }
    [ -d node_modules/electron ] || npm ci
    if [ ! -x tools/groot_export/.venv/bin/python ] && command -v python3 >/dev/null; then
      python3 -m venv tools/groot_export/.venv && tools/groot_export/.venv/bin/pip install -q -r tools/groot_export/requirements.txt \
        || echo "Python setup failed; \"Generate dataset\" will say what is missing." >&2
    fi
    exec npm start ;;
  *) echo "usage: ./codered.sh [isaac [seed]|groot|studio|check]" >&2; exit 2 ;;
esac
