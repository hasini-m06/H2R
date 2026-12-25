#!/usr/bin/env bash
# One-command GR00T N1.6 setup: clone Isaac-GR00T (pinned), build its venv, download the base model.
# Usage: ./setup.sh            full setup (idempotent; skips steps already done)
#        ./setup.sh --check    only report what is present / missing, install nothing
#
# Installs into the workspace  <repo>/robotics/  (the path the repo's train.sh / policy_client.py
# default to). Nothing system-wide. See ../../docs/DATA.md.
# Pins come from ../../versions.toml: GR00T n1.6-release, torch 2.7.1+cu128.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"

REPO_ROOT="$(cd ../.. && pwd)"
WS="$REPO_ROOT/robotics"
GROOT_REPO="$WS/Isaac-GR00T"
VENV="$WS/groot-n16-venv"
. ./groot_python.sh
PY="$(groot_python "$VENV")"
MODEL_DIR="$WS/models/GR00T-N1.6-3B"
GROOT_REF="${GROOT_REF:-n1.6-release}"        # versions.toml: installed_ref n1.6-release @ ead5283
MODEL_ID="nvidia/GR00T-N1.6-3B"

say()  { echo "groot/setup: $*"; }
have() { command -v "$1" >/dev/null 2>&1; }

check() {
  echo "=== GR00T N1.6 setup status ==="
  echo "workspace     : $WS"
  [ -d "$GROOT_REPO/.git" ] && echo "Isaac-GR00T   : present ($(git -C "$GROOT_REPO" rev-parse --short HEAD 2>/dev/null))" || echo "Isaac-GR00T   : MISSING"
  [ -x "$PY" ]              && echo "gr00t python  : present ($PY)" || echo "gr00t python  : MISSING"
  [ -x "$PY" ] && "$PY" -c 'import gr00t' 2>/dev/null && echo "import gr00t  : OK" || echo "import gr00t  : not importable"
  [ -d "$MODEL_DIR" ]      && echo "base model    : present ($(du -sh "$MODEL_DIR" 2>/dev/null | cut -f1))" || echo "base model    : MISSING"
}

[ "${1:-}" = "--check" ] && { check; exit 0; }
[ $# -eq 0 ] || { echo "usage: ./setup.sh [--check]" >&2; exit 2; }

# --- preflight ---
[ "$(uname -s)-$(uname -m)" = "Linux-x86_64" ] || { echo "needs Linux x86_64" >&2; exit 1; }
have git || { echo "install git: sudo apt install git" >&2; exit 1; }
have uv  || { echo "install uv: https://docs.astral.sh/uv/getting-started/installation/" >&2; exit 1; }
mkdir -p "$WS" "$WS/models"

# --- 1. clone Isaac-GR00T at the pinned ref ---
if [ ! -d "$GROOT_REPO/.git" ]; then
  say "cloning Isaac-GR00T @ $GROOT_REF"
  git clone --depth 1 --branch "$GROOT_REF" https://github.com/NVIDIA/Isaac-GR00T "$GROOT_REPO"
else
  say "Isaac-GR00T already cloned, skipping"
fi

# --- 2. build the venv (skip the 3.6 GB tensorrt libs, per INSTALL.md); retry on network errors ---
if [ ! -x "$PY" ] || ! "$PY" -c 'import gr00t' 2>/dev/null; then
  PY="$VENV/bin/python"  # only ever build the venv, never install into a conda env
  say "building groot-n16-venv (this is ~8.7 GB, retried on flaky network)"
  export UV_PROJECT_ENVIRONMENT="$VENV" UV_HTTP_TIMEOUT=120 UV_CONCURRENT_DOWNLOADS=3 CUDA_VISIBLE_DEVICES=""
  ( cd "$GROOT_REPO"
    for i in 1 2 3 4 5 6 7 8; do
      uv sync --frozen --no-install-package tensorrt-cu13-libs && break
      say "uv sync attempt $i failed, retrying in 60s"; sleep 60
    done )
else
  say "gr00t already importable with $PY, skipping"
fi

# --- 3. download the base model ---
if [ ! -d "$MODEL_DIR" ] || [ -z "$(ls -A "$MODEL_DIR" 2>/dev/null)" ]; then
  say "downloading $MODEL_ID (~6.2 GB)"
  "$PY" - "$MODEL_ID" "$MODEL_DIR" <<'PY'
import sys
from huggingface_hub import snapshot_download
snapshot_download(repo_id=sys.argv[1], local_dir=sys.argv[2])
print("model downloaded to", sys.argv[2])
PY
else
  say "base model already present, skipping"
fi

# --- verify ---
say "verifying"
CUDA_VISIBLE_DEVICES="" "$PY" -c 'import gr00t, torch; print("gr00t OK, torch", torch.__version__)'
echo
check
echo
say "done. Fine-tune with:  cd isaac/groot && ./train.sh   (needs a free GPU; 40 GB+ for a full fine-tune)"
