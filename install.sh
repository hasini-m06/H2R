#!/usr/bin/env bash
# CODE RED VORTEX installer for Linux. Paste in a terminal:
#   curl -fsSL https://raw.githubusercontent.com/tharunpista/code-red-vortex/main/install.sh | bash
# Installs git if missing, clones (or updates) the repo into the current folder, then runs codered.sh.
set -e
REPO=https://github.com/tharunpista/code-red-vortex.git
REF=${CODERED_REF:-v0.1.0}   # a tagged release; set CODERED_REF=main for the latest code
DIR="$PWD/code-red-vortex"

if ! command -v git >/dev/null; then
  command -v apt-get >/dev/null || { echo "Install git and paste the command again." >&2; exit 1; }
  echo "Installing git..."
  sudo apt-get update -qq && sudo apt-get install -y -qq git
fi

if [ -d "$DIR/.git" ]; then
  echo "Updating $DIR to $REF"
  git -C "$DIR" fetch -q --depth 1 origin "$REF" && git -C "$DIR" checkout -q FETCH_HEAD
else
  git clone -q --depth 1 --branch "$REF" "$REPO" "$DIR"
fi

# stdin is this script when piped from curl; give the setup the keyboard back for the licence prompt.
exec "$DIR/codered.sh" "$@" < /dev/tty
