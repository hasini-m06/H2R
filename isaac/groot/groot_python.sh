# Sourced by setup.sh and serve.sh: print the GR00T python to use.
# $GROOT_PYTHON, else the venv in $1 if it exists, else the conda env `gr00t`, else the venv path (to be built).
groot_python() {
  local venv="$1/bin/python" py
  if [ -n "${GROOT_PYTHON:-}" ]; then echo "$GROOT_PYTHON"; return; fi
  if [ ! -x "$venv" ]; then
    py="$("${CONDA_EXE:-conda}" info --base 2>/dev/null || echo "$HOME/miniconda3")/envs/gr00t/bin/python"
    if [ -x "$py" ]; then echo "$py"; return; fi
  fi
  echo "$venv"
}
