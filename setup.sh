#!/usr/bin/env bash
# LoRA Studio setup for macOS: installs what the page needs, but not the training tools, which need
# the Windows PC's NVIDIA GPU. Installs outside this folder, so copying the folder to the PC stays clean.
set -euo pipefail
cd "$(dirname "$0")"
VENV="${LORA_VENV:-$HOME/.venvs/lorastudio}"

if [ ! -x "$VENV/bin/python" ]; then
  PY=""
  for p in python3.12 python3.13 python3.11 python3; do
    if command -v "$p" >/dev/null && "$p" -c 'import sys; sys.exit(not (3, 11) <= sys.version_info[:2] <= (3, 13))'; then
      PY="$p"; break
    fi
  done
  [ -n "$PY" ] || { echo "LoRA Studio needs Python 3.11, 3.12 or 3.13. On a Mac: brew install python@3.12"; exit 1; }
  echo "Creating $VENV with $("$PY" --version)"
  "$PY" -m venv "$VENV"
fi
"$VENV/bin/python" -m pip install --quiet --upgrade pip
"$VENV/bin/python" -m pip install --quiet -r requirements-ui.txt
cp requirements-ui.txt "$VENV/installed.txt"
echo "Setup complete."
