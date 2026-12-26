#!/usr/bin/env bash
# Starts LoRA Studio on macOS: sets it up the first time, loads your keys if there are any, opens the page.
#   ./loraStudio.sh          the real thing (training needs the Windows PC: use loraStudio.bat there)
#   ./loraStudio.sh --demo   Chat and Voice give sample replies, to try the page without a trained LoRA
# Other options are passed on, e.g. --port 7872. Press Ctrl+C, or Quit on the page, to stop.
set -euo pipefail
cd "$(dirname "$0")"
VENV="${LORA_VENV:-$HOME/.venvs/lorastudio}"

if [ ! -x "$VENV/bin/python" ] || ! cmp -s requirements-ui.txt "$VENV/installed.txt"; then
  echo "Setting up LoRA Studio. This takes a minute or two."
  ./setup.sh
fi

load_key() {   # load_key VARIABLE file: a variable that's already set wins
  if [ -n "${!1:-}" ]; then
    echo "$1: already set"
  elif [ -s "$2" ]; then
    export "$1=$(tr -d '[:space:]' < "$2")"
    echo "$1: loaded from $2"
  fi
}
load_key ELEVENLABS_API_KEY elevenlabs_key.txt
load_key HF_TOKEN hf_token.txt

exec "$VENV/bin/python" lora/app.py "$@"
