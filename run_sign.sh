#!/usr/bin/env bash
# Foreground; safe to restart with the same options in tmux.
set -euo pipefail
cd "$(dirname "$0")"
export VAC_RUN="${SIGN_RUN:-sign_c1_r2}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
mkdir -p "$RUNS_DIR"
exec 9>"$RUNS_DIR/$VAC_RUN.lock"
flock -n 9 || { echo "Active run: $VAC_RUN"; exit 1; }
if [[ -z "${PYTHON:-}" ]]; then
  for py in ../dlm24/.venv/bin/python ../../dlm24/.venv/bin/python python3 python; do
    if "$py" -c 'import transformers, torch; assert torch.cuda.is_available()' >/dev/null 2>&1; then
      PYTHON="$py"
      break
    fi
  done
fi
: "${PYTHON:?Set PYTHON to the interpreter used for Day 2}"
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH
exec "$PYTHON" -m ebcdlm.sign "$@"
