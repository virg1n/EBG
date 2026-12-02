#!/usr/bin/env bash
# Option 1: Zero-shot compact Math PRM benchmark (~3.1 GB model, ~1-2 min on 1 GPU).
# Uses online HF download (does NOT set HF_HUB_OFFLINE=1).
# Examples:
#   bash run_prm_probe.sh
#   bash run_prm_probe.sh --cleanup-cache
#   bash run_prm_probe.sh --prm-model Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B
set -euo pipefail
cd "$(dirname "$0")"

export PRM_RUN="${PRM_RUN:-prm_probe}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
mkdir -p "$RUNS_DIR" "$HF_HOME"

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="${GPUS%%,*}"
else
  export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
fi

# Discover working research Python interpreter
if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/vac.log" "$RUNS_DIR/${D2_RUN:-day2}.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(vacation|run_day2)\] python: (.*)$/\2/p' "$file" | tail -n 1)
      if [[ -n "$last_py" ]]; then candidates+=("$last_py"); fi
    fi
  done
  candidates+=(../dlm24/.venv/bin/python ../../dlm24/.venv/bin/python .venv/bin/python python3 python)
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then candidates+=("$VIRTUAL_ENV/bin/python"); fi
  if [[ -n "${CONDA_PREFIX:-}" ]]; then candidates+=("$CONDA_PREFIX/bin/python"); fi
  if command -v conda >/dev/null 2>&1; then
    conda_base=$(conda info --base 2>/dev/null || true)
    if [[ -n "$conda_base" ]]; then candidates+=("$conda_base"/envs/*/bin/python); fi
  fi
  if [[ -r "$HOME/.conda/environments.txt" ]]; then
    while IFS= read -r prefix; do
      if [[ -n "$prefix" ]]; then candidates+=("$prefix/bin/python"); fi
    done < "$HOME/.conda/environments.txt"
  fi
fi

selected=""
declare -A checked=()
for candidate in "${candidates[@]}"; do
  py=$(command -v -- "$candidate" || true)
  if [[ -z "$py" || ! -x "$py" || -n "${checked[$py]:-}" ]]; then continue; fi
  checked[$py]=1
  echo "[prm_probe] checking $py"
  if "$py" -c 'import sys, torch, transformers
print(f"  python={sys.executable} torch={torch.__version__} CUDA={torch.version.cuda} GPUs={torch.cuda.device_count()}", flush=True)
if not torch.cuda.is_available(): sys.exit("  CUDA unavailable")'; then
    selected=$py
    break
  fi
done

if [[ -z "$selected" ]]; then
  echo "[prm_probe] No usable CUDA Python interpreter found." >&2
  exit 1
fi

PYTHON=$selected
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH

echo "[prm_probe] python: $PYTHON"
echo "[prm_probe] sigma:  $MODEL_PATH"
exec "$PYTHON" -m ebcdlm.prm_probe "$@"
