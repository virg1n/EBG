#!/usr/bin/env bash
# Step 1: LoRA-Sigma EBM training & Gate-2 check on 1-4 GPUs (foreground; run in tmux).
# Examples:
#   bash run_step1.sh --smoke
#   bash run_step1.sh
#   GPUS=0,1,2,3 bash run_step1.sh
set -euo pipefail
cd "$(dirname "$0")"

export STEP1_RUN="${STEP1_RUN:-step1}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR"

exec 9>"$RUNS_DIR/$STEP1_RUN.lock"
flock -n 9 || { echo "Active run: $STEP1_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

# Discover the working research Python interpreter (same logic as run_sign.sh)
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
  echo "[step1] checking $py"
  if "$py" -c 'import sys, torch, transformers, safetensors
print(f"  python={sys.executable} torch={torch.__version__} CUDA={torch.version.cuda} GPUs={torch.cuda.device_count()}", flush=True)
if not torch.cuda.is_available(): sys.exit("  CUDA unavailable")'; then
    selected=$py
    break
  fi
done

if [[ -z "$selected" ]]; then
  echo "[step1] No usable CUDA Python interpreter found." >&2
  exit 1
fi

PYTHON=$selected
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH

NGPUS="$("$PYTHON" -c 'import torch; print(torch.cuda.device_count())')"
echo "[step1] python: $PYTHON"
echo "[step1] model:  $MODEL_PATH"
echo "[step1] GPUs:   $NGPUS (CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-all})"

LOG="$RUNS_DIR/$STEP1_RUN.log"
if [[ "$NGPUS" -gt 1 ]]; then
  "$PYTHON" -m torch.distributed.run --standalone --nproc_per_node="$NGPUS" -m ebcdlm.step1 "$@" 2>&1 | tee -a "$LOG"
else
  "$PYTHON" -m ebcdlm.step1 "$@" 2>&1 | tee -a "$LOG"
fi
