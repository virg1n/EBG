#!/usr/bin/env bash
# 12-hour 4-GPU parallel RL pilot (1 GPU per arm: score_grpo, ebm_grpo, ebm_iter, sigma_lora_grpo).
# Safe to run in tmux and restart to resume from each arm's last.pt.
# Examples:
#   bash run_rl_pilot.sh --smoke          # ~3 min end-to-end verification of all 4 arms
#   bash run_rl_pilot.sh                  # full 12-hour 4-GPU pilot
#   bash run_rl_pilot.sh --hours 14       # custom wall-clock budget
#   touch runs/rl_pilot/STOP              # graceful stop
set -euo pipefail
cd "$(dirname "$0")"

export RL_RUN="${RL_RUN:-rl_pilot}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR"

exec 9>"$RUNS_DIR/$RL_RUN.lock"
flock -n 9 || { echo "Active run: $RL_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

# Discover the working research Python interpreter (same logic as run_sign.sh / run_step1.sh)
if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/vac.log" "$RUNS_DIR/${D2_RUN:-day2}.log" "$RUNS_DIR/step1.log" "$RUNS_DIR/step1_reg.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(vacation|run_day2|step1)\] python: (.*)$/\2/p' "$file" | tail -n 1)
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
  echo "[rl_pilot] checking $py"
  if "$py" -c 'import sys, torch, transformers, safetensors
from ebcdlm import grading as g
print(f"  python={sys.executable} torch={torch.__version__} CUDA={torch.version.cuda} GPUs={torch.cuda.device_count()}", flush=True)
if not torch.cuda.is_available(): sys.exit("  CUDA unavailable")
if not g.HAVE_MATH_VERIFY: sys.exit(f"  math_verify unavailable: {g.MV_SELFTEST}")'; then
    selected=$py
    break
  fi
done

if [[ -z "$selected" ]]; then
  echo "[rl_pilot] No usable CUDA+math_verify Python interpreter found." >&2
  exit 1
fi

PYTHON=$selected
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH

echo "[rl_pilot] python: $PYTHON"
echo "[rl_pilot] model:  $MODEL_PATH"
LOG="$RUNS_DIR/$RL_RUN.log"
"$PYTHON" -m ebcdlm.rl_pilot run "$@" 2>&1 | tee -a "$LOG"
