#!/usr/bin/env bash
# 4-GPU DDP Guided Reflow Distillation (DDIM-16 w=3.0,tau=0.3 -> DDIM-8 w=1.0,tau=1.0).
# Achieves 7.3x NFE reduction vs DDIM-32 (w=3.0): 9 NFE/blk vs 66 NFE/blk.
# Examples:
#   bash run_reflow_distill.sh --smoke
#   bash run_reflow_distill.sh              # default 12h (override with --hours 24)
#   bash run_reflow_distill.sh --status
#   touch runs/reflow_distill/STOP
set -euo pipefail
cd "$(dirname "$0")"

export REFLOW_RUN="${REFLOW_RUN:-reflow_distill}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR"

if [[ "${1:-}" == "--status" || "${1:-}" == "status" || "${1:-}" == "report" ]]; then
  st="$RUNS_DIR/$REFLOW_RUN/STATUS.md"
  rep="$RUNS_DIR/$REFLOW_RUN/report.md"
  if [[ -r "$st" ]]; then
    cat "$st"
    echo ""
  fi
  if [[ -r "$rep" ]]; then
    cat "$rep"
  else
    echo "No report yet at $rep (check $RUNS_DIR/$REFLOW_RUN.log)"
  fi
  exit 0
fi

exec 9>"$RUNS_DIR/$REFLOW_RUN.lock"
flock -n 9 || { echo "Active run: $REFLOW_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/dpo_v2.log" "$RUNS_DIR/lora_suite.log" "$RUNS_DIR/fewstep_diag.log" "$RUNS_DIR/${D2_RUN:-day2}.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(dpo_v2|lora_suite|fewstep_diag|run_day2)\] python: (.*)$/\2/p' "$file" | tail -n 1)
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
  echo "[reflow] checking $py"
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
  echo "[reflow] No usable CUDA+math_verify Python interpreter found." >&2
  exit 1
fi

PYTHON=$selected
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH

echo "[reflow] python: $PYTHON"
echo "[reflow] model:  $MODEL_PATH"
LOG="$RUNS_DIR/$REFLOW_RUN.log"
"$PYTHON" -m ebcdlm.reflow_distill run --run-name "$REFLOW_RUN" "$@" 2>&1 | tee -a "$LOG"
