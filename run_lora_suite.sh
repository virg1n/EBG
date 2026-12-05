#!/usr/bin/env bash
# 12-Hour 4-GPU (2x2-GPU DDP) LoRA Experiment Suite on Sigma-3B-instruct:
#   GPUs 0,1 (DDP, 12h): fewstep_distill  (Progressive 2-to-1 DDIM-16 -> DDIM-8 Trajectory Distillation)
#   GPUs 2,3 (DDP, 12h): diff_rft_dpo     (Online Diffusion-DPO + RFT Anchor on DDIM-16 LoRA)
# Examples:
#   bash run_lora_suite.sh --smoke
#   bash run_lora_suite.sh
#   bash run_lora_suite.sh --status
#   touch runs/lora_suite/STOP
set -euo pipefail
cd "$(dirname "$0")"

export LORA_RUN="${LORA_RUN:-lora_suite}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR"

if [[ "${1:-}" == "--status" || "${1:-}" == "status" || "${1:-}" == "report" ]]; then
  rep="$RUNS_DIR/$LORA_RUN/report.md"
  st="$RUNS_DIR/$LORA_RUN/STATUS.md"
  if [[ -r "$st" ]]; then
    cat "$st"
    echo ""
  fi
  if [[ -r "$rep" ]]; then
    cat "$rep"
  else
    echo "No report yet at $rep (check $RUNS_DIR/$LORA_RUN.log)"
  fi
  exit 0
fi

exec 9>"$RUNS_DIR/$LORA_RUN.lock"
flock -n 9 || { echo "Active run: $LORA_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/fewstep_diag.log" "$RUNS_DIR/code_diag.log" "$RUNS_DIR/sigma_rl_suite.log" "$RUNS_DIR/elbo_rl.log" "$RUNS_DIR/${D2_RUN:-day2}.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(fewstep_diag|code_diag|sigma_rl_suite|elbo_rl|run_day2)\] python: (.*)$/\2/p' "$file" | tail -n 1)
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
  echo "[lora_suite] checking $py"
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
  echo "[lora_suite] No usable CUDA+math_verify Python interpreter found." >&2
  exit 1
fi

PYTHON=$selected
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH

echo "[lora_suite] python: $PYTHON"
echo "[lora_suite] model:  $MODEL_PATH"
if [[ "${1:-}" == "--eval-ddim32" ]]; then
  shift
  "$PYTHON" -m ebcdlm.lora_suite eval-ckpt \
    --ckpt "$RUNS_DIR/$LORA_RUN/diff_rft_dpo/best.pt" \
    --steps 32 --panel test "$@"
  exit 0
fi
LOG="$RUNS_DIR/$LORA_RUN.log"
"$PYTHON" -m ebcdlm.lora_suite run --run-name "$LORA_RUN" "$@" 2>&1 | tee -a "$LOG"
