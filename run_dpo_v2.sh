#!/usr/bin/env bash
# 24-Hour 4-GPU DDP Upgraded Diffusion-DPO + RFT (dpo_v2) on Sigma-3B-instruct.
#   - Coding pool: APPS intro+interview (~2.2k+) + MBPP train (374)
#   - Math pool:   MATH L3-L5 (~6k)
#   - Self-conditioning (x_sc, p=0.5), mid-to-late timestep focus, cosine LR (2e-5 -> 2e-6)
#   - 2-seed Dev selection + automatic final paired Test at BOTH DDIM-16 and DDIM-32
# Examples:
#   bash run_dpo_v2.sh --smoke
#   bash run_dpo_v2.sh
#   bash run_dpo_v2.sh --status
#   touch runs/dpo_v2/STOP
set -euo pipefail
cd "$(dirname "$0")"

export DPO2_RUN="${DPO2_RUN:-dpo_v2}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR"

if [[ "${1:-}" == "--status" || "${1:-}" == "status" || "${1:-}" == "report" ]]; then
  st="$RUNS_DIR/$DPO2_RUN/STATUS.md"
  rep="$RUNS_DIR/$DPO2_RUN/report.md"
  if [[ -r "$st" ]]; then
    cat "$st"
    echo ""
  fi
  if [[ -r "$rep" ]]; then
    cat "$rep"
  else
    echo "No report yet at $rep (check $RUNS_DIR/$DPO2_RUN.log)"
  fi
  exit 0
fi

exec 9>"$RUNS_DIR/$DPO2_RUN.lock"
flock -n 9 || { echo "Active run: $DPO2_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/lora_suite.log" "$RUNS_DIR/fewstep_diag.log" "$RUNS_DIR/code_diag.log" "$RUNS_DIR/${D2_RUN:-day2}.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(lora_suite|fewstep_diag|code_diag|run_day2)\] python: (.*)$/\2/p' "$file" | tail -n 1)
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
  echo "[dpo_v2] checking $py"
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
  echo "[dpo_v2] No usable CUDA+math_verify Python interpreter found." >&2
  exit 1
fi

PYTHON=$selected
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH

echo "[dpo_v2] python: $PYTHON"
echo "[dpo_v2] model:  $MODEL_PATH"

if [[ "${1:-}" == "--eval-apps-test" ]]; then
  shift
  if [[ ! -s data/apps_test.jsonl ]]; then
    echo "[dpo_v2] fetching compact unseen data/apps_test.jsonl..."
    HF_HUB_OFFLINE=0 "$PYTHON" -m ebcdlm.code_data --with-apps-test
  fi
  export HF_HUB_OFFLINE=1
  "$PYTHON" -m ebcdlm.dpo_v2 eval-apps-test \
    --ckpt "$RUNS_DIR/$DPO2_RUN/best.pt" "$@"
  exit 0
fi

# Fetch compact APPS + MBPP + HumanEval JSONLs once if missing (needs network only on first run)
if [[ ! -s data/apps_train.jsonl || ! -s data/apps_val.jsonl ]]; then
  echo "[dpo_v2] preparing MBPP + HumanEval + APPS compact JSONLs under data/..."
  HF_HUB_OFFLINE=0 "$PYTHON" -m ebcdlm.code_data --with-apps || echo "[dpo_v2] WARN: APPS fetch failed; continuing with MBPP+HumanEval"
fi

export HF_HUB_OFFLINE=1
LOG="$RUNS_DIR/$DPO2_RUN.log"
"$PYTHON" -m ebcdlm.dpo_v2 run --run-name "$DPO2_RUN" "$@" 2>&1 | tee -a "$LOG"
