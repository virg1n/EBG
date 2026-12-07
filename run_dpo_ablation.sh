#!/usr/bin/env bash
# 4-GPU Controlled Ablation Suite of `dpo_v2` on `distill-3B-nfe8` (`fresh_x0-8`, w=1.0, tau=1.0):
#   GPU 0: full_dpo_v2   (dpo=1.0, rft=0.25, p_sc=0.5)
#   GPU 1: pure_rft      (dpo=0.0, rft=1.00, p_sc=0.5, all passing prompts)
#   GPU 2: pure_dpo      (dpo=1.0, rft=0.00, p_sc=0.5)
#   GPU 3: no_selfcond   (dpo=1.0, rft=0.25, p_sc=0.0)
# Examples:
#   bash run_dpo_ablation.sh --smoke
#   bash run_dpo_ablation.sh --hours 8
#   bash run_dpo_ablation.sh --status
#   touch runs/dpo_ablation/STOP
set -euo pipefail
cd "$(dirname "$0")"

export ABL_RUN="${ABL_RUN:-dpo_ablation}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export MODELS_ROOT="${MODELS_ROOT:-$PWD/../dlm24/models}"
export NFE8_MODEL_PATH="${NFE8_MODEL_PATH:-$MODELS_ROOT/nvidia--Nemotron-Labs-Sigma-distill-3B-nfe8}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR"

if [[ "${1:-}" == "--status" || "${1:-}" == "status" || "${1:-}" == "report" ]]; then
  st="$RUNS_DIR/$ABL_RUN/STATUS.md"
  rep="$RUNS_DIR/$ABL_RUN/report.md"
  if [[ -r "$st" ]]; then
    cat "$st"
    echo ""
  fi
  if [[ -r "$rep" ]]; then
    cat "$rep"
  else
    echo "No report yet at $rep (check $RUNS_DIR/$ABL_RUN.log)"
  fi
  exit 0
fi

exec 9>"$RUNS_DIR/$ABL_RUN.lock"
flock -n 9 || { echo "Active run: $ABL_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/dpo_models.log" "$RUNS_DIR/dpo_v2.log" "$RUNS_DIR/reflow_distill.log" "$RUNS_DIR/lora_suite.log" "$RUNS_DIR/${D2_RUN:-day2}.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(dpo_models|dpo_v2|reflow|lora_suite|run_day2)\] python: (.*)$/\2/p' "$file" | tail -n 1)
      if [[ -n "$last_py" ]]; then candidates+=("$last_py"); fi
    fi
  done
  candidates+=(../dlm24/.venv/bin/python ../../dlm24/.venv/bin/python .venv/bin/python python3 python)
  if [[ -n "${VIRTUAL_ENV:-}" ]]; then candidates+=("$VIRTUAL_ENV/bin/python"); fi
  if [[ -n "${CONDA_PREFIX:-}" ]]; then candidates+=("$CONDA_PREFIX/bin/python"); fi
fi

selected=""
declare -A checked=()
for candidate in "${candidates[@]}"; do
  py=$(command -v -- "$candidate" || true)
  if [[ -z "$py" || ! -x "$py" || -n "${checked[$py]:-}" ]]; then continue; fi
  checked[$py]=1
  echo "[dpo_ablation] checking $py"
  if "$py" -c 'import sys, torch, transformers, safetensors, huggingface_hub
from ebcdlm import grading as g
print(f"  python={sys.executable} torch={torch.__version__} CUDA={torch.version.cuda} GPUs={torch.cuda.device_count()}", flush=True)
if not torch.cuda.is_available(): sys.exit("  CUDA unavailable")
if not g.HAVE_MATH_VERIFY: sys.exit(f"  math_verify unavailable: {g.MV_SELFTEST}")'; then
    selected=$py
    break
  fi
done

if [[ -z "$selected" ]]; then
  echo "[dpo_ablation] No usable CUDA+math_verify Python interpreter found." >&2
  exit 1
fi
PYTHON=$selected
echo "[dpo_ablation] python: $PYTHON"

if [[ ! -s "$NFE8_MODEL_PATH/config.json" ]]; then
  echo "[dpo_ablation] ERROR: distill-3B-nfe8 not found at $NFE8_MODEL_PATH" >&2
  exit 1
fi
echo "[dpo_ablation] model:  $NFE8_MODEL_PATH"

if [[ ! -s data/apps_train.jsonl || ! -s data/apps_val.jsonl ]]; then
  echo "[dpo_ablation] preparing MBPP + HumanEval + APPS compact JSONLs under data/..."
  HF_HUB_OFFLINE=0 "$PYTHON" -m ebcdlm.code_data --with-apps || echo "[dpo_ablation] WARN: APPS fetch failed; continuing with MBPP+HumanEval"
fi

export HF_HUB_OFFLINE=1
LOG="$RUNS_DIR/$ABL_RUN.log"
"$PYTHON" -m ebcdlm.dpo_ablation run --run-name "$ABL_RUN" \
  --model-path "$NFE8_MODEL_PATH" "$@" 2>&1 | tee -a "$LOG"
