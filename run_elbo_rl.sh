#!/usr/bin/env bash
# Direction 1: 4-hour 2x2-GPU DDP pilot (On-Manifold Energy + Token/ELBO GRPO).
#   GPUs 0,1: ebm_logit_grpo        (100% frozen Sigma 3B + OnManifoldEnergyHead)
#   GPUs 2,3: sigma_lora_elbo_grpo  (LoRA Token/ELBO GRPO baseline on Sigma 3B)
# Examples:
#   bash run_elbo_rl.sh --smoke
#   bash run_elbo_rl.sh
#   bash run_elbo_rl.sh --hours 12
#   touch runs/elbo_rl/STOP
set -euo pipefail
cd "$(dirname "$0")"

export ELBO_RUN="${ELBO_RUN:-elbo_rl}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR"

exec 9>"$RUNS_DIR/$ELBO_RUN.lock"
flock -n 9 || { echo "Active run: $ELBO_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

# Discover the working research Python interpreter
if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/rl_pilot.log" "$RUNS_DIR/vac.log" "$RUNS_DIR/${D2_RUN:-day2}.log" "$RUNS_DIR/step1_reg.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(rl_pilot|vacation|run_day2|step1)\] python: (.*)$/\2/p' "$file" | tail -n 1)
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
  echo "[elbo_rl] checking $py"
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
  echo "[elbo_rl] No usable CUDA+math_verify Python interpreter found." >&2
  exit 1
fi

PYTHON=$selected
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH

echo "[elbo_rl] python: $PYTHON"
echo "[elbo_rl] model:  $MODEL_PATH"
LOG="$RUNS_DIR/$ELBO_RUN.log"
"$PYTHON" -m ebcdlm.elbo_rl run "$@" 2>&1 | tee -a "$LOG"
