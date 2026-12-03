#!/usr/bin/env bash
# 36-Hour 4-GPU Sigma-Specific RL Suite (all arms keep Sigma 3B 100% frozen).
#   GPU 0     (36h):       renoise_rl   (Per-Token Continuous Partial Re-Noising)
#   GPUs 1,2  (36h, DDP):  z0_prior_rl  (Block-Conditional Initial-Noise Prior)
#   GPU 3     (14h):       ebm_rest_em  (Positive-Only ReST-EM on OnManifoldEnergyHead)
# Examples:
#   bash run_sigma_rl_suite.sh --smoke
#   bash run_sigma_rl_suite.sh
#   touch runs/sigma_rl_suite/STOP
set -euo pipefail
cd "$(dirname "$0")"

export SUITE_RUN="${SUITE_RUN:-sigma_rl_suite}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR"

if [[ "${1:-}" == "--status" || "${1:-}" == "status" || "${1:-}" == "report" ]]; then
  rep="$RUNS_DIR/$SUITE_RUN/report.md"
  if [[ -r "$rep" ]]; then
    cat "$rep"
  else
    echo "No report yet at $rep (check $RUNS_DIR/$SUITE_RUN.log)"
  fi
  exit 0
fi

exec 9>"$RUNS_DIR/$SUITE_RUN.lock"
flock -n 9 || { echo "Active run: $SUITE_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

# Discover the working research Python interpreter
if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/elbo_rl.log" "$RUNS_DIR/rl_pilot.log" "$RUNS_DIR/vac.log" "$RUNS_DIR/${D2_RUN:-day2}.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(elbo_rl|rl_pilot|vacation|run_day2)\] python: (.*)$/\2/p' "$file" | tail -n 1)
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
  echo "[sigma_rl_suite] checking $py"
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
  echo "[sigma_rl_suite] No usable CUDA+math_verify Python interpreter found." >&2
  exit 1
fi

PYTHON=$selected
if [[ -z "${MODEL_PATH:-}" ]]; then
  MODEL_PATH="$("$PYTHON" -c 'import json,sys; print(json.load(open(sys.argv[1]))["MODEL_PATH"])' "$RUNS_DIR/${D2_RUN:-day2}/config.json")"
fi
export MODEL_PATH

echo "[sigma_rl_suite] python: $PYTHON"
echo "[sigma_rl_suite] model:  $MODEL_PATH"
LOG="$RUNS_DIR/$SUITE_RUN.log"
"$PYTHON" -m ebcdlm.sigma_rl_suite run "$@" 2>&1 | tee -a "$LOG"
