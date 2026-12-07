#!/usr/bin/env bash
# 2x2-GPU DDP Diffusion-DPO + RFT v2 Suite on:
#   GPUs 0,1: nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8  (native fresh_x0, 8 steps, w=1, tau=1)
#   GPUs 2,3: nvidia/Nemotron-Labs-Sigma-3B                (base model, DDIM-16 + DDIM-32 test)
# Automatically deletes ../dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct to free disk space
# before downloading the two target models if they are not already present.
# Examples:
#   bash run_dpo_models.sh --smoke
#   bash run_dpo_models.sh --hours 16
#   bash run_dpo_models.sh --status
#   touch runs/dpo_models/STOP
set -euo pipefail
cd "$(dirname "$0")"

export MODELS_RUN="${MODELS_RUN:-dpo_models}"
export RUNS_DIR="${RUNS_DIR:-$PWD/runs}"
export MODELS_ROOT="${MODELS_ROOT:-$PWD/../dlm24/models}"
export NFE8_MODEL_PATH="${NFE8_MODEL_PATH:-$MODELS_ROOT/nvidia--Nemotron-Labs-Sigma-distill-3B-nfe8}"
export BASE_MODEL_PATH="${BASE_MODEL_PATH:-$MODELS_ROOT/nvidia--Nemotron-Labs-Sigma-3B}"
export OLD_INSTRUCT_PATH="${OLD_INSTRUCT_PATH:-$MODELS_ROOT/nvidia--Nemotron-Labs-Sigma-3B-instruct}"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="${HF_HOME:-$PWD/.cache/hf}"
export NCCL_DEBUG="${NCCL_DEBUG:-WARN}"
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
mkdir -p "$RUNS_DIR" "$MODELS_ROOT"

if [[ "${1:-}" == "--status" || "${1:-}" == "status" || "${1:-}" == "report" ]]; then
  st="$RUNS_DIR/$MODELS_RUN/STATUS.md"
  rep="$RUNS_DIR/$MODELS_RUN/report.md"
  if [[ -r "$st" ]]; then
    cat "$st"
    echo ""
  fi
  if [[ -r "$rep" ]]; then
    cat "$rep"
  else
    echo "No report yet at $rep (check $RUNS_DIR/$MODELS_RUN.log)"
  fi
  exit 0
fi

exec 9>"$RUNS_DIR/$MODELS_RUN.lock"
flock -n 9 || { echo "Active run: $MODELS_RUN"; exit 1; }

if [[ -n "${GPUS:-}" ]]; then
  export CUDA_VISIBLE_DEVICES="$GPUS"
fi

if [[ -n "${PYTHON:-}" ]]; then
  candidates=("$PYTHON")
else
  candidates=()
  for file in "$RUNS_DIR/dpo_v2.log" "$RUNS_DIR/reflow_distill.log" "$RUNS_DIR/lora_suite.log" "$RUNS_DIR/${D2_RUN:-day2}.log"; do
    if [[ -r "$file" ]]; then
      last_py=$(sed -nE 's/^\[(dpo_v2|reflow|lora_suite|run_day2)\] python: (.*)$/\2/p' "$file" | tail -n 1)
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
  echo "[dpo_models] checking $py"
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
  echo "[dpo_models] No usable CUDA+math_verify Python interpreter found." >&2
  exit 1
fi
PYTHON=$selected
echo "[dpo_models] python: $PYTHON"

if [[ "${1:-}" == "--eval-apps-test" ]]; then
  shift
  if [[ ! -s data/apps_test.jsonl ]]; then
    echo "[dpo_models] fetching compact unseen data/apps_test.jsonl..."
    HF_HUB_OFFLINE=0 "$PYTHON" -m ebcdlm.code_data --with-apps-test
  fi
  export HF_HUB_OFFLINE=1
  found_any=0
  nfe8_ckpt="$RUNS_DIR/$MODELS_RUN/distill_nfe8_dpo/best.pt"
  base_ckpt="$RUNS_DIR/$MODELS_RUN/sigma_base_dpo/best.pt"
  if [[ -s "$nfe8_ckpt" ]]; then
    found_any=1
    "$PYTHON" -m ebcdlm.dpo_v2 eval-apps-test \
      --ckpt "$nfe8_ckpt" --model-path "$NFE8_MODEL_PATH" \
      --allow-distilled --sampler fresh_x0 --steps-list 8 --w 1.0 --tau 1.0 "$@"
  fi
  if [[ -s "$base_ckpt" ]]; then
    found_any=1
    "$PYTHON" -m ebcdlm.dpo_v2 eval-apps-test \
      --ckpt "$base_ckpt" --model-path "$BASE_MODEL_PATH" \
      --sampler ddim --steps-list 16,32 --w 3.0 --tau 0.3 "$@"
  fi
  if [[ "$found_any" -eq 0 ]]; then
    echo "[dpo_models] ERROR: no best.pt found under $RUNS_DIR/$MODELS_RUN/{distill_nfe8_dpo,sigma_base_dpo}" >&2
    exit 1
  fi
  exit 0
fi

# Swap models cleanly if either target model is missing (delete old instruct first to free ~6 GB)
if [[ ! -s "$NFE8_MODEL_PATH/config.json" || ! -s "$BASE_MODEL_PATH/config.json" ]]; then
  if [[ -d "$OLD_INSTRUCT_PATH" ]]; then
    echo "[dpo_models] removing old instruct model to free disk space: $OLD_INSTRUCT_PATH"
    rm -rf "$OLD_INSTRUCT_PATH"
  fi
  HF_HUB_OFFLINE=0 "$PYTHON" - << 'PYEOF'
import os, shutil
from pathlib import Path
from huggingface_hub import snapshot_download

targets = [
    ("nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8", Path(os.environ["NFE8_MODEL_PATH"])),
    ("nvidia/Nemotron-Labs-Sigma-3B", Path(os.environ["BASE_MODEL_PATH"])),
]
for repo, dst in targets:
    if (dst / "config.json").exists() and any(dst.glob("*.safetensors")):
        print(f"[dpo_models] already present: {dst}", flush=True)
        continue
    print(f"[dpo_models] downloading {repo} -> {dst} ...", flush=True)
    dst.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=repo, local_dir=str(dst))
    # Remove duplicate HF blob cache so we don't store 2x copies on disk
    hf_hub = Path(os.environ.get("HF_HOME", ".cache/hf")) / "hub"
    slug = "models--" + repo.replace("/", "--")
    if (hf_hub / slug).exists():
        shutil.rmtree(hf_hub / slug, ignore_errors=True)
PYEOF
fi

echo "[dpo_models] nfe8 model: $NFE8_MODEL_PATH"
echo "[dpo_models] base model: $BASE_MODEL_PATH"

export HF_HUB_OFFLINE=1
LOG="$RUNS_DIR/$MODELS_RUN.log"
"$PYTHON" -m ebcdlm.dpo_models_suite run --run-name "$MODELS_RUN" \
  --nfe8-model-path "$NFE8_MODEL_PATH" \
  --base-model-path "$BASE_MODEL_PATH" "$@" 2>&1 | tee -a "$LOG"
