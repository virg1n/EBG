#!/usr/bin/env bash
# Day 3: diagnostics of the Day-2 value-head result.
#
#     bash run_day3.sh
#
#   needs a FINISHED Day-2 run in runs/day2 (it must not be running: the GPUs are needed)
#   1) smoke run in the foreground (~10 min, real data and weights, tiny sizes)
#   2) full run in the background:
#        LP  linear probes on the stored snapshots, prompt-centred (CPU, minutes)
#        FH  recomputed features: alignment check, full hidden states, clean-prefix state (GPU, ~15 min)
#        BR  branching: 100 mixed prompts x blocks 4/9/19 x (correct, wrong) prefix x M=8 continuations
#            (GPU, a few hours; D3_BR_HOURS=5 deadline; touch runs/day3/STOP to end it early)
#      result: runs/day3/report.md (rewritten after every phase; send this file back)
# Disk: ~0.5 GB (recomputed features of ~20k snapshots + continuations).
set -euo pipefail
cd "$(dirname "$0")"
HERE="$(pwd)"

export HF_HOME="$HERE/.cache/hf"
export XDG_CACHE_HOME="$HERE/.cache"
export TRITON_CACHE_DIR="$HERE/.cache/triton"
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_DISABLE_TELEMETRY=1
export PIP_NO_CACHE_DIR=1
export TOKENIZERS_PARALLELISM=false
export PYTHONUNBUFFERED=1
export PYTHONUTF8=1
export PYTORCH_CUDA_ALLOC_CONF="${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}"
RUN="${D3_RUN:-day3}"
mkdir -p runs "$HF_HOME"

# ------------------------------------------------------------ model weights
if [ -z "${MODEL_PATH:-}" ]; then
  for c in "$HERE/../dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct" \
           "$HERE/../../dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct" \
           "$HOME/cityu-cs-research/CityUHK-CS-Admission-FAQ/bogdan/dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct"; do
    if [ -f "$c/config.json" ]; then MODEL_PATH="$(cd "$c" && pwd)"; break; fi
  done
fi
if [ -z "${MODEL_PATH:-}" ] || [ ! -f "$MODEL_PATH/config.json" ]; then
  echo "[run_day3] model weights not found; set MODEL_PATH=/path/to/nvidia--Nemotron-Labs-Sigma-3B-instruct"
  exit 1
fi
export MODEL_PATH
echo "[run_day3] model: $MODEL_PATH"

# ------------------------------------------------------------ python (no venv is created: 8 GB budget)
CHECK='import torch, transformers, safetensors
assert torch.cuda.is_available(), "no CUDA"
assert tuple(int(x) for x in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 4), torch.__version__
assert tuple(int(x) for x in transformers.__version__.split(".")[:2]) >= (4, 55), transformers.__version__'
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in "$HERE/../dlm24/.venv/bin/python" "$HERE/../../dlm24/.venv/bin/python"            "$(command -v python3 || true)" "$(command -v python || true)"; do
    if [ -n "$c" ] && [ -x "$c" ] && "$c" -c "$CHECK" > /dev/null 2>&1; then PY="$c"; break; fi
  done
fi
if [ -z "$PY" ]; then
  echo "[run_day3] no python with torch>=2.4 + transformers>=4.55 + CUDA found."
  echo "           Set PYTHON=/path/to/python (e.g. the one that runs dlm24)."
  exit 1
fi
"$PY" -c "$CHECK"
"$PY" - << 'PYEOF'
import torch, transformers, shutil, subprocess
print("[run_day3] torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=60).stdout.strip())
except Exception as e:
    print("[run_day3] nvidia-smi:", e)
print(f"[run_day3] free disk: {shutil.disk_usage('.').free / 1e9:.0f} GB")
PYEOF
echo "[run_day3] python: $PY"

# ------------------------------------------------------------ math-verify (rewards of the continuations)
"$PY" -c "from ebcdlm import grading as G; import sys; sys.exit(0 if (G.HAVE_MATH_VERIFY and G.MV_SELFTEST.get('ok')) else 1)"   || { echo "[run_day3] math-verify is required (see run_day2.sh)"; exit 1; }

# ------------------------------------------------------------ Day 2 must be finished and not running
D2="${D2_RUN:-day2}"
if command -v flock > /dev/null && [ -f "runs/$D2.lock" ]; then
  exec 8> "runs/$D2.lock"
  flock -n 8 || { echo "[run_day3] Day 2 is still running (runs/$D2.lock is held): touch runs/$D2/STOP and wait for it to finish"; exit 1; }
  exec 8>&-
fi
[ -f "runs/$D2/baseline.json" ] && [ -d "runs/$D2/snap" ] || { echo "[run_day3] no Day-2 data in runs/$D2"; exit 1; }

# ------------------------------------------------------------ one instance at a time
if command -v flock > /dev/null; then
  exec 9> "runs/$RUN.lock"
  flock -n 9 || { echo "[run_day3] already running (PID $(cat runs/$RUN.pid 2> /dev/null))"; exit 1; }
fi

# ------------------------------------------------------------ smoke run
if [ "${SKIP_SMOKE:-0}" != "1" ] && [ ! -f "runs/$RUN/config.json" ]; then
  echo "== smoke run, log runs/smoke_$RUN.log"
  rm -rf "runs/smoke_$RUN"
  if ! D3_SMOKE=1 D3_RUN="smoke_$RUN" "$PY" -m ebcdlm.day3 run 2>&1 | tee "runs/smoke_$RUN.log"; then
    echo "== smoke run FAILED: see runs/smoke_$RUN.log, runs/smoke_$RUN/logs/"
    exit 1
  fi
  cp "runs/smoke_$RUN/report.md" "runs/smoke_$RUN.report.md"
  rm -rf "runs/smoke_$RUN"
  echo "== smoke OK (its report: runs/smoke_$RUN.report.md)"
fi

# ------------------------------------------------------------ full run
if [ "${FOREGROUND:-0}" = "1" ]; then
  echo $$ > "runs/$RUN.pid"
  exec env D3_RUN="$RUN" "$PY" -m ebcdlm.day3 run
fi
echo "== starting the full run in the background"
if command -v setsid > /dev/null; then
  D3_RUN="$RUN" setsid nohup "$PY" -m ebcdlm.day3 run >> "runs/$RUN.log" 2>&1 < /dev/null &
else
  D3_RUN="$RUN" nohup "$PY" -m ebcdlm.day3 run >> "runs/$RUN.log" 2>&1 < /dev/null &
fi
echo $! > "runs/$RUN.pid"
echo "PID     $(cat runs/$RUN.pid)"
echo "status  cat $HERE/runs/$RUN/STATUS.md"
echo "report  $HERE/runs/$RUN/report.md   (sections 1-2 after ~20 min, section 3 at the end)"
echo "stop    touch $HERE/runs/$RUN/STOP   (ends branching gracefully, then the analysis runs)"
