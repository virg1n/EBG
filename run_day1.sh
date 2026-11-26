#!/usr/bin/env bash
# Day 1 of the value-head experiment on Nemotron-Labs-Sigma-3B-instruct. One command:
#
#     bash run_day1.sh
#
#   1) environment checks (python with torch+CUDA, model weights, optional math-verify)
#   2) a smoke run in the foreground (~5-10 min, real weights, tiny sizes); if it fails nothing else starts
#   3) the full run in the background on every free GPU:
#        check -> A (GSM8K + MATH-500 vs paper) -> C (pass@k, Gate 1) -> B (CFG x tau grid) -> D (pass@k of the winner)
#      result: runs/day1/report.md   (rewritten after every phase; send this file back)
#
# Re-running the same command resumes (finished generations are never recomputed).
#   GPUS=0,1 bash run_day1.sh        only these GPUs          SKIP_SMOKE=1 bash run_day1.sh   no smoke run
#   FOREGROUND=1 bash run_day1.sh    full run in the foreground   BATCH=32 ...  rows per sampler call
#   MODEL_PATH=/path/to/model ...    weights elsewhere        PYTHON=/path/to/python ...       interpreter
# Nothing big is written: results are a few tens of MB; math-verify (~100 MB) goes to .pylib/ if missing.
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
RUN="${RUN_NAME:-day1}"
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
  echo "[run_day1] model weights not found; set MODEL_PATH=/path/to/nvidia--Nemotron-Labs-Sigma-3B-instruct"
  exit 1
fi
export MODEL_PATH
echo "[run_day1] model: $MODEL_PATH"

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
  echo "[run_day1] no python with torch>=2.4 + transformers>=4.55 + CUDA found."
  echo "           Set PYTHON=/path/to/python (e.g. the one that runs dlm24)."
  exit 1
fi
"$PY" -c "$CHECK"
"$PY" - << 'PYEOF'
import torch, transformers, shutil, subprocess
print("[run_day1] torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=60).stdout.strip())
except Exception as e:
    print("[run_day1] nvidia-smi:", e)
print(f"[run_day1] free disk: {shutil.disk_usage('.').free / 1e9:.0f} GB")
PYEOF
echo "[run_day1] python: $PY"

# ------------------------------------------------------------ math-verify (optional second grader)
if ! "$PY" -c "import sys; sys.path.append('$HERE/.pylib'); import math_verify" > /dev/null 2>&1; then
  echo "[run_day1] installing math-verify into .pylib/ ..."
  "$PY" -m pip install -q --no-cache-dir --target "$HERE/.pylib" "math-verify[antlr4_13_2]" > /dev/null 2>&1 \
    || echo "[run_day1]   failed (no internet?): only the built-in grader will be used"
fi

# ------------------------------------------------------------ one instance at a time
if command -v flock > /dev/null; then
  exec 9> "runs/$RUN.lock"
  flock -n 9 || { echo "[run_day1] already running (PID $(cat runs/$RUN.pid 2> /dev/null)); stop: kill -- -\$(cat runs/$RUN.pid)"; exit 1; }
fi

# ------------------------------------------------------------ smoke run
if [ "${SKIP_SMOKE:-0}" != "1" ] && [ ! -f "runs/$RUN/config.json" ]; then
  echo "== smoke run (real weights, tiny sizes), log runs/smoke_$RUN.log"
  rm -rf "runs/smoke_$RUN"
  if ! SMOKE=1 RUN_NAME="smoke_$RUN" "$PY" -m ebcdlm.day1 run 2>&1 | tee "runs/smoke_$RUN.log"; then
    echo "== smoke run FAILED: see runs/smoke_$RUN.log, runs/smoke_$RUN/report.md, runs/smoke_$RUN/logs/"
    exit 1
  fi
  cp "runs/smoke_$RUN/report.md" "runs/smoke_$RUN.report.md"
  sed -n '1,40p' "runs/smoke_$RUN/report.md"
  rm -rf "runs/smoke_$RUN"
  echo "== smoke OK (its report: runs/smoke_$RUN.report.md)"
fi

# ------------------------------------------------------------ full run
if [ "${FOREGROUND:-0}" = "1" ]; then
  echo $$ > "runs/$RUN.pid"
  exec env RUN_NAME="$RUN" "$PY" -m ebcdlm.day1 run
fi
echo "== starting the full run in the background"
if command -v setsid > /dev/null; then
  RUN_NAME="$RUN" setsid nohup "$PY" -m ebcdlm.day1 run >> "runs/$RUN.log" 2>&1 < /dev/null &
else
  RUN_NAME="$RUN" nohup "$PY" -m ebcdlm.day1 run >> "runs/$RUN.log" 2>&1 < /dev/null &
fi
echo $! > "runs/$RUN.pid"
echo "PID     $(cat runs/$RUN.pid)"
echo "status  cat $HERE/runs/$RUN/STATUS.md"
echo "log     tail -f $HERE/runs/$RUN.log      (per GPU: runs/$RUN/logs/)"
echo "report  $HERE/runs/$RUN/report.md        (rewritten after every phase)"
echo "stop    kill -- -\$(cat $HERE/runs/$RUN.pid)   (whole process group: orchestrator + GPU workers;"
echo "        then  bash run_day1.sh  resumes where it stopped)"
