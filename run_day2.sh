#!/usr/bin/env bash
# Day 2 of the value-head experiment: trajectory collection with state snapshots + first value heads.
#
#     bash run_day2.sh
#
#   needs a FINISHED Day-1 run in runs/day1 (baseline w/tau and the BOS choice are read from it)
#   1) environment checks; math-verify is mandatory (rewards)
#   2) a smoke run in the foreground (~10 min, real weights, tiny sizes): probe, refill, forced OOM
#      recovery, disk-cap stop + resume, rewards, shard consistency, a tiny head training
#   3) the full run in the background:
#        P probe (~30 min: memory stress test + throughput of static vs streaming batching, PCA)
#        G collection (MATH train levels 4-5 x K=8, until done / D2_COLLECT_HOURS=20 / D2_MAX_SNAP_GB=5)
#        R rewards, T value heads (a) BCE (b) BCE+rank (c) no hidden states
#      result: runs/day2/report.md (send this file back)
#
# Re-running resumes. Useful overrides:
#   D2_COLLECT_HOURS=12   D2_MAX_SNAP_GB=5   D2_POOL_TEST=1 (also MATH-test problems outside MATH-500)
#   D2_MODE=stream D2_SLOTS=96 (skip the probe's choice)   SKIP_SMOKE=1   FOREGROUND=1   GPUS=0,1
# Disk: snapshots are capped at D2_MAX_SNAP_GB (default 5 GB); trajectories ~0.3 GB.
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
RUN="${D2_RUN:-day2}"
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
  echo "[run_day2] model weights not found; set MODEL_PATH=/path/to/nvidia--Nemotron-Labs-Sigma-3B-instruct"
  exit 1
fi
export MODEL_PATH
echo "[run_day2] model: $MODEL_PATH"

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
  echo "[run_day2] no python with torch>=2.4 + transformers>=4.55 + CUDA found."
  echo "           Set PYTHON=/path/to/python (e.g. the one that runs dlm24)."
  exit 1
fi
"$PY" -c "$CHECK"
"$PY" - << 'PYEOF'
import torch, transformers, shutil, subprocess
print("[run_day2] torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=60).stdout.strip())
except Exception as e:
    print("[run_day2] nvidia-smi:", e)
print(f"[run_day2] free disk: {shutil.disk_usage('.').free / 1e9:.0f} GB")
PYEOF
echo "[run_day2] python: $PY"

# ------------------------------------------------------------ math-verify (mandatory for rewards)
if ! "$PY" -c "import sys; sys.path.append('$HERE/.pylib'); import math_verify" > /dev/null 2>&1; then
  echo "[run_day2] installing math-verify into .pylib/ ..."
  "$PY" -m pip install -q --no-cache-dir --target "$HERE/.pylib" "math-verify[antlr4_13_2]" > /dev/null 2>&1 || true
fi
"$PY" -c "from ebcdlm import grading as G; import sys; ok = G.HAVE_MATH_VERIFY and G.MV_SELFTEST.get('ok'); print('[run_day2] math_verify', G.MV_SELFTEST); sys.exit(0 if ok else 1)"   || { echo "[run_day2] math-verify is required (rewards). Install it: $PY -m pip install --target $HERE/.pylib 'math-verify[antlr4_13_2]'"; exit 1; }

# ------------------------------------------------------------ Day 1 must be finished
D1="${D2_D1_RUN:-day1}"
if [ "${D2_D1_FORCE:-0}" != "1" ]; then
  if [ ! -f "runs/$D1/report.md" ] || head -n 4 "runs/$D1/report.md" | grep -q "(in progress)"; then
    echo "[run_day2] runs/$D1/report.md is not final: wait for Day 1 to finish (or D2_D1_FORCE=1)"; exit 1
  fi
fi

# ------------------------------------------------------------ one instance at a time
if command -v flock > /dev/null; then
  exec 9> "runs/$RUN.lock"
  flock -n 9 || { echo "[run_day2] already running (PID $(cat runs/$RUN.pid 2> /dev/null)); stop: kill -- -\$(cat runs/$RUN.pid)"; exit 1; }
fi

# ------------------------------------------------------------ smoke run
if [ "${SKIP_SMOKE:-0}" != "1" ] && [ ! -f "runs/$RUN/config.json" ]; then
  echo "== smoke run (real weights, tiny sizes), log runs/smoke_$RUN.log"
  rm -rf "runs/smoke_$RUN"
  if ! D2_SMOKE=1 D2_RUN="smoke_$RUN" "$PY" -m ebcdlm.day2 run 2>&1 | tee "runs/smoke_$RUN.log"; then
    echo "== smoke run FAILED: see runs/smoke_$RUN.log, runs/smoke_$RUN/report.md, runs/smoke_$RUN/logs/"
    exit 1
  fi
  cp "runs/smoke_$RUN/report.md" "runs/smoke_$RUN.report.md"
  rm -rf "runs/smoke_$RUN"
  echo "== smoke OK (its report: runs/smoke_$RUN.report.md)"
fi

# ------------------------------------------------------------ full run
if [ "${FOREGROUND:-0}" = "1" ]; then
  echo $$ > "runs/$RUN.pid"
  exec env D2_RUN="$RUN" "$PY" -m ebcdlm.day2 run
fi
echo "== starting the full run in the background"
if command -v setsid > /dev/null; then
  D2_RUN="$RUN" setsid nohup "$PY" -m ebcdlm.day2 run >> "runs/$RUN.log" 2>&1 < /dev/null &
else
  D2_RUN="$RUN" nohup "$PY" -m ebcdlm.day2 run >> "runs/$RUN.log" 2>&1 < /dev/null &
fi
echo $! > "runs/$RUN.pid"
echo "PID     $(cat runs/$RUN.pid)"
echo "status  cat $HERE/runs/$RUN/STATUS.md"
echo "log     tail -f $HERE/runs/$RUN.log      (per GPU: runs/$RUN/logs/)"
echo "report  $HERE/runs/$RUN/report.md        (rewritten after every phase)"
echo "stop    touch $HERE/runs/$RUN/STOP   (graceful: finishes live rows, then rewards + heads)"
echo "        kill -- -\$(cat $HERE/runs/$RUN.pid)   (immediate; bash run_day2.sh resumes)"
