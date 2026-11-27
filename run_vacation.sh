#!/usr/bin/env bash
# Unattended 4-day queue (see ebcdlm/vac.py, settings in ebcdlm/cfgv.py). One command:
#
#     bash run_vacation.sh
#
#   1) checks: Day 2 and Day 3 are finished and not running, math-verify works, the GPUs are free
#   2) smoke run of EVERY stage on real weights and data, tiny sizes (~30-40 min, in the foreground);
#      if any stage fails nothing else starts
#   3) the queue in the background (96 h): pilot (head b) -> MC labels -> heads C1/C2 -> pilot (best head)
#      -> MC labels -> heads -> pilot -> early search -> pre-registered confirmation -> Day-2 collection
#      result: runs/vac/report.md (rewritten after every stage), progress: runs/vac/STATUS.md
#
# After a server/pod restart run the same command again: the smoke run is skipped and the queue resumes
# (finished stages are skipped, the running one continues from what was written).
#   touch runs/vac/STOP     graceful stop of the whole queue
#   VAC_HOURS=72 ...        shorter queue (the schedule scales)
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
RUN="${VAC_RUN:-vac}"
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
  echo "[vacation] model weights not found; set MODEL_PATH=/path/to/nvidia--Nemotron-Labs-Sigma-3B-instruct"
  exit 1
fi
export MODEL_PATH
echo "[vacation] model: $MODEL_PATH"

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
  echo "[vacation] no python with torch>=2.4 + transformers>=4.55 + CUDA found."
  echo "           Set PYTHON=/path/to/python (e.g. the one that runs dlm24)."
  exit 1
fi
"$PY" -c "$CHECK"
"$PY" - << 'PYEOF'
import torch, transformers, shutil, subprocess
print("[vacation] torch", torch.__version__, "| transformers", transformers.__version__, "| GPUs", torch.cuda.device_count())
try:
    print(subprocess.run(["nvidia-smi", "--query-gpu=index,name,memory.used,memory.total", "--format=csv,noheader"],
                         capture_output=True, text=True, timeout=60).stdout.strip())
except Exception as e:
    print("[vacation] nvidia-smi:", e)
print(f"[vacation] free disk: {shutil.disk_usage('.').free / 1e9:.0f} GB")
PYEOF
echo "[vacation] python: $PY"

# ------------------------------------------------------------ math-verify
"$PY" -c "from ebcdlm import grading as G; import sys; sys.exit(0 if (G.HAVE_MATH_VERIFY and G.MV_SELFTEST.get('ok')) else 1)"   || { echo "[vacation] math-verify is required (see run_day2.sh)"; exit 1; }

# ------------------------------------------------------------ Day 2 / Day 3 finished and not running
for D in "${D2_RUN:-day2}" "${VAC_D3_RUN:-day3}"; do
  if command -v flock > /dev/null && [ -f "runs/$D.lock" ]; then
    exec 8> "runs/$D.lock"
    flock -n 8 || { echo "[vacation] runs/$D is still running (runs/$D.lock is held): stop it first"; exit 1; }
    exec 8>&-
  fi
done
D2="${D2_RUN:-day2}"
for f in "runs/$D2/baseline.json" "runs/$D2/proj.pt" "runs/$D2/heads/b.pt" "runs/$D2/choice.json"; do
  [ -f "$f" ] || { echo "[vacation] missing $f (finish Day 2 first)"; exit 1; }
done

# ------------------------------------------------------------ one instance at a time
if command -v flock > /dev/null; then
  exec 9> "runs/$RUN.lock"
  flock -n 9 || { echo "[vacation] already running (PID $(cat runs/$RUN.pid 2> /dev/null))"; exit 1; }
fi

# ------------------------------------------------------------ smoke run of every stage
if [ "${SKIP_SMOKE:-0}" != "1" ] && [ ! -f "runs/$RUN/state.json" ]; then
  echo "== smoke run of every stage (~30-40 min), log runs/smoke_$RUN.log"
  rm -rf "runs/smoke_$RUN"
  if ! VAC_SMOKE=1 VAC_RUN="smoke_$RUN" "$PY" -m ebcdlm.vac run 2>&1 | tee "runs/smoke_$RUN.log"; then
    echo "== smoke run FAILED: see runs/smoke_$RUN.log, runs/smoke_$RUN/report.md, runs/smoke_$RUN/logs/"
    exit 1
  fi
  cp "runs/smoke_$RUN/report.md" "runs/smoke_$RUN.report.md"
  rm -rf "runs/smoke_$RUN"
  echo "== smoke OK (its report: runs/smoke_$RUN.report.md)"
fi

# ------------------------------------------------------------ the queue
if [ "${FOREGROUND:-0}" = "1" ]; then
  echo $$ > "runs/$RUN.pid"
  exec env VAC_RUN="$RUN" "$PY" -m ebcdlm.vac run
fi
echo "== starting the 4-day queue in the background"
if command -v setsid > /dev/null; then
  VAC_RUN="$RUN" setsid nohup "$PY" -m ebcdlm.vac run >> "runs/$RUN.log" 2>&1 < /dev/null &
else
  VAC_RUN="$RUN" nohup "$PY" -m ebcdlm.vac run >> "runs/$RUN.log" 2>&1 < /dev/null &
fi
echo $! > "runs/$RUN.pid"
echo "PID     $(cat runs/$RUN.pid)"
echo "status  cat $HERE/runs/$RUN/STATUS.md"
echo "report  $HERE/runs/$RUN/report.md   (rewritten after every stage)"
echo "stop    touch $HERE/runs/$RUN/STOP"
echo "resume  bash run_vacation.sh   (after a restart; finished stages are skipped)"
