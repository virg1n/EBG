"""Settings for the Day-1 run. Every value can be overridden by an environment variable of the same
name, e.g.  BATCH=32 GPUS=0,1 bash run_day1.sh .  SMOKE=1 shrinks everything to a few-minute check."""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def _env(name, default, cast=str):
    v = os.environ.get(name)
    if v is None or v == "":
        return default
    if cast is bool:
        return v.lower() in ("1", "true", "yes", "y")
    return cast(v)


def _floats(name, default):
    return [float(x) for x in str(_env(name, default)).split(",") if x.strip()]


SMOKE = _env("SMOKE", False, bool)
RUN_NAME = _env("RUN_NAME", "smoke_day1" if SMOKE else "day1")
RUN_DIR = Path(_env("RUNS_DIR", str(ROOT / "runs"))) / RUN_NAME
MODEL_PATH = _env("MODEL_PATH", str(ROOT.parent / "dlm24" / "models" / "nvidia--Nemotron-Labs-Sigma-3B-instruct"))
GPUS = _env("GPUS", "")                                  # "" = every GPU with < 1 GB in use
DEVICE = _env("DEVICE", "cuda")                          # "cpu" only for the local pipeline test
SEED = _env("SEED", 0, int)

# sampler: the paper's DDIM-32 recipe (uniform-gamma grid = 'log_snr', 32-token blocks, self-cond on)
STEPS = _env("STEPS", 32, int)
BLOCK = _env("BLOCK", 32, int)
SAMPLER = _env("SAMPLER", "ddim")
SCHEDULE = _env("SCHEDULE", "log_snr")
W0 = _env("W0", 3.0, float)                               # default CFG weight
TAU0 = _env("TAU0", 0.3, float)                           # default score temperature
ENABLE_THINKING = _env("ENABLE_THINKING", False, bool)    # paper: enable_thinking=false
BATCH = _env("BATCH", 8 if SMOKE else 64, int)            # rows per sampler call (halved on OOM)
# BOS before the chat prompt: the model card does not add one, dlm24 does. "auto" = the check phase
# answers SANITY_N GSM8K *train* problems both ways and keeps the better one (tie -> no BOS, as in the
# model card). Nothing is chosen on GSM8K test / MATH-500: phase A only measures the fixed paper recipe.
ADD_BOS = _env("ADD_BOS", "auto")
SANITY_N = _env("SANITY_N", 16, int)
SANITY_MAXTOK = _env("SANITY_MAXTOK", 512, int)
CHECK_STRICT = _env("CHECK_STRICT", True, bool)           # the check must see correct real answers

# phase A: reproduction of the paper's numbers
N_GSM8K = _env("N_GSM8K", 8 if SMOKE else 1319, int)
N_MATH500 = _env("N_MATH500", 4 if SMOKE else 200, int)
A_SAMPLES = _env("A_SAMPLES", 1, int)
MAXTOK_GSM8K = _env("MAXTOK_GSM8K", 64 if SMOKE else 1024, int)      # paper: 1024 at 3B
MAXTOK_MATH500 = _env("MAXTOK_MATH500", 64 if SMOKE else 4096, int)  # paper: 4096

# dev set: the first N_DEV of 500 fixed original-MATH-train ids (data/dev_ids.json, N_DEV/5 per level)
N_DEV = _env("N_DEV", 5 if SMOKE else 200, int)
MAXTOK_DEV = _env("MAXTOK_DEV", 64 if SMOKE else 2048, int)
GRID_W = _floats("GRID_W", "1,3" if SMOKE else "1,2,3,4")
GRID_TAU = _floats("GRID_TAU", "0.3,1.0" if SMOKE else "0.3,0.5,1.0")
GRID_K = _env("GRID_K", 2 if SMOKE else 4, int)           # samples per prompt in the grid
PASSK_K = _env("PASSK_K", 4 if SMOKE else 16, int)        # samples per prompt for pass@k
GATE_GAP = _env("GATE_GAP", 10.0, float)                  # Gate 1: pass@16 - pass@1 >= this (points)

# Day-2 projection in the report
D2_PROMPTS = _env("D2_PROMPTS", 6000, int)
D2_K = _env("D2_K", 8, int)

# paper reference (arXiv:2610.02665 Tab. 4/21, Sigma-3B-instruct, DDIM-32 w=3 tau=0.3, 10 lanes)
PAPER = {"gsm8k": (88.82, 0.15), "math500": (72.10, 0.74)}


def as_dict():
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}
