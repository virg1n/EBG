"""Settings of the unattended 4-day queue (run_vacation.sh). Override any value with VAC_<NAME>.

The schedule is a list of stages with an end time in hours after the first launch (T0). A stage that
finishes early hands its time to the next one; a stage that fails is recorded and the queue moves on.
VAC_HOURS rescales the whole schedule (the smoke run uses ~1 hour).
"""
from __future__ import annotations

from pathlib import Path

from . import cfg2 as _c2
from .config import _env


def _ints(name, default):
    return [int(x) for x in str(_env(name, default)).split(",") if x.strip()]


def _floats(name, default):
    return [float(x) for x in str(_env(name, default)).split(",") if x.strip()]


ROOT = _c2.ROOT
SMOKE = _env("VAC_SMOKE", False, bool)
RUN_NAME = _env("VAC_RUN", "smoke_vac" if SMOKE else "vac")
RUNS = Path(_env("RUNS_DIR", str(ROOT / "runs")))
RUN_DIR = RUNS / RUN_NAME
D2_DIR = _c2.RUN_DIR
D3_DIR = RUNS / _env("VAC_D3_RUN", "day3")
MODEL_PATH, GPUS, DEVICE, SEED = _c2.MODEL_PATH, _c2.GPUS, _c2.DEVICE, _c2.SEED
STEPS, BLOCK, SAMPLER, SCHEDULE = _c2.STEPS, _c2.BLOCK, _c2.SAMPLER, _c2.SCHEDULE
MAXTOK = _c2.MAXTOK
CAP = _env("VAC_CAP", 256 if SMOKE else MAXTOK, int)          # token cap of every generation here
SLOTS = _env("VAC_SLOTS", 4 if SMOKE else 64, int)
MAX_GB = _env("VAC_MAX_GB", 7.0, float)                        # whole runs/ directory; data stages stop above
HOURS = _env("VAC_HOURS", 3.0 if SMOKE else 96.0, float)     # stages end early when their work is done
REPORT_EVERY_MIN = _env("VAC_REPORT_EVERY_MIN", 2.0 if SMOKE else 20.0, float)

# (stage, argument, end hour on the 96-hour clock)
PLAN = [
    ("pilot", "day2b", 8),          # mechanism check on the Day-2 head (b)
    ("br", "", 26),                 # MC value labels, all GPUs
    ("train", "1", 32),             # heads C1/C2 on 1 GPU, labelling continues on the others
    ("pilot", "new", 38),           # same pilot items for EACH new head of the round (C1 and C2, short)
    ("br", "", 46),
    ("train", "2", 50),
    ("pilot", "new", 56),
    ("search", "", 68),             # early search with an oracle MC value (+ the best head as selector)
    ("confirm", "", 86),            # one pre-registered follow-up chosen from a pilot result
    ("collect", "", 96),            # filler: resume the Day-2 collection
]

# pilot: restore the state of a Day-2 trajectory at (block b, step t*), move the clean estimate along
# +g / -g / a random direction, continue with common random numbers
PILOT_BLOCKS = _ints("VAC_PILOT_BLOCKS", "1" if SMOKE else "4,9")
PILOT_N = _env("VAC_PILOT_N", 2 if SMOKE else 100, int)        # prefixes per block (first run)
PILOT_N_SHORT = _env("VAC_PILOT_N_SHORT", 2 if SMOKE else 50, int)
PILOT_M = _env("VAC_PILOT_M", 2 if SMOKE else 4, int)          # continuations per arm
PILOT_STEP = _env("VAC_PILOT_STEP", 4, int)                    # t*: a noisy step
CHANGE_TARGETS = _floats("VAC_CHANGE_TARGETS", "0.05,0.20")    # token change rates the two scales aim at
CALIB_ALPHAS = _floats("VAC_CALIB_ALPHAS", "0.02,0.05,0.1,0.2,0.4,0.8,1.6,3.2")
CALIB_N = _env("VAC_CALIB_N", 2 if SMOKE else 24, int)
REPRO_MIN = _env("VAC_REPRO_MIN", 0.9, float)                  # arm 0 must reproduce the original block

# B: MC value labels of prefixes of Day-2 trajectories (aligned with the Day-2 snapshot blocks)
BR_BLOCKS = _ints("VAC_BR_BLOCKS", "1,2" if SMOKE else "2,4,6,9,13")
BR_M = _env("VAC_BR_M", 2 if SMOKE else 8, int)
BR_ROUNDS = _env("VAC_BR_ROUNDS", 1 if SMOKE else 3, int)      # (correct, wrong) trajectory pairs per prompt
BR_PROMPTS = _env("VAC_BR_PROMPTS", 3 if SMOKE else 0, int)    # 0 = every mixed prompt

# C: heads
LAYER_FRACS = _floats("VAC_LAYER_FRACS", "0.5,0.75")           # residual layers (fraction of depth) + final
SUMM_DIM = _env("VAC_SUMM_DIM", 8 if SMOKE else 256, int)      # PCA of per-block summaries
SUMM_PCA_TRAJ = _env("VAC_SUMM_PCA_TRAJ", 8 if SMOKE else 400, int)
SUMM_MAX_TRAJ = _env("VAC_SUMM_MAX_TRAJ", 64 if SMOKE else 0, int)     # 0 = every Day-2 trajectory
HEAD_D = _env("VAC_HEAD_D", 32 if SMOKE else 256, int)
HEAD_LAYERS = _env("VAC_HEAD_LAYERS", 2, int)
HEAD_EPOCHS = _env("VAC_HEAD_EPOCHS", 1 if SMOKE else 4, int)
HEAD_LR = _env("VAC_HEAD_LR", 3e-4, float)
HEAD_BATCH = _env("VAC_HEAD_BATCH", 256, int)
GATE_PAIR = _env("VAC_GATE_PAIR", 0.7, float)                  # pair AUC on held-out branching pairs

# D: early search
SEARCH_POINTS = _ints("VAC_SEARCH_POINTS", "0" if SMOKE else "0,2")   # decision blocks
SEARCH_CHUNK = _env("VAC_SEARCH_CHUNK", 1 if SMOKE else 2, int)       # blocks per candidate
SEARCH_N = _env("VAC_SEARCH_N", 2 if SMOKE else 4, int)               # candidates
SEARCH_M = _env("VAC_SEARCH_M", 2, int)                               # MC rollouts per candidate
SEARCH_PROMPTS = _env("VAC_SEARCH_PROMPTS", 2 if SMOKE else 200, int)
SEARCH_BATCH = _env("VAC_SEARCH_BATCH", 2 if SMOKE else 40, int)
BASE_K = _env("VAC_BASE_K", 2 if SMOKE else 16, int)                  # baseline samples per prompt

# F: confirmation, pre-registered rules on the latest pilot of the selected head
RULE_GAIN_HI = _env("VAC_RULE_GAIN_HI", 0.03, float)    # "no gain": CI upper bound of (+g - 0) below this
RULE_CHANGE_MIN = _env("VAC_RULE_CHANGE_MIN", 0.05, float)
RULE_MIN_PROMPTS = _env("VAC_RULE_MIN_PROMPTS", 1 if SMOKE else 30, int)   # independent prompts in the contrasts
CONF_SAMPLES = _env("VAC_CONF_SAMPLES", 1 if SMOKE else 2, int)
CONF_PROMPTS = _env("VAC_CONF_PROMPTS", 2 if SMOKE else 500, int)     # MATH-500
# smoke: run both follow-ups so that both code paths are exercised; "" = the pre-registered rules
FORCE_ACTIONS = [x for x in str(_env("VAC_FORCE_ACTIONS", "guided,rerank" if SMOKE else "")).split(",") if x.strip()]
CONF_BLOCKS = _ints("VAC_CONF_BLOCKS", "0,1" if SMOKE else "2,9")     # guidance on blocks lo..hi
N_BOOT = _env("VAC_N_BOOT", 200 if SMOKE else 1000, int)


def as_dict():
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}
