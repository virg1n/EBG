"""Settings for Day 2 (trajectory collection with state snapshots + first value-head training).

Every value can be overridden by an environment variable of the same name. Day-2 names start with
D2_ so they never change the Day-1 config (shared: MODEL_PATH, GPUS, DEVICE, SEED and the sampler
settings STEPS/BLOCK/SAMPLER/SCHEDULE, which Day 2 must keep equal to Day 1).
"""
from __future__ import annotations

from pathlib import Path

from . import config as _c1
from .config import _env

ROOT = _c1.ROOT
SMOKE = _env("D2_SMOKE", False, bool)
RUN_NAME = _env("D2_RUN", "smoke_day2" if SMOKE else "day2")
RUN_DIR = Path(_env("RUNS_DIR", str(ROOT / "runs"))) / RUN_NAME
D1_NAME = _env("D2_D1_RUN", "day1")                  # the Day-1 run: baseline (w, tau), BOS
D1_DIR = RUN_DIR.parent / D1_NAME
D1_FORCE = _env("D2_D1_FORCE", False, bool)          # allow a Day-1 report that is not final

MODEL_PATH, GPUS, DEVICE, SEED = _c1.MODEL_PATH, _c1.GPUS, _c1.DEVICE, _c1.SEED
STEPS, BLOCK, SAMPLER, SCHEDULE, ENABLE_THINKING = _c1.STEPS, _c1.BLOCK, _c1.SAMPLER, _c1.SCHEDULE, _c1.ENABLE_THINKING

MAXTOK = _env("D2_MAXTOK", 96 if SMOKE else 2048, int)          # same cap as the Day-1 dev runs
K = _env("D2_K", 2 if SMOKE else 8, int)                         # samples per prompt
# training pool: MATH problems of these levels from the ORIGINAL MATH train split ('train/' uids),
# minus all 500 fixed dev ids. D2_POOL_TEST=1 adds the MATH-test problems outside MATH-500.
POOL_LEVELS = [int(x) for x in str(_env("D2_POOL_LEVELS", "4,5")).split(",") if x.strip()]
POOL_TEST = _env("D2_POOL_TEST", False, bool)
N_PROMPTS = _env("D2_PROMPTS_MAX", 6 if SMOKE else 0, int)       # 0 = the whole pool

# probe: memory stress test + throughput of static vs streaming batching, one config per GPU,
# on the Day-1 phase-C jobs of dev levels 4-5 (same keys and seeds -> direct comparison)
PROBE_CONFIGS = _env("D2_PROBE_CONFIGS", "static:4,stream:4" if SMOKE else "static:64,stream:64,stream:96,stream:128")
PROBE_MIN = _env("D2_PROBE_MIN", 2.0 if SMOKE else 35.0, float)
PROBE_WARM_MIN = _env("D2_PROBE_WARM_MIN", 0.0 if SMOKE else 15.0, float)
PCA_DIM = _env("D2_PCA_DIM", 16 if SMOKE else 128, int)
PCA_SAMPLES = _env("D2_PCA_SAMPLES", 256 if SMOKE else 16384, int)   # hidden vectors per probe GPU
# probe gate: lower bound of the prompt-clustered 95% CI of (probe - Day 1) accuracy on the same keys
# must be >= -GATE_MARGIN, with at least GATE_MIN_N paired generations over GATE_MIN_PROMPTS prompts
GATE_MARGIN = _env("D2_GATE_MARGIN", 0.10, float)
GATE_MIN_N = _env("D2_GATE_MIN_N", 100, int)
GATE_MIN_PROMPTS = _env("D2_GATE_MIN_PROMPTS", 30, int)
MODE = _env("D2_MODE", "")                                        # "" = chosen by the probe
SLOTS = _env("D2_SLOTS", 0, int)                                  # 0 = chosen by the probe

# collection
SNAP_BLOCKS = [int(x) for x in str(_env("D2_SNAP_BLOCKS", "0,1,2" if SMOKE else
                                        "0,1,2,4,6,9,13,19,27,40,58")).split(",") if x.strip()]
COLLECT_HOURS = _env("D2_COLLECT_HOURS", 0.5 if SMOKE else 20.0, float)
MAX_SNAP_GB = _env("D2_MAX_SNAP_GB", 5.0, float)
FLUSH_N = _env("D2_FLUSH_N", 4 if SMOKE else 64, int)
FORCE_OOM_ONCE = _env("D2_FORCE_OOM_ONCE", SMOKE, bool)
REPORT_EVERY_MIN = _env("D2_REPORT_EVERY_MIN", 2.0 if SMOKE else 30.0, float)   # rewards + report during collection

# value head (first training at the end of Day 2)
TRAIN = _env("D2_TRAIN", True, bool)
HEAD_D = _env("D2_HEAD_D", 64 if SMOKE else 256, int)
HEAD_LAYERS = _env("D2_HEAD_LAYERS", 2, int)
HEAD_EPOCHS = _env("D2_HEAD_EPOCHS", 1 if SMOKE else 4, int)
HEAD_LR = _env("D2_HEAD_LR", 3e-4, float)
HEAD_GROUPS = _env("D2_HEAD_GROUPS", 64, int)                     # (prompt, block) groups per batch
RANK_W = _env("D2_RANK_W", 1.0, float)
VAL_FRAC = _env("D2_VAL_FRAC", 0.1, float)
GATE2 = _env("D2_GATE2", 0.6, float)                              # within-prompt AUC, middle blocks


def as_dict():
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}
