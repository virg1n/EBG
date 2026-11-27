"""Settings for Day 3: diagnostics of the Day-2 value-head result (Gate 2 failed at ~0.55).

Every value can be overridden by an environment variable of the same name (prefix D3_). Day 3 reads
the Day-2 run selected by D2_RUN (default runs/day2) and writes runs/<D3_RUN>.

  LP  linear probes on the stored snapshots, with prompt-centred features and targets
      (difficulty removed), by block, with prompt-bootstrap CIs; the Day-2 heads re-scored with CIs
  FH  recomputed features for a subset of snapshots: alignment check (recomputed vs stored guided
      estimate and PCA hidden states), full 3072-dim hidden states of the conditional pass, and the
      clean-prefix state (last committed token, mean of the last committed block); probes on each
  BR  branching: for mixed prompts, one correct and one wrong Day-2 trajectory, cut at blocks
      4 / 9 / 19, M fresh continuations each -> V(prefix) with little noise: how much V differs
      inside a prompt (the ceiling of any value head) and whether heads/probes follow it
"""
from __future__ import annotations

from pathlib import Path

from . import cfg2 as _c2
from .config import _env

ROOT = _c2.ROOT
SMOKE = _env("D3_SMOKE", False, bool)
RUN_NAME = _env("D3_RUN", "smoke_day3" if SMOKE else "day3")
RUN_DIR = Path(_env("RUNS_DIR", str(ROOT / "runs"))) / RUN_NAME
D2_DIR = _c2.RUN_DIR                                          # the Day-2 run (D2_RUN)
MODEL_PATH, GPUS, DEVICE, SEED = _c2.MODEL_PATH, _c2.GPUS, _c2.DEVICE, _c2.SEED
STEPS, BLOCK, SAMPLER, SCHEDULE = _c2.STEPS, _c2.BLOCK, _c2.SAMPLER, _c2.SCHEDULE
MAXTOK = _c2.MAXTOK

# LP: linear probes on stored snapshots
# ridge penalty on standardised, prompt-centred features: (X'X/n + lambda I) w = X'y/n, lambda by CV
LP_LAMBDAS = [float(x) for x in str(_env("D3_LP_LAMBDAS", "0.0001,0.001,0.01,0.1,1")).split(",")]
LP_FOLDS = _env("D3_LP_FOLDS", 3 if SMOKE else 5, int)
N_BOOT = _env("D3_N_BOOT", 200 if SMOKE else 1000, int)

# FH: recomputed features
FH_TRAIN = _env("D3_FH_TRAIN", 64 if SMOKE else 16000, int)   # train snapshots from mixed groups
FH_BATCH = _env("D3_FH_BATCH", 8 if SMOKE else 32, int)

# BR: branching
BR_BLOCKS = [int(x) for x in str(_env("D3_BR_BLOCKS", "1,2" if SMOKE else "4,9,19")).split(",") if x.strip()]
BR_PROMPTS = _env("D3_BR_PROMPTS", 3 if SMOKE else 100, int)  # prompts per block
BR_M = _env("D3_BR_M", 2 if SMOKE else 8, int)                # continuations per prefix
BR_CAP = _env("D3_BR_CAP", 256 if SMOKE else 0, int)            # total token cap of a branch (0 = Day-2 cap)
BR_SLOTS = _env("D3_BR_SLOTS", 4 if SMOKE else 64, int)
BR_HOURS = _env("D3_BR_HOURS", 0.3 if SMOKE else 5.0, float)
REPORT_EVERY_MIN = _env("D3_REPORT_EVERY_MIN", 1.0 if SMOKE else 20.0, float)


def as_dict():
    return {k: (str(v) if isinstance(v, Path) else v) for k, v in globals().items()
            if k.isupper() and not k.startswith("_")}
