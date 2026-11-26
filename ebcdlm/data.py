"""Datasets (small jsonl files shipped in data/, so the server run needs no network).

  data/gsm8k_test.jsonl     1319  GSM8K test               (openai/grade-school-math)
  data/gsm8k_train.jsonl    7473  GSM8K train              (only the check phase uses it: BOS choice, sanity)
  data/math500.jsonl         500  MATH-500                 (openai/prm800k math_splits/test.jsonl)
  data/math_train12k.jsonl 12000  MATH train + the 4.5k MATH test problems outside MATH-500
                                  (openai/prm800k math_splits/train.jsonl; disjoint from MATH-500)
  data/dev_ids.json          500  fixed dev set: uids from the original MATH *train* split ('train/...'),
                                  100 per level, ordered so that the first 5n hold n per level
                                  (Day 1 uses the first N_DEV=200; later days must exclude all 500
                                  from training prompts)

`python -m ebcdlm.data` re-downloads and rebuilds them.
"""
from __future__ import annotations

import json
import random
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"

SOURCES = {
    "gsm8k_test": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/test.jsonl",
    "gsm8k_train": "https://raw.githubusercontent.com/openai/grade-school-math/master/grade_school_math/data/train.jsonl",
    "math500": "https://media.githubusercontent.com/media/openai/prm800k/main/prm800k/math_splits/test.jsonl",
    "math_train12k": "https://media.githubusercontent.com/media/openai/prm800k/main/prm800k/math_splits/train.jsonl",
}

DEV_SEED = 12345
DEV_PER_LEVEL = 100
MATH_SUFFIX = "Please reason step by step, and put your final answer within \\boxed{}."


def _read(name):
    with open(DATA / f"{name}.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def load(name):
    """Rows with keys uid, dataset ('gsm8k' | 'math'), question, gold, level (int or None)."""
    return _read(name)


def dev_rows(n):
    """The first n rows of the fixed dev set (n per level / 5 when n is a multiple of 5)."""
    ids = json.load(open(DATA / "dev_ids.json", encoding="utf-8"))["ids"]
    if n > len(ids):
        raise ValueError(f"N_DEV={n} > {len(ids)} fixed dev ids")
    by = {r["uid"]: r for r in _read("math_train12k")}
    return [by[u] for u in ids[:n]]


def make_dev_ids(rows, per_level=DEV_PER_LEVEL, seed=DEV_SEED):
    """Original-MATH-train uids only, per_level per level, interleaved by level."""
    rng = random.Random(seed)
    by = {}
    for r in rows:
        if r["uid"].startswith("train/") and r["level"] in (1, 2, 3, 4, 5):
            by.setdefault(r["level"], []).append(r["uid"])
    picks = {lv: rng.sample(sorted(us), per_level) for lv, us in sorted(by.items())}
    return [picks[lv][i] for i in range(per_level) for lv in sorted(picks)]


def user_text(row):
    return f"{row['question']}\n{MATH_SUFFIX}"


def sample_rows(rows, n, seed, stratify_level=False):
    """Deterministic subset of n rows (stratified by MATH level if asked)."""
    rng = random.Random(seed)
    if n >= len(rows):
        return list(rows)
    if not stratify_level:
        return rng.sample(rows, n)
    by = {}
    for r in rows:
        by.setdefault(r["level"], []).append(r)
    levels = sorted(by)
    per = [n // len(levels)] * len(levels)
    for i in range(n - sum(per)):
        per[i] += 1
    out = []
    for lv, k in zip(levels, per):
        out += rng.sample(by[lv], min(k, len(by[lv])))
    rng.shuffle(out)
    return out


# ------------------------------------------------------------------ rebuild
def _fetch(url):
    with urllib.request.urlopen(url, timeout=120) as r:
        return [json.loads(line) for line in r.read().decode("utf-8").splitlines() if line.strip()]


def _level(x):
    try:
        return int(x)
    except (TypeError, ValueError):
        return None


def build():
    from .grading import gsm8k_gold
    DATA.mkdir(exist_ok=True)
    gs = _fetch(SOURCES["gsm8k_test"])
    rows = [{"uid": f"gsm8k/test/{i}", "dataset": "gsm8k", "question": r["question"],
             "gold": gsm8k_gold(r["answer"]), "level": None} for i, r in enumerate(gs)]
    _write("gsm8k_test", rows)
    gs = _fetch(SOURCES["gsm8k_train"])
    rows = [{"uid": f"gsm8k/train/{i}", "dataset": "gsm8k", "question": r["question"],
             "gold": gsm8k_gold(r["answer"]), "level": None} for i, r in enumerate(gs)]
    _write("gsm8k_train", rows)
    for name in ("math500", "math_train12k"):
        src = _fetch(SOURCES[name])
        rows = [{"uid": r["unique_id"], "dataset": "math", "question": r["problem"], "gold": r["answer"],
                 "level": _level(r["level"]), "subject": r["subject"]} for r in src]
        _write(name, rows)
    a = {r["question"] for r in _read("math500")}
    b = {r["question"] for r in _read("math_train12k")}
    assert not (a & b), "MATH-500 overlaps the train pool"
    ids = make_dev_ids(_read("math_train12k"))
    json.dump({"seed": DEV_SEED, "per_level": DEV_PER_LEVEL, "source": "math_train12k, uid prefix train/",
               "ids": ids}, open(DATA / "dev_ids.json", "w", encoding="utf-8"), indent=0)
    print({n: len(_read(n)) for n in SOURCES}, "dev ids", len(ids))


def _write(name, rows):
    with open(DATA / f"{name}.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    build()
