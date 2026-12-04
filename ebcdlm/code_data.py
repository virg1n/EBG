"""Lightweight coding datasets (MBPP + HumanEval) saved as tiny JSONLs under data/ (< 2 MB total).

Splits follow the standard Austin et al. (2021) MBPP partitioning:
  * mbpp_test  : task_id 11..510  (500 problems)
  * mbpp_val   : task_id 511..600 (90 problems)
  * mbpp_train : task_id 601..974 (374 problems)
  * humaneval  : all 164 HumanEval problems

Run `python -m ebcdlm.code_data` to download/verify them once; subsequent calls work offline.
"""
from __future__ import annotations

import gzip
import json
import random
import urllib.request
from pathlib import Path

from .data import DATA

MBPP_URL = "https://raw.githubusercontent.com/google-research/google-research/master/mbpp/mbpp.jsonl"
HUMANEVAL_URL = "https://raw.githubusercontent.com/openai/human-eval/master/data/HumanEval.jsonl.gz"

DATASET_FILES = ("mbpp_test", "mbpp_val", "mbpp_train", "humaneval")


def _write_jsonl(name: str, rows: list[dict]) -> Path:
    DATA.mkdir(parents=True, exist_ok=True)
    path = DATA / f"{name}.jsonl"
    tmp = DATA / f"{name}.jsonl.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return path


def _fetch_bytes(url: str, timeout: int = 120) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "ebcdlm-code-diag/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def parse_mbpp_rows(raw_lines: list[dict]) -> dict[str, list[dict]]:
    """Splits raw MBPP JSONL dicts into mbpp_test / mbpp_val / mbpp_train."""
    splits: dict[str, list[dict]] = {"mbpp_test": [], "mbpp_val": [], "mbpp_train": []}
    for r in raw_lines:
        tid = int(r["task_id"])
        norm = {
            "uid": f"mbpp/{tid}",
            "dataset": "mbpp",
            "task_id": tid,
            "text": str(r["text"]).strip(),
            "test_setup_code": str(r.get("test_setup_code") or ""),
            "test_list": [str(t) for t in r["test_list"]],
            "challenge_test_list": [str(t) for t in (r.get("challenge_test_list") or [])],
            "code": str(r.get("code") or ""),
        }
        if 11 <= tid <= 510:
            splits["mbpp_test"].append(norm)
        elif 511 <= tid <= 600:
            splits["mbpp_val"].append(norm)
        elif 601 <= tid <= 974:
            splits["mbpp_train"].append(norm)
    for k in splits:
        splits[k].sort(key=lambda x: int(x["task_id"]))
    return splits


def parse_humaneval_rows(raw_lines: list[dict]) -> list[dict]:
    """Normalizes raw HumanEval JSONL dicts."""
    out = []
    for r in raw_lines:
        tid = str(r["task_id"])
        num = int(tid.split("/")[-1]) if "/" in tid else 0
        out.append({
            "uid": tid,
            "dataset": "humaneval",
            "task_id": tid,
            "task_num": num,
            "prompt": str(r["prompt"]),
            "entry_point": str(r["entry_point"]),
            "test": str(r["test"]),
            "canonical_solution": str(r.get("canonical_solution") or ""),
        })
    out.sort(key=lambda x: int(x["task_num"]))
    return out


def ensure_datasets(force: bool = False) -> dict[str, Path]:
    """Downloads MBPP & HumanEval to data/ if missing (or when force=True). Offline-safe if present."""
    paths = {name: DATA / f"{name}.jsonl" for name in DATASET_FILES}
    if not force and all(p.exists() and p.stat().st_size > 0 for p in paths.values()):
        return paths

    if force or not all(paths[k].exists() and paths[k].stat().st_size > 0 for k in ("mbpp_test", "mbpp_val", "mbpp_train")):
        raw_mbpp = [
            json.loads(line)
            for line in _fetch_bytes(MBPP_URL).decode("utf-8").splitlines()
            if line.strip()
        ]
        splits = parse_mbpp_rows(raw_mbpp)
        for name, rows in splits.items():
            _write_jsonl(name, rows)

    if force or not (paths["humaneval"].exists() and paths["humaneval"].stat().st_size > 0):
        raw_bytes = gzip.decompress(_fetch_bytes(HUMANEVAL_URL)).decode("utf-8")
        raw_he = [json.loads(line) for line in raw_bytes.splitlines() if line.strip()]
        _write_jsonl("humaneval", parse_humaneval_rows(raw_he))

    return paths


def load_code_dataset(name: str, auto_download: bool = True) -> list[dict]:
    """Loads one of ('mbpp_test', 'mbpp_val', 'mbpp_train', 'humaneval')."""
    if name not in DATASET_FILES:
        raise ValueError(f"Unknown code dataset {name!r}; expected one of {DATASET_FILES}")
    path = DATA / f"{name}.jsonl"
    if not path.exists() or path.stat().st_size == 0:
        if not auto_download:
            raise FileNotFoundError(f"Missing dataset {path}; run `python -m ebcdlm.code_data`")
        ensure_datasets(force=False)
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def sample_code_rows(rows: list[dict], n: int | None, seed: int) -> list[dict]:
    """Deterministically samples n rows without replacement (or returns all if n is None or >= len)."""
    if n is None or n <= 0 or n >= len(rows):
        return list(rows)
    rng = random.Random(seed)
    return rng.sample(rows, n)


def code_user_text(row: dict) -> str:
    """Formats an MBPP or HumanEval problem into a clean instruction prompt for Sigma-3B-instruct."""
    if row["dataset"] == "mbpp":
        ex = row["test_list"][0] if row.get("test_list") else ""
        return (
            f"Write a Python function to solve the following problem.\n"
            f"{row['text']}\n\n"
            f"Your code should pass this example test:\n"
            f"```python\n{ex}\n```\n\n"
            f"Return only the Python code inside a ```python ... ``` block."
        )
    if row["dataset"] == "humaneval":
        return (
            "Complete the following Python function. "
            "Return only the complete Python code inside a ```python ... ``` block.\n\n"
            f"```python\n{row['prompt']}```"
        )
    raise ValueError(f"Unsupported dataset: {row.get('dataset')!r}")


if __name__ == "__main__":
    ps = ensure_datasets(force=False)
    for k, p in ps.items():
        n_rows = len(load_code_dataset(k, auto_download=False))
        print(f"{k}: {n_rows} rows ({p.stat().st_size / 1024:.1f} KB)")
