# EBG: energy/value guidance for Nemotron-Labs-Sigma (continuous diffusion LM)

## Day 1: sanity checks, baseline, headroom

```bash
bash run_day1.sh
```

That command:

1. Finds Python (`$PYTHON`, then `../dlm24/.venv`, then `python3`) and the weights (`$MODEL_PATH`, then `../dlm24/models/nvidia--Nemotron-Labs-Sigma-3B-instruct`). It never creates a venv.
2. Runs a smoke test in the foreground (about 5–10 minutes, real weights, tiny sizes).
3. Starts the full run in the background on every free GPU. The result is `runs/day1/report.md`, which is rewritten after every phase.

| phase | what | volume |
|---|---|---|
| check | parity with the released `generate()`, padded batch vs single rows, NaN, 16 real answers on GSM8K **train** (also picks BOS) | about 2 minutes |
| A | DDIM-32, w=3, τ=0.3 on GSM8K test (1319, cap 1024) and MATH-500 (200, cap 4096), compared with the paper (88.82 / 72.10); fixed recipe, nothing is selected on test | 1519 generations |
| C | pass@k, k=1..16, on dev (first 200 of 500 fixed original-MATH-train ids, 40 per level) → **Gate 1** | 3200 |
| B | grid w ∈ {1,2,3,4} × τ ∈ {0.3,0.5,1.0}, 4 samples per prompt, same noise in every cell | 8800 |
| D | pass@k at the chosen config, only if it is not the default | ≤ 2400 |

Progress and ETA are in `runs/day1/STATUS.md`. Stop with `kill -- -$(cat runs/day1.pid)`. Rerunning `bash run_day1.sh` resumes the run; it refuses to resume if the model, sampler settings, code or data changed (use another `RUN_NAME`). Every parameter can be overridden through an environment variable; see `ebcdlm/config.py`.

Local tests (CPU, tiny random model from dlm24):

```bash
TINY_MODEL=../dlm24/tests/_tiny_model python -m pytest -q tests/
```

## Layout

- `ebcdlm/sigma.py`: loads the model (fixes ported from dlm24) and `BlockSampler`, which re-implements the released `generate()`. It adds per-row seeds, per-row EOS stopping, and NaN-safe padding.
- `ebcdlm/grading.py`: the `\boxed{}` answer plus Hendrycks normalisation, alongside math_verify. GSM8K also accepts the last number.
- `ebcdlm/day1.py`: the orchestrator, with one worker per GPU.
- `ebcdlm/report.py`: statistics and `report.md`.
- `data/`: GSM8K test and train, MATH-500, the 12k MATH pool (PRM800K splits, disjoint from MATH-500), and `dev_ids.json`: 500 fixed dev ids from the original MATH train split, 100 per level. Later days must exclude these 500 from training prompts.
