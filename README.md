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

## Day 2: trajectory collection with state snapshots, first value heads

```bash
bash run_day2.sh          # only after Day 1 has finished: it reads the baseline (w, tau) and BOS from runs/day1
```

| phase | what | time |
|---|---|---|
| smoke | real weights, tiny sizes: probe, refill, forced OOM recovery, stop + resume, rewards, shard consistency, tiny head training | ~10 min |
| P | one config per GPU (`static:64, stream:64, stream:96, stream:128`): memory stress test at the worst-case context, 25 min of the Day-1 phase-C jobs on dev L4–5 (outputs compared with Day 1), throughput, PCA of hidden states | ~30 min |
| G | training pool (original MATH train, levels 4–5, minus the 500 dev ids: ~3.8k prompts) × K=8, snapshots at blocks 0,1,2,4,6,9,13,19,27,40,58 (one step per prompt and block, shared by the K samples) | until done, 20 h, or 5 GB of snapshots |
| R | rewards: math_verify (mandatory) is the primary grader | minutes |
| T | value heads (a) BCE, (b) BCE + within-prompt ranking, (c) as (b) without hidden states; within-prompt AUC → **Gate 2** | ~30 min |

`runs/day2/report.md` is the file to send back. Graceful stop: `touch runs/day2/STOP` (live rows finish, then rewards and heads run). Retrain on whatever is collected: `python -m ebcdlm.day2 train`.

Each snapshot stores z_t, the self-conditioning input, the guided estimate, the estimate after score temperature (16 dims each), and the PCA-projected last hidden states. Each trajectory stores its token ids, so any hidden state can be recomputed later.

## Day 3: why did Gate 2 fail?

```bash
touch runs/day2/STOP      # if Day 2 is still collecting; wait until it has finished
bash run_day3.sh
```

| phase | what | time |
|---|---|---|
| LP | ridge probes on the stored snapshots with prompt-centred features and targets (difficulty removed); the Day-2 heads re-scored; prompt-bootstrap CIs | CPU, minutes |
| FH | for ~20k snapshots: recompute from tokens + stored z / self-cond (alignment check), full 3072-dim hidden states, clean-prefix state (last committed token, last committed block); probes on each | GPU, ~15 min |
| BR | 100 mixed prompts per block b ∈ {4, 9, 19}: one correct and one wrong Day-2 trajectory cut after block b, M=8 continuations each → V(prefix); ΔV, within-prompt spread of V, the oracle pair AUC (lower bound of what any value head can reach), and whether heads and probes follow V | GPU, a few hours |

`runs/day3/report.md` is the file to send back. `touch runs/day3/STOP` ends branching early.

## Unattended 4-day queue

```bash
bash run_vacation.sh      # after Day 2 and Day 3 have finished
```

First a smoke run of every stage on real weights and data with tiny sizes (~30–40 min, in the foreground). If any stage fails, nothing starts. Then the queue runs in the background for 96 h (`ebcdlm/vac.py`, settings `ebcdlm/cfgv.py`):

| hours | stage | what |
|---|---|---|
| 0–8 | pilot (Day-2 head b) | restore the state of Day-2 trajectories at blocks 4/9, step 4; move the clean estimate by +g / −g / random at two scales (calibrated once to ~5% / ~20% changed tokens); M=4 continuations with common random numbers; arm 0 must reproduce the original block |
| 8–26 | br | MC value labels: (correct, wrong) trajectories of mixed prompts, prefixes at blocks 2/4/6/9/13, M=8 |
| 26–32 | train 1 | prefix summaries; heads C1 (old architecture, MC target) and C2 (prefix head) on 1 GPU, labelling continues on the others |
| 32–38 | pilot (new) | the same pilot panel for C1 and C2 of round 1 |
| 38–50 | br, train 2 | more labels, retrain |
| 50–56 | pilot (new) | C1 and C2 of round 2 |
| 56–68 | search | early search on dev L4–5: oracle MC value (verifier + reference) and the best head as selector; fresh final rollout; compute vs best-of-N |
| 68–86 | confirm | one follow-up chosen by pre-registered rules from the pilot of one checkpoint (`vac.decide`): guidance on MATH-500 / head as selector on MATH-500 / more pilot prompts never seen by any head / more labels if restoration is broken |
| 86–96 | collect | resume the Day-2 collection |

`runs/vac/report.md` is the file to send back, progress is in `runs/vac/STATUS.md`. After a restart, the same command resumes the queue. `touch runs/vac/STOP` stops it gracefully.

Local tests (CPU, tiny random model from dlm24):

```bash
TINY_MODEL=../dlm24/tests/_tiny_model python -m pytest -q tests/
```

## Layout

- `ebcdlm/sigma.py`: loads the model (fixes ported from dlm24) and `BlockSampler`, which re-implements the released `generate()`. It adds per-row seeds, per-row EOS stopping, and NaN-safe padding.
- `ebcdlm/grading.py`: the `\boxed{}` answer plus Hendrycks normalisation, alongside math_verify. GSM8K also accepts the last number.
- `ebcdlm/day1.py`: the orchestrator, with one worker per GPU.
- `ebcdlm/report.py`: statistics and `report.md`.
- `ebcdlm/stream.py`: `StreamSampler`, continuous batching (a finished row is replaced at the next block) with state snapshots and OOM recovery; same arithmetic as `BlockSampler`.
- `ebcdlm/day2.py`, `cfg2.py`, `report2.py`: the Day-2 pipeline, settings (`D2_*` environment variables), report.
- `ebcdlm/head.py`: snapshot loader, value head, training, within-prompt AUC.
- `data/`: GSM8K test and train, MATH-500, the 12k MATH pool (PRM800K splits, disjoint from MATH-500), and `dev_ids.json`: 500 fixed dev ids from the original MATH train split, 100 per level. Later days must exclude these 500 from training prompts.
## Paired sign-selection experiment

On the same Linux server as the vacation run, launch `bash run_sign.sh` in tmux.
It uses `runs/vac/heads_r2/c1.pt`, the Day-2 projection, baseline and model path.
Outputs and worker logs are in `runs/sign_c1_r2/`. Re-run the same command to resume.
For a separate short end-to-end check use
`SIGN_RUN=sign_smoke bash run_sign.sh --train 8 --eval 6 --calibration 12 --repeats 2`.
GPU selection uses the existing `GPUS` setting. Override the interpreter with `PYTHON`.

The default run generates one fresh prefix per prompt, keeps prompts reaching block 9,
and calibrates on 32 separate training prompts by comparing decoded blocks for opposite signs.
A frozen C1 provides the direction at step 4. A ridge head learns two paired reward
differences from 500 original MATH train prompts and two shared future seeds.
Its inputs are pre-action pooled projected hidden states, clean estimates, noisy latents,
and gradient features. It chooses between zero, positive and negative actions.
Evaluation uses 200 original MATH test prompts from the PRM800K pool outside MATH-500.
All prompts are level 4 or 5. The reported accuracy is conditional on reaching block 9.
The uniform random sign baseline uses the exact average of both sign rewards.
The fixed sign is chosen on train. `report.md` contains prompt-bootstrap confidence
intervals, `policy.npz` contains the fitted selector and `result.json` the numeric results.

## Step 1: LoRA-Sigma EBM (Gate 2 verifier + end-to-end latent EBM)

Trains a pure-PyTorch LoRA adapter + `EnergyReadout` (+ `LatentBlockEmbedder`) on top of the 100%
frozen Sigma-3B encoder using the existing Day-2 / Day-3 / Vac data (no new rollouts; < 250 MB disk).

```bash
bash run_step1.sh --smoke   # quick 1-2 min sanity check
bash run_step1.sh           # full 4-GPU DDP run (~20-35 min): clean_mc, clean_all, latent_all
```

Outputs are written to `runs/step1/` (`report.md`, `metrics.json`, and trainable-only checkpoints
`clean_mc.pt`, `clean_all.pt`, `latent_all.pt`, ~50-60 MB each). Evaluates on the exact same
held-out validation split and branching pairs as `runs/vac/report.md` (reference `c1_r2 = 0.579`,
oracle `≈ 0.857`, Gate 2 target `≥ 0.75`) plus an end-to-end gradient sanity check on
`d(logit)/d(x_est)` and `d(logit)/d(z_t)`.

## 12-Hour 4-GPU Parallel RL Pilot

Runs all 4 RL arms simultaneously (1× RTX 6000 Ada per arm, identical MATH L3–L5 prompt stream,
verifiable `math_verify` rewards, < 300 MB disk total):

- GPU 0 `score_grpo`: Frozen Sigma 3B + `LatentScoreHead` (`g_phi`), direct DDPM-GRPO
- GPU 1 `ebm_grpo`: Frozen Sigma 3B + `ScalarEBMHead` (`dE_phi/dz_t`), direct 2nd-order DDPM-GRPO
- GPU 2 `ebm_iter`: Frozen Sigma 3B + `SigmaEBM` (`dE_phi/dx_rec`), iterative on-policy Energy-RL
- GPU 3 `sigma_lora_grpo`: Standard LoRA DDPM-GRPO directly on Sigma 3B (baseline)

```bash
bash run_rl_pilot.sh --smoke    # ~3 min end-to-end check of all 4 arms
bash run_rl_pilot.sh            # 12-hour 4-GPU pilot (Phase 0 DDPM check + training + final eval)
```

Live comparison table and progress are continuously written to `runs/rl_pilot/report.md` and
`runs/rl_pilot/STATUS.md`. Graceful stop: `touch runs/rl_pilot/STOP`.

## Direction 1: On-Manifold Energy + Token/ELBO GRPO (4-Hour 2x2-GPU Pilot)

Eliminates Gaussian noise (`nz`) REINFORCE variance by optimizing exact categorical token/ELBO
log-likelihoods + analytical categorical KL on Sigma's `DDIM-32 (w=3.0, tau=0.3)` sampler:

- GPUs 0–1 `ebm_logit_grpo`: 100% frozen Sigma 3B + `OnManifoldEnergyHead` (~2.9M, `fp32` ckpt)
- GPUs 2–3 `sigma_lora_elbo_grpo`: Standard LoRA (`r=8`) Token/ELBO GRPO baseline on Sigma 3B

```bash
bash run_elbo_rl.sh --smoke     # ~3 min end-to-end check of both 2-GPU DDP arms
bash run_elbo_rl.sh             # 4-hour pilot (~60 MB disk total)
```

Live comparison table: `runs/elbo_rl/report.md`. Graceful stop: `touch runs/elbo_rl/STOP`.

## 36-Hour 4-GPU Sigma-Specific RL Suite

Runs 3 distinct frozen-Sigma-3B RL methods in parallel (< 100 MB disk total):

- GPU 0 (36h) `renoise_rl`: RL per-token continuous partial re-noising + 8-step RePaint refinement (`PartialRenoisePolicy`)
- GPUs 1–2 (36h, 2-GPU DDP) `z0_prior_rl`: Block-conditional initial-noise prior $z_0^{(b)} \sim \mathcal{N}(\mu_\phi, I)$ (`InitialNoisePolicy`)
- GPU 3 (14h) `ebm_rest_em`: Positive-only ReST-EM on `OnManifoldEnergyHead` (fixes the `adv < 0` argmax collapse)

```bash
bash run_sigma_rl_suite.sh --smoke   # ~3 min end-to-end check of all 3 arms
bash run_sigma_rl_suite.sh           # 36-hour run (reuses runs/elbo_rl/ddim_base.json if present)
bash run_sigma_rl_suite.sh --status  # print live preliminary results anytime without disturbing the run
```

Live table: `runs/sigma_rl_suite/report.md` (updated every 30s). Graceful stop: `touch runs/sigma_rl_suite/STOP`.
