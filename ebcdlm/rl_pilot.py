"""12-hour 4-GPU parallel RL pilot for Continuous Diffusion Language Models (Sigma 3B).

Runs 4 apples-to-apples RL arms simultaneously (1 GPU per arm, identical prompt stream & reward):
  GPU 0  score_grpo       Frozen Sigma 3B + LatentScoreHead g_phi(h, z_t, t)   | direct DDPM-GRPO
  GPU 1  ebm_grpo         Frozen Sigma 3B + ScalarEBMHead dE_phi/dz_t          | direct 2nd-order DDPM-GRPO
  GPU 2  ebm_iter         Frozen Sigma 3B + LoRA-Sigma EBM (end-to-end grad)   | iterative on-policy Energy-RL
  GPU 3  sigma_lora_grpo  LoRA fine-tuning directly on Sigma 3B                | standard DDPM-GRPO baseline

Phase 0 (all GPUs, ~3-4 min):
  Verifies stochastic DDPM-32 baseline accuracy (tau=0.3 vs tau=0.5 quick paired check on 40 dev
  prompts, then full 120-prompt dev L3-L5 baseline -> runs/rl_pilot/ddpm_base.json).

Phase 1 (1 GPU per arm, ~11h training + ~1h final dev + MATH-500 eval):
  Online rollouts (no trajectories/snapshots saved on disk -> < 300 MB total disk across all 4 arms!).
  Live status & unified comparison table written continuously to runs/rl_pilot/report.md.

Usage:
    bash run_rl_pilot.sh --smoke     # ~3 min end-to-end check of all 4 arms
    bash run_rl_pilot.sh             # 12-hour 4-GPU pilot
    touch runs/rl_pilot/STOP         # graceful stop
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import random
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import cfg2 as C2
from . import cfgv as V
from . import data as D
from .day1 import _find_gpus, encode, log, noise_seed
from .day2 import require_math_verify, reward_of
from .ebm import SigmaEBM, attach_lora, lora_disabled, set_lora_enabled
from .guide import paired_ci
from .rl_models import LatentScoreHead, ScalarEBMHead, ddpm_step_stats, grpo_step_loss
from .sigma import BlockSampler, load_model
from .step1 import dir_mb, jdump, pad_left

ALL_ARMS = ("score_grpo", "ebm_grpo", "ebm_iter", "sigma_lora_grpo")


# ------------------------------------------------------------------ JSONL / file helpers
def jload(path: Path, default=None):
    p = Path(path)
    return json.load(open(p, encoding="utf-8")) if p.exists() else default


def append_jsonl(path: Path, rec: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(rec, ensure_ascii=False, default=float) + "\n")


def read_jsonl_list(path: Path) -> list[dict]:
    p = Path(path)
    if not p.exists():
        return []
    out = []
    with open(p, encoding="utf-8") as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                pass
    return out


# ------------------------------------------------------------------ prompt pools
def load_train_prompts(seed: int = 0) -> list[dict]:
    """MATH L3-L5 train prompts strictly excluding all 500 dev_ids and test/MATH-500."""
    dev_uids = {r["uid"] for r in D.dev_rows(500)}
    rows = [
        r for r in D.load("math_train12k")
        if r["uid"].startswith("train/") and r["uid"] not in dev_uids and r["level"] in (3, 4, 5)
    ]
    rows.sort(key=lambda r: r["uid"])
    rng = random.Random(seed + 4242)
    rng.shuffle(rows)
    return rows


def load_dev_prompts(n_per_level: int = 40) -> list[dict]:
    """Stratified held-out dev L3-L5 panel from dev_ids.json (default 120 prompts)."""
    rows = D.dev_rows(500)
    out = []
    for lv in (3, 4, 5):
        out.extend([r for r in rows if r["level"] == lv][:n_per_level])
    return out


def load_math500_prompts(n: int = 200) -> list[dict]:
    return D.load("math500")[:n]


# ------------------------------------------------------------------ DDPM rollout engine
class DDPMRolloutEngine:
    """Batched DDPM block-diffusion sampler supporting all 4 RL arms and reservoir transition capture."""

    def __init__(self, model, tok, *, steps: int = 32, block: int = 32, schedule: str = "log_snr",
                 w: float = 3.0, tau: float = 0.3):
        self.smp = BlockSampler(model, tok, steps=steps, block=block, sampler="ddpm",
                                schedule=schedule, check_finite=True)
        self.model = model
        self.tok = tok
        self.device = self.smp.device
        self.steps = int(steps)
        self.block = int(block)
        self.w = float(w)
        self.tau = float(tau)
        self._want_h = False
        self._h = None
        self._hook = model.encoder.register_forward_hook(self._grab_h, with_kwargs=True)

    def close(self) -> None:
        self._hook.remove()

    def _grab_h(self, module, args, kwargs, out):
        if self._want_h and kwargs.get("cache_mode") == "read":
            self._h = out

    def _ebm_iter_shift(self, ebm: SigmaEBM, prefix_seqs: list[list[int]], x_rec: torch.Tensor,
                        z: torch.Tensor, gamma_t: torch.Tensor, eta: float, max_u: float,
                        max_seq_len: int, chunk: int = 4) -> torch.Tensor:
        """Computes normalized end-to-end gradient shift d V_phi / d x_rec in small VRAM-safe chunks."""
        ebm.eval()
        ebm.set_grad_checkpointing(False)
        B = len(prefix_seqs)
        pre_cap = max(64, max_seq_len - self.block)
        out_u = torch.zeros((B, self.block, self.smp.ed), device=self.device, dtype=torch.float32)
        for s in range(0, B, chunk):
            e = min(B, s + chunk)
            seqs = [seq[-pre_cap:] if len(seq) > pre_cap else seq for seq in prefix_seqs[s:e]]
            ids, kv = pad_left(seqs, self.smp.pad_id, self.device)
            with torch.enable_grad():
                x_in = x_rec[s:e].float().detach().requires_grad_(True)
                z_in = z[s:e].float().detach()
                g_in = gamma_t.float().expand(e - s)
                lg = ebm.forward_latent(ids, kv, x_in, z_in, g_in)
                gx = torch.autograd.grad(lg.sum(), x_in)[0]
            rms = gx.pow(2).mean(dim=(-1, -2), keepdim=True).sqrt().clamp_min(1e-8)
            u = (float(eta) * gx / rms).clamp(-max_u, max_u)
            out_u[s:e] = torch.nan_to_num(u.detach(), nan=0.0, posinf=0.0, neginf=0.0)
        return out_u

    @torch.no_grad()
    def rollout(self, prompt_ids_list: list[list[int]], seeds: list[int], *,
                arm: str = "base", head=None, ebm: SigmaEBM | None = None,
                max_new_tokens: int = 1280, guide_lo: int = 4, guide_hi: int = 24,
                ebm_steps: tuple[int, ...] = (6, 10, 14, 18), ebm_blo: int = 2, ebm_bhi: int = 19,
                ebm_eta: float = 0.25, max_u: float = 1.5, max_seq_len: int = 2048,
                record: bool = False, max_trans_per_traj: int = 16, rng_seed: int = 0):
        """Runs DDPM block-parallel generation and optionally reservoir-samples transitions per row.

        Returns `(rows, stats)` where each `rows[i]` has `{tokens, text, finished, blocks, transitions}`.
        """
        smp, model, block, steps = self.smp, self.model, self.block, self.steps
        B = len(prompt_ids_list)
        # Ensure frozen Sigma during generation for base / score_grpo / ebm_grpo / ebm_iter;
        # ONLY sigma_lora_grpo runs the denoiser with LoRA enabled!
        if arm == "sigma_lora_grpo":
            set_lora_enabled(model.encoder, True)
        else:
            set_lora_enabled(model.encoder, False)

        cache, key_valid, prompt_lengths, ctx_len = smp._encode_prompts(prompt_ids_list)
        num_blocks = math.ceil(max_new_tokens / block)
        alive = list(range(B))
        out_toks: list[list[int]] = [[] for _ in range(B)]
        done = [False] * B
        nblk = [0] * B
        reservoir: list[list[dict]] = [[] for _ in range(B)]
        seen_trans = [0] * B
        rng = random.Random(rng_seed)
        row_blocks = 0
        guide_set = set(range(int(guide_lo), min(steps, int(guide_hi))))
        ebm_step_set = {s for s in ebm_steps if 0 <= s < steps}

        for block_idx in range(num_blocks):
            cur = len(alive)
            block_pos = prompt_lengths[:, None] + block_idx * block + torch.arange(block, device=self.device)[None]
            z = smp._row_noise([seeds[i] for i in alive], block_idx)
            x_selfcond = None
            blk_t = torch.full((cur,), block_idx, dtype=torch.long, device=self.device)

            for i in range(steps + 1):
                gamma_t = smp.grid[i:i + 1]
                need_h = (i in guide_set) and (arm in ("score_grpo", "ebm_grpo"))
                self._want_h = need_h
                try:
                    if arm == "ebm_iter":
                        set_lora_enabled(model.encoder, False)
                    logits, x_rec, cond_mean, _ = model._denoise_block(
                        z, gamma_t, cache, key_valid, block_pos, smp.E, x_selfcond, self.w
                    )
                    h_theta = self._h
                finally:
                    self._want_h, self._h = False, None

                if i == steps:
                    token_ids = logits.argmax(dim=-1)
                    break

                gamma_s = smp.grid[i + 1:i + 2]
                mu_base, std_step, _ = ddpm_step_stats(z, x_rec, gamma_t, gamma_s, self.tau)
                nz = smp._row_noise([seeds[r] for r in alive], block_idx, step=i)

                # Policy steering shift u_step [cur, 32, 16] in dimensionless std_step units
                u_step = None
                if arm in ("score_grpo", "ebm_grpo") and head is not None and i in guide_set:
                    u_step = head(h_theta, x_rec, z, gamma_t.expand(cur), blk_t)
                elif (arm == "ebm_iter" and ebm is not None and i in ebm_step_set
                      and ebm_blo <= block_idx <= ebm_bhi):
                    pre_seqs = [prompt_ids_list[orig] + out_toks[orig][:block_idx * block] for orig in alive]
                    u_step = self._ebm_iter_shift(ebm, pre_seqs, x_rec, z, gamma_t, ebm_eta, max_u, max_seq_len)
                    set_lora_enabled(model.encoder, False)

                if u_step is not None:
                    z_next = mu_base + std_step * (u_step.double() + nz)
                else:
                    z_next = mu_base + std_step * nz

                # Reservoir-sample transition for RL update
                if record and max_trans_per_traj > 0 and i in guide_set:
                    want_rec = (arm != "ebm_iter") or (i in ebm_step_set and block_idx >= 1)
                    if want_rec:
                        eps_tilde = (u_step.double() + nz) if u_step is not None else nz
                        for r_idx, orig in enumerate(alive):
                            seen_trans[orig] += 1
                            cnt = seen_trans[orig]
                            if len(reservoir[orig]) < max_trans_per_traj:
                                slot = len(reservoir[orig])
                                reservoir[orig].append(None)
                            else:
                                slot = rng.randrange(cnt)
                                if slot >= max_trans_per_traj:
                                    continue
                            if arm in ("score_grpo", "ebm_grpo"):
                                reservoir[orig][slot] = {
                                    "h": h_theta[r_idx].detach().to(torch.bfloat16).cpu(),
                                    "x_rec": x_rec[r_idx].detach().half().cpu(),
                                    "z_t": z[r_idx].detach().half().cpu(),
                                    "eps_tilde": eps_tilde[r_idx].detach().half().cpu(),
                                    "u_old": (u_step[r_idx].detach().half().cpu() if u_step is not None
                                              else torch.zeros(block, smp.ed, dtype=torch.float16)),
                                    "step": i, "blk": block_idx,
                                }
                            elif arm == "ebm_iter":
                                reservoir[orig][slot] = {
                                    "prefix": list(out_toks[orig][:block_idx * block]),
                                    "x_rec": x_rec[r_idx].detach().half().cpu(),
                                    "z_t": z[r_idx].detach().half().cpu(),
                                    "step": i, "blk": block_idx,
                                }
                            elif arm == "sigma_lora_grpo":
                                reservoir[orig][slot] = {
                                    "prefix": list(out_toks[orig][:block_idx * block]),
                                    "z_t": z[r_idx].detach().half().cpu(),
                                    "xsc": (x_selfcond[r_idx].detach().half().cpu()
                                            if x_selfcond is not None else None),
                                    "z_next": z_next[r_idx].detach().half().cpu(),
                                    "mu_old": mu_base[r_idx].detach().half().cpu(),
                                    "step": i, "blk": block_idx,
                                }

                x_selfcond = cond_mean.detach().float()
                z = z_next

            # Commit block tokens + drop EOS rows
            row_blocks += cur
            tok_cpu = token_ids.tolist()
            for r_idx, orig in enumerate(alive):
                nblk[orig] += 1
                if not done[orig]:
                    for t in tok_cpu[r_idx]:
                        out_toks[orig].append(t)
                        if t in smp.eos_set:
                            done[orig] = True
                            break
            if block_idx + 1 >= num_blocks:
                break
            keep = [r_idx for r_idx, orig in enumerate(alive) if not done[orig]]
            if not keep:
                break
            if len(keep) < cur:
                idx = torch.tensor(keep, device=self.device)
                for li in range(len(cache.keys)):
                    cache.keys[li] = cache.keys[li].index_select(0, idx)
                    cache.values[li] = cache.values[li].index_select(0, idx)
                key_valid = key_valid.index_select(0, idx)
                prompt_lengths = prompt_lengths.index_select(0, idx)
                block_pos = block_pos.index_select(0, idx)
                token_ids = token_ids.index_select(0, idx)
                alive = [alive[r_idx] for r_idx in keep]
            key_valid = torch.cat([key_valid, torch.ones(len(alive), block, dtype=torch.bool,
                                                         device=self.device)], dim=1)
            if arm == "sigma_lora_grpo":
                set_lora_enabled(model.encoder, True)
            else:
                set_lora_enabled(model.encoder, False)
            model._encode_clean(token_ids, ctx_len, block_pos, key_valid, cache)
            ctx_len += block

        rows = []
        for i in range(B):
            toks = out_toks[i][:max_new_tokens]
            rows.append({
                "tokens": toks,
                "text": smp.decode(toks),
                "finished": bool(done[i]) and len(out_toks[i]) <= max_new_tokens,
                "blocks": nblk[i],
                "transitions": reservoir[i],
            })
        return rows, {"row_blocks": row_blocks}


# ------------------------------------------------------------------ GRPO / Energy-RL updates
def compute_group_advantages(rewards: list[int], K: int) -> tuple[list[float], int]:
    """Group-normalized advantages for blocks of K samples per prompt. Returns `(advs, n_mixed)`."""
    advs = []
    n_mixed = 0
    for s in range(0, len(rewards), K):
        grp = rewards[s:s + K]
        mu = float(np.mean(grp))
        sd = float(np.std(grp))
        if sd < 1e-6:
            advs.extend([0.0] * len(grp))
        else:
            n_mixed += 1
            advs.extend([(r - mu) / (sd + 1e-6) for r in grp])
    return advs, n_mixed


def update_head_grpo(arm: str, head: torch.nn.Module, opt: torch.optim.Optimizer,
                     rows: list[dict], advs: list[float], grid: torch.Tensor,
                     device: torch.device, *, ppo_epochs: int = 2, minibatch: int = 32,
                     clip_eps: float = 0.2, kl_beta: float = 0.02) -> dict:
    """GRPO update for GPU 0 (`score_grpo`, 1st-order) and GPU 1 (`ebm_grpo`, 2nd-order through small head)."""
    items = []
    for row, adv in zip(rows, advs):
        if abs(adv) < 1e-6:
            continue
        for tr in row["transitions"]:
            items.append((tr, float(adv)))
    if not items:
        return {"updated": False, "n_trans": 0}

    head.train()
    is_ebm = (arm == "ebm_grpo")
    stat_accum = collections.defaultdict(list)
    rng = random.Random(len(items) + 13)

    for _ in range(ppo_epochs):
        rng.shuffle(items)
        for s in range(0, len(items), minibatch):
            bt = items[s:s + minibatch]
            h = torch.stack([x[0]["h"] for x in bt]).to(device, dtype=torch.float32)
            xr = torch.stack([x[0]["x_rec"] for x in bt]).to(device, dtype=torch.float32)
            zt = torch.stack([x[0]["z_t"] for x in bt]).to(device, dtype=torch.float32)
            et = torch.stack([x[0]["eps_tilde"] for x in bt]).to(device, dtype=torch.float32)
            uo = torch.stack([x[0]["u_old"] for x in bt]).to(device, dtype=torch.float32)
            st_idx = torch.tensor([x[0]["step"] for x in bt], dtype=torch.long, device=device)
            blk = torch.tensor([x[0]["blk"] for x in bt], dtype=torch.long, device=device)
            adv = torch.tensor([x[1] for x in bt], dtype=torch.float32, device=device)
            gamma = grid[st_idx].float()

            u_new = head(h, xr, zt, gamma, blk, create_graph=is_ebm) if is_ebm else head(h, xr, zt, gamma, blk)
            loss, st = grpo_step_loss(u_new, uo, et, adv, clip_eps=clip_eps, kl_beta=kl_beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item())
            opt.step()
            for k, v in st.items():
                stat_accum[k].append(v)
            stat_accum["grad_norm"].append(gnorm)

    head.eval()
    return {
        "updated": True, "n_trans": len(items),
        **{k: float(np.mean(v)) for k, v in stat_accum.items()},
    }


def update_ebm_iter(ebm: SigmaEBM, opt: torch.optim.Optimizer, prompt_ids_list: list[list[int]],
                    rows: list[dict], rewards: list[int], K: int, replay: collections.deque,
                    grid: torch.Tensor, pad_id: int, device: torch.device,
                    *, max_seq_len: int = 2048, bce_w: float = 0.25, batch_pairs: int = 4,
                    max_updates: int = 24) -> dict:
    """On-policy iterative Energy-RL update (1st-order contrastive + soft-BCE) for GPU 2 (`ebm_iter`)."""
    new_pairs = []
    for p_idx in range(0, len(rows), K):
        p_ids = prompt_ids_list[p_idx]
        pos_rows = [rows[p_idx + j] for j in range(K) if rewards[p_idx + j] == 1 and rows[p_idx + j]["transitions"]]
        neg_rows = [rows[p_idx + j] for j in range(K) if rewards[p_idx + j] == 0 and rows[p_idx + j]["transitions"]]
        if not pos_rows or not neg_rows:
            continue
        for pr in pos_rows:
            for nr in neg_rows:
                # Match transitions at similar block depth when possible
                pt = pr["transitions"]
                nt = nr["transitions"]
                by_b = {t["blk"]: t for t in nt}
                matched = [(a, by_b[a["blk"]]) for a in pt if a["blk"] in by_b]
                if not matched:
                    matched = [(pt[len(pt) // 2], nt[len(nt) // 2])]
                for a, b in matched[:3]:
                    new_pairs.append((p_ids, a, b))

    if new_pairs:
        replay.append(new_pairs)
    pool = [pair for batch in replay for pair in batch]
    if not pool:
        return {"updated": False, "n_pairs": 0}

    rng = random.Random(len(pool) + 31)
    rng.shuffle(pool)
    use = pool[:batch_pairs * max_updates]
    ebm.train()
    ebm.set_grad_checkpointing(True)
    pre_cap = max(64, max_seq_len - ebm.block)
    losses, ranks, bces, accs = [], [], [], []

    for s in range(0, len(use), batch_pairs):
        bt = use[s:s + batch_pairs]
        nb = len(bt)
        seqs, x_list, z_list, g_list = [], [], [], []
        for side in (1, 2):
            for p_ids, ta, tb in bt:
                tr = ta if side == 1 else tb
                seq = p_ids + tr["prefix"]
                if len(seq) > pre_cap:
                    seq = seq[-pre_cap:]
                seqs.append(seq)
                x_list.append(tr["x_rec"].float().to(device))
                z_list.append(tr["z_t"].float().to(device))
                g_list.append(grid[tr["step"]].float())
        ids, kv = pad_left(seqs, pad_id, device)
        x_est = torch.stack(x_list, dim=0)
        z_t = torch.stack(z_list, dim=0)
        gamma = torch.stack(g_list, dim=0)

        lg = ebm.forward_latent(ids, kv, x_est, z_t, gamma)
        s_pos, s_neg = lg[:nb], lg[nb:]
        l_rank = F.softplus(-(s_pos - s_neg)).mean()
        l_bce = 0.5 * (
            F.binary_cross_entropy_with_logits(s_pos, torch.ones_like(s_pos))
            + F.binary_cross_entropy_with_logits(s_neg, torch.zeros_like(s_neg))
        )
        loss = l_rank + bce_w * l_bce
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in ebm.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(float(loss.detach()))
        ranks.append(float(l_rank.detach()))
        bces.append(float(l_bce.detach()))
        accs.append(float((s_pos > s_neg).float().mean().detach()))

    ebm.eval()
    return {
        "updated": True, "n_pairs": len(use), "new_pairs": len(new_pairs),
        "loss": float(np.mean(losses)), "rank_loss": float(np.mean(ranks)),
        "bce_loss": float(np.mean(bces)), "pair_acc": float(np.mean(accs)),
    }


def update_sigma_lora_grpo(engine: DDPMRolloutEngine, opt: torch.optim.Optimizer,
                           prompt_ids_list: list[list[int]], rows: list[dict], advs: list[float],
                           *, minibatch: int = 4, grad_accum: int = 4, clip_eps: float = 0.2,
                           kl_beta: float = 0.02, max_seq_len: int = 2048) -> dict:
    """Standard DDPM-GRPO update on Sigma 3B LoRA weights (GPU 3 baseline)."""
    smp, model, dev = engine.smp, engine.model, engine.device
    items = []
    for p_ids, row, adv in zip(prompt_ids_list, rows, advs):
        if abs(adv) < 1e-6:
            continue
        for tr in row["transitions"]:
            items.append((p_ids, tr, float(adv)))
    if not items:
        return {"updated": False, "n_trans": 0}

    # Group by (step, has_xsc) so every minibatch shares a single scalar gamma_t and xsc flag
    by_grp = collections.defaultdict(list)
    for it in items:
        by_grp[(it[1]["step"], it[1]["xsc"] is not None)].append(it)

    batches = []
    for grp in by_grp.values():
        grp.sort(key=lambda x: len(x[0]) + len(x[1]["prefix"]))
        for s in range(0, len(grp), minibatch):
            batches.append(grp[s:s + minibatch])
    random.Random(len(items) + 7).shuffle(batches)

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    stat_accum = collections.defaultdict(list)
    opt.zero_grad(set_to_none=True)
    accum_cnt = 0
    pre_cap = max(64, max_seq_len - engine.block)

    for bi, bt in enumerate(batches):
        step_i = bt[0][1]["step"]
        has_xsc = bt[0][1]["xsc"] is not None
        gamma_t = smp.grid[step_i:step_i + 1]
        gamma_s = smp.grid[step_i + 1:step_i + 2]

        pre_seqs = []
        for p_ids, tr, _ in bt:
            seq = p_ids + tr["prefix"]
            pre_seqs.append(seq[-pre_cap:] if len(seq) > pre_cap else seq)
        z_t = torch.stack([x[1]["z_t"] for x in bt]).to(dev, dtype=torch.float64)
        z_next = torch.stack([x[1]["z_next"] for x in bt]).to(dev, dtype=torch.float32)
        mu_old = torch.stack([x[1]["mu_old"] for x in bt]).to(dev, dtype=torch.float32)
        xsc = torch.stack([x[1]["xsc"] for x in bt]).to(dev, dtype=torch.float32) if has_xsc else None
        adv = torch.tensor([x[2] for x in bt], dtype=torch.float32, device=dev)

        # 1. Reference frozen Sigma mean (no grad, LoRA disabled)
        with torch.no_grad(), lora_disabled(model.encoder):
            cache_ref, kv_ref, plen_ref, _ = smp._encode_prompts(pre_seqs)
            bpos = plen_ref[:, None] + torch.arange(engine.block, device=dev)[None]
            _, x_ref, _, _ = model._denoise_block(z_t, gamma_t, cache_ref, kv_ref, bpos, smp.E, xsc, engine.w)
            mu_ref, std_step, _ = ddpm_step_stats(z_t.float(), x_ref.float(), gamma_t, gamma_s, engine.tau)
            eps_tilde = (z_next - mu_ref) / std_step
            u_old = (mu_old - mu_ref) / std_step
            del cache_ref, kv_ref

        # 2. Policy pass: prefix KV cache detached (no_grad), current 32-token denoise WITH grad!
        set_lora_enabled(model.encoder, True)
        with torch.no_grad():
            cache_pol, kv_pol, plen_pol, _ = smp._encode_prompts(pre_seqs)
            bpos_pol = plen_pol[:, None] + torch.arange(engine.block, device=dev)[None]
        with torch.enable_grad():
            _, x_new, _, _ = model._denoise_block(z_t, gamma_t, cache_pol, kv_pol, bpos_pol, smp.E, xsc, engine.w)
            if not x_new.requires_grad:
                raise RuntimeError("sigma_lora_grpo: _denoise_block output has requires_grad=False!")
            mu_new, std_step_n, _ = ddpm_step_stats(z_t.float(), x_new.float(), gamma_t, gamma_s, engine.tau)
            u_new = (mu_new - mu_ref.detach()) / std_step_n.detach()
            loss, st = grpo_step_loss(u_new, u_old, eps_tilde, adv, clip_eps=clip_eps, kl_beta=kl_beta)
            (loss / grad_accum).backward()
        del cache_pol, kv_pol

        accum_cnt += 1
        for k, v in st.items():
            stat_accum[k].append(v)
        if accum_cnt >= grad_accum or bi + 1 == len(batches):
            gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
            opt.step()
            opt.zero_grad(set_to_none=True)
            stat_accum["grad_norm"].append(gnorm)
            accum_cnt = 0

    return {
        "updated": True, "n_trans": len(items),
        **{k: float(np.mean(v)) for k, v in stat_accum.items()},
    }


# ------------------------------------------------------------------ evaluation helper
def evaluate_panel(engine: DDPMRolloutEngine, prompts: list[dict], add_bos: bool, *,
                   arm: str, head=None, ebm=None, eval_bs: int = 32, max_new_tokens: int = 1536,
                   seed_offset: int = 90000, guide_lo: int = 4, guide_hi: int = 24,
                   ebm_steps: tuple[int, ...] = (6, 10, 14, 18), ebm_eta: float = 0.25,
                   max_u: float = 1.5, max_seq_len: int = 2048,
                   base_rewards: dict[str, int] | None = None, n_boot: int = 1000) -> dict:
    """Evaluates an arm on `prompts` with deterministic per-prompt seeds (paired with ddpm_base)."""
    t0 = time.time()
    p_ids_all = [encode(engine.tok, D.user_text(r), add_bos) for r in prompts]
    seeds_all = [noise_seed(r["uid"], seed_offset) for r in prompts]
    per_uid = {}
    lens, fin = [], []

    for s in range(0, len(prompts), eval_bs):
        bt_r = prompts[s:s + eval_bs]
        bt_p = p_ids_all[s:s + eval_bs]
        bt_s = seeds_all[s:s + eval_bs]
        rows, _ = engine.rollout(
            bt_p, bt_s, arm=arm, head=head, ebm=ebm, max_new_tokens=max_new_tokens,
            guide_lo=guide_lo, guide_hi=guide_hi, ebm_steps=ebm_steps, ebm_eta=ebm_eta,
            max_u=max_u, max_seq_len=max_seq_len, record=False,
        )
        for r, out in zip(bt_r, rows):
            g = reward_of(out["text"], r["gold"])
            per_uid[r["uid"]] = int(g["reward"])
            lens.append(len(out["tokens"]))
            fin.append(int(out["finished"]))

    acc = float(np.mean(list(per_uid.values()))) if per_uid else float("nan")
    by_lv = {}
    for lv in sorted({r.get("level", 0) for r in prompts}):
        vals = [per_uid[r["uid"]] for r in prompts if r.get("level", 0) == lv and r["uid"] in per_uid]
        if vals:
            by_lv[str(lv)] = {"acc": float(np.mean(vals)), "n": len(vals)}
    delta = None
    if base_rewards:
        diffs, grps = [], []
        for r in prompts:
            u = r["uid"]
            if u in per_uid and u in base_rewards:
                diffs.append(per_uid[u] - base_rewards[u])
                grps.append(u)
        if diffs:
            delta = paired_ci(diffs, grps, n_boot=n_boot)
    return {
        "n": len(per_uid), "acc": acc, "by_level": by_lv, "delta_vs_base": delta,
        "mean_len": float(np.mean(lens)) if lens else 0.0,
        "finished_frac": float(np.mean(fin)) if fin else 0.0,
        "secs": time.time() - t0, "per_uid": per_uid,
    }


# ------------------------------------------------------------------ Phase 0 worker (ddpm check)
def worker_ddpm_check(spec_file: str, rank: int, world: int) -> None:
    require_math_verify()
    spec = jload(Path(spec_file))
    model, tok = load_model(spec["model_path"], "cuda" if torch.cuda.is_available() else "cpu")
    prompts = load_dev_prompts(spec["dev_per_level"])
    if spec.get("smoke"):
        prompts = prompts[:max(world * 2, 8)]
    mine = prompts[rank::world]
    out_dir = Path(spec["out_dir"])
    res = {}
    for tau in spec["taus"]:
        eng = DDPMRolloutEngine(model, tok, steps=spec["steps"], block=C2.BLOCK, w=spec["w"], tau=tau)
        try:
            ev = evaluate_panel(eng, mine, spec["add_bos"], arm="base", eval_bs=spec["eval_bs"],
                                max_new_tokens=spec["eval_cap"], seed_offset=90000, n_boot=100)
        finally:
            eng.close()
        res[str(tau)] = ev["per_uid"]
    jdump(res, out_dir / f"ddpm_check_r{rank}.json")


# ------------------------------------------------------------------ Phase 1 worker (single RL arm)
def worker_arm(spec_file: str) -> None:
    require_math_verify()
    spec = jload(Path(spec_file))
    arm = spec["arm"]
    arm_dir = Path(spec["arm_dir"])
    arm_dir.mkdir(parents=True, exist_ok=True)
    stop_file = Path(spec["stop_file"])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])

    log(f"[{arm}] starting on {device}; train_deadline={(spec['train_deadline'] - time.time()) / 3600:.2f}h")
    model, tok = load_model(spec["model_path"], device)
    with torch.no_grad():
        g0, g1 = model.gamma_bounds()
        g_lo, g_hi = float(min(g0, g1)), float(max(g0, g1))
        H, D_emb = int(model.config.hidden_size), int(model.config.embed_dim)

    engine = DDPMRolloutEngine(model, tok, steps=spec["steps"], block=C2.BLOCK, w=spec["w"], tau=spec["tau"])
    head = None
    ebm = None
    replay = collections.deque(maxlen=4)

    # Build arm-specific trainable module & optimizer
    if arm == "score_grpo":
        head = LatentScoreHead(H, D_emb, d=spec["head_d"], layers=spec["head_layers"],
                               block=C2.BLOCK, g_lo=g_lo, g_hi=g_hi, max_u=spec["max_u"]).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=spec["lr_head"], weight_decay=0.01)
        trainable_m = sum(p.numel() for p in head.parameters()) / 1e6
    elif arm == "ebm_grpo":
        head = ScalarEBMHead(H, D_emb, d=spec["head_d"], layers=spec["head_layers"],
                             block=C2.BLOCK, g_lo=g_lo, g_hi=g_hi, max_u=spec["max_u"]).to(device)
        opt = torch.optim.AdamW(head.parameters(), lr=spec["lr_head"], weight_decay=0.01)
        trainable_m = sum(p.numel() for p in head.parameters()) / 1e6
    elif arm == "ebm_iter":
        start_l = min(spec["ebm_start_layer"], max(0, len(model.encoder.layers) - 1))
        ebm_r = spec["ebm_r"]
        ebm_alpha = spec["ebm_alpha"]
        warm_path = Path(spec["ebm_warm_ckpt"]) if spec.get("ebm_warm_ckpt") else None
        if warm_path and warm_path.exists():
            ck = torch.load(warm_path, map_location="cpu")
            lc = ck.get("lora_cfg", {})
            ebm_r = int(lc.get("r", ebm_r))
            ebm_alpha = float(lc.get("alpha", ebm_alpha))
            start_l = int(lc.get("start_layer", start_l))
        ebm = SigmaEBM(model, r=ebm_r, alpha=ebm_alpha, dropout=0.1, start_layer=start_l,
                       block=C2.BLOCK, with_latent=True, grad_ckpt=True)
        if warm_path and warm_path.exists():
            ck = torch.load(warm_path, map_location="cpu")
            ebm.load_trainable_state_dict(ck["state"], strict=False)
            log(f"[{arm}] warm-started SigmaEBM from {warm_path}")
        lora_p = [p for n, p in ebm.named_parameters() if p.requires_grad and "lora_" in n]
        other_p = [p for n, p in ebm.named_parameters() if p.requires_grad and "lora_" not in n]
        opt = torch.optim.AdamW([{"params": lora_p, "lr": spec["lr_lora"], "weight_decay": 0.02},
                                 {"params": other_p, "lr": spec["lr_head"], "weight_decay": 0.02}])
        trainable_m = ebm.num_trainable_params() / 1e6
    elif arm == "sigma_lora_grpo":
        start_l = min(spec["sigma_start_layer"], max(0, len(model.encoder.layers) - 1))
        attach_lora(model.encoder, r=spec["sigma_lora_r"], alpha=spec["sigma_lora_alpha"],
                    dropout=0.05, start_layer=start_l)
        lora_params = [p for p in model.encoder.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(lora_params, lr=spec["lr_sigma_lora"], weight_decay=0.01)
        trainable_m = sum(p.numel() for p in lora_params) / 1e6
    else:
        raise ValueError(f"unknown arm: {arm}")

    log(f"[{arm}] trainable params: {trainable_m:.2f}M")

    def save_ckpt(name: str, step_idx: int, dev_acc: float) -> None:
        if arm in ("score_grpo", "ebm_grpo"):
            # Keep small 2.6M heads in exact fp32 (~10 MB) so reload has zero bf16 gradient drift
            sd = {k: v.detach().cpu().float() for k, v in head.state_dict().items()}
            extra = {"cfg": head.cfg}
        elif arm == "ebm_iter":
            sd = {k: v.to(torch.bfloat16) for k, v in ebm.trainable_state_dict().items()}
            extra = {"lora_cfg": dict(ebm.lora_cfg)}
        else:
            sd = {k: v.detach().cpu().to(torch.bfloat16) for k, v in model.encoder.named_parameters() if v.requires_grad}
            extra = {"start_layer": spec["sigma_start_layer"], "r": spec["sigma_lora_r"], "alpha": spec["sigma_lora_alpha"]}
        torch.save({"arm": arm, "step": step_idx, "dev_acc": dev_acc, "state": sd, **extra}, arm_dir / f"{name}.pt")

    def load_ckpt(path: Path) -> int:
        ck = torch.load(path, map_location="cpu")
        if arm in ("score_grpo", "ebm_grpo"):
            head.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        elif arm == "ebm_iter":
            ebm.load_trainable_state_dict(ck["state"], strict=True)
        else:
            cur = dict(model.encoder.named_parameters())
            with torch.no_grad():
                for k, v in ck["state"].items():
                    if k in cur:
                        cur[k].copy_(v.to(cur[k].device, cur[k].dtype))
        return int(ck.get("step", 0))

    # Resume if last.pt exists
    start_step = 0
    best_dev_acc = -1.0
    prev_evals = read_jsonl_list(arm_dir / "eval.jsonl")
    for ev in prev_evals:
        if ev.get("panel") == "dev" and ev.get("acc", -1) > best_dev_acc:
            best_dev_acc = float(ev["acc"])
    if (arm_dir / "last.pt").exists():
        start_step = load_ckpt(arm_dir / "last.pt")
        log(f"[{arm}] resumed from last.pt at step {start_step} (best dev acc {best_dev_acc:.3f})")

    train_rows = load_train_prompts(spec["seed"])
    dev_rows = load_dev_prompts(spec["dev_per_level"])
    if spec.get("smoke"):
        dev_rows = dev_rows[:8]
    ddpm_base = jload(Path(spec["ddpm_base_file"]), {})
    base_dev_rewards = ddpm_base.get("dev_per_uid", {})

    P = spec["prompts_per_step"]
    K = spec["k"]
    step = start_step
    last_eval_t = time.time()
    max_steps = spec["max_steps"]

    try:
        while step < max_steps and time.time() < spec["train_deadline"] and not stop_file.exists():
            t0 = time.time()
            # Cycle deterministically over the shuffled train pool
            batch_rows = [train_rows[(step * P + j) % len(train_rows)] for j in range(P)]
            p_ids_list, seeds_list, golds_list = [], [], []
            for r in batch_rows:
                pids = encode(tok, D.user_text(r), spec["add_bos"])
                for ki in range(K):
                    p_ids_list.append(pids)
                    seeds_list.append(noise_seed(f"{r['uid']}|s{step}", ki))
                    golds_list.append(r["gold"])

            rows_out, rstats = engine.rollout(
                p_ids_list, seeds_list, arm=arm, head=head, ebm=ebm,
                max_new_tokens=spec["rollout_cap"], guide_lo=spec["guide_lo"], guide_hi=spec["guide_hi"],
                ebm_steps=tuple(spec["ebm_steps"]), ebm_blo=spec["ebm_blo"], ebm_bhi=spec["ebm_bhi"],
                ebm_eta=spec["ebm_eta"], max_u=spec["max_u"], max_seq_len=spec["max_seq_len"],
                record=True, max_trans_per_traj=spec["max_trans_sigma"] if arm == "sigma_lora_grpo" else spec["max_trans"],
                rng_seed=spec["seed"] + step * 97,
            )
            t_roll = time.time() - t0
            rewards = [int(reward_of(o["text"], g)["reward"]) for o, g in zip(rows_out, golds_list)]
            advs, n_mixed = compute_group_advantages(rewards, K)

            t1 = time.time()
            if arm in ("score_grpo", "ebm_grpo"):
                ustats = update_head_grpo(
                    arm, head, opt, rows_out, advs, engine.smp.grid, device,
                    ppo_epochs=spec["ppo_epochs"], minibatch=spec["head_mb"],
                    clip_eps=spec["clip_eps"], kl_beta=spec["kl_beta"],
                )
            elif arm == "ebm_iter":
                ustats = update_ebm_iter(
                    ebm, opt, p_ids_list, rows_out, rewards, K, replay, engine.smp.grid,
                    engine.smp.pad_id, device, max_seq_len=spec["max_seq_len"],
                    bce_w=0.25, batch_pairs=4, max_updates=16,
                )
            else:
                ustats = update_sigma_lora_grpo(
                    engine, opt, p_ids_list, rows_out, advs,
                    minibatch=spec["sigma_mb"], grad_accum=spec["sigma_ga"],
                    clip_eps=spec["clip_eps"], kl_beta=spec["kl_beta"],
                    max_seq_len=spec["max_seq_len"],
                )
            t_upd = time.time() - t1
            step += 1

            rec = {
                "arm": arm, "step": step, "trajs": step * P * K,
                "reward": float(np.mean(rewards)), "mixed_prompts": n_mixed, "total_prompts": P,
                "finished": float(np.mean([o["finished"] for o in rows_out])),
                "mean_len": float(np.mean([len(o["tokens"]) for o in rows_out])),
                "t_roll": t_roll, "t_upd": t_upd, "trainable_m": trainable_m, **ustats,
            }
            append_jsonl(arm_dir / "metrics.jsonl", rec)
            save_ckpt("last", step, best_dev_acc)
            log(f"[{arm}] step {step} | rew={rec['reward']:.3f} mixed={n_mixed}/{P} "
                f"kl={rec.get('kl', float('nan')):.4f} u_rms={rec.get('u_rms', float('nan')):.3f} "
                f"roll={t_roll:.0f}s upd={t_upd:.0f}s")

            # Periodic paired dev eval
            due = (step % spec["eval_every_steps"] == 0) or (time.time() - last_eval_t >= spec["eval_every_min"] * 60)
            if due and time.time() < spec["train_deadline"] and not stop_file.exists():
                ev = evaluate_panel(
                    engine, dev_rows, spec["add_bos"], arm=arm, head=head, ebm=ebm,
                    eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"], seed_offset=90000,
                    guide_lo=spec["guide_lo"], guide_hi=spec["guide_hi"],
                    ebm_steps=tuple(spec["ebm_steps"]), ebm_eta=spec["ebm_eta"],
                    max_u=spec["max_u"], max_seq_len=spec["max_seq_len"],
                    base_rewards=base_dev_rewards, n_boot=200 if spec.get("smoke") else 1000,
                )
                last_eval_t = time.time()
                ev_rec = {"arm": arm, "panel": "dev", "step": step, "trajs": step * P * K,
                          **{k: v for k, v in ev.items() if k != "per_uid"}}
                append_jsonl(arm_dir / "eval.jsonl", ev_rec)
                if ev["acc"] >= best_dev_acc:
                    best_dev_acc = ev["acc"]
                    save_ckpt("best", step, best_dev_acc)
                d = ev.get("delta_vs_base") or {}
                log(f"[{arm}] EVAL dev step {step}: acc={ev['acc']:.3f} "
                    f"Δ={d.get('mean', float('nan')):+.3f} [{d.get('lo', float('nan')):+.3f},{d.get('hi', float('nan')):+.3f}] "
                    f"({ev['secs']:.0f}s)")

            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Final evaluation (best.pt or last.pt) on dev + MATH-500 (if budget permits)
        if not stop_file.exists():
            best_p = arm_dir / "best.pt"
            use_p = best_p if best_p.exists() else (arm_dir / "last.pt")
            used_step = load_ckpt(use_p) if use_p.exists() else step
            ev_dev = evaluate_panel(
                engine, dev_rows, spec["add_bos"], arm=arm, head=head, ebm=ebm,
                eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"], seed_offset=90000,
                guide_lo=spec["guide_lo"], guide_hi=spec["guide_hi"],
                ebm_steps=tuple(spec["ebm_steps"]), ebm_eta=spec["ebm_eta"],
                max_u=spec["max_u"], max_seq_len=spec["max_seq_len"],
                base_rewards=base_dev_rewards, n_boot=200 if spec.get("smoke") else 1000,
            )
            append_jsonl(arm_dir / "eval.jsonl", {
                "arm": arm, "panel": "dev_final", "step": used_step, "trajs": step * P * K,
                **{k: v for k, v in ev_dev.items() if k != "per_uid"},
            })
            if spec.get("final_math500", 0) > 0 and time.time() < spec["hard_deadline"]:
                m500 = load_math500_prompts(spec["final_math500"])
                ev_m5 = evaluate_panel(
                    engine, m500, spec["add_bos"], arm=arm, head=head, ebm=ebm,
                    eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"], seed_offset=95000,
                    guide_lo=spec["guide_lo"], guide_hi=spec["guide_hi"],
                    ebm_steps=tuple(spec["ebm_steps"]), ebm_eta=spec["ebm_eta"],
                    max_u=spec["max_u"], max_seq_len=spec["max_seq_len"],
                    base_rewards=None, n_boot=200 if spec.get("smoke") else 1000,
                )
                append_jsonl(arm_dir / "eval.jsonl", {
                    "arm": arm, "panel": "math500_final", "step": used_step, "trajs": step * P * K,
                    **{k: v for k, v in ev_m5.items() if k != "per_uid"},
                })
                log(f"[{arm}] FINAL math500 (n={ev_m5['n']}): acc={ev_m5['acc']:.3f} ({ev_m5['secs']:.0f}s)")
    finally:
        engine.close()
        gc.collect()
    log(f"[{arm}] finished at step {step}")


# ------------------------------------------------------------------ unified report writer
def write_report(out_dir: Path, arms: list[str], t0: float, hours: float) -> None:
    ddpm_base = jload(out_dir / "ddpm_base.json", {})
    base_acc = ddpm_base.get("dev_acc", float("nan"))
    elapsed_h = (time.time() - t0) / 3600.0
    lines = [
        f"# 12-Hour 4-GPU RL Pilot Report — {out_dir.name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours:.1f}h | "
        f"dir size: **{dir_mb(out_dir):.1f} MB**",
        "",
        "## 0. Phase 0 — Stochastic DDPM-32 Baseline",
        "",
        f"- chosen recipe: `sampler=ddpm`, `steps={ddpm_base.get('steps', 32)}`, "
        f"`w={ddpm_base.get('w', 3.0)}`, `tau={ddpm_base.get('tau', 0.3)}`",
        f"- quick tau check: `{ddpm_base.get('tau_accs', {})}`",
        f"- held-out dev L3-L5 (`n={ddpm_base.get('n_dev', 0)}`): **acc = {base_acc:.3f}** "
        f"(by level: `{ddpm_base.get('by_level', {})}`)",
        "",
        "## 1. Side-by-Side Comparison Across All 4 GPU Arms",
        "",
        "| arm | frozen Sigma? | steps | trajs | train rew (first→last 10) | KL | best dev acc | Δ vs DDPM base [95% CI] | final MATH-500 |",
        "|---|---|---:|---:|---|---:|---:|---|---:|",
    ]
    arm_details = {}
    for arm in arms:
        ad = out_dir / f"arm_{arm}"
        ms = read_jsonl_list(ad / "metrics.jsonl")
        es = read_jsonl_list(ad / "eval.jsonl")
        arm_details[arm] = (ms, es)
        frozen = "NO (LoRA)" if arm == "sigma_lora_grpo" else "**YES**"
        steps_n = ms[-1]["step"] if ms else 0
        trajs_n = ms[-1]["trajs"] if ms else 0
        if ms:
            r_first = float(np.mean([m["reward"] for m in ms[:10]]))
            r_last = float(np.mean([m["reward"] for m in ms[-10:]]))
            rew_str = f"{r_first:.3f} → {r_last:.3f}"
            kls = [m["kl"] for m in ms[-10:] if "kl" in m and m["kl"] == m["kl"]]
            kl_str = f"{np.mean(kls):.4f}" if kls else "—"
        else:
            rew_str, kl_str = "—", "—"
        dev_es = [e for e in es if e.get("panel") in ("dev", "dev_final")]
        if dev_es:
            best_e = max(dev_es, key=lambda e: e.get("acc", -1))
            dev_str = f"**{best_e['acc']:.3f}** (ep/st {best_e['step']})"
            d = best_e.get("delta_vs_base")
            d_str = f"{100 * d['mean']:+.2f}pp [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]" if d else "—"
        else:
            dev_str, d_str = "—", "—"
        m5_es = [e for e in es if e.get("panel") == "math500_final"]
        m5_str = f"**{m5_es[-1]['acc']:.3f}** (n={m5_es[-1]['n']})" if m5_es else "—"
        lines.append(f"| `{arm}` | {frozen} | {steps_n} | {trajs_n} | {rew_str} | {kl_str} | {dev_str} | {d_str} | {m5_str} |")

    lines += ["", "## 2. Evaluation Trajectory (Held-Out Dev L3-L5)", ""]
    lines += ["| arm | panel | step | trajs | acc | Δ vs base [95% CI] | mean len | finished |",
              "|---|---|---:|---:|---:|---|---:|---:|"]
    for arm in arms:
        _, es = arm_details[arm]
        for e in es:
            d = e.get("delta_vs_base")
            d_str = f"{100 * d['mean']:+.2f}pp [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]" if d else "—"
            lines.append(
                f"| `{arm}` | {e['panel']} | {e['step']} | {e['trajs']} | {e['acc']:.3f} | "
                f"{d_str} | {e.get('mean_len', 0):.0f} | {e.get('finished_frac', 0):.2f} |"
            )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "STATUS.md").write_text(
        f"# STATUS {out_dir.name}\n\nupdated {time.strftime('%Y-%m-%d %H:%M:%S')} | "
        f"elapsed {elapsed_h:.2f}h / {hours:.1f}h | disk {dir_mb(out_dir):.1f} MB\n\n"
        + "\n".join(f"- `{a}`: steps={len(arm_details[a][0])}, evals={len(arm_details[a][1])}" for a in arms) + "\n",
        encoding="utf-8",
    )


# ------------------------------------------------------------------ orchestrator
def run_orchestrator(args) -> None:
    require_math_verify()
    out_dir = V.RUNS / (f"{args.run_name}_smoke" if args.smoke and not args.run_name.endswith("smoke") else args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    stop_file = out_dir / "STOP"

    base_d2 = jload(args.d2_dir / "baseline.json", {"w": 3.0, "tau": 0.3, "add_bos": True})
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    gpu_list = _find_gpus()
    if len(gpu_list) < len(arms):
        log(f"Warning: {len(gpu_list)} GPUs available for {len(arms)} arms; truncating arms to {arms[:len(gpu_list)]}")
        arms = arms[:len(gpu_list)]
    t0 = time.time()

    # Phase 0: DDPM-32 baseline check (parallel across all visible GPUs)
    ddpm_base_file = out_dir / "ddpm_base.json"
    if not ddpm_base_file.exists():
        log(f"[phase 0] measuring DDPM-32 baseline on {len(gpu_list)} GPU(s)...")
        taus = [0.3] if args.smoke else [0.3, 0.5]
        spec0 = {
            "model_path": args.model_path, "out_dir": str(out_dir), "steps": args.steps,
            "w": base_d2["w"], "add_bos": base_d2["add_bos"], "taus": taus,
            "dev_per_level": args.dev_per_level, "eval_bs": args.eval_bs,
            "eval_cap": args.eval_cap, "smoke": args.smoke,
        }
        s0_path = out_dir / "ddpm_check.spec.json"
        jdump(spec0, s0_path)
        procs = []
        for r, g in enumerate(gpu_list):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            lf = open(logs_dir / f"phase0.r{r}.log", "w")
            p = subprocess.Popen([sys.executable, "-m", "ebcdlm.rl_pilot", "worker-ddpm",
                                  str(s0_path), str(r), str(len(gpu_list))],
                                 cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((p, lf))
        for p, lf in procs:
            code = p.wait()
            lf.close()
            if code != 0:
                raise RuntimeError(f"Phase 0 ddpm check failed (exit {code}); see {logs_dir}")
        merged = {str(t): {} for t in taus}
        for r in range(len(gpu_list)):
            d = jload(out_dir / f"ddpm_check_r{r}.json", {})
            for t_str, m in d.items():
                merged[t_str].update(m)
        tau_accs = {t_str: float(np.mean(list(m.values()))) for t_str, m in merged.items() if m}
        # Keep default 0.3 unless 0.5 beats it by >= 2.5pp
        chosen_tau = 0.5 if ("0.5" in tau_accs and "0.3" in tau_accs and tau_accs["0.5"] >= tau_accs["0.3"] + 0.025) else taus[0]
        dev_rewards = merged[str(chosen_tau)]
        dev_rows = load_dev_prompts(args.dev_per_level)
        by_lv = {}
        for lv in (3, 4, 5):
            vs = [dev_rewards[r["uid"]] for r in dev_rows if r["level"] == lv and r["uid"] in dev_rewards]
            if vs:
                by_lv[str(lv)] = {"acc": float(np.mean(vs)), "n": len(vs)}
        jdump({
            "steps": args.steps, "w": base_d2["w"], "tau": chosen_tau, "add_bos": base_d2["add_bos"],
            "tau_accs": tau_accs, "n_dev": len(dev_rewards),
            "dev_acc": float(np.mean(list(dev_rewards.values()))),
            "by_level": by_lv, "dev_per_uid": dev_rewards,
        }, ddpm_base_file)
        log(f"[phase 0] DDPM-32 baseline: tau_accs={tau_accs} -> chosen tau={chosen_tau}, dev_acc={tau_accs[str(chosen_tau)]:.3f}")

    ddpm_base = jload(ddpm_base_file)
    # Reserve last 0.85h for final dev + MATH-500 evaluation (in smoke, 10 min cap)
    reserve_h = 0.05 if args.smoke else min(0.85, 0.15 * args.hours)
    train_deadline = t0 + max(0.05, args.hours - reserve_h) * 3600.0
    hard_deadline = t0 + args.hours * 3600.0

    warm_ckpt = args.ebm_warm_ckpt
    if not warm_ckpt:
        cand = V.RUNS / "step1_reg" / "clean_all.pt"
        if cand.exists():
            warm_ckpt = str(cand)

    # Spawn 1 worker per GPU (4 parallel RL arms!)
    procs = []
    for arm, g in zip(arms, gpu_list):
        spec = {
            "arm": arm, "arm_dir": str(out_dir / f"arm_{arm}"), "stop_file": str(stop_file),
            "ddpm_base_file": str(ddpm_base_file), "model_path": args.model_path,
            "steps": args.steps, "w": ddpm_base["w"], "tau": ddpm_base["tau"],
            "add_bos": ddpm_base["add_bos"], "seed": args.seed, "smoke": args.smoke,
            "prompts_per_step": 2 if args.smoke else args.prompts_per_step,
            "k": 2 if args.smoke else args.k,
            "max_steps": 2 if args.smoke else args.max_steps,
            "rollout_cap": 128 if args.smoke else args.rollout_cap,
            "eval_cap": 128 if args.smoke else args.eval_cap,
            "eval_bs": 4 if args.smoke else args.eval_bs,
            "dev_per_level": args.dev_per_level,
            "final_math500": 4 if args.smoke else args.final_math500,
            "eval_every_steps": 1 if args.smoke else args.eval_every_steps,
            "eval_every_min": 10.0 if args.smoke else args.eval_every_min,
            "train_deadline": train_deadline, "hard_deadline": hard_deadline,
            "guide_lo": args.guide_lo, "guide_hi": args.guide_hi,
            "ebm_steps": [6, 10, 14, 18] if args.steps >= 20 else [1, 2],
            "ebm_blo": 0 if args.smoke else 2, "ebm_bhi": 19,
            "ebm_eta": args.ebm_eta, "max_u": args.max_u, "max_seq_len": args.max_seq_len,
            "head_d": 256, "head_layers": 2, "lr_head": args.lr_head,
            "lr_lora": args.lr_lora, "lr_sigma_lora": args.lr_sigma_lora,
            "ebm_r": 4, "ebm_alpha": 8.0, "ebm_start_layer": 20, "ebm_warm_ckpt": warm_ckpt,
            "sigma_lora_r": args.sigma_lora_r, "sigma_lora_alpha": 2.0 * args.sigma_lora_r,
            "sigma_start_layer": args.sigma_start_layer,
            "ppo_epochs": args.ppo_epochs, "head_mb": 32, "sigma_mb": 2 if args.smoke else 4, "sigma_ga": 4,
            "clip_eps": args.clip_eps, "kl_beta": args.kl_beta,
            "max_trans": 4 if args.smoke else args.max_trans,
            "max_trans_sigma": 2 if args.smoke else args.max_trans_sigma,
        }
        sp = out_dir / f"spec_{arm}.json"
        jdump(spec, sp)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(logs_dir / f"{arm}.gpu{g}.log", "a")
        p = subprocess.Popen([sys.executable, "-m", "ebcdlm.rl_pilot", "worker-arm", str(sp)],
                             cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((arm, g, p, lf))
        log(f"[orchestrator] launched {arm} on GPU {g} (pid={p.pid})")

    jdump({"arms": arms, "gpus": gpu_list[:len(arms)], "t0": t0, "hours": args.hours}, out_dir / "config.json")
    write_report(out_dir, arms, t0, args.hours)

    while any(p.poll() is None for _, _, p, _ in procs):
        time.sleep(10 if args.smoke else 90)
        write_report(out_dir, arms, t0, args.hours)

    codes = {}
    for arm, g, p, lf in procs:
        codes[arm] = p.returncode
        lf.close()
    write_report(out_dir, arms, t0, args.hours)
    log(f"[orchestrator] all arms exited: {codes}")
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"), flush=True)
    if any(c != 0 for c in codes.values()):
        raise SystemExit(f"Some arms failed: {codes}; see {logs_dir}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--run-name", type=str, default=os.environ.get("RL_RUN", "rl_pilot"))
    r.add_argument("--hours", type=float, default=12.0)
    r.add_argument("--arms", type=str, default=",".join(ALL_ARMS))
    r.add_argument("--d2-dir", type=Path, default=V.D2_DIR)
    r.add_argument("--model-path", type=str, default=V.MODEL_PATH)
    r.add_argument("--steps", type=int, default=C2.STEPS)
    r.add_argument("--prompts-per-step", type=int, default=8)
    r.add_argument("--k", type=int, default=4)
    r.add_argument("--max-steps", type=int, default=500)
    r.add_argument("--rollout-cap", type=int, default=1280)
    r.add_argument("--eval-cap", type=int, default=1536)
    r.add_argument("--eval-bs", type=int, default=32)
    r.add_argument("--dev-per-level", type=int, default=40)
    r.add_argument("--final-math500", type=int, default=200)
    r.add_argument("--eval-every-steps", type=int, default=25)
    r.add_argument("--eval-every-min", type=float, default=150.0)
    r.add_argument("--guide-lo", type=int, default=4)
    r.add_argument("--guide-hi", type=int, default=24)
    r.add_argument("--ebm-eta", type=float, default=0.25)
    r.add_argument("--max-u", type=float, default=1.5)
    r.add_argument("--max-seq-len", type=int, default=2048)
    r.add_argument("--lr-head", type=float, default=3e-4)
    r.add_argument("--lr-lora", type=float, default=5e-5)
    r.add_argument("--lr-sigma-lora", type=float, default=5e-5)
    r.add_argument("--sigma-lora-r", type=int, default=8)
    r.add_argument("--sigma-start-layer", type=int, default=14)
    r.add_argument("--ppo-epochs", type=int, default=2)
    r.add_argument("--clip-eps", type=float, default=0.2)
    r.add_argument("--kl-beta", type=float, default=0.02)
    r.add_argument("--max-trans", type=int, default=16)
    r.add_argument("--max-trans-sigma", type=int, default=8)
    r.add_argument("--ebm-warm-ckpt", type=str, default="")
    r.add_argument("--seed", type=int, default=0)

    wd = sub.add_parser("worker-ddpm")
    wd.add_argument("spec")
    wd.add_argument("rank", type=int)
    wd.add_argument("world", type=int)

    wa = sub.add_parser("worker-arm")
    wa.add_argument("spec")

    rp = sub.add_parser("report")
    rp.add_argument("--run-name", type=str, default=os.environ.get("RL_RUN", "rl_pilot"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "run":
        run_orchestrator(args)
    elif args.cmd == "worker-ddpm":
        worker_ddpm_check(args.spec, args.rank, args.world)
    elif args.cmd == "worker-arm":
        worker_arm(args.spec)
    elif args.cmd == "report":
        out_dir = V.RUNS / args.run_name
        cfg = jload(out_dir / "config.json", {"arms": list(ALL_ARMS), "t0": time.time(), "hours": 12.0})
        write_report(out_dir, cfg["arms"], cfg["t0"], cfg["hours"])
        print((out_dir / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
