"""Direction 1: On-Manifold Energy-Tilted Denoising + Low-Variance Token/ELBO GRPO (2x2-GPU DDP pilot).

Fixes the two root causes discovered in the DDPM-GRPO pilot:
  1. Eliminates high-variance 512-dim Gaussian noise (`nz`) REINFORCE by optimizing exact categorical
     token-level ELBO log-likelihoods (`logits -> committed block tokens`) + analytical categorical KL.
  2. Keeps frozen-Sigma steering 100% ON-MANIFOLD via Boltzmann energy tilting of Sigma's token logits:
         p_tilt = softmax(logits_base - E_phi),   x_rec_new = x_rec_base + (p_tilt - p_base) @ E_16
     and works natively on Sigma's best `DDIM-32 (w=3.0, tau=0.3)` sampler!

Default 4-GPU layout (2 GPUs per arm in parallel via independent PyTorch DDP):
  GPUs 0,1  ebm_logit_grpo         Frozen Sigma 3B + OnManifoldEnergyHead (~2.9M, fp32 ckpt ~11 MB)
  GPUs 2,3  sigma_lora_elbo_grpo   Standard LoRA (r=8, layers 14+) on Sigma 3B with exact same Token/ELBO GRPO

Usage:
    bash run_elbo_rl.sh --smoke     # ~3 min end-to-end verification of both 2-GPU DDP arms
    bash run_elbo_rl.sh             # 4-hour 2x2-GPU pilot (Phase 0 DDIM base + ~3.4h RL + final paired eval)
    touch runs/elbo_rl/STOP         # graceful stop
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
import torch.distributed as dist
import torch.nn.functional as F

from . import cfg2 as C2
from . import cfgv as V
from . import data as D
from .day1 import _find_gpus, encode, log, noise_seed
from .day2 import require_math_verify, reward_of
from .ebm import attach_lora, lora_disabled, set_lora_enabled
from .guide import paired_ci
from .rl_models import OnManifoldEnergyHead, token_elbo_grpo_loss
from .rl_pilot import (
    append_jsonl,
    compute_group_advantages,
    jload,
    load_dev_prompts,
    load_math500_prompts,
    read_jsonl_list,
)
from .sigma import BlockSampler, load_model
from .step1 import barrier, dir_mb, gather_list, init_dist, jdump

ELBO_ARMS = ("ebm_logit_grpo", "sigma_lora_elbo_grpo")


def load_train_prompts_l25(seed: int = 0) -> list[dict]:
    """MATH L2-L5 train prompts strictly excluding all 500 dev_ids and test/MATH-500."""
    dev_uids = {r["uid"] for r in D.dev_rows(500)}
    rows = [
        r for r in D.load("math_train12k")
        if r["uid"].startswith("train/") and r["uid"] not in dev_uids and r["level"] in (2, 3, 4, 5)
    ]
    rows.sort(key=lambda r: r["uid"])
    rng = random.Random(seed + 7331)
    rng.shuffle(rows)
    return rows


# ------------------------------------------------------------------ candidate extraction helper
@torch.no_grad()
def build_candidates(logits_base: torch.Tensor, logits_old: torch.Tensor,
                     target_toks: torch.Tensor, top_m: int = 128):
    """Builds Top-M candidate set guaranteed to contain `target_toks` for every position.

    Args:
      logits_base: [B, T, V] frozen reference logits (or unperturbed logits)
      logits_old:  [B, T, V] actual rollout policy logits (equals logits_base for sigma_lora rollout)
      target_toks: [B, T]    committed token IDs of the block

    Returns `(cand_ids [B, T, M], cand_base [B, T, M], target_pos [B, T], old_logp [B, T])`.
    """
    B, T, V_sz = logits_base.shape
    M = min(int(top_m), V_sz)
    top_vals, top_ids = torch.topk(logits_base.float(), k=M, dim=-1)      # [B, T, M]
    old_vals = logits_old.float().gather(-1, top_ids)                      # [B, T, M]

    # Check if target_toks is already inside top_ids
    eq = top_ids.eq(target_toks.unsqueeze(-1))                             # [B, T, M]
    found = eq.any(dim=-1)                                                 # [B, T]
    target_pos = eq.long().argmax(dim=-1)                                  # [B, T]

    if not found.all():
        miss = ~found
        t_exp = target_toks.unsqueeze(-1)
        t_base = logits_base.float().gather(-1, t_exp).squeeze(-1)
        t_old = logits_old.float().gather(-1, t_exp).squeeze(-1)
        top_ids = top_ids.clone()
        top_vals = top_vals.clone()
        old_vals = old_vals.clone()
        top_ids[miss, M - 1] = target_toks[miss]
        top_vals[miss, M - 1] = t_base[miss]
        old_vals[miss, M - 1] = t_old[miss]
        target_pos = torch.where(miss, torch.full_like(target_pos, M - 1), target_pos)

    old_logp = F.log_softmax(old_vals, dim=-1).gather(-1, target_pos.unsqueeze(-1)).squeeze(-1)
    return top_ids, top_vals, target_pos, old_logp


# ------------------------------------------------------------------ On-Manifold DDIM Rollout Engine
class OnManifoldDDIMEngine:
    """DDIM-32 block sampler supporting untouched base, `ebm_logit_grpo`, and `sigma_lora_elbo_grpo`."""

    def __init__(self, model, tok, *, steps: int = 32, block: int = 32, schedule: str = "log_snr",
                 w: float = 3.0, tau: float = 0.3):
        self.smp = BlockSampler(model, tok, steps=steps, block=block, sampler="ddim",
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

    @torch.no_grad()
    def _apply_energy_tilt(self, head: OnManifoldEnergyHead, h_theta: torch.Tensor,
                           x_rec_base: torch.Tensor, z: torch.Tensor, gamma_t: torch.Tensor,
                           blk_t: torch.Tensor, logits_base: torch.Tensor,
                           is_final: bool, chunk: int = 8):
        """Computes chunked on-manifold Boltzmann tilt to keep peak [chunk, 32, V] VRAM tiny.

        Returns `(logits_tilted, delta_x_16)` where `delta_x_16 = (p_tilt - p_base) @ E_16` (None if is_final).
        """
        W_diff = self.model.diffusion_head.weight
        E16 = self.smp.E.float()
        B = logits_base.shape[0]
        tilted_parts = []
        dx_parts = [] if not is_final else None
        for s in range(0, B, chunk):
            e = min(B, s + chunk)
            dl = head.delta_logits(h_theta[s:e], x_rec_base[s:e], z[s:e], gamma_t.expand(e - s), blk_t[s:e], W_diff)
            lb = logits_base[s:e].float()
            lt = lb + dl
            tilted_parts.append(lt.to(logits_base.dtype))
            if not is_final:
                p_base = torch.softmax(lb, dim=-1)
                p_tilt = torch.softmax(lt, dim=-1)
                dx = torch.matmul(p_tilt - p_base, E16)
                dx_parts.append(dx)
        logits_tilted = torch.cat(tilted_parts, dim=0)
        delta_x = torch.cat(dx_parts, dim=0) if dx_parts is not None else None
        return logits_tilted, delta_x

    @torch.no_grad()
    def rollout(self, prompt_ids_list: list[list[int]], seeds: list[int], *,
                arm: str = "base", head: OnManifoldEnergyHead | None = None,
                max_new_tokens: int = 1536, guide_lo: int = 12,
                record_steps: tuple[int, ...] = (14, 20, 26, 32), top_m: int = 128,
                record: bool = False, max_trans_per_traj: int = 12, rng_seed: int = 0):
        """Runs DDIM-32 generation and reservoir-samples token/ELBO transitions with committed block targets."""
        smp, model, block, steps = self.smp, self.model, self.block, self.steps
        B = len(prompt_ids_list)
        if arm == "sigma_lora_elbo_grpo":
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
        rec_set = {s for s in record_steps if 0 <= s <= steps}

        for block_idx in range(num_blocks):
            cur = len(alive)
            block_pos = prompt_lengths[:, None] + block_idx * block + torch.arange(block, device=self.device)[None]
            z = smp._row_noise([seeds[i] for i in alive], block_idx)
            x_selfcond = None
            blk_t = torch.full((cur,), block_idx, dtype=torch.long, device=self.device)
            blk_buf = []                                              # temporary step cache until token_ids are known

            for i in range(steps + 1):
                gamma_t = smp.grid[i:i + 1]
                use_head = (arm == "ebm_logit_grpo") and (head is not None) and (i >= guide_lo)
                self._want_h = use_head
                try:
                    logits_base, x_rec_base, cond_mean, _ = model._denoise_block(
                        z, gamma_t, cache, key_valid, block_pos, smp.E, x_selfcond, self.w
                    )
                    h_theta = self._h
                finally:
                    self._want_h, self._h = False, None

                is_final = (i == steps)
                if use_head:
                    logits_use, delta_x = self._apply_energy_tilt(
                        head, h_theta, x_rec_base, z, gamma_t, blk_t, logits_base, is_final=is_final
                    )
                else:
                    logits_use, delta_x = logits_base, None

                # Buffer step state for reservoir sampling once committed token_ids arrive at i == steps
                if record and max_trans_per_traj > 0 and i in rec_set:
                    lg_dt = torch.bfloat16 if self.device.type == "cuda" else torch.float32
                    if arm == "ebm_logit_grpo" and head is not None:
                        blk_buf.append({
                            "step": i, "h": h_theta.detach().to(torch.bfloat16).cpu(),
                            "x_rec": x_rec_base.detach().half().cpu(),
                            "z_t": z.detach().half().cpu(),
                            "logits_base": logits_base.detach().to(lg_dt),
                            "logits_use": logits_use.detach().to(lg_dt),
                        })
                    elif arm == "sigma_lora_elbo_grpo":
                        blk_buf.append({
                            "step": i, "z_t": z.detach().half().cpu(),
                            "xsc": (x_selfcond.detach().half().cpu() if x_selfcond is not None else None),
                            "logits_use": logits_use.detach().to(lg_dt),
                        })

                if is_final:
                    token_ids = logits_use.argmax(dim=-1)
                    break

                # Exact on-manifold shift + DDIM-32 transition
                x_eff = (x_rec_base.double() + delta_x.double()) if delta_x is not None else x_rec_base.double()
                x_selfcond = (cond_mean.detach().float() + delta_x.detach().float()) if delta_x is not None else cond_mean.detach().float()
                alpha_sq_t = torch.sigmoid(-gamma_t)
                sigma_t = torch.sigmoid(gamma_t).sqrt()
                alpha_t = alpha_sq_t.sqrt()
                eps = (z - alpha_t * x_eff) / sigma_t.clamp(min=1e-8)
                if self.tau != 1.0:
                    eps = eps / self.tau
                    x_eff = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
                gamma_s = smp.grid[i + 1:i + 2]
                alpha_s = torch.sigmoid(-gamma_s).sqrt()
                sigma_s = torch.sigmoid(gamma_s).sqrt()
                z = alpha_s * x_eff + sigma_s * eps

            # Finalize buffered transitions with committed `token_ids` and reservoir-sample
            if blk_buf:
                for rec in blk_buf:
                    if arm == "ebm_logit_grpo":
                        c_ids, c_base, t_pos, old_lp = build_candidates(
                            rec["logits_base"], rec["logits_use"], token_ids, top_m=top_m
                        )
                        c_ids_c = c_ids.to(torch.int32).cpu()
                        c_base_c = c_base.half().cpu()
                        t_pos_c = t_pos.to(torch.int16).cpu()
                        old_lp_c = old_lp.float().cpu()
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
                            reservoir[orig][slot] = {
                                "h": rec["h"][r_idx], "x_rec": rec["x_rec"][r_idx], "z_t": rec["z_t"][r_idx],
                                "cand_ids": c_ids_c[r_idx], "cand_base": c_base_c[r_idx],
                                "target_pos": t_pos_c[r_idx], "old_logp": old_lp_c[r_idx],
                                "step": rec["step"], "blk": block_idx,
                            }
                    else:
                        # sigma_lora_elbo_grpo: store old_logp on full vocab (or top_m) + prefix + target_toks
                        _, _, _, old_lp = build_candidates(
                            rec["logits_use"], rec["logits_use"], token_ids, top_m=top_m
                        )
                        old_lp_c = old_lp.float().cpu()
                        toks_c = token_ids.to(torch.int32).cpu()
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
                            reservoir[orig][slot] = {
                                "prefix": list(out_toks[orig][:block_idx * block]),
                                "z_t": rec["z_t"][r_idx],
                                "xsc": (rec["xsc"][r_idx] if rec["xsc"] is not None else None),
                                "target_toks": toks_c[r_idx],
                                "old_logp": old_lp_c[r_idx],
                                "step": rec["step"], "blk": block_idx,
                            }
                del blk_buf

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


# ------------------------------------------------------------------ DDP-safe GRPO updates
def _sync_item_count(local_n: int, world: int) -> tuple[int, int]:
    """Returns `(total_n_across_ranks, max_local_n)` so all DDP ranks run identical step counts."""
    counts = gather_list(local_n, world)
    return int(sum(counts)), int(max(counts))


def update_ebm_logit_grpo(ddp_head, raw_head: OnManifoldEnergyHead, opt: torch.optim.Optimizer,
                          W_diff: torch.Tensor, rows: list[dict], advs: list[float],
                          grid: torch.Tensor, device: torch.device, world: int,
                          *, ppo_epochs: int = 2, minibatch: int = 16,
                          clip_eps: float = 0.2, kl_beta: float = 0.04) -> dict:
    """Deadlock-free 2-GPU DDP Token/ELBO GRPO update for `ebm_logit_grpo` (zero Sigma re-run!)."""
    items = [(tr, float(adv)) for row, adv in zip(rows, advs) if abs(adv) >= 1e-6 for tr in row["transitions"]]
    total_n, max_n = _sync_item_count(len(items), world)
    if total_n == 0:
        return {"updated": False, "n_trans": 0}

    # If this rank has 0 mixed items while another rank has >0, pad with adv=0 dummy transitions to keep DDP in sync
    if not items:
        fallback = [tr for row in rows for tr in row["transitions"]]
        if not fallback:
            return {"updated": False, "n_trans": 0}
        items = [(fallback[i % len(fallback)], 0.0) for i in range(max(1, max_n))]
    elif len(items) < max_n:
        items = items + [items[i % len(items)] for i in range(max_n - len(items))]

    ddp_head.train()
    stat_accum = collections.defaultdict(list)
    rng = random.Random(total_n + 19)
    n_batches = math.ceil(max_n / minibatch)

    for _ in range(ppo_epochs):
        rng.shuffle(items)
        for bi in range(n_batches):
            bt = items[bi * minibatch:(bi + 1) * minibatch]
            h = torch.stack([x[0]["h"] for x in bt]).to(device, dtype=torch.float32)
            xr = torch.stack([x[0]["x_rec"] for x in bt]).to(device, dtype=torch.float32)
            zt = torch.stack([x[0]["z_t"] for x in bt]).to(device, dtype=torch.float32)
            c_ids = torch.stack([x[0]["cand_ids"] for x in bt]).to(device, dtype=torch.long)
            c_base = torch.stack([x[0]["cand_base"] for x in bt]).to(device, dtype=torch.float32)
            t_pos = torch.stack([x[0]["target_pos"] for x in bt]).to(device, dtype=torch.long)
            old_lp = torch.stack([x[0]["old_logp"] for x in bt]).to(device, dtype=torch.float32)
            st_idx = torch.tensor([x[0]["step"] for x in bt], dtype=torch.long, device=device)
            blk = torch.tensor([x[0]["blk"] for x in bt], dtype=torch.long, device=device)
            adv = torch.tensor([x[1] for x in bt], dtype=torch.float32, device=device)
            gamma = grid[st_idx].float()

            # DDP forward through `ddp_head` returns delta_hidden [N, 32, out_dim], then project onto cand_ids
            dh = ddp_head(h, xr, zt, gamma, blk)
            full_raw = F.linear(dh.to(W_diff.dtype), W_diff)
            cand_raw = full_raw.gather(-1, c_ids).float()
            cand_delta = raw_head.max_delta * torch.tanh(cand_raw / raw_head.max_delta)
            cand_new = c_base + cand_delta

            loss, st = token_elbo_grpo_loss(cand_new, c_base, old_lp, t_pos, adv,
                                            clip_eps=clip_eps, kl_beta=kl_beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_head.parameters(), 1.0).item())
            opt.step()
            for k, v in st.items():
                stat_accum[k].append(v)
            stat_accum["grad_norm"].append(gnorm)

    raw_head.eval()
    return {"updated": True, "n_trans": total_n, **{k: float(np.mean(v)) for k, v in stat_accum.items()}}


class _HeadDeltaWrapper(torch.nn.Module):
    """Thin wrapper so DDP calls `OnManifoldEnergyHead.delta_hidden` inside `forward()`."""

    def __init__(self, head: OnManifoldEnergyHead):
        super().__init__()
        self.head = head

    def forward(self, h, xr, zt, gamma, blk):
        return self.head.delta_hidden(h, xr, zt, gamma, blk)


def update_sigma_lora_elbo_grpo(engine: OnManifoldDDIMEngine, opt: torch.optim.Optimizer,
                                prompt_ids_list: list[list[int]], rows: list[dict], advs: list[float],
                                world: int, *, minibatch: int = 4, grad_accum: int = 4,
                                top_m: int = 128, clip_eps: float = 0.2, kl_beta: float = 0.04,
                                max_seq_len: int = 2048) -> dict:
    """Deadlock-free 2-GPU Token/ELBO GRPO update on Sigma 3B LoRA weights (manual gradient all-reduce)."""
    smp, model, dev = engine.smp, engine.model, engine.device
    items = [
        (p_ids, tr, float(adv))
        for p_ids, row, adv in zip(prompt_ids_list, rows, advs)
        if abs(adv) >= 1e-6 for tr in row["transitions"]
    ]
    total_n, max_n = _sync_item_count(len(items), world)
    if total_n == 0:
        return {"updated": False, "n_trans": 0}

    # Build (step, has_xsc)-homogeneous microbatches; pad across ranks to identical opt-step count
    if not items:
        fallback = [(p_ids, tr, 0.0) for p_ids, row in zip(prompt_ids_list, rows) for tr in row["transitions"]]
        if not fallback:
            return {"updated": False, "n_trans": 0}
        items = [fallback[i % len(fallback)] for i in range(max(1, max_n))]

    by_grp = collections.defaultdict(list)
    for it in items:
        by_grp[(it[1]["step"], it[1]["xsc"] is not None)].append(it)
    batches = []
    for grp in by_grp.values():
        grp.sort(key=lambda x: len(x[0]) + len(x[1]["prefix"]))
        for s in range(0, len(grp), minibatch):
            batches.append(grp[s:s + minibatch])
    random.Random(total_n + 23).shuffle(batches)

    # Sync exact number of optimizer steps across both GPUs so all_reduce never mismatches
    n_opt_local = max(1, math.ceil(len(batches) / grad_accum))
    n_opt_sync = max(gather_list(n_opt_local, world))
    need_batches = n_opt_sync * grad_accum
    if len(batches) < need_batches:
        # Pad with adv=0 copies so extra padded microbatches add zero policy bias while syncing all_reduce
        pad_src = [(p, t, 0.0) for p, t, _ in batches[0]]
        while len(batches) < need_batches:
            batches.append(pad_src)

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    stat_accum = collections.defaultdict(list)
    opt.zero_grad(set_to_none=True)
    pre_cap = max(64, max_seq_len - engine.block)

    for oi in range(n_opt_sync):
        chunk_bt = batches[oi * grad_accum:(oi + 1) * grad_accum]
        for bt in chunk_bt:
            step_i = bt[0][1]["step"]
            has_xsc = bt[0][1]["xsc"] is not None
            gamma_t = smp.grid[step_i:step_i + 1]
            pre_seqs = []
            for p_ids, tr, _ in bt:
                seq = p_ids + tr["prefix"]
                pre_seqs.append(seq[-pre_cap:] if len(seq) > pre_cap else seq)
            z_t = torch.stack([x[1]["z_t"] for x in bt]).to(dev, dtype=torch.float64)
            xsc = torch.stack([x[1]["xsc"] for x in bt]).to(dev, dtype=torch.float32) if has_xsc else None
            target_toks = torch.stack([x[1]["target_toks"] for x in bt]).to(dev, dtype=torch.long)
            old_lp = torch.stack([x[1]["old_logp"] for x in bt]).to(dev, dtype=torch.float32)
            adv = torch.tensor([x[2] for x in bt], dtype=torch.float32, device=dev)

            # 1. Frozen reference logits + candidate set (no grad, LoRA disabled)
            with torch.no_grad(), lora_disabled(model.encoder):
                cache_ref, kv_ref, plen_ref, _ = smp._encode_prompts(pre_seqs)
                bpos_ref = plen_ref[:, None] + torch.arange(engine.block, device=dev)[None]
                logits_ref, _, _, _ = model._denoise_block(z_t, gamma_t, cache_ref, kv_ref, bpos_ref, smp.E, xsc, engine.w)
                c_ids, c_ref, t_pos, _ = build_candidates(logits_ref, logits_ref, target_toks, top_m=top_m)
                del cache_ref, kv_ref, logits_ref

            # 2. Policy pass: prefix KV cache detached, current 32-token denoise WITH grad
            set_lora_enabled(model.encoder, True)
            with torch.no_grad():
                cache_pol, kv_pol, plen_pol, _ = smp._encode_prompts(pre_seqs)
                bpos_pol = plen_pol[:, None] + torch.arange(engine.block, device=dev)[None]
            with torch.enable_grad():
                logits_new, _, _, _ = model._denoise_block(z_t, gamma_t, cache_pol, kv_pol, bpos_pol, smp.E, xsc, engine.w)
                if not logits_new.requires_grad:
                    raise RuntimeError("sigma_lora_elbo_grpo: _denoise_block logits have requires_grad=False!")
                c_new = logits_new.gather(-1, c_ids).float()
                loss, st = token_elbo_grpo_loss(c_new, c_ref, old_lp, t_pos, adv,
                                                clip_eps=clip_eps, kl_beta=kl_beta)
                (loss / len(chunk_bt)).backward()
            del cache_pol, kv_pol, logits_new
            for k, v in st.items():
                stat_accum[k].append(v)

        # Average gradients across 2-GPU world cleanly via all_reduce
        if world > 1:
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        opt.zero_grad(set_to_none=True)
        stat_accum["grad_norm"].append(gnorm)

    return {"updated": True, "n_trans": total_n, **{k: float(np.mean(v)) for k, v in stat_accum.items()}}


# ------------------------------------------------------------------ distributed paired evaluation
def evaluate_panel_dist(engine: OnManifoldDDIMEngine, prompts: list[dict], add_bos: bool, *,
                        arm: str, head=None, eval_bs: int = 32, max_new_tokens: int = 2048,
                        seed_offset: int = 90000, guide_lo: int = 12,
                        base_rewards: dict[str, int] | None = None,
                        rank: int = 0, world: int = 1, n_boot: int = 1000) -> dict:
    """Evaluates `prompts` sharded across `world` GPUs, gathers on all ranks, computes paired CI."""
    t0 = time.time()
    mine = prompts[rank::world]
    p_ids = [encode(engine.tok, D.user_text(r), add_bos) for r in mine]
    seeds = [noise_seed(r["uid"], seed_offset) for r in mine]
    local_uid = {}
    local_lens, local_fin, local_box = [], [], []

    for s in range(0, len(mine), eval_bs):
        bt_r = mine[s:s + eval_bs]
        rows, _ = engine.rollout(
            p_ids[s:s + eval_bs], seeds[s:s + eval_bs], arm=arm, head=head,
            max_new_tokens=max_new_tokens, guide_lo=guide_lo, record=False,
        )
        for r, o in zip(bt_r, rows):
            g = reward_of(o["text"], r["gold"])
            local_uid[r["uid"]] = int(g["reward"])
            local_lens.append(len(o["tokens"]))
            local_fin.append(int(o["finished"]))
            local_box.append(int(g["boxed"]))

    per_uid = {}
    for d in gather_list(local_uid, world):
        per_uid.update(d)
    lens = [x for xs in gather_list(local_lens, world) for x in xs]
    fin = [x for xs in gather_list(local_fin, world) for x in xs]
    box = [x for xs in gather_list(local_box, world) for x in xs]

    acc = float(np.mean(list(per_uid.values()))) if per_uid else float("nan")
    by_lv = {}
    for lv in sorted({r.get("level", 0) for r in prompts}):
        vs = [per_uid[r["uid"]] for r in prompts if r.get("level", 0) == lv and r["uid"] in per_uid]
        if vs:
            by_lv[f"L{lv}"] = {"acc": float(np.mean(vs)), "n": len(vs)}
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
            delta["wins"] = int(sum(1 for d in diffs if d > 0))
            delta["losses"] = int(sum(1 for d in diffs if d < 0))
    return {
        "n": len(per_uid), "acc": acc, "by_level": by_lv, "delta_vs_base": delta,
        "mean_len": float(np.mean(lens)) if lens else 0.0,
        "finished": float(np.mean(fin)) if fin else 0.0,
        "no_boxed": float(1.0 - np.mean(box)) if box else 0.0,
        "secs": time.time() - t0, "per_uid": per_uid,
    }


# ------------------------------------------------------------------ Phase 0 worker (DDIM-32 baseline)
def worker_ddim_base_shard(spec_file: str, rank: int, world: int) -> None:
    """Standalone Phase-0 shard worker (no torch.distributed required)."""
    require_math_verify()
    spec = jload(Path(spec_file))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(spec["model_path"], device)
    eng = OnManifoldDDIMEngine(model, tok, steps=spec["steps"], block=C2.BLOCK, w=spec["w"], tau=spec["tau"])
    dev_rows = load_dev_prompts(spec["dev_per_level"])
    m500_rows = load_math500_prompts(spec["n_math500"])
    if spec.get("smoke"):
        dev_rows = dev_rows[:max(world * 2, 8)]
        m500_rows = m500_rows[:max(world * 2, 8)]
    out_dir = Path(spec["out_dir"])
    try:
        ev_dev = evaluate_panel_dist(eng, dev_rows[rank::world], spec["add_bos"], arm="base",
                                     eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"],
                                     seed_offset=90000, rank=0, world=1, n_boot=100)
        ev_m5 = evaluate_panel_dist(eng, m500_rows[rank::world], spec["add_bos"], arm="base",
                                    eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"],
                                    seed_offset=95000, rank=0, world=1, n_boot=100)
    finally:
        eng.close()
    jdump({"dev": ev_dev["per_uid"], "math500": ev_m5["per_uid"]}, out_dir / f"ddim_base_r{rank}.json")


# ------------------------------------------------------------------ Phase 1 worker (2-GPU DDP per arm)
def worker_arm_ddp(spec_file: str) -> None:
    require_math_verify()
    rank, world, local = init_dist()
    spec = jload(Path(spec_file))
    arm = spec["arm"]
    arm_dir = Path(spec["arm_dir"])
    if rank == 0:
        arm_dir.mkdir(parents=True, exist_ok=True)
    barrier()
    stop_file = Path(spec["stop_file"])
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(spec["seed"])
    np.random.seed(spec["seed"])

    if rank == 0:
        log(f"[{arm}] starting 2-GPU DDP (world={world}) train_deadline={(spec['train_deadline'] - time.time()) / 3600:.2f}h")
    model, tok = load_model(spec["model_path"], device)
    with torch.no_grad():
        g0, g1 = model.gamma_bounds()
        g_lo, g_hi = float(min(g0, g1)), float(max(g0, g1))
        H, D_emb = int(model.config.hidden_size), int(model.config.embed_dim)
        W_diff = model.diffusion_head.weight
        out_dim = int(W_diff.shape[1])

    engine = OnManifoldDDIMEngine(model, tok, steps=spec["steps"], block=C2.BLOCK, w=spec["w"], tau=spec["tau"])
    raw_head = None
    ddp_head = None

    if arm == "ebm_logit_grpo":
        raw_head = OnManifoldEnergyHead(
            H, out_dim, D_emb, d=spec["head_d"], layers=spec["head_layers"],
            block=C2.BLOCK, g_lo=g_lo, g_hi=g_hi, max_delta=spec["max_delta"],
        ).to(device)
        wrap = _HeadDeltaWrapper(raw_head).to(device)
        ddp_head = torch.nn.parallel.DistributedDataParallel(
            wrap, device_ids=[local] if device.type == "cuda" else None, find_unused_parameters=False
        ) if world > 1 else wrap
        opt = torch.optim.AdamW(raw_head.parameters(), lr=spec["lr_head"], weight_decay=0.01)
        trainable_m = sum(p.numel() for p in raw_head.parameters()) / 1e6
    elif arm == "sigma_lora_elbo_grpo":
        start_l = min(spec["sigma_start_layer"], max(0, len(model.encoder.layers) - 1))
        attach_lora(model.encoder, r=spec["sigma_lora_r"], alpha=spec["sigma_lora_alpha"],
                    dropout=0.05, start_layer=start_l)
        lora_params = [p for p in model.encoder.parameters() if p.requires_grad]
        opt = torch.optim.AdamW(lora_params, lr=spec["lr_sigma_lora"], weight_decay=0.01)
        trainable_m = sum(p.numel() for p in lora_params) / 1e6
    else:
        raise ValueError(f"unknown arm: {arm}")

    if rank == 0:
        log(f"[{arm}] trainable params: {trainable_m:.2f}M")

    def save_ckpt(name: str, step_idx: int, dev_acc: float) -> None:
        if rank != 0:
            return
        if arm == "ebm_logit_grpo":
            # Exact fp32 (~11 MB) -> zero quantization drift on reload!
            sd = {k: v.detach().cpu().float() for k, v in raw_head.state_dict().items()}
            extra = {"cfg": raw_head.cfg}
        else:
            sd = {k: v.detach().cpu().float() for k, v in model.encoder.named_parameters() if v.requires_grad}
            extra = {"start_layer": spec["sigma_start_layer"], "r": spec["sigma_lora_r"], "alpha": spec["sigma_lora_alpha"]}
        torch.save({"arm": arm, "step": step_idx, "dev_acc": dev_acc, "state": sd, **extra}, arm_dir / f"{name}.pt")

    def load_ckpt(path: Path) -> int:
        ck = torch.load(path, map_location="cpu")
        if arm == "ebm_logit_grpo":
            raw_head.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        else:
            cur = dict(model.encoder.named_parameters())
            with torch.no_grad():
                for k, v in ck["state"].items():
                    if k in cur:
                        cur[k].copy_(v.to(cur[k].device, cur[k].dtype))
        return int(ck.get("step", 0))

    start_step = 0
    best_dev_acc = -1.0
    for ev in read_jsonl_list(arm_dir / "eval.jsonl"):
        if ev.get("panel") == "dev" and ev.get("acc", -1) > best_dev_acc:
            best_dev_acc = float(ev["acc"])
    if (arm_dir / "last.pt").exists():
        start_step = load_ckpt(arm_dir / "last.pt")
        if rank == 0:
            log(f"[{arm}] resumed from last.pt at step {start_step} (best dev {best_dev_acc:.3f})")
    barrier()

    train_rows = load_train_prompts_l25(spec["seed"])
    dev_rows = load_dev_prompts(spec["dev_per_level"])
    m500_rows = load_math500_prompts(spec["n_math500"])
    if spec.get("smoke"):
        dev_rows = dev_rows[:max(world * 2, 8)]
        m500_rows = m500_rows[:max(world * 2, 8)]
    ddim_base = jload(Path(spec["ddim_base_file"]), {})
    base_dev = ddim_base.get("dev_per_uid", {})
    base_m5 = ddim_base.get("math500_per_uid", {})

    P_global = spec["prompts_per_step"]          # global prompts across the 2 GPUs (e.g. 8 = 4 per GPU)
    K = spec["k"]
    step = start_step
    last_eval_t = time.time()
    rec_steps = tuple(spec["record_steps"])

    try:
        while step < spec["max_steps"]:
            # Synchronize stop decision across both DDP ranks so they never diverge
            should_stop = (time.time() >= spec["train_deadline"]) or stop_file.exists()
            if any(gather_list(should_stop, world)):
                break

            t0 = time.time()
            global_batch = [train_rows[(step * P_global + j) % len(train_rows)] for j in range(P_global)]
            my_batch = global_batch[rank::world]
            p_ids_list, seeds_list, golds_list = [], [], []
            for r in my_batch:
                pids = encode(tok, D.user_text(r), spec["add_bos"])
                for ki in range(K):
                    p_ids_list.append(pids)
                    seeds_list.append(noise_seed(f"{r['uid']}|e{step}", ki))
                    golds_list.append(r["gold"])

            rows_out, _ = engine.rollout(
                p_ids_list, seeds_list, arm=arm, head=raw_head,
                max_new_tokens=spec["rollout_cap"], guide_lo=spec["guide_lo"],
                record_steps=rec_steps, top_m=spec["top_m"], record=True,
                max_trans_per_traj=spec["max_trans_sigma"] if arm == "sigma_lora_elbo_grpo" else spec["max_trans"],
                rng_seed=spec["seed"] + step * 131 + rank,
            )
            t_roll = time.time() - t0
            rewards = [int(reward_of(o["text"], g)["reward"]) for o, g in zip(rows_out, golds_list)]
            advs, n_mixed_local = compute_group_advantages(rewards, K)

            t1 = time.time()
            if arm == "ebm_logit_grpo":
                ustats = update_ebm_logit_grpo(
                    ddp_head, raw_head, opt, W_diff, rows_out, advs, engine.smp.grid, device, world,
                    ppo_epochs=spec["ppo_epochs"], minibatch=spec["head_mb"],
                    clip_eps=spec["clip_eps"], kl_beta=spec["kl_beta"],
                )
            else:
                ustats = update_sigma_lora_elbo_grpo(
                    engine, opt, p_ids_list, rows_out, advs, world,
                    minibatch=spec["sigma_mb"], grad_accum=spec["sigma_ga"], top_m=spec["top_m"],
                    clip_eps=spec["clip_eps"], kl_beta=spec["kl_beta"], max_seq_len=spec["max_seq_len"],
                )
            t_upd = time.time() - t1
            step += 1

            # Aggregate step metrics across both GPUs on rank 0
            all_rew = [r for rs in gather_list(rewards, world) for r in rs]
            all_mix = sum(gather_list(n_mixed_local, world))
            all_fin = [int(o["finished"]) for os_ in gather_list([{"finished": o["finished"]} for o in rows_out], world) for o in os_]
            all_len = [l for ls in gather_list([len(o["tokens"]) for o in rows_out], world) for l in ls]
            if rank == 0:
                rec = {
                    "arm": arm, "step": step, "trajs": step * P_global * K,
                    "reward": float(np.mean(all_rew)), "mixed_prompts": int(all_mix), "total_prompts": P_global,
                    "finished": float(np.mean(all_fin)), "mean_len": float(np.mean(all_len)),
                    "t_roll": t_roll, "t_upd": t_upd, "trainable_m": trainable_m, **ustats,
                }
                append_jsonl(arm_dir / "metrics.jsonl", rec)
                save_ckpt("last", step, best_dev_acc)
                log(f"[{arm}] step {step} (trajs={rec['trajs']}) | rew={rec['reward']:.3f} mixed={all_mix}/{P_global} "
                    f"kl={rec.get('kl', float('nan')):.4f} ent={rec.get('entropy', float('nan')):.3f} "
                    f"roll={t_roll:.0f}s upd={t_upd:.0f}s")

            # Periodic paired dev eval (synchronized across both GPUs!)
            due_local = (step % spec["eval_every_steps"] == 0) or (time.time() - last_eval_t >= spec["eval_every_min"] * 60)
            do_eval = any(gather_list(due_local, world)) and not any(gather_list(stop_file.exists(), world))
            if do_eval and not any(gather_list(time.time() >= spec["train_deadline"], world)):
                ev = evaluate_panel_dist(
                    engine, dev_rows, spec["add_bos"], arm=arm, head=raw_head,
                    eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"], seed_offset=90000,
                    guide_lo=spec["guide_lo"], base_rewards=base_dev,
                    rank=rank, world=world, n_boot=200 if spec.get("smoke") else 1000,
                )
                last_eval_t = time.time()
                if rank == 0:
                    ev_rec = {"arm": arm, "panel": "dev", "step": step, "trajs": step * P_global * K,
                              **{k: v for k, v in ev.items() if k != "per_uid"}}
                    append_jsonl(arm_dir / "eval.jsonl", ev_rec)
                    if ev["acc"] >= best_dev_acc:
                        best_dev_acc = ev["acc"]
                        save_ckpt("best", step, best_dev_acc)
                    d = ev.get("delta_vs_base") or {}
                    log(f"[{arm}] EVAL dev step {step}: acc={ev['acc']:.3f} "
                        f"Δ={100 * d.get('mean', float('nan')):+.2f}pp "
                        f"[{100 * d.get('lo', float('nan')):+.2f},{100 * d.get('hi', float('nan')):+.2f}] "
                        f"(+{d.get('wins', 0)}/-{d.get('losses', 0)}, {ev['secs']:.0f}s)")
                barrier()

            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Final paired eval on BOTH dev_120 and math500_200 using best.pt (fallback last.pt)
        if not any(gather_list(stop_file.exists(), world)):
            barrier()
            use_p = (arm_dir / "best.pt") if (arm_dir / "best.pt").exists() else (arm_dir / "last.pt")
            used_step = load_ckpt(use_p) if use_p.exists() else step
            barrier()
            ev_dev = evaluate_panel_dist(
                engine, dev_rows, spec["add_bos"], arm=arm, head=raw_head,
                eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"], seed_offset=90000,
                guide_lo=spec["guide_lo"], base_rewards=base_dev,
                rank=rank, world=world, n_boot=200 if spec.get("smoke") else 2000,
            )
            ev_m5 = evaluate_panel_dist(
                engine, m500_rows, spec["add_bos"], arm=arm, head=raw_head,
                eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"], seed_offset=95000,
                guide_lo=spec["guide_lo"], base_rewards=base_m5,
                rank=rank, world=world, n_boot=200 if spec.get("smoke") else 2000,
            )
            if rank == 0:
                append_jsonl(arm_dir / "eval.jsonl", {
                    "arm": arm, "panel": "dev_final", "step": used_step, "trajs": step * P_global * K,
                    **{k: v for k, v in ev_dev.items() if k != "per_uid"},
                })
                append_jsonl(arm_dir / "eval.jsonl", {
                    "arm": arm, "panel": "math500_final", "step": used_step, "trajs": step * P_global * K,
                    **{k: v for k, v in ev_m5.items() if k != "per_uid"},
                })
                dm = ev_m5.get("delta_vs_base") or {}
                log(f"[{arm}] FINAL math500 (n={ev_m5['n']}, ckpt step {used_step}): acc={ev_m5['acc']:.3f} "
                    f"Δ={100 * dm.get('mean', float('nan')):+.2f}pp "
                    f"[{100 * dm.get('lo', float('nan')):+.2f},{100 * dm.get('hi', float('nan')):+.2f}] "
                    f"(+{dm.get('wins', 0)}/-{dm.get('losses', 0)})")
            barrier()
    finally:
        engine.close()
        gc.collect()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


# ------------------------------------------------------------------ unified report
def write_report(out_dir: Path, arms: list[str], t0: float, hours: float) -> None:
    base = jload(out_dir / "ddim_base.json", {})
    elapsed_h = (time.time() - t0) / 3600.0
    lines = [
        f"# Direction 1 Pilot Report — {out_dir.name} (On-Manifold Energy + Token/ELBO GRPO, 2 GPUs/arm)",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours:.1f}h | "
        f"dir size: **{dir_mb(out_dir):.1f} MB**",
        "",
        "## 0. Phase 0 — Exact Paired `DDIM-32` Baseline",
        "",
        f"- recipe: `sampler=ddim`, `steps={base.get('steps', 32)}`, `w={base.get('w', 3.0)}`, "
        f"`tau={base.get('tau', 0.3)}`, `cap={base.get('eval_cap', 2048)}`",
        f"- held-out dev L3-L5 (`n={base.get('n_dev', 0)}`): **acc = {100 * base.get('dev_acc', float('nan')):.2f}%**",
        f"- MATH-500 (`n={base.get('n_math500', 0)}`): **acc = {100 * base.get('math500_acc', float('nan')):.2f}%**",
        "",
        "## 1. Side-by-Side Comparison (2 GPUs per Arm, Paired Shared Seeds)",
        "",
        "| arm | frozen Sigma? | steps | trajs | KL | best dev acc | Δ dev vs DDIM [95% CI] | final MATH-500 | Δ MATH-500 vs DDIM [95% CI] | wins/losses |",
        "|---|---|---:|---:|---:|---:|---|---:|---|---:|",
    ]
    arm_data = {}
    for arm in arms:
        ad = out_dir / f"arm_{arm}"
        ms = read_jsonl_list(ad / "metrics.jsonl")
        es = read_jsonl_list(ad / "eval.jsonl")
        arm_data[arm] = (ms, es)
        frozen = "**YES**" if arm == "ebm_logit_grpo" else "NO (LoRA)"
        st_n = ms[-1]["step"] if ms else 0
        tr_n = ms[-1]["trajs"] if ms else 0
        kls = [m["kl"] for m in ms[-5:] if "kl" in m and m["kl"] == m["kl"]]
        kl_s = f"{np.mean(kls):.4f}" if kls else "—"

        dev_es = [e for e in es if e.get("panel") in ("dev", "dev_final")]
        if dev_es:
            bd = max(dev_es, key=lambda e: e.get("acc", -1))
            d = bd.get("delta_vs_base")
            dev_s = f"**{100 * bd['acc']:.2f}%** (st {bd['step']})"
            d_s = f"{100 * d['mean']:+.2f}pp [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]" if d else "—"
        else:
            dev_s, d_s = "—", "—"

        m5_es = [e for e in es if e.get("panel") == "math500_final"]
        if m5_es:
            bm = m5_es[-1]
            dm = bm.get("delta_vs_base")
            m5_s = f"**{100 * bm['acc']:.2f}%** (n={bm['n']})"
            dm_s = f"**{100 * dm['mean']:+.2f}pp** [{100 * dm['lo']:+.2f}, {100 * dm['hi']:+.2f}]" if dm else "—"
            wl_s = f"+{dm.get('wins', 0)} / -{dm.get('losses', 0)}" if dm else "—"
        else:
            m5_s, dm_s, wl_s = "—", "—", "—"
        lines.append(f"| `{arm}` | {frozen} | {st_n} | {tr_n} | {kl_s} | {dev_s} | {d_s} | {m5_s} | {dm_s} | {wl_s} |")

    lines += ["", "## 2. Evaluation Trajectory", ""]
    lines += ["| arm | panel | step | trajs | acc % | Δ vs DDIM [95% CI] | wins/losses | mean len | finished |",
              "|---|---|---:|---:|---:|---|---:|---:|---:|"]
    for arm in arms:
        _, es = arm_data[arm]
        for e in es:
            d = e.get("delta_vs_base")
            d_s = f"{100 * d['mean']:+.2f}pp [{100 * d['lo']:+.2f}, {100 * d['hi']:+.2f}]" if d else "—"
            wl_s = f"+{d.get('wins', 0)} / -{d.get('losses', 0)}" if d else "—"
            lines.append(
                f"| `{arm}` | {e['panel']} | {e['step']} | {e['trajs']} | {100 * e['acc']:.2f}% | "
                f"{d_s} | {wl_s} | {e.get('mean_len', 0):.0f} | {100 * e.get('finished', 0):.1f}% |"
            )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (out_dir / "STATUS.md").write_text(
        f"# STATUS {out_dir.name}\n\nupdated {time.strftime('%Y-%m-%d %H:%M:%S')} | "
        f"elapsed {elapsed_h:.2f}h / {hours:.1f}h | disk {dir_mb(out_dir):.1f} MB\n\n"
        + "\n".join(f"- `{a}`: steps={len(arm_data[a][0])}, evals={len(arm_data[a][1])}" for a in arms) + "\n",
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
    t0 = time.time()

    # Phase 0: Exact paired DDIM-32 baseline across all visible GPUs (~6-8 min)
    ddim_base_file = out_dir / "ddim_base.json"
    if not ddim_base_file.exists():
        log(f"[phase 0] measuring DDIM-32 baseline (w={base_d2['w']}, tau={base_d2['tau']}) on {len(gpu_list)} GPU(s)...")
        spec0 = {
            "model_path": args.model_path, "out_dir": str(out_dir), "steps": args.steps,
            "w": base_d2["w"], "tau": base_d2["tau"], "add_bos": base_d2["add_bos"],
            "dev_per_level": args.dev_per_level, "n_math500": args.n_math500,
            "eval_bs": 4 if args.smoke else args.eval_bs,
            "eval_cap": 128 if args.smoke else args.eval_cap, "smoke": args.smoke,
        }
        s0_path = out_dir / "ddim_base.spec.json"
        jdump(spec0, s0_path)
        procs = []
        for r, g in enumerate(gpu_list):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            lf = open(logs_dir / f"phase0.r{r}.log", "w")
            p = subprocess.Popen([sys.executable, "-m", "ebcdlm.elbo_rl", "worker-base",
                                  str(s0_path), str(r), str(len(gpu_list))],
                                 cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
            procs.append((p, lf))
        for p, lf in procs:
            code = p.wait()
            lf.close()
            if code != 0:
                raise RuntimeError(f"Phase 0 DDIM baseline failed (exit {code}); see {logs_dir}")
        dev_map, m5_map = {}, {}
        for r in range(len(gpu_list)):
            sh = jload(out_dir / f"ddim_base_r{r}.json", {})
            dev_map.update(sh.get("dev", {}))
            m5_map.update(sh.get("math500", {}))
        jdump({
            "steps": args.steps, "w": base_d2["w"], "tau": base_d2["tau"], "add_bos": base_d2["add_bos"],
            "eval_cap": spec0["eval_cap"], "n_dev": len(dev_map), "n_math500": len(m5_map),
            "dev_acc": float(np.mean(list(dev_map.values()))) if dev_map else float("nan"),
            "math500_acc": float(np.mean(list(m5_map.values()))) if m5_map else float("nan"),
            "dev_per_uid": dev_map, "math500_per_uid": m5_map,
        }, ddim_base_file)
        log(f"[phase 0] DDIM-32 baseline: dev={100 * np.mean(list(dev_map.values())):.2f}% (n={len(dev_map)}), "
            f"math500={100 * np.mean(list(m5_map.values())):.2f}% (n={len(m5_map)})")

    # Split visible GPUs evenly across arms (4 GPUs / 2 arms = 2 GPUs per arm!)
    gpus_per_arm = max(1, len(gpu_list) // max(1, len(arms)))
    reserve_h = 0.05 if args.smoke else min(0.55, 0.20 * args.hours)
    train_deadline = t0 + max(0.05, args.hours - reserve_h) * 3600.0
    rec_steps = [14, 20, 26, args.steps] if args.steps >= 28 else [max(1, args.steps // 2), args.steps]

    procs = []
    for ai, arm in enumerate(arms):
        arm_gpus = gpu_list[ai * gpus_per_arm:(ai + 1) * gpus_per_arm]
        if not arm_gpus:
            raise RuntimeError(f"Not enough GPUs for arm {arm}: gpu_list={gpu_list}")
        spec = {
            "arm": arm, "arm_dir": str(out_dir / f"arm_{arm}"), "stop_file": str(stop_file),
            "ddim_base_file": str(ddim_base_file), "model_path": args.model_path,
            "steps": args.steps, "w": base_d2["w"], "tau": base_d2["tau"], "add_bos": base_d2["add_bos"],
            "seed": args.seed, "smoke": args.smoke,
            "prompts_per_step": max(len(arm_gpus), 2) if args.smoke else args.prompts_per_step,
            "k": 2 if args.smoke else args.k,
            "max_steps": 2 if args.smoke else args.max_steps,
            "rollout_cap": 128 if args.smoke else args.rollout_cap,
            "eval_cap": 128 if args.smoke else args.eval_cap,
            "eval_bs": 4 if args.smoke else args.eval_bs,
            "dev_per_level": args.dev_per_level, "n_math500": args.n_math500,
            "eval_every_steps": 1 if args.smoke else args.eval_every_steps,
            "eval_every_min": 10.0 if args.smoke else args.eval_every_min,
            "train_deadline": train_deadline,
            "guide_lo": args.guide_lo, "record_steps": rec_steps, "top_m": args.top_m,
            "head_d": 256, "head_layers": 2, "max_delta": args.max_delta,
            "lr_head": args.lr_head, "lr_sigma_lora": args.lr_sigma_lora,
            "sigma_lora_r": args.sigma_lora_r, "sigma_lora_alpha": 2.0 * args.sigma_lora_r,
            "sigma_start_layer": args.sigma_start_layer,
            "ppo_epochs": args.ppo_epochs, "head_mb": 4 if args.smoke else 16,
            "sigma_mb": 2 if args.smoke else 4, "sigma_ga": 2 if args.smoke else 4,
            "clip_eps": args.clip_eps, "kl_beta": args.kl_beta, "max_seq_len": args.max_seq_len,
            "max_trans": 4 if args.smoke else args.max_trans,
            "max_trans_sigma": 2 if args.smoke else args.max_trans_sigma,
        }
        sp = out_dir / f"spec_{arm}.json"
        jdump(spec, sp)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(g) for g in arm_gpus))
        lf = open(logs_dir / f"{arm}.log", "a")
        if len(arm_gpus) > 1:
            port = 29511 + ai * 17
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={len(arm_gpus)}", f"--master_port={port}",
                   "-m", "ebcdlm.elbo_rl", "worker-arm", str(sp)]
        else:
            cmd = [sys.executable, "-m", "ebcdlm.elbo_rl", "worker-arm", str(sp)]
        p = subprocess.Popen(cmd, cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((arm, arm_gpus, p, lf))
        log(f"[orchestrator] launched {arm} on GPUs {arm_gpus} (pid={p.pid})")

    jdump({"arms": arms, "gpus": gpu_list, "gpus_per_arm": gpus_per_arm, "t0": t0, "hours": args.hours},
          out_dir / "config.json")
    write_report(out_dir, arms, t0, args.hours)

    while any(p.poll() is None for _, _, p, _ in procs):
        time.sleep(10 if args.smoke else 60)
        write_report(out_dir, arms, t0, args.hours)

    codes = {}
    for arm, _, p, lf in procs:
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
    r.add_argument("--run-name", type=str, default=os.environ.get("ELBO_RUN", "elbo_rl"))
    r.add_argument("--hours", type=float, default=4.0)
    r.add_argument("--arms", type=str, default=",".join(ELBO_ARMS))
    r.add_argument("--d2-dir", type=Path, default=V.D2_DIR)
    r.add_argument("--model-path", type=str, default=V.MODEL_PATH)
    r.add_argument("--steps", type=int, default=C2.STEPS)
    r.add_argument("--prompts-per-step", type=int, default=8, help="global prompts/step (4 per GPU on 2 GPUs)")
    r.add_argument("--k", type=int, default=8, help="samples per prompt (4x8 = 32 trajs/GPU)")
    r.add_argument("--max-steps", type=int, default=500)
    r.add_argument("--rollout-cap", type=int, default=1536)
    r.add_argument("--eval-cap", type=int, default=2048)
    r.add_argument("--eval-bs", type=int, default=32)
    r.add_argument("--dev-per-level", type=int, default=40)
    r.add_argument("--n-math500", type=int, default=200)
    r.add_argument("--eval-every-steps", type=int, default=12)
    r.add_argument("--eval-every-min", type=float, default=65.0)
    r.add_argument("--guide-lo", type=int, default=12)
    r.add_argument("--top-m", type=int, default=128)
    r.add_argument("--max-delta", type=float, default=5.0)
    r.add_argument("--lr-head", type=float, default=1e-4)
    r.add_argument("--lr-sigma-lora", type=float, default=5e-5)
    r.add_argument("--sigma-lora-r", type=int, default=8)
    r.add_argument("--sigma-start-layer", type=int, default=14)
    r.add_argument("--ppo-epochs", type=int, default=2)
    r.add_argument("--clip-eps", type=float, default=0.2)
    r.add_argument("--kl-beta", type=float, default=0.04)
    r.add_argument("--max-seq-len", type=int, default=2048)
    r.add_argument("--max-trans", type=int, default=12)
    r.add_argument("--max-trans-sigma", type=int, default=8)
    r.add_argument("--seed", type=int, default=0)

    wb = sub.add_parser("worker-base")
    wb.add_argument("spec")
    wb.add_argument("rank", type=int)
    wb.add_argument("world", type=int)

    wa = sub.add_parser("worker-arm")
    wa.add_argument("spec")

    rp = sub.add_parser("report")
    rp.add_argument("--run-name", type=str, default=os.environ.get("ELBO_RUN", "elbo_rl"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "run":
        run_orchestrator(args)
    elif args.cmd == "worker-base":
        worker_ddim_base_shard(args.spec, args.rank, args.world)
    elif args.cmd == "worker-arm":
        worker_arm_ddp(args.spec)
    elif args.cmd == "report":
        out_dir = V.RUNS / args.run_name
        cfg = jload(out_dir / "config.json", {"arms": list(ELBO_ARMS), "t0": time.time(), "hours": 4.0})
        write_report(out_dir, cfg["arms"], cfg["t0"], cfg["hours"])
        print((out_dir / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
