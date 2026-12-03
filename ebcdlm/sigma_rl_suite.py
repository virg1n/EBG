"""36-Hour 4-GPU Multi-Idea Sigma-Specific RL Suite (all arms keep Sigma 3B 100% frozen).

Runs 3 distinct RL approaches in parallel with exact paired evaluation against DDIM-32 (w=3.0, tau=0.3):
  GPU 0     (36h)       renoise_rl   Per-token continuous partial re-noising + 8-step refinement
  GPUs 1,2  (36h, DDP)  z0_prior_rl  Block-conditional initial noise prior N(mu_phi, I) for DDIM-32
  GPU 3     (14h)       ebm_rest_em  Positive-only ReST-EM on OnManifoldEnergyHead (fixes adv < 0)

Usage:
    bash run_sigma_rl_suite.sh --smoke     # ~3 min end-to-end check of all 3 arms
    bash run_sigma_rl_suite.sh             # 36-hour 4-GPU suite
    touch runs/sigma_rl_suite/STOP         # graceful stop
"""
from __future__ import annotations

import argparse
import collections
import gc
import json
import math
import os
import random
import shutil
import subprocess
import sys
import time
from importlib import import_module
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
from .ebm import set_lora_enabled
from .elbo_rl import (
    OnManifoldDDIMEngine,
    _sync_item_count,
    load_train_prompts_l25,
)
from .guide import paired_ci
from .rl_models import (
    InitialNoisePolicy,
    OnManifoldEnergyHead,
    PartialRenoisePolicy,
    grpo_step_loss,
    renoise_grpo_loss,
    rest_em_token_loss,
)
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

SUITE_ARMS = ("renoise_rl", "z0_prior_rl", "ebm_rest_em")


# ------------------------------------------------------------------ Arm 1: Partial Re-Noising Engine
class PartialRenoiseEngine:
    """DDIM-32 block sampler with learned per-token continuous partial re-noising refinement."""

    def __init__(self, model, tok, *, steps: int = 32, block: int = 32, schedule: str = "log_snr",
                 w: float = 3.0, tau: float = 0.3, refine_steps: int = 8, refine_thresh: float = 0.25):
        self.smp = BlockSampler(model, tok, steps=steps, block=block, sampler="ddim",
                                schedule=schedule, check_finite=True)
        self.model = model
        self.tok = tok
        self.device = self.smp.device
        self.steps = int(steps)
        self.block = int(block)
        self.w = float(w)
        self.tau = float(tau)
        self.refine_steps = max(1, min(int(refine_steps), self.steps - 1))
        self.refine_thresh = float(refine_thresh)
        self._want_h = False
        self._h = None
        self._hook = model.encoder.register_forward_hook(self._grab_h, with_kwargs=True)
        with torch.no_grad():
            self.e_rms = float(self.smp.E.float().pow(2).mean().sqrt().item())

    def close(self) -> None:
        self._hook.remove()

    def _grab_h(self, module, args, kwargs, out):
        if self._want_h and kwargs.get("cache_mode") == "read":
            self._h = out

    def _slice_cache(self, cache, idx_t: torch.Tensor):
        mod = import_module(type(self.model).__module__)
        sub = mod.KVCache(len(cache.keys))
        for li in range(len(cache.keys)):
            sub.keys[li] = cache.keys[li].index_select(0, idx_t)
            sub.values[li] = cache.values[li].index_select(0, idx_t)
        return sub

    @torch.no_grad()
    def rollout(self, prompt_ids_list: list[list[int]], seeds: list[int], *,
                policy: PartialRenoisePolicy | None = None, max_new_tokens: int = 1536,
                record: bool = False, max_trans_per_traj: int = 16, rng_seed: int = 0):
        smp, model, block, steps = self.smp, self.model, self.block, self.steps
        B = len(prompt_ids_list)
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
        gen_act = torch.Generator(device=self.device).manual_seed(rng_seed + 1009)

        i_mid = steps // 2
        i_late = max(0, steps - self.refine_steps)
        i_start = max(1, steps - self.refine_steps)
        row_blocks = 0
        refined_blocks = 0
        total_blocks = 0
        gate_vals = []

        for block_idx in range(num_blocks):
            cur = len(alive)
            block_pos = prompt_lengths[:, None] + block_idx * block + torch.arange(block, device=self.device)[None]
            z = smp._row_noise([seeds[i] for i in alive], block_idx)
            x_selfcond = None
            x_mid = x_late = x_last = None

            for i in range(steps + 1):
                gamma_t = smp.grid[i:i + 1]
                self._want_h = (i == steps) and (policy is not None)
                try:
                    logits, x_rec, cond_mean, _ = model._denoise_block(
                        z, gamma_t, cache, key_valid, block_pos, smp.E, x_selfcond, self.w
                    )
                    h_final = self._h
                finally:
                    self._want_h, self._h = False, None

                if i == i_mid:
                    x_mid = x_rec.detach().float()
                if i == i_late:
                    x_late = x_rec.detach().float()
                if i == steps - 1:
                    x_last = x_rec.detach().float()
                if i == steps:
                    token_ids = logits.argmax(dim=-1)
                    break

                x_selfcond = cond_mean.detach().float()
                alpha_sq_t = torch.sigmoid(-gamma_t)
                sigma_t = torch.sigmoid(gamma_t).sqrt()
                alpha_t = alpha_sq_t.sqrt()
                x64 = x_rec.double()
                eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
                if self.tau != 1.0:
                    eps = eps / self.tau
                    x64 = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
                gamma_s = smp.grid[i + 1:i + 2]
                alpha_s = torch.sigmoid(-gamma_s).sqrt()
                sigma_s = torch.sigmoid(gamma_s).sqrt()
                z = alpha_s * x64 + sigma_s * eps

            row_blocks += cur
            total_blocks += cur

            if policy is not None:
                # 4D trajectory geometry per token: [vel_late, vel_mid, entropy, -margin]
                if x_last is None:
                    x_last = smp.E[token_ids].float()
                if x_late is None:
                    x_late = x_last
                if x_mid is None:
                    x_mid = x_late
                vel_late = (x_last - x_late).norm(dim=-1)
                vel_mid = (x_late - x_mid).norm(dim=-1)
                lg_f = logits.float()
                logp_f = F.log_softmax(lg_f, dim=-1)
                ent = -(logp_f.exp() * logp_f).sum(dim=-1)
                top2 = lg_f.topk(min(2, lg_f.shape[-1]), dim=-1).values
                neg_margin = -(top2[..., 0] - top2[..., 1]) if top2.shape[-1] == 2 else torch.zeros_like(ent)
                geom = torch.stack([vel_late, vel_mid, ent, neg_margin], dim=-1).clamp(-20.0, 20.0)
                blk_t = torch.full((cur,), block_idx, dtype=torch.long, device=self.device)

                mu, std = policy(h_final, geom, blk_t)
                if record:
                    noise_a = torch.randn(mu.shape, device=self.device, dtype=mu.dtype, generator=gen_act)
                    action = mu + std * noise_a
                    old_logp = (-0.5 * ((action - mu).pow(2) / std.pow(2)
                                        + 2.0 * std.log() + math.log(2.0 * math.pi))).mean(dim=-1)
                else:
                    action = mu
                    old_logp = torch.zeros(cur, device=self.device)
                m = torch.sigmoid(action)
                gate_vals.append(float(m.mean().item()))

                if record and max_trans_per_traj > 0:
                    h_c = h_final.detach().to(torch.bfloat16).cpu()
                    g_c = geom.detach().half().cpu()
                    a_c = action.detach().half().cpu()
                    lp_c = old_logp.detach().float().cpu()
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
                            "h_final": h_c[r_idx], "geom": g_c[r_idx],
                            "action": a_c[r_idx], "old_logp": lp_c[r_idx], "blk": block_idx,
                        }

                # Continuous partial re-noising + 8-step RePaint-style refinement for triggered rows
                ref_idx = [r_idx for r_idx in range(cur) if m[r_idx].max().item() > self.refine_thresh]
                if ref_idx:
                    refined_blocks += len(ref_idx)
                    idx_t = torch.tensor(ref_idx, device=self.device, dtype=torch.long)
                    cache_sub = self._slice_cache(cache, idx_t)
                    kv_sub = key_valid.index_select(0, idx_t)
                    bpos_sub = block_pos.index_select(0, idx_t)
                    x0 = smp.E[token_ids.index_select(0, idx_t)].float()
                    m_sub = m.index_select(0, idx_t).unsqueeze(-1).float()         # [R, block, 1]

                    # Deterministic per-(seed, block) re-noising noise
                    xi_list, eps_list = [], []
                    for r_idx in ref_idx:
                        g_ref = torch.Generator(device=self.device)
                        g_ref.manual_seed((int(seeds[alive[r_idx]]) * 1000003 + block_idx * 7919 + 99991) % (2 ** 63 - 1))
                        xi_list.append(torch.randn(block, smp.ed, device=self.device, dtype=torch.float32, generator=g_ref))
                        eps_list.append(torch.randn(block, smp.ed, device=self.device, dtype=torch.float32, generator=g_ref))
                    xi = torch.stack(xi_list, dim=0)
                    eps_init = torch.stack(eps_list, dim=0)

                    gamma_start = smp.grid[i_start:i_start + 1]
                    alpha_start = torch.sigmoid(-gamma_start).sqrt()
                    sigma_start = torch.sigmoid(gamma_start).sqrt()
                    x0_pert = (1.0 - m_sub.pow(2)).clamp_min(0.0).sqrt() * x0 + m_sub * self.e_rms * xi
                    z_ref = alpha_start * x0_pert.double() + sigma_start * eps_init.double()
                    x_sc = x0.clone()

                    for i in range(i_start, steps + 1):
                        gamma_t = smp.grid[i:i + 1]
                        logits_r, x_rec_r, cond_mean_r, _ = model._denoise_block(
                            z_ref, gamma_t, cache_sub, kv_sub, bpos_sub, smp.E, x_sc, self.w
                        )
                        if i == steps:
                            token_ids[idx_t] = logits_r.argmax(dim=-1)
                            break
                        x_eff_r = (1.0 - m_sub) * x0 + m_sub * x_rec_r.float()
                        x_sc = ((1.0 - m_sub) * x0 + m_sub * cond_mean_r.float()).detach()
                        alpha_sq_t = torch.sigmoid(-gamma_t)
                        sigma_t = torch.sigmoid(gamma_t).sqrt()
                        alpha_t = alpha_sq_t.sqrt()
                        x64_r = x_eff_r.double()
                        eps_r = (z_ref - alpha_t * x64_r) / sigma_t.clamp(min=1e-8)
                        if self.tau != 1.0:
                            eps_r = eps_r / self.tau
                            x64_r = (z_ref - sigma_t * eps_r) / alpha_t.clamp(min=1e-8)
                        gamma_s = smp.grid[i + 1:i + 2]
                        alpha_s = torch.sigmoid(-gamma_s).sqrt()
                        sigma_s = torch.sigmoid(gamma_s).sqrt()
                        z_ref = alpha_s * x64_r + sigma_s * eps_r

            # Commit block tokens + drop EOS rows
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
        return rows, {
            "row_blocks": row_blocks,
            "refine_frac": float(refined_blocks / max(1, total_blocks)),
            "mean_gate": float(np.mean(gate_vals)) if gate_vals else 0.0,
        }


def update_renoise_grpo(policy: PartialRenoisePolicy, opt: torch.optim.Optimizer,
                        rows: list[dict], advs: list[float], device: torch.device,
                        *, ppo_epochs: int = 2, minibatch: int = 32,
                        clip_eps: float = 0.2, kl_beta: float = 0.03,
                        compute_pen: float = 0.005) -> dict:
    items = [(tr, float(adv)) for row, adv in zip(rows, advs) if abs(adv) >= 1e-6 for tr in row["transitions"]]
    if not items:
        return {"updated": False, "n_trans": 0}

    policy.train()
    stat_accum = collections.defaultdict(list)
    rng = random.Random(len(items) + 41)

    for _ in range(ppo_epochs):
        rng.shuffle(items)
        for s in range(0, len(items), minibatch):
            bt = items[s:s + minibatch]
            h = torch.stack([x[0]["h_final"] for x in bt]).to(device, dtype=torch.float32)
            g = torch.stack([x[0]["geom"] for x in bt]).to(device, dtype=torch.float32)
            a = torch.stack([x[0]["action"] for x in bt]).to(device, dtype=torch.float32)
            olp = torch.stack([x[0]["old_logp"] for x in bt]).to(device, dtype=torch.float32)
            blk = torch.tensor([x[0]["blk"] for x in bt], dtype=torch.long, device=device)
            adv = torch.tensor([x[1] for x in bt], dtype=torch.float32, device=device)

            mu, std = policy(h, g, blk)
            loss, st = renoise_grpo_loss(
                mu, std, a, olp, adv, init_mu=policy.init_mu, init_std=policy.init_std,
                clip_eps=clip_eps, kl_beta=kl_beta, compute_pen=compute_pen,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0).item())
            opt.step()
            for k, v in st.items():
                stat_accum[k].append(v)
            stat_accum["grad_norm"].append(gnorm)

    policy.eval()
    return {"updated": True, "n_trans": len(items), **{k: float(np.mean(v)) for k, v in stat_accum.items()}}


# ------------------------------------------------------------------ Arm 2: Initial-Noise Prior Engine
class InitialNoiseEngine:
    """DDIM-32 block sampler driven by a learned block-conditional initial-noise prior N(mu_phi, I)."""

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
        self._want_write = False
        self._write_h = None
        self._hook = model.encoder.register_forward_hook(self._grab_write, with_kwargs=True)

    def close(self) -> None:
        self._hook.remove()

    def _grab_write(self, module, args, kwargs, out):
        if self._want_write and kwargs.get("cache_mode") == "write":
            self._write_h = out

    def _tail_h(self, h_enc: torch.Tensor, kv: torch.Tensor):
        """Extracts trailing `block` positions (left-padded with 0 / False if prompt < block)."""
        B, L, H = h_enc.shape
        T = self.block
        if L >= T:
            return h_enc[:, -T:].detach(), kv[:, -T:]
        pad_n = T - L
        h_pad = torch.zeros((B, pad_n, H), device=h_enc.device, dtype=h_enc.dtype)
        m_pad = torch.zeros((B, pad_n), device=kv.device, dtype=torch.bool)
        return torch.cat([h_pad, h_enc.detach()], dim=1), torch.cat([m_pad, kv], dim=1)

    @torch.no_grad()
    def rollout(self, prompt_ids_list: list[list[int]], seeds: list[int], *,
                policy: InitialNoisePolicy | None = None, max_new_tokens: int = 1536,
                record: bool = False, max_trans_per_traj: int = 16, rng_seed: int = 0):
        smp, model, block, steps = self.smp, self.model, self.block, self.steps
        B = len(prompt_ids_list)
        set_lora_enabled(model.encoder, False)

        self._want_write = (policy is not None)
        try:
            cache, key_valid, prompt_lengths, ctx_len = smp._encode_prompts(prompt_ids_list)
            h_write = self._write_h
        finally:
            self._want_write, self._write_h = False, None

        if policy is not None:
            h_prev, h_mask = self._tail_h(h_write, key_valid)
        else:
            h_prev = h_mask = None

        num_blocks = math.ceil(max_new_tokens / block)
        alive = list(range(B))
        out_toks: list[list[int]] = [[] for _ in range(B)]
        done = [False] * B
        nblk = [0] * B
        reservoir: list[list[dict]] = [[] for _ in range(B)]
        seen_trans = [0] * B
        rng = random.Random(rng_seed)
        row_blocks = 0

        for block_idx in range(num_blocks):
            cur = len(alive)
            block_pos = prompt_lengths[:, None] + block_idx * block + torch.arange(block, device=self.device)[None]
            eps_0 = smp._row_noise([seeds[i] for i in alive], block_idx)

            if policy is not None:
                blk_t = torch.full((cur,), block_idx, dtype=torch.long, device=self.device)
                mu_phi = policy(h_prev, h_mask, blk_t)
                z = mu_phi.double() + eps_0
                if record and max_trans_per_traj > 0:
                    hp_c = h_prev.detach().to(torch.bfloat16).cpu()
                    hm_c = h_mask.detach().cpu()
                    z_c = z.detach().half().cpu()
                    mu_c = mu_phi.detach().half().cpu()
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
                            "h_prev": hp_c[r_idx], "h_mask": hm_c[r_idx],
                            "eps_tilde": z_c[r_idx], "u_old": mu_c[r_idx], "blk": block_idx,
                        }
            else:
                z = eps_0

            # 100% untouched DDIM-32 loop
            x_selfcond = None
            for i in range(steps + 1):
                gamma_t = smp.grid[i:i + 1]
                logits, x_rec, cond_mean, _ = model._denoise_block(
                    z, gamma_t, cache, key_valid, block_pos, smp.E, x_selfcond, self.w
                )
                if i == steps:
                    token_ids = logits.argmax(dim=-1)
                    break
                x_selfcond = cond_mean.detach().float()
                alpha_sq_t = torch.sigmoid(-gamma_t)
                sigma_t = torch.sigmoid(gamma_t).sqrt()
                alpha_t = alpha_sq_t.sqrt()
                x64 = x_rec.double()
                eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
                if self.tau != 1.0:
                    eps = eps / self.tau
                    x64 = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
                gamma_s = smp.grid[i + 1:i + 2]
                alpha_s = torch.sigmoid(-gamma_s).sqrt()
                sigma_s = torch.sigmoid(gamma_s).sqrt()
                z = alpha_s * x64 + sigma_s * eps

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
            self._want_write = (policy is not None)
            try:
                model._encode_clean(token_ids, ctx_len, block_pos, key_valid, cache)
                h_clean = self._write_h
            finally:
                self._want_write, self._write_h = False, None
            if policy is not None:
                h_prev = h_clean.detach()
                h_mask = torch.ones((len(alive), block), dtype=torch.bool, device=self.device)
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


def update_z0_prior_grpo(ddp_policy, raw_policy: InitialNoisePolicy, opt: torch.optim.Optimizer,
                         rows: list[dict], advs: list[float], device: torch.device, world: int,
                         *, ppo_epochs: int = 2, minibatch: int = 32,
                         clip_eps: float = 0.2, kl_beta: float = 0.03) -> dict:
    """Deadlock-free 2-GPU DDP GRPO update for `z0_prior_rl`."""
    items = [(tr, float(adv)) for row, adv in zip(rows, advs) if abs(adv) >= 1e-6 for tr in row["transitions"]]
    total_n, max_n = _sync_item_count(len(items), world)
    if total_n == 0:
        return {"updated": False, "n_trans": 0}

    if not items:
        fallback = [tr for row in rows for tr in row["transitions"]]
        if not fallback:
            return {"updated": False, "n_trans": 0}
        items = [(fallback[i % len(fallback)], 0.0) for i in range(max(1, max_n))]
    elif len(items) < max_n:
        items = items + [items[i % len(items)] for i in range(max_n - len(items))]

    ddp_policy.train()
    stat_accum = collections.defaultdict(list)
    rng = random.Random(total_n + 59)
    n_batches = math.ceil(max_n / minibatch)

    for _ in range(ppo_epochs):
        rng.shuffle(items)
        for bi in range(n_batches):
            bt = items[bi * minibatch:(bi + 1) * minibatch]
            hp = torch.stack([x[0]["h_prev"] for x in bt]).to(device, dtype=torch.float32)
            hm = torch.stack([x[0]["h_mask"] for x in bt]).to(device, dtype=torch.bool)
            et = torch.stack([x[0]["eps_tilde"] for x in bt]).to(device, dtype=torch.float32)
            uo = torch.stack([x[0]["u_old"] for x in bt]).to(device, dtype=torch.float32)
            blk = torch.tensor([x[0]["blk"] for x in bt], dtype=torch.long, device=device)
            adv = torch.tensor([x[1] for x in bt], dtype=torch.float32, device=device)

            mu_new = ddp_policy(hp, hm, blk)
            loss, st = grpo_step_loss(mu_new, uo, et, adv, clip_eps=clip_eps, kl_beta=kl_beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(raw_policy.parameters(), 1.0).item())
            opt.step()
            for k, v in st.items():
                stat_accum[k].append(v)
            stat_accum["grad_norm"].append(gnorm)

    raw_policy.eval()
    return {"updated": True, "n_trans": total_n, **{k: float(np.mean(v)) for k, v in stat_accum.items()}}


# ------------------------------------------------------------------ Arm 3: Positive-Only ReST-EM on OnManifoldEnergyHead
def compute_rest_em_weights(rewards: list[int], K: int) -> tuple[list[float], int]:
    """Positive-only difficulty-scaled weights on mixed prompts: winning gets (1 - p), losing gets 0."""
    weights = []
    n_mixed = 0
    for s in range(0, len(rewards), K):
        grp = rewards[s:s + K]
        n_pos = sum(grp)
        if 0 < n_pos < len(grp):
            n_mixed += 1
            p_win = n_pos / float(len(grp))
            w_pos = 1.0 - p_win
            weights.extend([w_pos if r == 1 else 0.0 for r in grp])
        else:
            weights.extend([-1.0] * len(grp))                       # mark non-mixed to skip
    return weights, n_mixed


def update_ebm_rest_em(head: OnManifoldEnergyHead, opt: torch.optim.Optimizer,
                       W_diff: torch.Tensor, rows: list[dict], pos_weights: list[float],
                       grid: torch.Tensor, device: torch.device,
                       *, epochs: int = 2, minibatch: int = 16, kl_beta: float = 0.05) -> dict:
    """Updates OnManifoldEnergyHead via positive-only ReST-EM NLL + all-state categorical KL."""
    items = [(tr, float(w)) for row, w in zip(rows, pos_weights) if w >= 0.0 for tr in row["transitions"]]
    if not items or all(w <= 0.0 for _, w in items):
        return {"updated": False, "n_trans": 0}

    head.train()
    stat_accum = collections.defaultdict(list)
    rng = random.Random(len(items) + 73)

    for _ in range(epochs):
        rng.shuffle(items)
        for s in range(0, len(items), minibatch):
            bt = items[s:s + minibatch]
            h = torch.stack([x[0]["h"] for x in bt]).to(device, dtype=torch.float32)
            xr = torch.stack([x[0]["x_rec"] for x in bt]).to(device, dtype=torch.float32)
            zt = torch.stack([x[0]["z_t"] for x in bt]).to(device, dtype=torch.float32)
            c_ids = torch.stack([x[0]["cand_ids"] for x in bt]).to(device, dtype=torch.long)
            c_base = torch.stack([x[0]["cand_base"] for x in bt]).to(device, dtype=torch.float32)
            t_pos = torch.stack([x[0]["target_pos"] for x in bt]).to(device, dtype=torch.long)
            st_idx = torch.tensor([x[0]["step"] for x in bt], dtype=torch.long, device=device)
            blk = torch.tensor([x[0]["blk"] for x in bt], dtype=torch.long, device=device)
            pw = torch.tensor([x[1] for x in bt], dtype=torch.float32, device=device)
            gamma = grid[st_idx].float()

            cand_delta = head.cand_delta_logits(h, xr, zt, gamma, blk, W_diff, c_ids)
            cand_new = c_base + cand_delta
            loss, st = rest_em_token_loss(cand_new, c_base, t_pos, pw, kl_beta=kl_beta)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gnorm = float(torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0).item())
            opt.step()
            for k, v in st.items():
                stat_accum[k].append(v)
            stat_accum["grad_norm"].append(gnorm)

    head.eval()
    return {"updated": True, "n_trans": len(items), **{k: float(np.mean(v)) for k, v in stat_accum.items()}}


# ------------------------------------------------------------------ Unified Evaluation
def evaluate_suite_panel(engine, prompts: list[dict], add_bos: bool, *, arm: str,
                         policy_or_head=None, eval_bs: int = 32, max_new_tokens: int = 2048,
                         seed_offset: int = 90000, guide_lo: int = 12,
                         base_rewards: dict[str, int] | None = None,
                         rank: int = 0, world: int = 1, n_boot: int = 1000) -> dict:
    """Evaluates any of the 3 suite arms on `prompts` (single-GPU or sharded 2-GPU DDP)."""
    t0 = time.time()
    mine = prompts[rank::world]
    p_ids = [encode(engine.tok, D.user_text(r), add_bos) for r in mine]
    seeds = [noise_seed(r["uid"], seed_offset) for r in mine]
    local_uid = {}
    local_lens, local_fin, local_box = [], [], []
    local_ref = []

    for s in range(0, len(mine), eval_bs):
        bt_r = mine[s:s + eval_bs]
        if arm == "renoise_rl":
            rows, rstats = engine.rollout(
                p_ids[s:s + eval_bs], seeds[s:s + eval_bs], policy=policy_or_head,
                max_new_tokens=max_new_tokens, record=False,
            )
            local_ref.append(rstats.get("refine_frac", 0.0))
        elif arm == "z0_prior_rl":
            rows, _ = engine.rollout(
                p_ids[s:s + eval_bs], seeds[s:s + eval_bs], policy=policy_or_head,
                max_new_tokens=max_new_tokens, record=False,
            )
        else:
            rows, _ = engine.rollout(
                p_ids[s:s + eval_bs], seeds[s:s + eval_bs], arm="ebm_logit_grpo", head=policy_or_head,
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
        "refine_frac": float(np.mean(local_ref)) if local_ref else 0.0,
        "secs": time.time() - t0, "per_uid": per_uid,
    }


# ------------------------------------------------------------------ Arm Worker
def worker_arm(spec_file: str) -> None:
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
        log(f"[{arm}] starting (world={world}, budget={spec['arm_hours']:.1f}h)")
    model, tok = load_model(spec["model_path"], device)
    with torch.no_grad():
        g0, g1 = model.gamma_bounds()
        g_lo, g_hi = float(min(g0, g1)), float(max(g0, g1))
        H, D_emb = int(model.config.hidden_size), int(model.config.embed_dim)
        W_diff = model.diffusion_head.weight
        out_dim = int(W_diff.shape[1])

    ddp_mod = None
    if arm == "renoise_rl":
        engine = PartialRenoiseEngine(
            model, tok, steps=spec["steps"], block=C2.BLOCK, w=spec["w"], tau=spec["tau"],
            refine_steps=spec["refine_steps"], refine_thresh=spec["refine_thresh"],
        )
        raw_mod = PartialRenoisePolicy(
            H, geom_dim=4, d=spec["head_d"], layers=spec["head_layers"], block=C2.BLOCK,
            init_mu=spec["init_mu"], init_std=spec["init_std"],
        ).to(device)
        opt = torch.optim.AdamW(raw_mod.parameters(), lr=spec["lr_renoise"], weight_decay=0.01)
    elif arm == "z0_prior_rl":
        engine = InitialNoiseEngine(model, tok, steps=spec["steps"], block=C2.BLOCK, w=spec["w"], tau=spec["tau"])
        raw_mod = InitialNoisePolicy(
            H, D_emb, d=spec["head_d"], layers=spec["head_layers"], block=C2.BLOCK, max_mu=spec["max_mu"],
        ).to(device)
        ddp_mod = torch.nn.parallel.DistributedDataParallel(
            raw_mod, device_ids=[local] if device.type == "cuda" else None, find_unused_parameters=False
        ) if world > 1 else raw_mod
        opt = torch.optim.AdamW(raw_mod.parameters(), lr=spec["lr_z0"], weight_decay=0.01)
    elif arm == "ebm_rest_em":
        engine = OnManifoldDDIMEngine(model, tok, steps=spec["steps"], block=C2.BLOCK, w=spec["w"], tau=spec["tau"])
        raw_mod = OnManifoldEnergyHead(
            H, out_dim, D_emb, d=spec["head_d"], layers=spec["head_layers"],
            block=C2.BLOCK, g_lo=g_lo, g_hi=g_hi, max_delta=spec["max_delta"],
        ).to(device)
        opt = torch.optim.AdamW(raw_mod.parameters(), lr=spec["lr_rest"], weight_decay=0.01)
    else:
        raise ValueError(f"unknown arm: {arm}")

    trainable_m = sum(p.numel() for p in raw_mod.parameters()) / 1e6
    if rank == 0:
        log(f"[{arm}] trainable params: {trainable_m:.2f}M")

    def save_ckpt(name: str, step_idx: int, dev_acc: float) -> None:
        if rank != 0:
            return
        sd = {k: v.detach().cpu().float() for k, v in raw_mod.state_dict().items()}
        p = arm_dir / f"{name}.pt"
        tmp = arm_dir / f"{name}.pt.tmp"
        torch.save({"arm": arm, "step": step_idx, "dev_acc": dev_acc, "cfg": raw_mod.cfg, "state": sd}, tmp)
        os.replace(tmp, p)

    def load_ckpt(path: Path) -> int:
        ck = torch.load(path, map_location="cpu")
        raw_mod.load_state_dict({k: v.float() for k, v in ck["state"].items()})
        return int(ck.get("step", 0))

    def set_phase(phase: str, extra: str = "") -> None:
        if rank == 0:
            jdump({"arm": arm, "phase": phase, "step": step, "ts": time.time(), "extra": extra},
                  arm_dir / "phase.json")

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

    P_global = spec["prompts_per_step"]
    K = spec["k"]
    step = start_step
    last_eval_t = time.time()
    rec_steps = tuple(spec["record_steps"])

    try:
        set_phase("train")
        while step < spec["max_steps"]:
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
                    seeds_list.append(noise_seed(f"{r['uid']}|s{step}", ki))
                    golds_list.append(r["gold"])

            if arm == "renoise_rl":
                rows_out, rstats = engine.rollout(
                    p_ids_list, seeds_list, policy=raw_mod, max_new_tokens=spec["rollout_cap"],
                    record=True, max_trans_per_traj=spec["max_trans"], rng_seed=spec["seed"] + step * 131,
                )
            elif arm == "z0_prior_rl":
                rows_out, rstats = engine.rollout(
                    p_ids_list, seeds_list, policy=raw_mod, max_new_tokens=spec["rollout_cap"],
                    record=True, max_trans_per_traj=spec["max_trans"], rng_seed=spec["seed"] + step * 131 + rank,
                )
            else:
                rows_out, rstats = engine.rollout(
                    p_ids_list, seeds_list, arm="ebm_logit_grpo", head=raw_mod,
                    max_new_tokens=spec["rollout_cap"], guide_lo=spec["guide_lo"],
                    record_steps=rec_steps, top_m=spec["top_m"], record=True,
                    max_trans_per_traj=spec["max_trans"], rng_seed=spec["seed"] + step * 131,
                )
            t_roll = time.time() - t0
            rewards = [int(reward_of(o["text"], g)["reward"]) for o, g in zip(rows_out, golds_list)]

            t1 = time.time()
            if arm == "renoise_rl":
                advs, n_mixed_local = compute_group_advantages(rewards, K)
                ustats = update_renoise_grpo(
                    raw_mod, opt, rows_out, advs, device, ppo_epochs=spec["ppo_epochs"],
                    minibatch=spec["head_mb"], clip_eps=spec["clip_eps"],
                    kl_beta=spec["kl_beta_renoise"], compute_pen=spec["compute_pen"],
                )
            elif arm == "z0_prior_rl":
                advs, n_mixed_local = compute_group_advantages(rewards, K)
                ustats = update_z0_prior_grpo(
                    ddp_mod, raw_mod, opt, rows_out, advs, device, world,
                    ppo_epochs=spec["ppo_epochs"], minibatch=spec["head_mb"],
                    clip_eps=spec["clip_eps"], kl_beta=spec["kl_beta_z0"],
                )
            else:
                weights, n_mixed_local = compute_rest_em_weights(rewards, K)
                ustats = update_ebm_rest_em(
                    raw_mod, opt, W_diff, rows_out, weights, engine.smp.grid, device,
                    epochs=spec["ppo_epochs"], minibatch=spec["rest_mb"], kl_beta=spec["kl_beta_rest"],
                )
            t_upd = time.time() - t1
            step += 1

            all_rew = [r for rs in gather_list(rewards, world) for r in rs]
            all_mix = sum(gather_list(n_mixed_local, world))
            all_fin = [int(o["finished"]) for os_ in gather_list([{"finished": o["finished"]} for o in rows_out], world) for o in os_]
            all_len = [l for ls in gather_list([len(o["tokens"]) for o in rows_out], world) for l in ls]
            if rank == 0:
                rec = {
                    "arm": arm, "step": step, "trajs": step * P_global * K,
                    "reward": float(np.mean(all_rew)), "mixed_prompts": int(all_mix), "total_prompts": P_global,
                    "finished": float(np.mean(all_fin)), "mean_len": float(np.mean(all_len)),
                    "refine_frac": float(rstats.get("refine_frac", 0.0)),
                    "t_roll": t_roll, "t_upd": t_upd, "trainable_m": trainable_m, **ustats,
                }
                append_jsonl(arm_dir / "metrics.jsonl", rec)
                save_ckpt("last", step, best_dev_acc)
                extra_s = f" ref={rec['refine_frac']:.2f} gate={rec.get('mean_gate', float('nan')):.3f}" if arm == "renoise_rl" else ""
                log(f"[{arm}] step {step} (trajs={rec['trajs']}) | rew={rec['reward']:.3f} mixed={all_mix}/{P_global} "
                    f"kl={rec.get('kl', float('nan')):.4f}{extra_s} roll={t_roll:.0f}s upd={t_upd:.0f}s")

            due_local = (step % spec["eval_every_steps"] == 0) or (time.time() - last_eval_t >= spec["eval_every_min"] * 60)
            do_eval = any(gather_list(due_local, world)) and not any(gather_list(stop_file.exists(), world))
            if do_eval and not any(gather_list(time.time() >= spec["train_deadline"], world)):
                set_phase("eval_dev", f"step {step}")
                ev = evaluate_suite_panel(
                    engine, dev_rows, spec["add_bos"], arm=arm, policy_or_head=raw_mod,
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
                set_phase("train")
                barrier()

            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Final paired evaluation on BOTH dev_120 and math500_200 using best.pt (fallback last.pt)
        if not any(gather_list(stop_file.exists(), world)):
            set_phase("eval_final", f"step {step}")
            barrier()
            use_p = (arm_dir / "best.pt") if (arm_dir / "best.pt").exists() else (arm_dir / "last.pt")
            used_step = load_ckpt(use_p) if use_p.exists() else step
            barrier()
            ev_dev = evaluate_suite_panel(
                engine, dev_rows, spec["add_bos"], arm=arm, policy_or_head=raw_mod,
                eval_bs=spec["eval_bs"], max_new_tokens=spec["eval_cap"], seed_offset=90000,
                guide_lo=spec["guide_lo"], base_rewards=base_dev,
                rank=rank, world=world, n_boot=200 if spec.get("smoke") else 2000,
            )
            ev_m5 = evaluate_suite_panel(
                engine, m500_rows, spec["add_bos"], arm=arm, policy_or_head=raw_mod,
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
            set_phase("done", f"step {step}")
            barrier()
        else:
            set_phase("stopped", f"step {step}")
    finally:
        engine.close()
        gc.collect()
        if dist.is_available() and dist.is_initialized():
            dist.destroy_process_group()


# ------------------------------------------------------------------ Report Writer
def _atomic_write(path: Path, text: str) -> None:
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def write_report(out_dir: Path, arms: list[str], arm_specs: dict[str, dict], t0: float,
                 max_hours: float, proc_codes: dict[str, int | None] | None = None) -> None:
    base = jload(out_dir / "ddim_base.json", {})
    elapsed_h = (time.time() - t0) / 3600.0
    lines = [
        f"# 36-Hour Sigma-Specific RL Suite Report — {out_dir.name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {max_hours:.1f}h | "
        f"dir size: **{dir_mb(out_dir):.1f} MB**",
        "",
        "All 3 arms keep **Sigma 3B 100% frozen** and compare paired against `DDIM-32`.",
        "",
        "## 0. Phase 0 — Exact Paired `DDIM-32` Baseline",
        "",
        f"- recipe: `sampler=ddim`, `steps={base.get('steps', 32)}`, `w={base.get('w', 3.0)}`, "
        f"`tau={base.get('tau', 0.3)}`, `cap={base.get('eval_cap', 2048)}`",
        f"- held-out dev L3-L5 (`n={base.get('n_dev', 0)}`): **acc = {100 * base.get('dev_acc', float('nan')):.2f}%**",
        f"- MATH-500 (`n={base.get('n_math500', 0)}`): **acc = {100 * base.get('math500_acc', float('nan')):.2f}%**",
        "",
        "## 1. Side-by-Side Comparison Across All 3 Arms",
        "",
        "| arm | state | GPUs (left) | steps | trajs | train rew (1st→last 10) | KL | extra | best dev acc | Δ dev vs DDIM [95% CI] | final MATH-500 | Δ MATH-500 vs DDIM [95% CI] | wins/losses |",
        "|---|---|---|---:|---:|---|---:|---|---:|---|---:|---|---:|",
    ]
    arm_data = {}
    status_lines = [
        f"# STATUS {out_dir.name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {max_hours:.1f}h | disk {dir_mb(out_dir):.1f} MB",
        "",
    ]
    for arm in arms:
        ad = out_dir / f"arm_{arm}"
        ms = read_jsonl_list(ad / "metrics.jsonl")
        es = read_jsonl_list(ad / "eval.jsonl")
        ph = jload(ad / "phase.json", {})
        arm_data[arm] = (ms, es)
        sp = arm_specs.get(arm, {})
        arm_h = float(sp.get("arm_hours", 0))
        left_h = max(0.0, arm_h - elapsed_h)
        code = (proc_codes or {}).get(arm)
        if code is not None:
            state_s = f"done (exit {code})" if code == 0 else f"FAILED ({code})"
            left_s = "0.0h"
        else:
            state_s = ph.get("phase", "starting")
            left_s = f"{left_h:.1f}h"
        gpu_s = f"{sp.get('gpus', '?')} ({left_s})"
        st_n = ms[-1]["step"] if ms else 0
        tr_n = ms[-1]["trajs"] if ms else 0
        if ms:
            r_first = float(np.mean([m["reward"] for m in ms[:10]]))
            r_last = float(np.mean([m["reward"] for m in ms[-10:]]))
            rew_s = f"{100 * r_first:.1f}% → {100 * r_last:.1f}%"
        else:
            rew_s = "—"
        kls = [m["kl"] for m in ms[-5:] if "kl" in m and m["kl"] == m["kl"]]
        kl_s = f"{np.mean(kls):.4f}" if kls else "—"
        if arm == "renoise_rl" and ms:
            extra_s = f"gate={ms[-1].get('mean_gate', 0):.3f}, ref={ms[-1].get('refine_frac', 0):.2f}"
        elif arm == "ebm_rest_em" and ms:
            extra_s = f"pos={ms[-1].get('pos_frac', 0):.2f}"
        elif arm == "z0_prior_rl" and ms:
            extra_s = f"u_rms={ms[-1].get('u_rms', 0):.3f}"
        else:
            extra_s = "—"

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
        lines.append(f"| `{arm}` | {state_s} | {gpu_s} | {st_n} | {tr_n} | {rew_s} | {kl_s} | {extra_s} | {dev_s} | {d_s} | {m5_s} | {dm_s} | {wl_s} |")
        sec_per = float(np.mean([m.get("t_roll", 0) + m.get("t_upd", 0) for m in ms[-5:]])) if ms else 0.0
        status_lines.append(
            f"- `{arm}` [{state_s}]: step={st_n}, trajs={tr_n}, rew={rew_s}, "
            f"step_time={sec_per:.0f}s, evals={len(es)}, best_dev={dev_s}"
        )

    lines += ["", "## 2. Evaluation Trajectory (Held-Out Dev & Final MATH-500)", ""]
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

    lines += ["", "## 3. Recent Training Progress (Last 5 Steps per Arm)", ""]
    lines += ["| arm | step | trajs | train rew | mixed | KL | finished | len | roll+upd s |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for arm in arms:
        ms, _ = arm_data[arm]
        for m in ms[-5:]:
            lines.append(
                f"| `{arm}` | {m['step']} | {m['trajs']} | {100 * m['reward']:.1f}% | "
                f"{m['mixed_prompts']}/{m['total_prompts']} | {m.get('kl', float('nan')):.4f} | "
                f"{100 * m['finished']:.0f}% | {m['mean_len']:.0f} | "
                f"{m.get('t_roll', 0) + m.get('t_upd', 0):.0f}s |"
            )

    _atomic_write(out_dir / "report.md", "\n".join(lines) + "\n")
    _atomic_write(out_dir / "STATUS.md", "\n".join(status_lines) + "\n")


# ------------------------------------------------------------------ Orchestrator
def _assign_gpus(arms: list[str], gpu_list: list[str]) -> dict[str, list[str]]:
    if set(arms) == set(SUITE_ARMS) and len(gpu_list) >= 4:
        return {"renoise_rl": [gpu_list[0]], "z0_prior_rl": [gpu_list[1], gpu_list[2]], "ebm_rest_em": [gpu_list[3]]}
    # Fallback for fewer GPUs or subset
    out = {}
    for i, arm in enumerate(arms):
        out[arm] = [gpu_list[i % len(gpu_list)]]
    return out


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
    gpu_map = _assign_gpus(arms, gpu_list)
    t0 = time.time()

    # Phase 0: Reuse matching runs/elbo_rl/ddim_base.json if present (saves ~15 min), else compute once
    ddim_base_file = out_dir / "ddim_base.json"
    if not ddim_base_file.exists():
        cand = V.RUNS / "elbo_rl" / "ddim_base.json"
        if not args.smoke and cand.exists():
            c_obj = jload(cand, {})
            if (int(c_obj.get("steps", -1)) == int(args.steps)
                    and float(c_obj.get("w", -1)) == float(base_d2["w"])
                    and float(c_obj.get("tau", -1)) == float(base_d2["tau"])
                    and int(c_obj.get("eval_cap", -1)) == int(args.eval_cap)
                    and int(c_obj.get("n_dev", 0)) >= 3 * args.dev_per_level
                    and int(c_obj.get("n_math500", 0)) >= args.n_math500):
                shutil.copy2(cand, ddim_base_file)
                log(f"[phase 0] reused matching DDIM-32 baseline from {cand}")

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
        log(f"[phase 0] DDIM-32 baseline: dev={100 * np.mean(list(dev_map.values())):.2f}%, "
            f"math500={100 * np.mean(list(m5_map.values())):.2f}%")

    hours_map = {"renoise_rl": args.hours_renoise, "z0_prior_rl": args.hours_z0, "ebm_rest_em": args.hours_rest}
    rec_steps = [14, 20, 26, args.steps] if args.steps >= 28 else [max(1, args.steps // 2), args.steps]
    procs = []
    arm_specs = {}
    max_hours = 0.0

    for ai, arm in enumerate(arms):
        arm_gpus = gpu_map[arm]
        arm_h = 0.08 if args.smoke else float(hours_map[arm])
        max_hours = max(max_hours, arm_h)
        reserve_h = 0.03 if args.smoke else min(0.75, 0.20 * arm_h)
        train_deadline = t0 + max(0.03, arm_h - reserve_h) * 3600.0
        # Global prompts/step: 4 on 1-GPU arms (x K=8 = 32 trajs), 8 on 2-GPU z0_prior_rl (x K=8 = 64 trajs)
        p_step = max(len(arm_gpus), 2) if args.smoke else (args.prompts_per_gpu * len(arm_gpus))
        spec = {
            "arm": arm, "arm_dir": str(out_dir / f"arm_{arm}"), "stop_file": str(stop_file),
            "ddim_base_file": str(ddim_base_file), "model_path": args.model_path,
            "steps": args.steps, "w": base_d2["w"], "tau": base_d2["tau"], "add_bos": base_d2["add_bos"],
            "seed": args.seed, "smoke": args.smoke, "gpus": arm_gpus, "arm_hours": arm_h,
            "prompts_per_step": p_step, "k": 2 if args.smoke else args.k,
            "max_steps": 2 if args.smoke else args.max_steps,
            "rollout_cap": 128 if args.smoke else args.rollout_cap,
            "eval_cap": 128 if args.smoke else args.eval_cap,
            "eval_bs": 4 if args.smoke else args.eval_bs,
            "dev_per_level": args.dev_per_level, "n_math500": args.n_math500,
            "eval_every_steps": 1 if args.smoke else args.eval_every_steps,
            "eval_every_min": 10.0 if args.smoke else args.eval_every_min,
            "train_deadline": train_deadline,
            "head_d": 256, "head_layers": 2, "ppo_epochs": args.ppo_epochs,
            "head_mb": 4 if args.smoke else 32, "rest_mb": 4 if args.smoke else 16,
            "clip_eps": args.clip_eps, "max_trans": 4 if args.smoke else args.max_trans,
            # Arm 1 (renoise_rl)
            "refine_steps": 2 if args.smoke else args.refine_steps,
            "refine_thresh": 0.0 if args.smoke else args.refine_thresh,
            "init_mu": args.init_mu, "init_std": args.init_std, "lr_renoise": args.lr_renoise,
            "kl_beta_renoise": args.kl_beta_renoise, "compute_pen": args.compute_pen,
            # Arm 2 (z0_prior_rl)
            "max_mu": args.max_mu, "lr_z0": args.lr_z0, "kl_beta_z0": args.kl_beta_z0,
            # Arm 3 (ebm_rest_em)
            "guide_lo": args.guide_lo, "record_steps": rec_steps, "top_m": args.top_m,
            "max_delta": args.max_delta, "lr_rest": args.lr_rest, "kl_beta_rest": args.kl_beta_rest,
        }
        arm_specs[arm] = spec
        sp = out_dir / f"spec_{arm}.json"
        jdump(spec, sp)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(str(g) for g in arm_gpus))
        lf = open(logs_dir / f"{arm}.log", "a")
        if len(arm_gpus) > 1:
            port = 29531 + ai * 17
            cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone",
                   f"--nproc_per_node={len(arm_gpus)}", f"--master_port={port}",
                   "-m", "ebcdlm.sigma_rl_suite", "worker-arm", str(sp)]
        else:
            cmd = [sys.executable, "-m", "ebcdlm.sigma_rl_suite", "worker-arm", str(sp)]
        p = subprocess.Popen(cmd, cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((arm, p, lf))
        log(f"[orchestrator] launched {arm} on GPUs {arm_gpus} (budget={arm_h:.1f}h, pid={p.pid})")

    jdump({"arms": arms, "arm_specs": {k: {"gpus": v["gpus"], "arm_hours": v["arm_hours"]} for k, v in arm_specs.items()},
           "t0": t0, "max_hours": max_hours}, out_dir / "config.json")
    log(f"[orchestrator] live report: cat {out_dir / 'report.md'}")
    write_report(out_dir, arms, arm_specs, t0, max_hours)

    while any(p.poll() is None for _, p, _ in procs):
        time.sleep(10 if args.smoke else 30)
        proc_codes = {arm: p.poll() for arm, p, _ in procs}
        write_report(out_dir, arms, arm_specs, t0, max_hours, proc_codes=proc_codes)

    codes = {}
    for arm, p, lf in procs:
        codes[arm] = p.returncode
        lf.close()
    write_report(out_dir, arms, arm_specs, t0, max_hours, proc_codes=codes)
    log(f"[orchestrator] all arms exited: {codes}")
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"), flush=True)
    if any(c != 0 for c in codes.values()):
        raise SystemExit(f"Some arms failed: {codes}; see {logs_dir}")


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--run-name", type=str, default=os.environ.get("SUITE_RUN", "sigma_rl_suite"))
    r.add_argument("--arms", type=str, default=",".join(SUITE_ARMS))
    r.add_argument("--hours-renoise", type=float, default=36.0)
    r.add_argument("--hours-z0", type=float, default=36.0)
    r.add_argument("--hours-rest", type=float, default=14.0)
    r.add_argument("--d2-dir", type=Path, default=V.D2_DIR)
    r.add_argument("--model-path", type=str, default=V.MODEL_PATH)
    r.add_argument("--steps", type=int, default=C2.STEPS)
    r.add_argument("--prompts-per-gpu", type=int, default=4)
    r.add_argument("--k", type=int, default=8)
    r.add_argument("--max-steps", type=int, default=2000)
    r.add_argument("--rollout-cap", type=int, default=1536)
    r.add_argument("--eval-cap", type=int, default=2048)
    r.add_argument("--eval-bs", type=int, default=32)
    r.add_argument("--dev-per-level", type=int, default=40)
    r.add_argument("--n-math500", type=int, default=200)
    r.add_argument("--eval-every-steps", type=int, default=15)
    r.add_argument("--eval-every-min", type=float, default=120.0)
    r.add_argument("--ppo-epochs", type=int, default=2)
    r.add_argument("--clip-eps", type=float, default=0.2)
    r.add_argument("--max-trans", type=int, default=16)
    # Arm 1 (renoise_rl)
    r.add_argument("--refine-steps", type=int, default=8)
    r.add_argument("--refine-thresh", type=float, default=0.25)
    r.add_argument("--init-mu", type=float, default=-2.5)
    r.add_argument("--init-std", type=float, default=0.8)
    r.add_argument("--lr-renoise", type=float, default=2e-4)
    r.add_argument("--kl-beta-renoise", type=float, default=0.03)
    r.add_argument("--compute-pen", type=float, default=0.005)
    # Arm 2 (z0_prior_rl)
    r.add_argument("--max-mu", type=float, default=1.0)
    r.add_argument("--lr-z0", type=float, default=1e-4)
    r.add_argument("--kl-beta-z0", type=float, default=0.03)
    # Arm 3 (ebm_rest_em)
    r.add_argument("--guide-lo", type=int, default=12)
    r.add_argument("--top-m", type=int, default=128)
    r.add_argument("--max-delta", type=float, default=5.0)
    r.add_argument("--lr-rest", type=float, default=1e-4)
    r.add_argument("--kl-beta-rest", type=float, default=0.05)
    r.add_argument("--seed", type=int, default=0)

    wa = sub.add_parser("worker-arm")
    wa.add_argument("spec")

    rp = sub.add_parser("report")
    rp.add_argument("--run-name", type=str, default=os.environ.get("SUITE_RUN", "sigma_rl_suite"))
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "run":
        run_orchestrator(args)
    elif args.cmd == "worker-arm":
        worker_arm(args.spec)
    elif args.cmd == "report":
        out_dir = V.RUNS / args.run_name
        cfg = jload(out_dir / "config.json", {"arms": list(SUITE_ARMS), "arm_specs": {}, "t0": time.time(), "max_hours": 36.0})
        write_report(out_dir, cfg["arms"], cfg.get("arm_specs", {}), cfg["t0"], cfg["max_hours"])
        print((out_dir / "report.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
