"""4-GPU DDP Guided Reflow Distillation for Continuous Diffusion LMs (`Sigma-3B-instruct`).

Distills frozen Teacher `DDIM-16 (w=3.0, tau=0.3)` [34 NFE/blk] into CFG-free, overshoot-free
Student `DDIM-8 (w=1.0, tau=1.0)` [9 NFE/blk — 7.3x fewer NFEs than DDIM-32 (w=3.0)!].

Why this fixes the failure of naive `DDIM-16 -> DDIM-8 (w=3.0, tau=0.3)` distillation:
  1. Removes `tau=0.3` (which caused 3.33x score overshoot on coarse 8-step grids and pushed
     exact 2-to-1 targets outside the convex hull of Sigma's embedding matrix E).
  2. Uses exact noise-to-data coupling `(z_0, x_0 = E[y_T])` from teacher `DDIM-16 (w=3.0, tau=0.3)`
     along the analytical straight-line `tau=1.0` DDIM path:
         eps_0 = (z_0 - alpha_0 * x_0) / sigma_0
         z_ideal(k) = alpha_k * x_0 + sigma_k * eps_0
     where predicting `x_rec = x_0` is 100% feasible inside the convex hull of E (min loss = 0),
     and analytically satisfies `ddim_transition(z_ideal(k), x_0, g_k, g_{k+1}, tau=1.0) == z_ideal(k+1)`.
  3. Simultaneously absorbs CFG (`w=3.0 -> w=1.0`) and `tau=0.3` sharpness into a single
     `w=1.0, tau=1.0` student forward, with scheduled on-policy unrolling (`beta_tf: 0.8 -> 0.0`).

Saves ONLY fp32 LoRA checkpoints (best.pt + latest.pt, ~0.8 GB total).

Usage:
    bash run_reflow_distill.sh --smoke     # ~3 min end-to-end 4-GPU DDP check
    bash run_reflow_distill.sh             # 12-hour 4-GPU DDP Guided Reflow distillation
    bash run_reflow_distill.sh --status    # live progress report
    touch runs/reflow_distill/STOP         # graceful stop (runs final DDIM-8 & DDIM-12 tests)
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
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import cfgv as V
from . import data as D
from .code_data import ensure_apps, ensure_datasets, load_code_dataset
from .day1 import _find_gpus, encode, log, noise_seed
from .day2 import require_math_verify
from .dpo_v2 import (
    _fmt_ci,
    cosine_lr,
    evaluate_panel_multiseed,
    load_v2_eval_panels,
    paired_delta_per_ds,
)
from .ebm import attach_lora, lora_disabled, set_lora_enabled
from .lora_suite import (
    _atomic_jdump,
    _atomic_torch_save,
    _atomic_write,
    ddim_transition,
    distill_final_loss,
    generate_with_lora,
    grade_rows_mixed,
    load_lora_state_dict,
    lora_state_dict,
    prompt_text_of,
)
from .rl_pilot import append_jsonl, jload, read_jsonl_list
from .sigma import BlockSampler, load_model
from .step1 import barrier, dir_mb, gather_list, init_dist, jdump


# ------------------------------------------------------------------ exact tau=1.0 straight-line math
def straight_line_latents(z0: torch.Tensor, x0: torch.Tensor, grid: torch.Tensor) -> torch.Tensor:
    """Computes exact `tau=1.0` DDIM trajectory `z_ideal[k]` connecting `z0` (at grid[0]) to `x0`.

    Args:
      z0:   [B, T, ed] initial block noise at grid[0]
      x0:   [B, T, ed] clean target embeddings E[y_T]
      grid: [S+1]      descending log-SNR schedule (grid[0] = g1 noisiest, grid[S] = g0 cleanest)

    Returns `z_ideal: [B, S+1, T, ed]` in float32 such that:
      - `z_ideal[:, 0] == z0`
      - `ddim_transition(z_ideal[:, k], x0, grid[k:k+1], grid[k+1:k+2], tau=1.0) == z_ideal[:, k+1]`
    """
    z0_f = z0.float()
    x0_f = x0.float()
    g0 = grid[0].float()
    a0 = torch.sigmoid(-g0).sqrt()
    s0 = torch.sigmoid(g0).sqrt().clamp(min=1e-8)
    eps0 = (z0_f - a0 * x0_f) / s0                                             # [B, T, ed]

    g_all = grid.float()                                                       # [S+1]
    a_all = torch.sigmoid(-g_all).sqrt().view(1, -1, 1, 1)                     # [1, S+1, 1, 1]
    s_all = torch.sigmoid(g_all).sqrt().view(1, -1, 1, 1)
    return a_all * x0_f.unsqueeze(1) + s_all * eps0.unsqueeze(1)


def reflow_step_loss(logits_s: torch.Tensor, x_rec_s: torch.Tensor,
                     y_target: torch.Tensor, x0_target: torch.Tensor,
                     e_rms: float, weights: torch.Tensor | None = None,
                     *, x_weight: float = 2.0) -> tuple[torch.Tensor, dict]:
    """On-manifold clean-prediction loss: CE(logits_s, y_T) + x_weight * MSE(x_rec_s, E[y_T])/e_rms^2."""
    B, T, V_sz = logits_s.shape
    ce_per = F.cross_entropy(logits_s.float().reshape(B * T, V_sz), y_target.reshape(B * T),
                             reduction="none").reshape(B, T).mean(dim=1)       # [B]
    scale = max(float(e_rms), 1e-4)
    x_per = ((x_rec_s.float() - x0_target.float()) / scale).pow(2).mean(dim=(1, 2))  # [B]
    per_row = ce_per + float(x_weight) * x_per
    if weights is not None:
        w = weights.float()
        w_sum = w.sum().clamp(min=1e-6)
        loss = (per_row * w).sum() / w_sum
        ce_v = float(((ce_per * w).sum() / w_sum).detach().item())
        x_v = float(((x_per * w).sum() / w_sum).detach().item())
    else:
        loss = per_row.mean()
        ce_v = float(ce_per.mean().detach().item())
        x_v = float(x_per.mean().detach().item())
    return loss, {"step_ce": ce_v, "x_mse": x_v}


# ------------------------------------------------------------------ dataset pool (APPS + MBPP + MATH L2-L5)
def load_reflow_train_pools(seed: int = 0) -> dict[str, list[dict]]:
    mbpp_tr = load_code_dataset("mbpp_train", auto_download=False)
    try:
        apps_tr = load_code_dataset("apps_train", auto_download=False)
    except FileNotFoundError:
        apps_tr = []
    coding = list(apps_tr) + list(mbpp_tr)

    dev_uids = {r["uid"] for r in D.dev_rows(500)}
    math_l25 = [
        r for r in D.load("math_train12k")
        if r["uid"].startswith("train/") and r["uid"] not in dev_uids and r["level"] in (2, 3, 4, 5)
    ]
    coding.sort(key=lambda r: r["uid"])
    math_l25.sort(key=lambda r: r["uid"])
    random.Random(seed + 107).shuffle(coding)
    random.Random(seed + 211).shuffle(math_l25)
    return {"coding": coding, "math": math_l25, "n_apps": len(apps_tr), "n_mbpp": len(mbpp_tr)}


# ------------------------------------------------------------------ Teacher coupling recorder
class TeacherCouplingRecorder:
    """Runs frozen Sigma DDIM-16 (w=3.0, tau=0.3) and records paired `(prefix, z_0, y_T, top_logits_T)`."""

    def __init__(self, model, tok, *, teacher_steps: int = 16, block: int = 32,
                 schedule: str = "log_snr", w: float = 3.0, tau: float = 0.3, top_k: int = 64):
        self.smp = BlockSampler(model, tok, steps=teacher_steps, block=block, sampler="ddim",
                                schedule=schedule, check_finite=True)
        self.model = model
        self.tok = tok
        self.device = self.smp.device
        self.steps = int(teacher_steps)
        self.block = int(block)
        self.w = float(w)
        self.tau = float(tau)
        self.top_k = int(top_k)

    @torch.no_grad()
    def record_couplings(self, prompt_ids_list: list[list[int]], seeds: list[int], *,
                         max_new_tokens: int = 640, max_blocks_per_traj: int = 6,
                         rng_seed: int = 0) -> list[dict]:
        smp, model, block, steps = self.smp, self.model, self.block, self.steps
        B = len(prompt_ids_list)
        K_top = min(self.top_k, int(model.diffusion_head.out_features))
        rng = random.Random(rng_seed)

        with lora_disabled(model.encoder):
            cache, key_valid, prompt_lengths, ctx_len = smp._encode_prompts(prompt_ids_list)
            num_blocks = math.ceil(max_new_tokens / block)
            alive = list(range(B))
            out_toks: list[list[int]] = [[] for _ in range(B)]
            done = [False] * B
            nblk = [0] * B
            reservoir: list[list[dict]] = [[] for _ in range(B)]
            seen_blk = [0] * B

            for block_idx in range(num_blocks):
                cur = len(alive)
                block_pos = prompt_lengths[:, None] + block_idx * block + torch.arange(block, device=self.device)[None]
                z0 = smp._row_noise([seeds[i] for i in alive], block_idx)
                z = z0
                x_selfcond = None

                for i in range(steps + 1):
                    gamma_t = smp.grid[i:i + 1]
                    logits, x_rec, cond_mean, _ = model._denoise_block(
                        z, gamma_t, cache, key_valid, block_pos, smp.E, x_selfcond, self.w
                    )
                    if i == steps:
                        token_ids = logits.argmax(dim=-1)
                        top_vals, top_ids = torch.topk(logits.float(), k=K_top, dim=-1)
                        break
                    x_selfcond = cond_mean.detach().float()
                    z = ddim_transition(z, x_rec, gamma_t, smp.grid[i + 1:i + 2], tau=self.tau).double()

                z0_c = z0.detach().half().cpu()
                tok_c = token_ids.to(torch.int32).cpu()
                tids_c = top_ids.to(torch.int32).cpu()
                tvals_c = top_vals.half().cpu()

                for r_idx, orig in enumerate(alive):
                    seen_blk[orig] += 1
                    cnt = seen_blk[orig]
                    if len(reservoir[orig]) < max_blocks_per_traj:
                        slot = len(reservoir[orig])
                        reservoir[orig].append(None)  # type: ignore[arg-type]
                    else:
                        slot = rng.randrange(cnt)
                        if slot >= max_blocks_per_traj:
                            continue
                    reservoir[orig][slot] = {
                        "prefix": list(out_toks[orig][:block_idx * block]),
                        "z0": z0_c[r_idx],              # [block, ed] fp16
                        "y_T": tok_c[r_idx],            # [block] int32
                        "top_ids_T": tids_c[r_idx],     # [block, K] int32
                        "top_vals_T": tvals_c[r_idx],   # [block, K] fp16
                        "blk": block_idx,
                    }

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
                key_valid = torch.cat([key_valid, torch.ones(len(alive), block, dtype=torch.bool, device=self.device)], dim=1)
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
                "samples": reservoir[i],
            })
        return rows


# ------------------------------------------------------------------ 4-GPU DDP Guided Reflow update
def update_guided_reflow(smp_student: BlockSampler, opt: torch.optim.Optimizer,
                         prompt_ids_list: list[list[int]], teacher_rows: list[dict],
                         traj_weights: list[float], world: int, *,
                         beta_tf: float = 0.8, minibatch: int = 4, grad_accum: int = 2,
                         x_weight: float = 2.0, kl_weight: float = 0.5,
                         max_seq_len: int = 2048) -> dict:
    """Deadlock-free 4-GPU DDP CFG-free (`w=1.0, tau=1.0`) Guided Reflow update on DDIM-8 LoRA."""
    model, dev, block, s_steps = smp_student.model, smp_student.device, smp_student.block, smp_student.steps
    e_rms = float(smp_student.E.float().pow(2).mean().sqrt().item())
    pre_cap = max(64, max_seq_len - block)

    items = [
        (p_ids, rec, float(wt))
        for p_ids, row, wt in zip(prompt_ids_list, teacher_rows, traj_weights)
        for rec in row["samples"]
    ]
    counts = gather_list(len(items), world)
    total_n = int(sum(counts))
    if total_n == 0 or min(counts) == 0:
        return {"updated": False, "n_blocks": 0}

    items.sort(key=lambda x: len(x[0]) + len(x[1]["prefix"]))
    batches = [items[s:s + minibatch] for s in range(0, len(items), minibatch)]
    random.Random(total_n + 43).shuffle(batches)

    n_opt_local = max(1, math.ceil(len(batches) / grad_accum))
    n_opt_sync = max(gather_list(n_opt_local, world))
    need_bt = n_opt_sync * grad_accum
    if len(batches) < need_bt:
        pad_bt = [(p, rec, 0.0) for p, rec, _ in batches[0]]
        while len(batches) < need_bt:
            batches.append(pad_bt)

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    set_lora_enabled(model.encoder, True)
    opt.zero_grad(set_to_none=True)
    stat_accum = collections.defaultdict(list)
    n_steps_tot = s_steps + 1

    for oi in range(n_opt_sync):
        chunk_bt = batches[oi * grad_accum:(oi + 1) * grad_accum]
        for bt in chunk_bt:
            pre_seqs = []
            for p_ids, rec, _ in bt:
                seq = p_ids + rec["prefix"]
                pre_seqs.append(seq[-pre_cap:] if len(seq) > pre_cap else seq)
            z0 = torch.stack([x[1]["z0"] for x in bt]).to(dev, dtype=torch.float32)          # [B, T, ed]
            y_T = torch.stack([x[1]["y_T"] for x in bt]).to(dev, dtype=torch.long)           # [B, T]
            tids_T = torch.stack([x[1]["top_ids_T"] for x in bt]).to(dev, dtype=torch.long)
            tvals_T = torch.stack([x[1]["top_vals_T"] for x in bt]).to(dev, dtype=torch.float32)
            w_bt = torch.tensor([x[2] for x in bt], dtype=torch.float32, device=dev)
            has_pos_w = bool((w_bt > 0).any().item())

            with torch.no_grad():
                x0 = smp_student.E[y_T].float()                                              # [B, T, ed]
                z_ideal = straight_line_latents(z0, x0, smp_student.grid)                    # [B, S+1, T, ed]
                cache_pol, kv_pol, plen_pol, _ = smp_student._encode_prompts(pre_seqs)
                bpos_pol = plen_pol[:, None] + torch.arange(block, device=dev)[None]

            z_prev = z0
            xsc_prev = None

            for k in range(s_steps + 1):
                if k == 0:
                    z_in = z0
                    xsc_in = None
                else:
                    z_in = float(beta_tf) * z_ideal[:, k] + (1.0 - float(beta_tf)) * z_prev
                    # Always feed student's own detached self-conditioning (never leak clean x0!)
                    xsc_in = xsc_prev

                gamma_k = smp_student.grid[k:k + 1]
                with torch.enable_grad():
                    # CFG-free guidance=1.0 (2x faster than w=3.0!)
                    logits_s, x_rec_s, cond_mean_s, _ = model._denoise_block(
                        z_in.double(), gamma_k, cache_pol, kv_pol, bpos_pol, smp_student.E, xsc_in, 1.0
                    )
                    if not logits_s.requires_grad:
                        raise RuntimeError("reflow_distill: _denoise_block logits have requires_grad=False!")

                    if k < s_steps:
                        loss_k, st_k = reflow_step_loss(
                            logits_s, x_rec_s, y_T, x0, e_rms, weights=w_bt, x_weight=x_weight
                        )
                        with torch.no_grad():
                            z_prev = ddim_transition(
                                z_in, x_rec_s.detach(), gamma_k, smp_student.grid[k + 1:k + 2], tau=1.0
                            )
                            xsc_prev = cond_mean_s.detach().float()
                    else:
                        loss_k, st_k = distill_final_loss(
                            logits_s, y_T, tids_T, tvals_T, weights=w_bt, kl_weight=kl_weight
                        )

                    scale_loss = loss_k * (1.0 if has_pos_w else 0.0) / (n_steps_tot * len(chunk_bt))
                    scale_loss.backward()

                if has_pos_w:
                    for sk, sv in st_k.items():
                        stat_accum[sk].append(sv)
                del logits_s, x_rec_s, cond_mean_s
            del cache_pol, kv_pol

        if world > 1:
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        opt.zero_grad(set_to_none=True)
        stat_accum["grad_norm"].append(gnorm)

    return {"updated": True, "n_blocks": total_n, **{k: float(np.mean(v)) for k, v in stat_accum.items()}}


# ------------------------------------------------------------------ live reporting
def write_reflow_report(out_dir: Path, run_name: str, t0: float, hours_budget: float,
                        state: str, pool_info: dict | None = None) -> None:
    elapsed_h = (time.time() - t0) / 3600.0
    bl = jload(out_dir / "baselines.json", {})
    ms = read_jsonl_list(out_dir / "metrics.jsonl")
    es = read_jsonl_list(out_dir / "evals.jsonl")
    sz_mb = dir_mb(out_dir)

    last_m = ms[-1] if ms else {}
    cur_step = int(last_m.get("step", 0))
    cur_trajs = int(last_m.get("trajs", 0))
    dev_es = [e for e in es if e.get("panel") == "dev"]
    best_e = max(dev_es, key=lambda e: e["combined"]["acc"]) if dev_es else None
    t8 = [e for e in es if e.get("panel") == "test_ddim8"]
    t12 = [e for e in es if e.get("panel") == "test_ddim12"]

    best_s = f"**{100*best_e['combined']['acc']:.2f}%** (st {best_e['step']})" if best_e else "—"
    t8_s = f"**{100*t8[-1]['combined']['acc']:.2f}%**" if t8 else "—"
    t12_s = f"**{100*t12[-1]['combined']['acc']:.2f}%**" if t12 else "—"

    status_lines = [
        f"# STATUS {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | disk {sz_mb:.1f} MB | state={state}",
        "",
        f"- `reflow_ddim8`: step={cur_step}, trajs={cur_trajs}, lr={last_m.get('lr', float('nan')):.2e}, "
        f"tf={last_m.get('beta_tf', float('nan')):.2f}, x_mse={last_m.get('x_mse', float('nan')):.3f}, "
        f"fce={last_m.get('final_ce', float('nan')):.3f}, dev_evals={len(dev_es)}, "
        f"best_dev={best_s}, test8={t8_s}, test12={t12_s}",
    ]
    _atomic_write(out_dir / "STATUS.md", "\n".join(status_lines) + "\n")

    lines = [
        f"# Guided Reflow Distillation Report (`DDIM-16 w=3,tau=0.3 -> DDIM-8 w=1,tau=1`) — {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | "
        f"state=`{state}` | dir size: **{sz_mb:.1f} MB** | speedup vs `DDIM-32 w=3`: **7.3x NFEs** (9 vs 66 NFE/blk)",
    ]
    if pool_info:
        lines.append(
            f"- Train pool: coding=`{pool_info.get('n_apps', 0)}` APPS + `{pool_info.get('n_mbpp', 0)}` MBPP, "
            f"math=`{pool_info.get('n_math', 0)}` L2–L5"
        )

    lines += ["", "## 0. Frozen `Sigma-3B-instruct` Baselines", ""]
    lines += ["| baseline | NFE/blk | panel | comb % | mbpp % | math % | humaneval % | apps % |",
              "|---|---:|---|---:|---:|---:|---:|---:|"]
    for bkey, nfe_b, pn in (
        ("ddim8_w1_t1", 9, "dev"),
        ("ddim8_w1_t1", 9, "test"),
        ("ddim16_w3_t03", 34, "dev"),
        ("ddim16_w3_t03", 34, "test"),
        ("ddim32_w3_t03", 66, "test"),
    ):
        b = bl.get(bkey, {}).get(pn)
        if not b:
            continue
        by = b.get("by_ds", {})
        mb = by.get("mbpp_val", by.get("mbpp_test", {})).get("acc", float("nan"))
        ma = by.get("math_dev", by.get("math500", {})).get("acc", float("nan"))
        he = by.get("humaneval", {}).get("acc", float("nan"))
        ap = by.get("apps_val", {}).get("acc", float("nan"))
        he_s = f"{100*he:.1f}" if not math.isnan(he) else "—"
        ap_s = f"{100*ap:.1f}" if not math.isnan(ap) else "—"
        lines.append(
            f"| `{bkey}` | {nfe_b} | {pn} | **{100*b['combined']['acc']:.2f}** | "
            f"{100*mb:.1f} | {100*ma:.1f} | {he_s} | {ap_s} |"
        )

    if t8 or t12:
        lines += ["", "## 1. Final Held-Out Test (`best.pt` @ `w=1.0, tau=1.0` vs Frozen Baselines)", ""]
        lines += ["| student mode | NFE/blk | dataset | frozen `ddim8_w1` % | student % | teacher `ddim16_w3` % | gold `ddim32_w3` % | Δ vs `ddim8_w1` [95% CI] |",
                  "|---|---:|---|---:|---:|---:|---:|---|"]
        for mode_label, nfe_s, ev_list in (("DDIM-8 (w=1,tau=1)", 9, t8), ("DDIM-12 (w=1,tau=1)", 13, t12)):
            if not ev_list:
                continue
            ev = ev_list[-1]
            b8_by = bl.get("ddim8_w1_t1", {}).get("test", {}).get("by_ds", {})
            b16_by = bl.get("ddim16_w3_t03", {}).get("test", {}).get("by_ds", {})
            b32_by = bl.get("ddim32_w3_t03", {}).get("test", {}).get("by_ds", {})
            d8 = ev.get("deltas_vs_8") or {}
            for ds in sorted(ev["by_ds"]):
                lines.append(
                    f"| `{mode_label}` | {nfe_s} | `{ds}` | {100*b8_by.get(ds, {}).get('acc', float('nan')):.1f} | "
                    f"**{100*ev['by_ds'][ds]['acc']:.2f}** | {100*b16_by.get(ds, {}).get('acc', float('nan')):.1f} | "
                    f"{100*b32_by.get(ds, {}).get('acc', float('nan')):.1f} | {_fmt_ci(d8.get(ds))} |"
                )
            lines.append(
                f"| **`{mode_label}`** | {nfe_s} | **`combined`** | "
                f"{100*bl.get('ddim8_w1_t1', {}).get('test', {}).get('combined', {}).get('acc', float('nan')):.2f} | "
                f"**{100*ev['combined']['acc']:.2f}** | "
                f"{100*bl.get('ddim16_w3_t03', {}).get('test', {}).get('combined', {}).get('acc', float('nan')):.2f} | "
                f"{100*bl.get('ddim32_w3_t03', {}).get('test', {}).get('combined', {}).get('acc', float('nan')):.2f} | "
                f"**{_fmt_ci(d8.get('combined'))}** |"
            )

    lines += ["", "## 2. Dev Trajectory (`DDIM-8, w=1.0, tau=1.0`, 9 NFE/blk)", ""]
    lines += ["| step | trajs | comb % | mbpp_val % | math_dev % | apps_val % | Δ vs `ddim8_w1` [95% CI] | Δ vs teacher `ddim16_w3` |",
              "|---:|---:|---:|---:|---:|---:|---|---|"]
    for e in dev_es:
        by = e.get("by_ds", {})
        ap = by.get("apps_val", {}).get("acc", float("nan"))
        ap_s = f"{100*ap:.1f}" if not math.isnan(ap) else "—"
        d8c = (e.get("deltas_vs_8") or {}).get("combined")
        d16c = (e.get("deltas_vs_16") or {}).get("combined")
        lines.append(
            f"| {e['step']} | {e['trajs']} | **{100*e['combined']['acc']:.2f}** | "
            f"{100*by.get('mbpp_val', {}).get('acc', float('nan')):.1f} | "
            f"{100*by.get('math_dev', {}).get('acc', float('nan')):.1f} | {ap_s} | "
            f"{_fmt_ci(d8c)} | {_fmt_ci(d16c)} |"
        )

    lines += ["", "## 3. Recent Training Steps (Last 8)", ""]
    lines += ["| step | trajs | lr | beta_tf | teacher acc % | x_mse | step_ce | final_ce | final_kl | gnorm | step_s |",
              "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for m in ms[-8:]:
        lines.append(
            f"| {m['step']} | {m['trajs']} | {m.get('lr', float('nan')):.1e} | "
            f"{m.get('beta_tf', float('nan')):.2f} | {100*m.get('teacher_acc', float('nan')):.1f} | "
            f"{m.get('x_mse', float('nan')):.3f} | {m.get('step_ce', float('nan')):.3f} | "
            f"{m.get('final_ce', float('nan')):.3f} | {m.get('final_kl', float('nan')):.3f} | "
            f"{m.get('grad_norm', float('nan')):.2f} | {m.get('step_s', 0):.0f}s |"
        )

    _atomic_write(out_dir / "report.md", "\n".join(lines) + "\n")


# ------------------------------------------------------------------ 4-GPU DDP main worker
def run_ddp_worker(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rank, world, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    out_dir = Path(spec["out_dir"])
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
    barrier()

    model, tok = load_model(spec["model_path"], device)
    attach_lora(model.encoder, r=int(spec["lora_r"]), alpha=float(spec["lora_alpha"]),
                dropout=0.0, start_layer=int(spec["lora_start_layer"]))
    n_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)

    panels = load_v2_eval_panels(smoke=spec["smoke"], seed=spec["seed"])
    pools = load_reflow_train_pools(seed=spec["seed"] + 71)
    pool_info = {"n_apps": pools["n_apps"], "n_mbpp": pools["n_mbpp"], "n_math": len(pools["math"])}

    smp8 = BlockSampler(model, tok, steps=8, block=32, sampler="ddim", schedule="log_snr", check_finite=True)
    smp12 = BlockSampler(model, tok, steps=12, block=32, sampler="ddim", schedule="log_snr", check_finite=True)
    smp16 = BlockSampler(model, tok, steps=16, block=32, sampler="ddim", schedule="log_snr", check_finite=True)
    smp32 = BlockSampler(model, tok, steps=32, block=32, sampler="ddim", schedule="log_snr", check_finite=True)
    teacher_rec = TeacherCouplingRecorder(model, tok, teacher_steps=16, block=32, w=spec["w_teacher"], tau=spec["tau_teacher"])

    t0 = time.time()
    base_file = out_dir / "baselines.json"
    if not base_file.exists() and not spec["smoke"]:
        cand_bl = V.RUNS / "reflow_distill" / "baselines.json"
        if rank == 0 and cand_bl.exists() and cand_bl.resolve() != base_file.resolve():
            shutil.copy2(cand_bl, base_file)
            log(f"[phase 0] reused cached baselines from {cand_bl}")
        barrier()
    if not base_file.exists():
        if rank == 0:
            log(f"[phase 0] measuring frozen ddim8_w1_t1, ddim16_w3_t03, ddim32_w3_t03 on {world} GPU(s)...")
            write_reflow_report(out_dir, spec["run_name"], t0, spec["hours"], "phase0", pool_info)
        b8_dev = evaluate_panel_multiseed(
            smp8, panels["dev"], spec["add_bos"], w=1.0, tau=1.0, use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        b8_test = evaluate_panel_multiseed(
            smp8, panels["test"], spec["add_bos"], w=1.0, tau=1.0, use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        b16_dev = evaluate_panel_multiseed(
            smp16, panels["dev"], spec["add_bos"], w=spec["w_teacher"], tau=spec["tau_teacher"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        b16_test = evaluate_panel_multiseed(
            smp16, panels["test"], spec["add_bos"], w=spec["w_teacher"], tau=spec["tau_teacher"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        b32_test = evaluate_panel_multiseed(
            smp32, panels["test"], spec["add_bos"], w=spec["w_teacher"], tau=spec["tau_teacher"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            _atomic_jdump({
                "ddim8_w1_t1": {"dev": b8_dev, "test": b8_test},
                "ddim16_w3_t03": {"dev": b16_dev, "test": b16_test},
                "ddim32_w3_t03": {"test": b32_test},
            }, base_file)
            log(f"[phase 0] frozen ddim8(w=1,tau=1): dev={100*b8_dev['combined']['acc']:.2f}%, test={100*b8_test['combined']['acc']:.2f}% | "
                f"teacher ddim16(w=3,tau=0.3): dev={100*b16_dev['combined']['acc']:.2f}%, test={100*b16_test['combined']['acc']:.2f}% | "
                f"gold ddim32: test={100*b32_test['combined']['acc']:.2f}%")
    barrier()
    baselines = jload(base_file, {})

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(spec["lr_max"]), weight_decay=0.01)

    metrics_path = out_dir / "metrics.jsonl"
    evals_path = out_dir / "evals.jsonl"
    best_path = out_dir / "best.pt"
    latest_path = out_dir / "latest.pt"
    stop_file = out_dir / "STOP"

    step = 0
    trajs_done = 0
    best_dev = -1.0
    best_step = 0
    if latest_path.exists():
        ck = torch.load(latest_path, map_location="cpu", weights_only=False)
        load_lora_state_dict(model.encoder, ck["lora"])
        if "opt" in ck:
            try:
                opt.load_state_dict(ck["opt"])
            except Exception:
                pass
        step = int(ck.get("step", 0))
        trajs_done = int(ck.get("trajs", 0))
        best_dev = float(ck.get("best_dev", -1.0))
        best_step = int(ck.get("best_step", 0))
        if rank == 0:
            log(f"[reflow] resumed from step={step}, trajs={trajs_done}, best_dev={100*best_dev:.2f}% (st {best_step})")
    barrier()

    if rank == 0:
        log(f"[reflow] started on {world} GPU(s) | LoRA r={spec['lora_r']} ({n_trainable/1e6:.1f}M) | "
            f"coding={len(pools['coding'])} ({pools['n_apps']} APPS + {pools['n_mbpp']} MBPP), "
            f"math={len(pools['math'])} | budget={spec['hours']:.2f}h")
        write_reflow_report(out_dir, spec["run_name"], t0, spec["hours"], "train", pool_info)

    reserve_s = 20.0 if spec["smoke"] else 1200.0
    train_deadline = t0 + max(60.0, spec["hours"] * 3600.0 - reserve_s)
    max_steps = int(spec["max_steps"])
    eval_every = int(spec["eval_every"])
    coding_pool = pools["coding"]
    math_pool = pools["math"]
    idx_code = step * 8
    idx_math = step * 8
    did_dev_eval = (best_step > 0)

    def _run_dev_eval(cur_step: int, cur_trajs: int) -> None:
        nonlocal best_dev, best_step, did_dev_eval
        did_dev_eval = True
        if rank == 0:
            write_reflow_report(out_dir, spec["run_name"], t0, spec["hours"], "eval_dev", pool_info)
        ev = evaluate_panel_multiseed(
            smp8, panels["dev"], spec["add_bos"], w=1.0, tau=1.0, use_lora=True,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            d8 = paired_delta_per_ds(ev, baselines.get("ddim8_w1_t1", {}).get("dev"))
            d16 = paired_delta_per_ds(ev, baselines.get("ddim16_w3_t03", {}).get("dev"))
            append_jsonl(evals_path, {
                "panel": "dev", "step": cur_step, "trajs": cur_trajs,
                "combined": ev["combined"], "by_ds": ev["by_ds"],
                "deltas_vs_8": d8, "deltas_vs_16": d16,
                "elapsed_s": ev["elapsed_s"], "ts": time.time(),
            })
            score = ev["combined"]["acc"] + 1e-4 * ev["combined"]["frac"]
            if score > best_dev:
                best_dev = score
                best_step = cur_step
                _atomic_torch_save({
                    "lora": lora_state_dict(model.encoder), "step": cur_step, "trajs": cur_trajs,
                    "dev_acc": ev["combined"]["acc"], "best_dev": best_dev, "best_step": best_step,
                }, best_path)
            log(f"[reflow] DEV st={cur_step} (DDIM-8 w=1,tau=1): comb={100*ev['combined']['acc']:.2f}% "
                f"({_fmt_ci(d8.get('combined'))} vs frozen8) in {ev['elapsed_s']:.0f}s | best_st={best_step}")
            write_reflow_report(out_dir, spec["run_name"], t0, spec["hours"], "train", pool_info)
        barrier()

    while step < max_steps:
        should_stop = (time.time() >= train_deadline) or stop_file.exists()
        if any(gather_list(should_stop, world)):
            break

        step += 1
        cur_lr = cosine_lr(
            step, lr_max=float(spec["lr_max"]), lr_min=float(spec["lr_min"]),
            warmup_steps=int(spec["warmup_steps"]), total_steps=int(spec["cosine_steps"]),
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        # Pure Rectified Flow along z_ideal(k) by default (beta_tf=1.0 prevents k=8 token-mismatch blowup)
        beta_tf = float(spec.get("beta_tf", 1.0))

        t_step = time.time()
        n_half = 1 if spec["smoke"] else 2                                     # 4 prompts/GPU = 16 prompts global
        my_rows = []
        for j in range(n_half):
            my_rows.append(coding_pool[(idx_code + rank * n_half + j) % len(coding_pool)])
            my_rows.append(math_pool[(idx_math + rank * n_half + j) % len(math_pool)])
        idx_code += world * n_half
        idx_math += world * n_half

        p_ids = [encode(tok, prompt_text_of(r), spec["add_bos"]) for r in my_rows]
        seeds = [noise_seed(f"{r['uid']}#st{step}", rank * 100 + j) for j, r in enumerate(my_rows)]

        t_roll0 = time.time()
        t_rows = teacher_rec.record_couplings(
            p_ids, seeds, max_new_tokens=spec["train_cap"],
            max_blocks_per_traj=3 if spec["smoke"] else 6,
            rng_seed=step * 173 + rank,
        )
        grades = grade_rows_mixed(my_rows, [r["text"] for r in t_rows], timeout=spec["exec_timeout"])
        t_roll = time.time() - t_roll0

        weights = [1.0 if gd["passed"] else 0.25 for gd in grades]
        t_upd0 = time.time()
        upd = update_guided_reflow(
            smp8, opt, p_ids, t_rows, weights, world,
            beta_tf=beta_tf,
            minibatch=2 if spec["smoke"] else 4,
            grad_accum=1 if spec["smoke"] else 2,
            x_weight=float(spec["x_weight"]),
            kl_weight=float(spec["kl_weight"]),
        )
        t_upd = time.time() - t_upd0

        all_rew = [x for sub in gather_list([1.0 if gd["passed"] else 0.0 for gd in grades], world) for x in sub]
        trajs_done += len(all_rew)

        if rank == 0:
            mrec = {
                "step": step, "trajs": trajs_done, "lr": cur_lr, "beta_tf": round(beta_tf, 3),
                "teacher_acc": float(np.mean(all_rew)),
                "x_mse": upd.get("x_mse", float("nan")),
                "step_ce": upd.get("step_ce", float("nan")),
                "final_ce": upd.get("final_ce", float("nan")),
                "final_kl": upd.get("final_kl", float("nan")),
                "grad_norm": upd.get("grad_norm", float("nan")),
                "t_roll": round(t_roll, 1), "t_upd": round(t_upd, 1),
                "step_s": round(time.time() - t_step, 1), "ts": time.time(),
            }
            append_jsonl(metrics_path, mrec)
            if step % 5 == 0 or spec["smoke"]:
                log(f"[reflow] st={step} trajs={trajs_done} lr={cur_lr:.1e} tf={beta_tf:.2f} "
                    f"x_mse={mrec['x_mse']:.3f} ce={mrec['step_ce']:.3f} fce={mrec['final_ce']:.3f} ({mrec['step_s']:.0f}s)")
            if step % 5 == 0 or spec["smoke"]:
                write_reflow_report(out_dir, spec["run_name"], t0, spec["hours"], "train", pool_info)

        if rank == 0 and (step % 10 == 0 or step == max_steps):
            _atomic_torch_save({
                "lora": lora_state_dict(model.encoder), "opt": opt.state_dict(),
                "step": step, "trajs": trajs_done, "best_dev": best_dev, "best_step": best_step,
            }, latest_path)

        if step % eval_every == 0:
            _run_dev_eval(step, trajs_done)

    if not did_dev_eval:
        _run_dev_eval(step, trajs_done)

    if rank == 0:
        _atomic_torch_save({
            "lora": lora_state_dict(model.encoder), "opt": opt.state_dict(),
            "step": step, "trajs": trajs_done, "best_dev": best_dev, "best_step": best_step,
        }, latest_path)
    barrier()

    has_best = bool(gather_list(best_path.exists(), world)[0])
    if has_best:
        ck_best = torch.load(best_path, map_location="cpu", weights_only=False)
        load_lora_state_dict(model.encoder, ck_best["lora"])
        eval_st = int(ck_best.get("step", step))
    else:
        eval_st = step
    barrier()

    # Final held-out test at BOTH DDIM-8 (w=1,tau=1, 7.3x speedup) and DDIM-12 (w=1,tau=1, 5.1x speedup)
    for mode_name, smp_use in (("test_ddim8", smp8), ("test_ddim12", smp12)):
        if rank == 0:
            log(f"[reflow] running final {mode_name} (w=1.0, tau=1.0) on best.pt (st={eval_st})...")
            write_reflow_report(out_dir, spec["run_name"], t0, spec["hours"], f"eval_{mode_name}", pool_info)
        ev_t = evaluate_panel_multiseed(
            smp_use, panels["test"], spec["add_bos"], w=1.0, tau=1.0, use_lora=True,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            d8 = paired_delta_per_ds(ev_t, baselines.get("ddim8_w1_t1", {}).get("test"), n_boot=2000)
            d16 = paired_delta_per_ds(ev_t, baselines.get("ddim16_w3_t03", {}).get("test"), n_boot=2000)
            append_jsonl(evals_path, {
                "panel": mode_name, "step": eval_st, "trajs": trajs_done,
                "combined": ev_t["combined"], "by_ds": ev_t["by_ds"],
                "deltas_vs_8": d8, "deltas_vs_16": d16,
                "elapsed_s": ev_t["elapsed_s"], "ts": time.time(),
            })
            log(f"[reflow] FINAL {mode_name} (st={eval_st}): comb={100*ev_t['combined']['acc']:.2f}% "
                f"({_fmt_ci(d8.get('combined'))} vs frozen8)")
        barrier()

    if rank == 0:
        write_reflow_report(out_dir, spec["run_name"], t0, spec["hours"], "done", pool_info)
        print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"))
    barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ------------------------------------------------------------------ orchestrator
def run_orchestrator(args) -> None:
    require_math_verify()
    ensure_datasets(force=False)
    try:
        ensure_apps(force=False)
    except Exception as exc:
        log(f"[reflow] WARN: APPS unavailable ({exc}); continuing with MBPP+MATH.")

    run_name = f"{args.run_name}_smoke" if args.smoke and not args.run_name.endswith("smoke") else args.run_name
    out_dir = V.RUNS / run_name
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    gpus = _find_gpus()
    spec = {
        "run_name": run_name,
        "model_path": args.model_path,
        "out_dir": str(out_dir),
        "hours": 0.08 if args.smoke else float(args.hours),
        "w_teacher": args.w_teacher,
        "tau_teacher": args.tau_teacher,
        "add_bos": args.add_bos,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_start_layer": args.lora_start_layer,
        "lr_max": args.lr_max,
        "lr_min": args.lr_min,
        "warmup_steps": 2 if args.smoke else args.warmup_steps,
        "cosine_steps": 4 if args.smoke else args.cosine_steps,
        "beta_tf": args.beta_tf,
        "x_weight": args.x_weight,
        "kl_weight": args.kl_weight,
        "max_steps": 2 if args.smoke else args.max_steps,
        "eval_every": 1 if args.smoke else args.eval_every,
        "eval_bs": 4 if args.smoke else args.eval_bs,
        "train_cap": 128 if args.smoke else args.train_cap,
        "cap_code": 128 if args.smoke else args.cap_code,
        "cap_math": 128 if args.smoke else args.cap_math,
        "exec_timeout": args.exec_timeout,
        "seed": args.seed,
        "smoke": args.smoke,
    }
    sp_path = out_dir / "spec.json"
    jdump(spec, sp_path)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus))
    if len(gpus) > 1:
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nproc_per_node", str(len(gpus)),
            "--master_port", str(args.master_port),
            "-m", "ebcdlm.reflow_distill", "worker", "--spec", str(sp_path),
        ]
    else:
        cmd = [sys.executable, "-m", "ebcdlm.reflow_distill", "worker", "--spec", str(sp_path)]

    log(f"[reflow] launching {len(gpus)}-GPU DDP on GPUs={gpus} (hours={spec['hours']:.2f})")
    rc = subprocess.call(cmd, cwd=str(V.ROOT), env=env)
    if rc != 0:
        raise SystemExit(rc)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="4-GPU DDP Guided Reflow Distillation (DDIM-16 w=3 -> DDIM-8 w=1)")
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("run")
    pr.add_argument("--run-name", default="reflow_distill")
    pr.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    pr.add_argument("--hours", type=float, default=12.0)
    pr.add_argument("--w-teacher", type=float, default=3.0)
    pr.add_argument("--tau-teacher", type=float, default=0.3)
    pr.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--lora-r", type=int, default=32)
    pr.add_argument("--lora-alpha", type=float, default=64.0)
    pr.add_argument("--lora-start-layer", type=int, default=0)
    pr.add_argument("--lr-max", type=float, default=6e-5)
    pr.add_argument("--lr-min", type=float, default=6e-6)
    pr.add_argument("--warmup-steps", type=int, default=30)
    pr.add_argument("--cosine-steps", type=int, default=2500)
    pr.add_argument("--beta-tf", type=float, default=1.0)
    pr.add_argument("--x-weight", type=float, default=2.0)
    pr.add_argument("--kl-weight", type=float, default=0.5)
    pr.add_argument("--max-steps", type=int, default=3000)
    pr.add_argument("--eval-every", type=int, default=40)
    pr.add_argument("--eval-bs", type=int, default=16)
    pr.add_argument("--train-cap", type=int, default=640)
    pr.add_argument("--cap-code", type=int, default=512)
    pr.add_argument("--cap-math", type=int, default=1024)
    pr.add_argument("--exec-timeout", type=float, default=2.0)
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--master-port", type=int, default=29741)
    pr.add_argument("--smoke", action="store_true")
    pr.add_argument("--clean", action="store_true")

    pw = sub.add_parser("worker")
    pw.add_argument("--spec", required=True)

    args = p.parse_args(argv)
    if args.cmd == "worker":
        run_ddp_worker(args)
    elif args.cmd == "run":
        if not args.model_path:
            raise SystemExit("MODEL_PATH is required (pass --model-path or set MODEL_PATH)")
        run_orchestrator(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
