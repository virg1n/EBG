"""12-Hour 4-GPU (2x2-GPU DDP) LoRA Experiment Suite on Sigma-3B-instruct.

Runs two complementary post-training / distillation arms in parallel with exact paired evaluation
against frozen DDIM-8, DDIM-16, and DDIM-32 across MBPP, HumanEval (zero-shot OOD), and MATH-500:

  GPUs 0,1 (DDP, 12h)  fewstep_distill  Progressive 2-to-1 Trajectory Distillation + Scheduled
                                        Sampling (DDIM-16 -> DDIM-8 LoRA, 4x speedup over DDIM-32)
  GPUs 2,3 (DDP, 12h)  diff_rft_dpo     Online Diffusion-DPO + RFT Anchor (L_dpo + 0.25 * L_rft)
                                        on DDIM-16 LoRA (explore tau=0.55, eval tau=0.3)

Both arms keep base Sigma-3B weights frozen and save ONLY fp32 LoRA checkpoints (best.pt + latest.pt,
~118 MB each, < 500 MB total disk). Zero 200k-dim REINFORCE noise and zero adv<0 ELBO collapse.

Usage:
    bash run_lora_suite.sh --smoke     # ~3-4 min end-to-end check of Phase 0 + both 2-GPU DDP arms
    bash run_lora_suite.sh             # 12-hour 4-GPU overnight suite
    bash run_lora_suite.sh --status    # live report at any time
    touch runs/lora_suite/STOP         # graceful stop (runs final test eval on best.pt first)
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
from .code_data import code_user_text, ensure_datasets, load_code_dataset, sample_code_rows
from .code_eval import grade_batch
from .day1 import _find_gpus, encode, log, noise_seed
from .day2 import require_math_verify, reward_of
from .ebm import LoRALinear, attach_lora, lora_disabled, set_lora_enabled
from .elbo_rl import _sync_item_count
from .guide import paired_ci
from .rl_pilot import append_jsonl, jload, read_jsonl_list
from .sigma import BlockSampler, load_model
from .step1 import barrier, dir_mb, gather_list, init_dist, jdump

SUITE_ARMS = ("fewstep_distill", "diff_rft_dpo")


# ------------------------------------------------------------------ atomic I/O & LoRA checkpoints
def _atomic_write(path: Path, text: str) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _atomic_jdump(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def _atomic_torch_save(obj, path: Path) -> None:
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def lora_state_dict(encoder: torch.nn.Module) -> dict[str, torch.Tensor]:
    """Extracts ONLY trainable LoRA tensors in exact float32 on CPU."""
    sd: dict[str, torch.Tensor] = {}
    for name, mod in encoder.named_modules():
        if isinstance(mod, LoRALinear):
            sd[f"{name}.lora_A"] = mod.lora_A.detach().float().cpu().clone()
            sd[f"{name}.lora_B"] = mod.lora_B.detach().float().cpu().clone()
    return sd


def load_lora_state_dict(encoder: torch.nn.Module, sd: dict[str, torch.Tensor]) -> None:
    """Restores exact float32 LoRA weights into an encoder already wrapped by `attach_lora`."""
    loaded = 0
    with torch.no_grad():
        for name, mod in encoder.named_modules():
            if isinstance(mod, LoRALinear):
                ka, kb = f"{name}.lora_A", f"{name}.lora_B"
                if ka in sd and kb in sd:
                    mod.lora_A.copy_(sd[ka].to(mod.lora_A.device, dtype=torch.float32))
                    mod.lora_B.copy_(sd[kb].to(mod.lora_B.device, dtype=torch.float32))
                    loaded += 1
    if loaded == 0:
        raise RuntimeError("load_lora_state_dict: matched 0 LoRALinear modules!")


# ------------------------------------------------------------------ differentiable diffusion math & losses
def ddim_transition(z: torch.Tensor, x_rec: torch.Tensor,
                    gamma_t: torch.Tensor, gamma_s: torch.Tensor,
                    tau: float = 0.3) -> torch.Tensor:
    """Exact differentiable DDIM transition matching BlockSampler.generate (including tau scaling)."""
    z_f = z.float()
    x_f = x_rec.float()
    alpha_t = torch.sigmoid(-gamma_t.float()).sqrt().clamp(min=1e-8)
    sigma_t = torch.sigmoid(gamma_t.float()).sqrt().clamp(min=1e-8)
    eps = (z_f - alpha_t * x_f) / sigma_t
    if float(tau) != 1.0:
        eps = eps / float(tau)
        x_eff = (z_f - sigma_t * eps) / alpha_t
    else:
        x_eff = x_f
    alpha_s = torch.sigmoid(-gamma_s.float()).sqrt()
    sigma_s = torch.sigmoid(gamma_s.float()).sqrt()
    return alpha_s * x_eff + sigma_s * eps


def forward_noise_block(E: torch.Tensor, tok_ids: torch.Tensor,
                        gamma_t: torch.Tensor, eps: torch.Tensor) -> torch.Tensor:
    """Sigma forward noising: z_t = alpha_t * E[tok_ids] + sigma_t * eps (float64 for _denoise_block)."""
    x0 = E[tok_ids].float()
    alpha_t = torch.sigmoid(-gamma_t.float()).sqrt()
    sigma_t = torch.sigmoid(gamma_t.float()).sqrt()
    z_t = alpha_t * x0 + sigma_t * eps.float()
    return z_t.double()


def distill_step_loss(z_next_s: torch.Tensor, z_target: torch.Tensor,
                      logits_s: torch.Tensor, y_target: torch.Tensor,
                      e_rms: float, weights: torch.Tensor | None = None,
                      *, ce_weight: float = 0.15) -> tuple[torch.Tensor, dict]:
    """2-to-1 DDIM trajectory matching (Huber on normalized z_next) + auxiliary clean-token CE."""
    scale = max(float(e_rms), 1e-4)
    z_diff = F.smooth_l1_loss(
        z_next_s.float() / scale, z_target.float() / scale, reduction="none", beta=1.0
    ).mean(dim=(1, 2))                                                         # [B]
    B, T, V_sz = logits_s.shape
    ce_per = F.cross_entropy(logits_s.float().reshape(B * T, V_sz), y_target.reshape(B * T),
                             reduction="none").reshape(B, T).mean(dim=1)      # [B]
    per_row = z_diff + float(ce_weight) * ce_per
    if weights is not None:
        w = weights.float()
        w_sum = w.sum().clamp(min=1e-6)
        loss = (per_row * w).sum() / w_sum
        z_val = float(((z_diff * w).sum() / w_sum).detach().item())
        ce_val = float(((ce_per * w).sum() / w_sum).detach().item())
    else:
        loss = per_row.mean()
        z_val = float(z_diff.mean().detach().item())
        ce_val = float(ce_per.mean().detach().item())
    return loss, {"z_loss": z_val, "step_ce": ce_val}


def distill_final_loss(logits_s: torch.Tensor, y_target: torch.Tensor,
                       top_ids_t: torch.Tensor, top_vals_t: torch.Tensor,
                       weights: torch.Tensor | None = None,
                       *, kl_weight: float = 0.5, temp: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Final-step (k=8) clean-token CE + soft top-K KL distillation from teacher's DDIM-16 logits."""
    B, T, V_sz = logits_s.shape
    ce_per = F.cross_entropy(logits_s.float().reshape(B * T, V_sz), y_target.reshape(B * T),
                             reduction="none").reshape(B, T).mean(dim=1)      # [B]
    s_top = logits_s.float().gather(-1, top_ids_t) / float(temp)              # [B, T, K]
    t_top = top_vals_t.float() / float(temp)                                  # [B, T, K]
    p_t = torch.softmax(t_top, dim=-1)
    log_p_t = F.log_softmax(t_top, dim=-1)
    log_p_s = F.log_softmax(s_top, dim=-1)
    kl_per = (p_t * (log_p_t - log_p_s)).sum(dim=-1).mean(dim=1) * (float(temp) ** 2)  # [B]
    per_row = ce_per + float(kl_weight) * kl_per
    if weights is not None:
        w = weights.float()
        w_sum = w.sum().clamp(min=1e-6)
        loss = (per_row * w).sum() / w_sum
        ce_val = float(((ce_per * w).sum() / w_sum).detach().item())
        kl_val = float(((kl_per * w).sum() / w_sum).detach().item())
    else:
        loss = per_row.mean()
        ce_val = float(ce_per.mean().detach().item())
        kl_val = float(kl_per.mean().detach().item())
    return loss, {"final_ce": ce_val, "final_kl": kl_val}


def diffusion_dpo_rft_loss(l_pos_theta: torch.Tensor, l_pos_ref: torch.Tensor,
                           l_neg_theta: torch.Tensor, l_neg_ref: torch.Tensor,
                           weights: torch.Tensor | None = None,
                           *, beta: float = 1.0, rft_weight: float = 0.25,
                           dpo_weight: float = 1.0) -> tuple[torch.Tensor, dict]:
    """Rao-Blackwellized Diffusion-DPO loss + RFT positive denoising anchor (no REINFORCE, no adv<0 collapse).

    Lower denoising CE loss = higher log-likelihood:
      delta_pos = l_pos_theta - l_pos_ref  (want negative: model improves on y^+)
      delta_neg = l_neg_theta - l_neg_ref  (want positive: model shifts mass away from y^-)
      margin    = -beta * (delta_pos - delta_neg)
      L_dpo     = -logsigmoid(margin)
      L_total   = dpo_weight * L_dpo + rft_weight * l_pos_theta
    """
    delta_pos = l_pos_theta.float() - l_pos_ref.detach().float()
    delta_neg = l_neg_theta.float() - l_neg_ref.detach().float()
    margin = -float(beta) * (delta_pos - delta_neg)
    dpo_per = -F.logsigmoid(margin)
    rft_per = l_pos_theta.float()
    per_row = float(dpo_weight) * dpo_per + float(rft_weight) * rft_per
    if weights is not None:
        w = weights.float()
        w_sum = w.sum().clamp(min=1e-6)
        loss = (per_row * w).sum() / w_sum
        m_w = w > 0
        if m_w.any():
            dpo_v = float(dpo_per[m_w].mean().detach().item())
            rft_v = float(rft_per[m_w].mean().detach().item())
            mar_v = float(margin[m_w].mean().detach().item())
            acc_v = float((margin[m_w] > 0).float().mean().detach().item())
        else:
            dpo_v = rft_v = mar_v = acc_v = 0.0
    else:
        loss = per_row.mean()
        dpo_v = float(dpo_per.mean().detach().item())
        rft_v = float(rft_per.mean().detach().item())
        mar_v = float(margin.mean().detach().item())
        acc_v = float((margin > 0).float().mean().detach().item())
    return loss, {"dpo_loss": dpo_v, "rft_loss": rft_v, "margin": mar_v, "pref_acc": acc_v}


# ------------------------------------------------------------------ datasets & grading helpers
def prompt_text_of(row: dict) -> str:
    if row["dataset"] == "math":
        return D.user_text(row)
    return code_user_text(row)


def grade_rows_mixed(rows: list[dict], texts: list[str], timeout: float = 2.0) -> list[dict]:
    """Grades a mixed batch of MBPP / HumanEval / MATH rows cleanly."""
    assert len(rows) == len(texts)
    out: list[dict | None] = [None] * len(rows)
    code_idx, code_rows, code_texts = [], [], []
    for i, (r, txt) in enumerate(zip(rows, texts)):
        if r["dataset"] == "math":
            res = reward_of(txt, r["gold"])
            ok = bool(res["reward"])
            out[i] = {"passed": ok, "pass_frac": 1.0 if ok else 0.0, "syntax_ok": bool(res.get("boxed"))}
        else:
            code_idx.append(i)
            code_rows.append(r)
            code_texts.append(txt)
    if code_rows:
        c_grades = grade_batch(code_rows, code_texts, timeout=timeout)
        for i, gd in zip(code_idx, c_grades):
            out[i] = {
                "passed": bool(gd["passed"]),
                "pass_frac": float(gd["pass_frac"]),
                "syntax_ok": bool(gd["syntax_ok"]),
            }
    return out  # type: ignore[return-value]


def load_train_pools(seed: int = 0) -> dict[str, list[dict]]:
    """Loads disjoint MBPP train (374) and MATH train L2-L5 (~8k, excluding all 500 dev_ids)."""
    mbpp_tr = load_code_dataset("mbpp_train", auto_download=False)
    dev_uids = {r["uid"] for r in D.dev_rows(500)}
    math_l25 = [
        r for r in D.load("math_train12k")
        if r["uid"].startswith("train/") and r["uid"] not in dev_uids and r["level"] in (2, 3, 4, 5)
    ]
    math_l35 = [r for r in math_l25 if r["level"] in (3, 4, 5)]
    mbpp_tr.sort(key=lambda r: r["uid"])
    math_l25.sort(key=lambda r: r["uid"])
    math_l35.sort(key=lambda r: r["uid"])
    random.Random(seed + 101).shuffle(mbpp_tr)
    random.Random(seed + 202).shuffle(math_l25)
    random.Random(seed + 303).shuffle(math_l35)
    return {"mbpp": mbpp_tr, "math_l25": math_l25, "math_l35": math_l35}


def load_eval_panels(smoke: bool = False, seed: int = 1234) -> dict[str, dict[str, list[dict]]]:
    """Fixed held-out Dev (mbpp_val + math_dev L3-L5) and Final Test (mbpp_test + humaneval + math500)."""
    mbpp_val = load_code_dataset("mbpp_val", auto_download=False)
    dev_all = D.dev_rows(500)
    by_lv: dict[int, list[dict]] = {3: [], 4: [], 5: []}
    for r in dev_all:
        if r["level"] in by_lv:
            by_lv[r["level"]].append(r)

    mbpp_test = load_code_dataset("mbpp_test", auto_download=False)
    humaneval = load_code_dataset("humaneval", auto_download=False)
    math500 = D.load("math500")

    if smoke:
        dev = {
            "mbpp_val": mbpp_val[:4],
            "math_dev": [by_lv[3][0], by_lv[4][0], by_lv[5][0], by_lv[3][1]],
        }
        test = {
            "mbpp_test": sample_code_rows(mbpp_test, 4, seed),
            "humaneval": sample_code_rows(humaneval, 4, seed),
            "math500": D.sample_rows(math500, 4, seed, stratify_level=True),
        }
    else:
        math_dev = []
        for lv in (3, 4, 5):
            math_dev.extend(by_lv[lv][:30])                                    # 90 L3-L5 problems
        dev = {
            "mbpp_val": mbpp_val,                                              # all 90 MBPP val
            "math_dev": math_dev,                                              # 90 MATH L3-L5 dev
        }
        test = {
            "mbpp_test": sample_code_rows(mbpp_test, 200, seed),               # 200 MBPP test
            "humaneval": humaneval,                                            # all 164 HumanEval (OOD)
            "math500": D.sample_rows(math500, 200, seed, stratify_level=True), # 200 MATH-500
        }
    return {"dev": dev, "test": test}


# ------------------------------------------------------------------ engines
class TeacherDDIM16Recorder:
    """Runs frozen Sigma DDIM-16 (lora_disabled) and records 2-to-1 student checkpoints z_T[0..8]."""

    def __init__(self, model, tok, *, teacher_steps: int = 16, block: int = 32,
                 schedule: str = "log_snr", w: float = 3.0, tau: float = 0.3, top_k: int = 64):
        assert teacher_steps % 2 == 0
        self.smp = BlockSampler(model, tok, steps=teacher_steps, block=block, sampler="ddim",
                                schedule=schedule, check_finite=True)
        self.model = model
        self.tok = tok
        self.device = self.smp.device
        self.steps = int(teacher_steps)
        self.student_steps = self.steps // 2
        self.block = int(block)
        self.w = float(w)
        self.tau = float(tau)
        self.top_k = int(top_k)

    @torch.no_grad()
    def record_rollout(self, prompt_ids_list: list[list[int]], seeds: list[int], *,
                       max_new_tokens: int = 512, max_blocks_per_traj: int = 6,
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
                z = smp._row_noise([seeds[i] for i in alive], block_idx)
                x_selfcond = None

                # Store checkpoints at even teacher steps i = 0, 2, ..., steps (9 points for DDIM-16 -> DDIM-8)
                z_ckpts: list[torch.Tensor] = []
                xsc_ckpts: list[torch.Tensor] = []

                for i in range(steps + 1):
                    if i % 2 == 0:
                        z_ckpts.append(z.detach().half().cpu())
                        if x_selfcond is not None:
                            xsc_ckpts.append(x_selfcond.detach().half().cpu())
                        else:
                            xsc_ckpts.append(torch.zeros((cur, block, smp.ed), dtype=torch.float16))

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

                # Stack [cur, student_steps+1, block, ed] on CPU
                z_stack = torch.stack(z_ckpts, dim=1)
                xsc_stack = torch.stack(xsc_ckpts, dim=1)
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
                        "z_T": z_stack[r_idx],         # [9, block, ed] fp16
                        "xsc_T": xsc_stack[r_idx],     # [9, block, ed] fp16
                        "y_T": tok_c[r_idx],           # [block] int32
                        "top_ids_T": tids_c[r_idx],    # [block, K] int32
                        "top_vals_T": tvals_c[r_idx],  # [block, K] fp16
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


@torch.no_grad()
def generate_with_lora(smp: BlockSampler, prompt_ids_list: list[list[int]], seeds: list[int], *,
                       w: float = 3.0, tau: float = 0.3, max_new_tokens: int = 512,
                       use_lora: bool = True) -> list[dict]:
    """Runs BlockSampler.generate with LoRA enabled or disabled, returning decoded rows."""
    set_lora_enabled(smp.model.encoder, use_lora)
    rows, _ = smp.generate(
        prompt_ids_list, seeds=seeds, guidance=w, score_temp=tau,
        max_new_tokens=max_new_tokens, stop_at_eos=True, noise="per_row",
    )
    for r in rows:
        r["text"] = smp.decode(r["tokens"])
    return rows


# ------------------------------------------------------------------ Arm 1 update: Few-Step Distillation
def update_fewstep_distill(smp_student: BlockSampler, opt: torch.optim.Optimizer,
                           prompt_ids_list: list[list[int]], teacher_rows: list[dict],
                           traj_weights: list[float], world: int, *,
                           w: float = 3.0, tau: float = 0.3, beta_tf: float = 1.0,
                           minibatch: int = 4, grad_accum: int = 2,
                           ce_weight: float = 0.15, kl_weight: float = 0.5,
                           max_seq_len: int = 2048) -> dict:
    """Deadlock-free 2-GPU Progressive 2-to-1 DDIM-16 -> DDIM-8 trajectory distillation update."""
    model, dev, block, s_steps = smp_student.model, smp_student.device, smp_student.block, smp_student.steps
    e_rms = float(smp_student.E.float().pow(2).mean().sqrt().item())
    pre_cap = max(64, max_seq_len - block)

    items = [
        (p_ids, smp_rec, float(wt))
        for p_ids, row, wt in zip(prompt_ids_list, teacher_rows, traj_weights)
        for smp_rec in row["samples"]
    ]
    counts = gather_list(len(items), world)
    total_n = int(sum(counts))
    if total_n == 0 or min(counts) == 0:
        return {"updated": False, "n_blocks": 0}

    items.sort(key=lambda x: len(x[0]) + len(x[1]["prefix"]))
    batches = [items[s:s + minibatch] for s in range(0, len(items), minibatch)]
    random.Random(total_n + 31).shuffle(batches)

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
            z_T = torch.stack([x[1]["z_T"] for x in bt]).to(dev, dtype=torch.float32)       # [B, 9, T, ed]
            xsc_T = torch.stack([x[1]["xsc_T"] for x in bt]).to(dev, dtype=torch.float32)   # [B, 9, T, ed]
            y_T = torch.stack([x[1]["y_T"] for x in bt]).to(dev, dtype=torch.long)          # [B, T]
            tids_T = torch.stack([x[1]["top_ids_T"] for x in bt]).to(dev, dtype=torch.long)
            tvals_T = torch.stack([x[1]["top_vals_T"] for x in bt]).to(dev, dtype=torch.float32)
            w_bt = torch.tensor([x[2] for x in bt], dtype=torch.float32, device=dev)

            with torch.no_grad():
                cache_pol, kv_pol, plen_pol, _ = smp_student._encode_prompts(pre_seqs)
                bpos_pol = plen_pol[:, None] + torch.arange(block, device=dev)[None]

            z_prev = z_T[:, 0]
            xsc_prev = None
            has_pos_w = bool((w_bt > 0).any().item())

            for k in range(s_steps + 1):
                if k == 0:
                    z_in = z_T[:, 0]
                    xsc_in = None
                else:
                    z_in = float(beta_tf) * z_T[:, k] + (1.0 - float(beta_tf)) * z_prev
                    xsc_in = float(beta_tf) * xsc_T[:, k] + (1.0 - float(beta_tf)) * xsc_prev

                gamma_k = smp_student.grid[k:k + 1]
                with torch.enable_grad():
                    logits_s, x_rec_s, cond_mean_s, _ = model._denoise_block(
                        z_in.double(), gamma_k, cache_pol, kv_pol, bpos_pol, smp_student.E, xsc_in, w
                    )
                    if not logits_s.requires_grad:
                        raise RuntimeError("fewstep_distill: _denoise_block logits have requires_grad=False!")

                    if k < s_steps:
                        z_next_s = ddim_transition(z_in, x_rec_s, gamma_k, smp_student.grid[k + 1:k + 2], tau=tau)
                        loss_k, st_k = distill_step_loss(
                            z_next_s, z_T[:, k + 1], logits_s, y_T, e_rms, weights=w_bt, ce_weight=ce_weight
                        )
                        z_prev = z_next_s.detach()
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


# ------------------------------------------------------------------ Arm 2 update: Diffusion-DPO + RFT
def _extract_block_and_mask(resp_toks: list[int], blk_idx: int, block: int,
                            eos_set: set[int], pad_id: int) -> tuple[list[int], list[int], list[bool]]:
    """Returns `(prefix_toks, target_block [block], valid_mask [block])` masking tokens after first EOS."""
    start = blk_idx * block
    prefix = resp_toks[:start]
    seg = resp_toks[start:start + block]
    tgt = []
    vm = []
    seen_eos = False
    for j in range(block):
        if j < len(seg) and not seen_eos:
            t = int(seg[j])
            tgt.append(t)
            vm.append(True)
            if t in eos_set:
                seen_eos = True
        else:
            tgt.append(int(pad_id))
            vm.append(False)
    if not any(vm):
        vm[0] = True
    return prefix, tgt, vm


def _masked_ce(logits: torch.Tensor, target: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Per-row masked cross-entropy loss [B] averaged over valid tokens."""
    B, T, V_sz = logits.shape
    ce = F.cross_entropy(logits.float().reshape(B * T, V_sz), target.reshape(B * T),
                         reduction="none").reshape(B, T)
    m = mask.float()
    return (ce * m).sum(dim=1) / m.sum(dim=1).clamp(min=1.0)


def build_dpo_pairs(prompt_ids_list: list[list[int]], group_size: int,
                    rollout_rows: list[dict], grades: list[dict],
                    max_pairs_per_prompt: int = 3) -> tuple[list[dict], int, int]:
    """Forms strict (y^+, y^-) preference pairs from mixed groups. Returns `(pairs, n_mixed, n_prompts)`."""
    n_prompts = len(prompt_ids_list) // group_size
    pairs: list[dict] = []
    n_mixed = 0
    for pi in range(n_prompts):
        s, e = pi * group_size, (pi + 1) * group_size
        p_ids = prompt_ids_list[s]
        pos = [rollout_rows[i] for i in range(s, e) if grades[i]["passed"] and len(rollout_rows[i]["tokens"]) > 0]
        neg = [rollout_rows[i] for i in range(s, e) if (not grades[i]["passed"]) and len(rollout_rows[i]["tokens"]) > 0]
        if not pos or not neg:
            continue
        n_mixed += 1
        # Prefer finished, concise passing solutions as y^+
        pos.sort(key=lambda r: (0 if r["finished"] else 1, len(r["tokens"])))
        neg.sort(key=lambda r: len(r["tokens"]))
        n_take = min(max_pairs_per_prompt, max(len(pos), len(neg)))
        for k in range(n_take):
            pairs.append({
                "p_ids": p_ids,
                "y_pos": pos[k % len(pos)]["tokens"],
                "y_neg": neg[k % len(neg)]["tokens"],
            })
    return pairs, n_mixed, n_prompts


def update_diff_rft_dpo(smp: BlockSampler, opt: torch.optim.Optimizer,
                        pairs: list[dict], world: int, *,
                        n_blocks_per_pair: int = 3, m_timesteps: int = 2,
                        beta: float = 1.0, rft_weight: float = 0.25,
                        grad_accum: int = 4, max_seq_len: int = 2048,
                        rng_seed: int = 0) -> dict:
    """Deadlock-free 2-GPU Rao-Blackwellized Diffusion-DPO + RFT anchor update on Sigma LoRA."""
    model, dev, block, steps = smp.model, smp.device, smp.block, smp.steps
    pre_cap = max(64, max_seq_len - block)
    rng = random.Random(rng_seed)

    # Expand pairs into (prefix_pos, tgt_pos, vm_pos, prefix_neg, tgt_neg, vm_neg, t_idx, weight) micro-items
    micro_items: list[dict] = []
    for pr in pairs:
        nb_pos = max(1, math.ceil(len(pr["y_pos"]) / block))
        nb_neg = max(1, math.ceil(len(pr["y_neg"]) / block))
        # Sample block indices (biased to overlap prefix where possible, plus uniform coverage)
        k_blk = min(n_blocks_per_pair, max(nb_pos, nb_neg))
        for _ in range(k_blk):
            bp = rng.randrange(nb_pos)
            bn = min(bp, nb_neg - 1) if rng.random() < 0.6 else rng.randrange(nb_neg)
            pre_p, tgt_p, vm_p = _extract_block_and_mask(pr["y_pos"], bp, block, smp.eos_set, smp.pad_id)
            pre_n, tgt_n, vm_n = _extract_block_and_mask(pr["y_neg"], bn, block, smp.eos_set, smp.pad_id)
            for _ in range(m_timesteps):
                t_idx = rng.randrange(steps)                                   # 0 .. steps-1
                micro_items.append({
                    "seq_p": (pr["p_ids"] + pre_p)[-pre_cap:],
                    "tgt_p": tgt_p, "vm_p": vm_p,
                    "seq_n": (pr["p_ids"] + pre_n)[-pre_cap:],
                    "tgt_n": tgt_n, "vm_n": vm_n,
                    "t_idx": t_idx, "w": 1.0,
                })

    total_n, max_n = _sync_item_count(len(micro_items), world)
    if total_n == 0:
        return {"updated": False, "n_items": 0}

    # If this rank had 0 mixed pairs while peer rank had >0, synthesize a 0-weight dummy to stay synced
    if not micro_items:
        dummy_tok = [int(smp.pad_id)] * block
        dummy_vm = [True] + [False] * (block - 1)
        micro_items = [{
            "seq_p": [int(smp.pad_id)], "tgt_p": dummy_tok, "vm_p": dummy_vm,
            "seq_n": [int(smp.pad_id)], "tgt_n": dummy_tok, "vm_n": dummy_vm,
            "t_idx": 0, "w": 0.0,
        }]
    rng.shuffle(micro_items)

    n_opt_local = max(1, math.ceil(len(micro_items) / grad_accum))
    n_opt_sync = max(gather_list(n_opt_local, world))
    need_items = n_opt_sync * grad_accum
    if len(micro_items) < need_items:
        pad_src = dict(micro_items[0], w=0.0)
        while len(micro_items) < need_items:
            micro_items.append(pad_src)

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    opt.zero_grad(set_to_none=True)
    stat_accum = collections.defaultdict(list)
    gen = torch.Generator(device=dev).manual_seed(rng_seed + 777)

    for oi in range(n_opt_sync):
        chunk = micro_items[oi * grad_accum:(oi + 1) * grad_accum]
        for it in chunk:
            seqs = [it["seq_p"], it["seq_n"]]
            tgts = torch.tensor([it["tgt_p"], it["tgt_n"]], dtype=torch.long, device=dev)
            vms = torch.tensor([it["vm_p"], it["vm_n"]], dtype=torch.bool, device=dev)
            gamma_t = smp.grid[it["t_idx"]:it["t_idx"] + 1]
            eps = torch.randn((2, block, smp.ed), device=dev, dtype=torch.float32, generator=gen)
            z_t = forward_noise_block(smp.E, tgts, gamma_t, eps)

            # 1. Frozen reference denoising CE (LoRA disabled, guidance=1.0 -> 2x faster exact conditional ELBO)
            with torch.no_grad(), lora_disabled(model.encoder):
                c_ref, kv_ref, pl_ref, _ = smp._encode_prompts(seqs)
                bp_ref = pl_ref[:, None] + torch.arange(block, device=dev)[None]
                lg_ref, _, _, _ = model._denoise_block(z_t, gamma_t, c_ref, kv_ref, bp_ref, smp.E, None, 1.0)
                l_ref = _masked_ce(lg_ref, tgts, vms)                          # [2]: [pos, neg]
                del c_ref, kv_ref, lg_ref

            # 2. Policy denoising CE (LoRA enabled, guidance=1.0) on EXACT SAME (z_t, gamma_t)
            set_lora_enabled(model.encoder, True)
            with torch.no_grad():
                c_pol, kv_pol, pl_pol, _ = smp._encode_prompts(seqs)
                bp_pol = pl_pol[:, None] + torch.arange(block, device=dev)[None]
            with torch.enable_grad():
                lg_pol, _, _, _ = model._denoise_block(z_t, gamma_t, c_pol, kv_pol, bp_pol, smp.E, None, 1.0)
                if not lg_pol.requires_grad:
                    raise RuntimeError("diff_rft_dpo: _denoise_block logits have requires_grad=False!")
                l_pol = _masked_ce(lg_pol, tgts, vms)
                wt = torch.tensor([it["w"]], dtype=torch.float32, device=dev)
                loss, st = diffusion_dpo_rft_loss(
                    l_pol[0:1], l_ref[0:1], l_pol[1:2], l_ref[1:2],
                    weights=wt, beta=beta, rft_weight=rft_weight,
                )
                ((loss * it["w"]) / len(chunk)).backward()
                del c_pol, kv_pol, lg_pol

            if it["w"] > 0.0:
                for sk, sv in st.items():
                    stat_accum[sk].append(sv)

        if world > 1:
            for p in trainable:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                dist.all_reduce(p.grad, op=dist.ReduceOp.AVG)
        gnorm = float(torch.nn.utils.clip_grad_norm_(trainable, 1.0).item())
        opt.step()
        opt.zero_grad(set_to_none=True)
        stat_accum["grad_norm"].append(gnorm)

    return {"updated": True, "n_items": total_n, **{k: float(np.mean(v)) for k, v in stat_accum.items()}}


# ------------------------------------------------------------------ distributed paired evaluation
def evaluate_panel_dist(smp: BlockSampler, panel_by_ds: dict[str, list[dict]], add_bos: bool, *,
                        w: float = 3.0, tau: float = 0.3, use_lora: bool = True,
                        eval_bs: int = 16, cap_code: int = 512, cap_math: int = 1024,
                        seed_offset: int = 90000, timeout: float = 2.0,
                        rank: int = 0, world: int = 1) -> dict:
    """Evaluates a multi-dataset panel sharded across `world` GPUs and gathers exact per-uid maps."""
    t0 = time.time()
    local_res: dict[str, dict[str, dict]] = {}

    for ds_name, rows in panel_by_ds.items():
        mine = rows[rank::world]
        p_ids = [encode(smp.tok, prompt_text_of(r), add_bos) for r in mine]
        order = sorted(range(len(mine)), key=lambda i: len(p_ids[i]))
        max_tok = cap_math if ds_name.startswith("math") else cap_code
        ds_map: dict[str, dict] = {}

        for s in range(0, len(order), eval_bs):
            idxs = order[s:s + eval_bs]
            bt_rows = [mine[i] for i in idxs]
            bt_pids = [p_ids[i] for i in idxs]
            bt_seeds = [noise_seed(r["uid"], seed_offset) for r in bt_rows]
            gen_rows = generate_with_lora(
                smp, bt_pids, bt_seeds, w=w, tau=tau, max_new_tokens=max_tok, use_lora=use_lora
            )
            grades = grade_rows_mixed(bt_rows, [g["text"] for g in gen_rows], timeout=timeout)
            for r, g, gd in zip(bt_rows, gen_rows, grades):
                ds_map[r["uid"]] = {
                    "passed": int(bool(gd["passed"])),
                    "pass_frac": float(gd["pass_frac"]),
                    "syntax_ok": int(bool(gd["syntax_ok"])),
                    "finished": int(bool(g["finished"])),
                    "n_tokens": len(g["tokens"]),
                }
        local_res[ds_name] = ds_map

    gathered = gather_list(local_res, world)
    merged: dict[str, dict[str, dict]] = {ds: {} for ds in panel_by_ds}
    for part in gathered:
        for ds, mp in part.items():
            merged[ds].update(mp)

    summary_by_ds: dict[str, dict] = {}
    all_pass, all_frac, all_fin, all_len = [], [], [], []
    for ds, mp in merged.items():
        vals = list(mp.values())
        acc = float(np.mean([v["passed"] for v in vals])) if vals else float("nan")
        frac = float(np.mean([v["pass_frac"] for v in vals])) if vals else float("nan")
        fin = float(np.mean([v["finished"] for v in vals])) if vals else float("nan")
        syn = float(np.mean([v["syntax_ok"] for v in vals])) if vals else float("nan")
        mlen = float(np.mean([v["n_tokens"] for v in vals])) if vals else float("nan")
        summary_by_ds[ds] = {"n": len(vals), "acc": acc, "frac": frac, "finished": fin, "syntax_ok": syn, "mean_len": mlen}
        all_pass.extend(v["passed"] for v in vals)
        all_frac.extend(v["pass_frac"] for v in vals)
        all_fin.extend(v["finished"] for v in vals)
        all_len.extend(v["n_tokens"] for v in vals)

    return {
        "combined": {
            "n": len(all_pass),
            "acc": float(np.mean(all_pass)) if all_pass else float("nan"),
            "frac": float(np.mean(all_frac)) if all_frac else float("nan"),
            "finished": float(np.mean(all_fin)) if all_fin else float("nan"),
            "mean_len": float(np.mean(all_len)) if all_len else float("nan"),
        },
        "by_ds": summary_by_ds,
        "per_uid": merged,
        "elapsed_s": round(time.time() - t0, 1),
    }


def paired_delta_against(eval_res: dict, base_eval: dict | None, n_boot: int = 1000) -> dict | None:
    if not base_eval:
        return None
    per_c = eval_res.get("per_uid") or {}
    per_b = base_eval.get("per_uid") or {}
    diffs, groups = [], []
    wins = losses = 0
    for ds in sorted(set(per_c) & set(per_b)):
        for u in sorted(set(per_c[ds]) & set(per_b[ds])):
            cv = int(per_c[ds][u]["passed"])
            bv = int(per_b[ds][u]["passed"])
            diffs.append(float(cv - bv))
            groups.append(f"{ds}:{u}")
            if cv > bv:
                wins += 1
            elif cv < bv:
                losses += 1
    if not diffs:
        return None
    ci = paired_ci(diffs, groups, n_boot=n_boot, seed=0)
    ci["wins"] = wins
    ci["losses"] = losses
    return ci


# ------------------------------------------------------------------ Phase 0 baseline worker
def run_phase0_worker(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rank, world = int(args.rank), int(args.world)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(spec["model_path"], device)
    panels = load_eval_panels(smoke=spec["smoke"], seed=spec["seed"])
    out_dir = Path(spec["out_dir"])

    res_local: dict[str, dict[str, dict[str, dict]]] = {}
    for steps in (8, 16, 32):
        key = f"ddim_{steps}"
        smp = BlockSampler(model, tok, steps=steps, block=32, sampler="ddim", schedule="log_snr", check_finite=True)
        res_local[key] = {}
        for panel_name in ("dev", "test"):
            res_local[key][panel_name] = {}
            for ds_name, rows in panels[panel_name].items():
                mine = rows[rank::world]
                p_ids = [encode(tok, prompt_text_of(r), spec["add_bos"]) for r in mine]
                order = sorted(range(len(mine)), key=lambda i: len(p_ids[i]))
                max_tok = spec["cap_math"] if ds_name.startswith("math") else spec["cap_code"]
                ds_map: dict[str, dict] = {}
                for s in range(0, len(order), spec["eval_bs"]):
                    idxs = order[s:s + spec["eval_bs"]]
                    bt_r = [mine[i] for i in idxs]
                    bt_p = [p_ids[i] for i in idxs]
                    bt_s = [noise_seed(r["uid"], 90000) for r in bt_r]
                    gen = generate_with_lora(smp, bt_p, bt_s, w=spec["w"], tau=spec["tau"],
                                             max_new_tokens=max_tok, use_lora=False)
                    gds = grade_rows_mixed(bt_r, [g["text"] for g in gen], timeout=spec["exec_timeout"])
                    for r, g, gd in zip(bt_r, gen, gds):
                        ds_map[r["uid"]] = {
                            "passed": int(bool(gd["passed"])),
                            "pass_frac": float(gd["pass_frac"]),
                            "syntax_ok": int(bool(gd["syntax_ok"])),
                            "finished": int(bool(g["finished"])),
                            "n_tokens": len(g["tokens"]),
                        }
                res_local[key][panel_name][ds_name] = ds_map
        log(f"[phase0 r{rank}] finished frozen {key}")

    jdump(res_local, out_dir / f"phase0_r{rank}.json")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ Arm training loops (2-GPU DDP)
def _write_phase(arm_dir: Path, rank: int, state: str, step: int, extra: str = "") -> None:
    if rank == 0:
        _atomic_jdump({"state": state, "step": step, "extra": extra, "ts": time.time()}, arm_dir / "phase.json")


def run_arm(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    arm = spec["arm"]
    rank, world, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    out_dir = Path(spec["out_dir"])
    arm_dir = out_dir / arm
    if rank == 0:
        arm_dir.mkdir(parents=True, exist_ok=True)
    barrier()

    _write_phase(arm_dir, rank, "loading", 0)
    model, tok = load_model(spec["model_path"], device)
    attach_lora(model.encoder, r=int(spec["lora_r"]), alpha=float(spec["lora_alpha"]),
                dropout=0.0, start_layer=int(spec["lora_start_layer"]))
    n_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)

    baselines = jload(out_dir / "baselines.json", {})
    panels = load_eval_panels(smoke=spec["smoke"], seed=spec["seed"])
    pools = load_train_pools(seed=spec["seed"] + (11 if arm == "fewstep_distill" else 29))

    eval_steps = 8 if arm == "fewstep_distill" else 16
    smp_eval = BlockSampler(model, tok, steps=eval_steps, block=32, sampler="ddim", schedule="log_snr", check_finite=True)

    teacher_rec = None
    if arm == "fewstep_distill":
        teacher_rec = TeacherDDIM16Recorder(
            model, tok, teacher_steps=16, block=32, schedule="log_snr", w=spec["w"], tau=spec["tau"]
        )
        # Verify 2-to-1 grid alignment between DDIM-16 and DDIM-8
        if not torch.allclose(smp_eval.grid.float(), teacher_rec.smp.grid[::2].float(), atol=1e-4):
            if rank == 0:
                log(f"[{arm}] WARN: grid_8 != grid_16[::2]; aligning student grid to teacher[::2]")
            smp_eval.grid = teacher_rec.smp.grid[::2].clone()

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    lr = float(spec["lr"])
    opt = torch.optim.AdamW(trainable, lr=lr, weight_decay=0.01)

    metrics_path = arm_dir / "metrics.jsonl"
    evals_path = arm_dir / "evals.jsonl"
    best_path = arm_dir / "best.pt"
    latest_path = arm_dir / "latest.pt"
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
            log(f"[{arm}] resumed from step={step}, trajs={trajs_done}, best_dev={100*best_dev:.2f}% (st {best_step})")
    barrier()

    if rank == 0:
        log(f"[{arm}] started on {world} GPU(s) | trainable LoRA={n_trainable/1e6:.2f}M | lr={lr:g} | "
            f"budget={spec['hours']:.2f}h | eval=DDIM-{eval_steps}")

    t_start = time.time()
    # Reserve final 12% (min 20 min on full run, 20s on smoke) for final test eval
    reserve_s = 20.0 if spec["smoke"] else max(1200.0, 0.10 * spec["hours"] * 3600.0)
    train_deadline = t_start + max(60.0, spec["hours"] * 3600.0 - reserve_s)
    max_steps = int(spec["max_steps"])
    eval_every = int(spec["eval_every"])
    mbpp_pool = pools["mbpp"]
    math_pool = pools["math_l25"] if arm == "fewstep_distill" else pools["math_l35"]
    idx_mbpp = step * 8
    idx_math = step * 8
    did_dev_eval = (best_step > 0)

    def _run_dev_eval(cur_step: int, cur_trajs: int) -> None:
        nonlocal best_dev, best_step, did_dev_eval
        did_dev_eval = True
        _write_phase(arm_dir, rank, "eval_dev", cur_step)
        ev = evaluate_panel_dist(
            smp_eval, panels["dev"], spec["add_bos"],
            w=spec["w"], tau=spec["tau"], use_lora=True,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            d8 = paired_delta_against(ev, baselines.get("ddim_8", {}).get("dev"))
            d16 = paired_delta_against(ev, baselines.get("ddim_16", {}).get("dev"))
            d32 = paired_delta_against(ev, baselines.get("ddim_32", {}).get("dev"))
            rec = {
                "panel": "dev", "step": cur_step, "trajs": cur_trajs,
                "combined": ev["combined"], "by_ds": ev["by_ds"],
                "delta_vs_8": d8, "delta_vs_16": d16, "delta_vs_32": d32,
                "elapsed_s": ev["elapsed_s"], "ts": time.time(),
            }
            append_jsonl(evals_path, rec)
            score = ev["combined"]["acc"] + 1e-4 * ev["combined"]["frac"]
            if score > best_dev:
                best_dev = score
                best_step = cur_step
                _atomic_torch_save({
                    "lora": lora_state_dict(model.encoder),
                    "step": cur_step, "trajs": cur_trajs,
                    "dev_acc": ev["combined"]["acc"], "best_dev": best_dev, "best_step": best_step,
                }, best_path)
            log(f"[{arm}] DEV st={cur_step}: comb={100*ev['combined']['acc']:.2f}% "
                f"(mbpp={100*ev['by_ds']['mbpp_val']['acc']:.1f}%, math={100*ev['by_ds']['math_dev']['acc']:.1f}%) "
                f"in {ev['elapsed_s']:.0f}s | best_st={best_step}")
        barrier()

    while step < max_steps:
        should_stop = (time.time() >= train_deadline) or stop_file.exists()
        if any(gather_list(should_stop, world)):
            break

        step += 1
        _write_phase(arm_dir, rank, "train", step)
        t_step = time.time()

        if arm == "fewstep_distill":
            # 2 MBPP + 2 MATH prompts per rank (= 8 prompts global) -> teacher DDIM-16 rollouts
            n_half = 1 if spec["smoke"] else 2
            my_rows = []
            for j in range(n_half):
                my_rows.append(mbpp_pool[(idx_mbpp + rank * n_half + j) % len(mbpp_pool)])
                my_rows.append(math_pool[(idx_math + rank * n_half + j) % len(math_pool)])
            idx_mbpp += world * n_half
            idx_math += world * n_half

            p_ids = [encode(tok, prompt_text_of(r), spec["add_bos"]) for r in my_rows]
            seeds = [noise_seed(f"{r['uid']}#st{step}", rank * 100 + j) for j, r in enumerate(my_rows)]
            t_roll0 = time.time()
            # Generate code and math separately if caps differ, keeping aligned order
            t_rows = teacher_rec.record_rollout(
                p_ids, seeds, max_new_tokens=spec["train_cap"],
                max_blocks_per_traj=3 if spec["smoke"] else 6,
                rng_seed=step * 131 + rank,
            )
            grades = grade_rows_mixed(my_rows, [r["text"] for r in t_rows], timeout=spec["exec_timeout"])
            t_roll = time.time() - t_roll0

            weights = [1.0 if gd["passed"] else 0.25 for gd in grades]
            beta_tf = max(0.25, 1.0 - 0.75 * (step / 120.0))
            t_upd0 = time.time()
            upd = update_fewstep_distill(
                smp_eval, opt, p_ids, t_rows, weights, world,
                w=spec["w"], tau=spec["tau"], beta_tf=beta_tf,
                minibatch=2 if spec["smoke"] else 4,
                grad_accum=1 if spec["smoke"] else 2,
                ce_weight=0.15, kl_weight=0.5,
            )
            t_upd = time.time() - t_upd0

            local_rew = [1.0 if gd["passed"] else 0.0 for gd in grades]
            local_fin = [1.0 if r["finished"] else 0.0 for r in t_rows]
            all_rew = [x for sub in gather_list(local_rew, world) for x in sub]
            all_fin = [x for sub in gather_list(local_fin, world) for x in sub]
            trajs_done += len(all_rew)

            if rank == 0:
                mrec = {
                    "step": step, "trajs": trajs_done,
                    "teacher_acc": float(np.mean(all_rew)), "finished": float(np.mean(all_fin)),
                    "beta_tf": round(beta_tf, 3),
                    "z_loss": upd.get("z_loss", float("nan")),
                    "step_ce": upd.get("step_ce", float("nan")),
                    "final_ce": upd.get("final_ce", float("nan")),
                    "final_kl": upd.get("final_kl", float("nan")),
                    "grad_norm": upd.get("grad_norm", float("nan")),
                    "n_blocks": upd.get("n_blocks", 0),
                    "t_roll": round(t_roll, 1), "t_upd": round(t_upd, 1),
                    "step_s": round(time.time() - t_step, 1), "ts": time.time(),
                }
                append_jsonl(metrics_path, mrec)
                if step % 5 == 0 or spec["smoke"]:
                    log(f"[{arm}] st={step} trajs={trajs_done} z={mrec['z_loss']:.3f} "
                        f"fce={mrec['final_ce']:.3f} fkl={mrec['final_kl']:.3f} "
                        f"tf={beta_tf:.2f} ({mrec['step_s']:.0f}s)")

        else:
            # Arm 2: diff_rft_dpo (1 MBPP + 1 MATH prompt/rank x K=8 samples at DDIM-16, tau=0.55)
            K = 4 if spec["smoke"] else int(spec["group_size"])
            my_prompts = [
                mbpp_pool[(idx_mbpp + rank) % len(mbpp_pool)],
                math_pool[(idx_math + rank) % len(math_pool)],
            ]
            idx_mbpp += world
            idx_math += world

            exp_rows = [r for r in my_prompts for _ in range(K)]
            p_ids = [encode(tok, prompt_text_of(r), spec["add_bos"]) for r in exp_rows]
            seeds = [noise_seed(f"{r['uid']}#st{step}", k) for r in my_prompts for k in range(K)]

            t_roll0 = time.time()
            gen_rows = generate_with_lora(
                smp_eval, p_ids, seeds, w=spec["w"], tau=float(spec["tau_explore"]),
                max_new_tokens=spec["train_cap"], use_lora=True,
            )
            grades = grade_rows_mixed(exp_rows, [g["text"] for g in gen_rows], timeout=spec["exec_timeout"])
            t_roll = time.time() - t_roll0

            pairs, n_mixed, n_pr = build_dpo_pairs(p_ids, K, gen_rows, grades, max_pairs_per_prompt=3)
            t_upd0 = time.time()
            upd = update_diff_rft_dpo(
                smp_eval, opt, pairs, world,
                n_blocks_per_pair=2 if spec["smoke"] else 3,
                m_timesteps=1 if spec["smoke"] else 2,
                beta=float(spec["dpo_beta"]), rft_weight=float(spec["rft_weight"]),
                grad_accum=2 if spec["smoke"] else 4,
                rng_seed=step * 997 + rank,
            )
            t_upd = time.time() - t_upd0

            all_rew = [x for sub in gather_list([1.0 if g["passed"] else 0.0 for g in grades], world) for x in sub]
            all_fin = [x for sub in gather_list([1.0 if r["finished"] else 0.0 for r in gen_rows], world) for x in sub]
            tot_mixed = sum(gather_list(n_mixed, world))
            tot_pr = sum(gather_list(n_pr, world))
            tot_pairs = sum(gather_list(len(pairs), world))
            trajs_done += len(all_rew)

            if rank == 0:
                mrec = {
                    "step": step, "trajs": trajs_done,
                    "train_acc": float(np.mean(all_rew)), "finished": float(np.mean(all_fin)),
                    "mixed": f"{tot_mixed}/{tot_pr}", "n_pairs": tot_pairs,
                    "updated": bool(upd.get("updated", False)),
                    "dpo_loss": upd.get("dpo_loss", float("nan")),
                    "rft_loss": upd.get("rft_loss", float("nan")),
                    "margin": upd.get("margin", float("nan")),
                    "pref_acc": upd.get("pref_acc", float("nan")),
                    "grad_norm": upd.get("grad_norm", float("nan")),
                    "t_roll": round(t_roll, 1), "t_upd": round(t_upd, 1),
                    "step_s": round(time.time() - t_step, 1), "ts": time.time(),
                }
                append_jsonl(metrics_path, mrec)
                if step % 3 == 0 or spec["smoke"]:
                    log(f"[{arm}] st={step} trajs={trajs_done} rew={100*mrec['train_acc']:.1f}% "
                        f"mix={mrec['mixed']} dpo={mrec['dpo_loss']:.3f} rft={mrec['rft_loss']:.3f} "
                        f"pref={100*mrec['pref_acc']:.0f}% ({mrec['step_s']:.0f}s)")

        if rank == 0 and (step % 5 == 0 or step == max_steps):
            _atomic_torch_save({
                "lora": lora_state_dict(model.encoder), "opt": opt.state_dict(),
                "step": step, "trajs": trajs_done, "best_dev": best_dev, "best_step": best_step,
            }, latest_path)

        if step % eval_every == 0:
            _run_dev_eval(step, trajs_done)

    # Ensure at least one dev eval before loading best.pt for final test eval (synced on ALL ranks!)
    if not did_dev_eval:
        _run_dev_eval(step, trajs_done)

    # Save final latest checkpoint & load best.pt for final held-out test panel (MBPP test + HumanEval OOD + MATH-500)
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
        eval_ckpt_step = int(ck_best.get("step", step))
    else:
        eval_ckpt_step = step
    barrier()

    _write_phase(arm_dir, rank, "eval_test_final", eval_ckpt_step)
    ev_test = evaluate_panel_dist(
        smp_eval, panels["test"], spec["add_bos"],
        w=spec["w"], tau=spec["tau"], use_lora=True,
        eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
        timeout=spec["exec_timeout"], rank=rank, world=world,
    )
    if rank == 0:
        d8 = paired_delta_against(ev_test, baselines.get("ddim_8", {}).get("test"))
        d16 = paired_delta_against(ev_test, baselines.get("ddim_16", {}).get("test"))
        d32 = paired_delta_against(ev_test, baselines.get("ddim_32", {}).get("test"))
        append_jsonl(evals_path, {
            "panel": "test_final", "step": eval_ckpt_step, "trajs": trajs_done,
            "combined": ev_test["combined"], "by_ds": ev_test["by_ds"],
            "delta_vs_8": d8, "delta_vs_16": d16, "delta_vs_32": d32,
            "elapsed_s": ev_test["elapsed_s"], "ts": time.time(),
        })
        log(f"[{arm}] FINAL TEST (best st={eval_ckpt_step}): comb={100*ev_test['combined']['acc']:.2f}% | "
            f"mbpp={100*ev_test['by_ds']['mbpp_test']['acc']:.1f}% "
            f"he={100*ev_test['by_ds']['humaneval']['acc']:.1f}% "
            f"math={100*ev_test['by_ds']['math500']['acc']:.1f}%")
    _write_phase(arm_dir, rank, "done", step)
    barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ------------------------------------------------------------------ live reporting
def _fmt_delta(d: dict | None) -> str:
    if not d or math.isnan(d.get("mean", float("nan"))):
        return "—"
    return f"{100*d['mean']:+.2f}pp [{100*d['lo']:+.2f}, {100*d['hi']:+.2f}]"


def _fmt_wl(d: dict | None) -> str:
    if not d:
        return "—"
    return f"+{d.get('wins', 0)} / -{d.get('losses', 0)}"


def write_suite_report(out_dir: Path, run_name: str, arms: list[str],
                       t0: float, hours_budget: float,
                       proc_states: dict[str, str] | None = None) -> None:
    elapsed_h = (time.time() - t0) / 3600.0
    baselines = jload(out_dir / "baselines.json", {})
    sz_mb = dir_mb(out_dir)

    lines = [
        f"# 12-Hour LoRA Suite Report — {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | dir size: **{sz_mb:.1f} MB**",
        "",
        "## 0. Phase 0 — Frozen `Sigma-3B-instruct` Baselines (`w=3.0, tau=0.3`, paired seed-0)",
        "",
        "| baseline | dev comb % | mbpp_val % | math_dev % | test comb % | mbpp_test % | humaneval % | math500 % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for bkey in ("ddim_8", "ddim_16", "ddim_32"):
        bd = baselines.get(bkey, {}).get("dev", {})
        bt = baselines.get(bkey, {}).get("test", {})
        if not bd and not bt:
            continue
        lines.append(
            f"| `{bkey}` | **{100*bd.get('combined', {}).get('acc', float('nan')):.2f}** | "
            f"{100*bd.get('by_ds', {}).get('mbpp_val', {}).get('acc', float('nan')):.1f} | "
            f"{100*bd.get('by_ds', {}).get('math_dev', {}).get('acc', float('nan')):.1f} | "
            f"**{100*bt.get('combined', {}).get('acc', float('nan')):.2f}** | "
            f"{100*bt.get('by_ds', {}).get('mbpp_test', {}).get('acc', float('nan')):.1f} | "
            f"{100*bt.get('by_ds', {}).get('humaneval', {}).get('acc', float('nan')):.1f} | "
            f"{100*bt.get('by_ds', {}).get('math500', {}).get('acc', float('nan')):.1f} |"
        )

    lines += [
        "",
        "## 1. Side-by-Side Comparison (2 GPUs/Arm, DDP)",
        "",
        "| arm | eval steps | state | step | trajs | best dev comb % | Δ dev vs base | final test comb % | mbpp_test % | humaneval (OOD) % | math500 % | Δ test vs base [95% CI] | wins/losses |",
        "|---|---:|---|---:|---:|---:|---|---:|---:|---:|---:|---|---:|",
    ]

    status_lines = [
        f"# STATUS {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | disk {sz_mb:.1f} MB",
        "",
    ]

    arm_evals: dict[str, list[dict]] = {}
    arm_metrics: dict[str, list[dict]] = {}

    for arm in arms:
        ad = out_dir / arm
        ms = read_jsonl_list(ad / "metrics.jsonl")
        es = read_jsonl_list(ad / "evals.jsonl")
        ph = jload(ad / "phase.json", {})
        arm_metrics[arm] = ms
        arm_evals[arm] = es

        st_label = (proc_states or {}).get(arm) or ph.get("state", "init")
        last_m = ms[-1] if ms else {}
        cur_step = int(last_m.get("step", ph.get("step", 0)))
        cur_trajs = int(last_m.get("trajs", 0))
        eval_steps = 8 if arm == "fewstep_distill" else 16
        delta_key = "delta_vs_8" if arm == "fewstep_distill" else "delta_vs_16"

        dev_es = [e for e in es if e.get("panel") == "dev"]
        best_e = max(dev_es, key=lambda e: e["combined"]["acc"]) if dev_es else None
        test_es = [e for e in es if e.get("panel") == "test_final"]
        test_e = test_es[-1] if test_es else None

        best_s = f"**{100*best_e['combined']['acc']:.2f}%** (st {best_e['step']})" if best_e else "—"
        best_d = _fmt_delta(best_e.get(delta_key)) if best_e else "—"
        if test_e:
            t_comb = f"**{100*test_e['combined']['acc']:.2f}%**"
            t_mbpp = f"{100*test_e['by_ds']['mbpp_test']['acc']:.1f}"
            t_he = f"{100*test_e['by_ds']['humaneval']['acc']:.1f}"
            t_m5 = f"{100*test_e['by_ds']['math500']['acc']:.1f}"
            t_d = _fmt_delta(test_e.get(delta_key))
            t_wl = _fmt_wl(test_e.get(delta_key))
        else:
            t_comb = t_mbpp = t_he = t_m5 = t_d = t_wl = "—"

        lines.append(
            f"| `{arm}` | DDIM-{eval_steps} | {st_label} | {cur_step} | {cur_trajs} | "
            f"{best_s} | {best_d} | {t_comb} | {t_mbpp} | {t_he} | {t_m5} | {t_d} | {t_wl} |"
        )

        extra_s = ""
        if arm == "fewstep_distill" and last_m:
            extra_s = f"z_loss={last_m.get('z_loss', float('nan')):.3f}, fce={last_m.get('final_ce', float('nan')):.3f}"
        elif arm == "diff_rft_dpo" and last_m:
            extra_s = (f"train_rew={100*last_m.get('train_acc', float('nan')):.1f}%, "
                       f"dpo={last_m.get('dpo_loss', float('nan')):.3f}, "
                       f"pref={100*last_m.get('pref_acc', float('nan')):.0f}%")
        status_lines.append(
            f"- `{arm}` [{st_label}]: step={cur_step}, trajs={cur_trajs}, {extra_s}, "
            f"dev_evals={len(dev_es)}, best_dev={best_s}, test={t_comb}"
        )

    lines += [
        "",
        "## 2. Evaluation Trajectory (Dev & Final Test)",
        "",
        "| arm | panel | step | comb % | mbpp % | math % | humaneval % | Δ vs DDIM-8 | Δ vs DDIM-16 | Δ vs DDIM-32 |",
        "|---|---|---:|---:|---:|---:|---:|---|---|---|",
    ]
    for arm in arms:
        for e in arm_evals[arm]:
            by = e.get("by_ds", {})
            mb = by.get("mbpp_val", by.get("mbpp_test", {})).get("acc", float("nan"))
            ma = by.get("math_dev", by.get("math500", {})).get("acc", float("nan"))
            he = by.get("humaneval", {}).get("acc", float("nan"))
            he_s = f"{100*he:.1f}" if not math.isnan(he) else "—"
            lines.append(
                f"| `{arm}` | {e['panel']} | {e['step']} | **{100*e['combined']['acc']:.2f}** | "
                f"{100*mb:.1f} | {100*ma:.1f} | {he_s} | "
                f"{_fmt_delta(e.get('delta_vs_8'))} | {_fmt_delta(e.get('delta_vs_16'))} | {_fmt_delta(e.get('delta_vs_32'))} |"
            )

    _atomic_write(out_dir / "report.md", "\n".join(lines) + "\n")
    _atomic_write(out_dir / "STATUS.md", "\n".join(status_lines) + "\n")


# ------------------------------------------------------------------ Orchestrator
def _merge_phase0(out_dir: Path, world: int) -> dict:
    merged: dict[str, dict[str, dict[str, dict]]] = {
        f"ddim_{st}": {"dev": {}, "test": {}} for st in (8, 16, 32)
    }
    for r in range(world):
        p = out_dir / f"phase0_r{r}.json"
        if not p.exists():
            continue
        obj = json.loads(p.read_text(encoding="utf-8"))
        for k, panels in obj.items():
            for pn, dss in panels.items():
                for ds, mp in dss.items():
                    merged[k][pn].setdefault(ds, {}).update(mp)
        p.unlink(missing_ok=True)

    out: dict[str, dict[str, dict]] = {}
    for k, panels in merged.items():
        out[k] = {}
        for pn, dss in panels.items():
            by_ds = {}
            all_p, all_f = [], []
            for ds, mp in dss.items():
                vals = list(mp.values())
                by_ds[ds] = {
                    "n": len(vals),
                    "acc": float(np.mean([v["passed"] for v in vals])) if vals else float("nan"),
                    "frac": float(np.mean([v["pass_frac"] for v in vals])) if vals else float("nan"),
                }
                all_p.extend(v["passed"] for v in vals)
                all_f.extend(v["pass_frac"] for v in vals)
            out[k][pn] = {
                "combined": {
                    "n": len(all_p),
                    "acc": float(np.mean(all_p)) if all_p else float("nan"),
                    "frac": float(np.mean(all_f)) if all_f else float("nan"),
                },
                "by_ds": by_ds,
                "per_uid": dss,
            }
    return out


def run_orchestrator(args) -> None:
    require_math_verify()
    ensure_datasets(force=False)

    run_name = f"{args.run_name}_smoke" if args.smoke and not args.run_name.endswith("smoke") else args.run_name
    out_dir = V.RUNS / run_name
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    gpus = _find_gpus()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    t0 = time.time()

    # Phase 0: Frozen DDIM-8, DDIM-16, DDIM-32 baselines on Dev + Final Test across all GPUs
    base_file = out_dir / "baselines.json"
    if not base_file.exists():
        log(f"[phase 0] measuring frozen DDIM-8/16/32 baselines on {len(gpus)} GPU(s)...")
        spec0 = {
            "model_path": args.model_path, "out_dir": str(out_dir),
            "w": args.w, "tau": args.tau, "add_bos": args.add_bos,
            "eval_bs": 4 if args.smoke else args.eval_bs,
            "cap_code": 128 if args.smoke else args.cap_code,
            "cap_math": 128 if args.smoke else args.cap_math,
            "exec_timeout": args.exec_timeout, "seed": args.seed, "smoke": args.smoke,
        }
        s0_path = out_dir / "phase0.spec.json"
        jdump(spec0, s0_path)
        procs0 = []
        for r, g in enumerate(gpus):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            lf = open(logs_dir / f"phase0.r{r}.log", "w", encoding="utf-8")
            p = subprocess.Popen(
                [sys.executable, "-m", "ebcdlm.lora_suite", "phase0-worker",
                 "--spec", str(s0_path), "--rank", str(r), "--world", str(len(gpus))],
                cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
            )
            procs0.append((p, lf, r))
        for p, lf, r in procs0:
            code = p.wait()
            lf.close()
            if code != 0:
                raise RuntimeError(f"Phase 0 worker rank {r} failed (exit {code}); see {logs_dir / f'phase0.r{r}.log'}")
        bl = _merge_phase0(out_dir, len(gpus))
        _atomic_jdump(bl, base_file)
        for bk in ("ddim_8", "ddim_16", "ddim_32"):
            log(f"[phase 0] frozen {bk}: dev={100*bl[bk]['dev']['combined']['acc']:.2f}%, "
                f"test={100*bl[bk]['test']['combined']['acc']:.2f}%")

    # Split GPUs: 2 GPUs per arm when 4+ GPUs and 2 arms
    gpu_map: dict[str, list[str]] = {}
    if len(arms) == 2 and len(gpus) >= 4:
        gpu_map[arms[0]] = [gpus[0], gpus[1]]
        gpu_map[arms[1]] = [gpus[2], gpus[3]]
    else:
        for i, arm in enumerate(arms):
            gpu_map[arm] = [gpus[i % len(gpus)]]

    hours = 0.08 if args.smoke else float(args.hours)
    ports = {"fewstep_distill": 29711, "diff_rft_dpo": 29712}
    procs = []

    for ai, arm in enumerate(arms):
        arm_gpus = gpu_map[arm]
        spec_a = {
            "arm": arm,
            "model_path": args.model_path,
            "out_dir": str(out_dir),
            "w": args.w,
            "tau": args.tau,
            "tau_explore": args.tau_explore,
            "add_bos": args.add_bos,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_start_layer": args.lora_start_layer,
            "lr": args.lr_distill if arm == "fewstep_distill" else args.lr_dpo,
            "dpo_beta": args.dpo_beta,
            "rft_weight": args.rft_weight,
            "group_size": args.group_size,
            "hours": hours,
            "max_steps": 2 if args.smoke else (args.max_steps_distill if arm == "fewstep_distill" else args.max_steps_dpo),
            "eval_every": 1 if args.smoke else (args.eval_every_distill if arm == "fewstep_distill" else args.eval_every_dpo),
            "eval_bs": 4 if args.smoke else args.eval_bs,
            "train_cap": 128 if args.smoke else args.train_cap,
            "cap_code": 128 if args.smoke else args.cap_code,
            "cap_math": 128 if args.smoke else args.cap_math,
            "exec_timeout": args.exec_timeout,
            "seed": args.seed,
            "smoke": args.smoke,
        }
        sa_path = out_dir / f"{arm}.spec.json"
        jdump(spec_a, sa_path)

        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(arm_gpus))
        lf = open(logs_dir / f"{arm}.log", "w", encoding="utf-8")
        if len(arm_gpus) > 1:
            cmd = [
                sys.executable, "-m", "torch.distributed.run",
                "--standalone", "--nproc_per_node", str(len(arm_gpus)),
                "--master_port", str(ports.get(arm, 29720 + ai)),
                "-m", "ebcdlm.lora_suite", "worker-arm", "--spec", str(sa_path),
            ]
        else:
            cmd = [sys.executable, "-m", "ebcdlm.lora_suite", "worker-arm", "--spec", str(sa_path)]

        p = subprocess.Popen(cmd, cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((arm, p, lf))
        log(f"[orchestrator] launched {arm} on GPUs {arm_gpus} (pid={p.pid})")

    # Live poll loop: rewrite STATUS.md and report.md every 30s
    while True:
        states: dict[str, str] = {}
        alive_any = False
        for arm, p, _ in procs:
            rc = p.poll()
            if rc is None:
                alive_any = True
                ph = jload(out_dir / arm / "phase.json", {})
                states[arm] = ph.get("state", "running")
            else:
                states[arm] = f"done (exit {rc})" if rc == 0 else f"FAILED (exit {rc})"
        write_suite_report(out_dir, run_name, arms, t0, hours, proc_states=states)
        if not alive_any:
            break
        time.sleep(10.0 if args.smoke else 30.0)

    exit_codes = {}
    for arm, p, lf in procs:
        exit_codes[arm] = p.wait()
        lf.close()

    final_states = {arm: (f"done (exit {rc})" if rc == 0 else f"FAILED (exit {rc})") for arm, rc in exit_codes.items()}
    write_suite_report(out_dir, run_name, arms, t0, hours, proc_states=final_states)
    log(f"[orchestrator] all arms exited: {exit_codes}")
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"))
    if any(rc != 0 for rc in exit_codes.values()):
        raise SystemExit(1)


def run_eval_ckpt_worker(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rank, world = int(args.rank), int(args.world)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(spec["model_path"], device)
    attach_lora(model.encoder, r=int(spec["lora_r"]), alpha=float(spec["lora_alpha"]),
                dropout=0.0, start_layer=int(spec["lora_start_layer"]))
    ck = torch.load(spec["ckpt_path"], map_location="cpu", weights_only=False)
    load_lora_state_dict(model.encoder, ck["lora"])

    smp = BlockSampler(model, tok, steps=int(spec["steps"]), block=32, sampler="ddim",
                       schedule="log_snr", check_finite=True)
    panels = load_eval_panels(smoke=spec["smoke"], seed=spec["seed"])
    panel = panels[spec["panel"]]

    res_local: dict[str, dict[str, dict]] = {}
    for ds_name, rows in panel.items():
        mine = rows[rank::world]
        p_ids = [encode(tok, prompt_text_of(r), spec["add_bos"]) for r in mine]
        order = sorted(range(len(mine)), key=lambda i: len(p_ids[i]))
        max_tok = spec["cap_math"] if ds_name.startswith("math") else spec["cap_code"]
        ds_map: dict[str, dict] = {}
        for s in range(0, len(order), spec["eval_bs"]):
            idxs = order[s:s + spec["eval_bs"]]
            bt_r = [mine[i] for i in idxs]
            bt_p = [p_ids[i] for i in idxs]
            bt_s = [noise_seed(r["uid"], 90000) for r in bt_r]
            gen = generate_with_lora(smp, bt_p, bt_s, w=spec["w"], tau=spec["tau"],
                                     max_new_tokens=max_tok, use_lora=True)
            gds = grade_rows_mixed(bt_r, [g["text"] for g in gen], timeout=spec["exec_timeout"])
            for r, g, gd in zip(bt_r, gen, gds):
                ds_map[r["uid"]] = {
                    "passed": int(bool(gd["passed"])),
                    "pass_frac": float(gd["pass_frac"]),
                    "syntax_ok": int(bool(gd["syntax_ok"])),
                    "finished": int(bool(g["finished"])),
                    "n_tokens": len(g["tokens"]),
                }
        res_local[ds_name] = ds_map

    jdump(res_local, Path(spec["out_dir"]) / f"eval_ckpt_r{rank}.json")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_eval_ckpt(args) -> None:
    require_math_verify()
    ensure_datasets(force=False)
    ckpt = Path(args.ckpt).resolve()
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt}")
    out_dir = ckpt.parent.parent
    base_path = Path(args.baselines) if args.baselines else (out_dir / "baselines.json")
    baselines = jload(base_path, {})

    ck_meta = torch.load(ckpt, map_location="cpu", weights_only=False)
    ck_step = int(ck_meta.get("step", -1))
    del ck_meta

    gpus = _find_gpus()
    t0 = time.time()
    spec = {
        "model_path": args.model_path,
        "ckpt_path": str(ckpt),
        "out_dir": str(out_dir),
        "steps": int(args.steps),
        "panel": args.panel,
        "w": args.w,
        "tau": args.tau,
        "add_bos": args.add_bos,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_start_layer": args.lora_start_layer,
        "eval_bs": args.eval_bs,
        "cap_code": args.cap_code,
        "cap_math": args.cap_math,
        "exec_timeout": args.exec_timeout,
        "seed": args.seed,
        "smoke": args.smoke,
    }
    sp_path = out_dir / f"eval_ddim{args.steps}.spec.json"
    jdump(spec, sp_path)
    log(f"[eval-ckpt] evaluating {ckpt.name} (st={ck_step}) at DDIM-{args.steps} on {len(gpus)} GPU(s)...")

    procs = []
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    for r, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(logs_dir / f"eval_ddim{args.steps}.r{r}.log", "w", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, "-m", "ebcdlm.lora_suite", "eval-ckpt-worker",
             "--spec", str(sp_path), "--rank", str(r), "--world", str(len(gpus))],
            cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
        )
        procs.append((p, lf, r))
    for p, lf, r in procs:
        code = p.wait()
        lf.close()
        if code != 0:
            raise RuntimeError(f"eval-ckpt worker r{r} failed (exit {code})")

    merged: dict[str, dict[str, dict]] = {}
    for r in range(len(gpus)):
        fp = out_dir / f"eval_ckpt_r{r}.json"
        if fp.exists():
            part = json.loads(fp.read_text(encoding="utf-8"))
            for ds, mp in part.items():
                merged.setdefault(ds, {}).update(mp)
            fp.unlink(missing_ok=True)

    base_key = f"ddim_{args.steps}"
    base_panel = baselines.get(base_key, {}).get(args.panel, {})
    base_per = base_panel.get("per_uid", {})

    lines = [
        f"# Paired Checkpoint Eval — `{ckpt.parent.name}/{ckpt.name}` (step {ck_step}) @ `DDIM-{args.steps}`",
        "",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {(time.time() - t0)/60:.1f} min | "
        f"panel=`{args.panel}`, `w={args.w}`, `tau={args.tau}` | GPUs={len(gpus)}",
        "",
        f"| dataset | n | frozen `DDIM-{args.steps}` % | LoRA `DDIM-{args.steps}` % | Δ vs frozen [95% CI] | wins / losses | frac % | finished % |",
        "|---|---:|---:|---:|---|---:|---:|---:|",
    ]

    all_c, all_b, all_g, all_f, all_fin = [], [], [], [], []
    all_w = all_l = 0
    for ds in sorted(merged):
        mp = merged[ds]
        bmp = base_per.get(ds, {})
        uids = sorted(mp)
        c_arr = [float(mp[u]["passed"]) for u in uids]
        f_arr = [float(mp[u]["pass_frac"]) for u in uids]
        fin_arr = [float(mp[u]["finished"]) for u in uids]
        common = [u for u in uids if u in bmp]
        b_arr = [float(bmp[u]["passed"]) for u in common]
        c_cm = [float(mp[u]["passed"]) for u in common]
        ci = paired_ci([c - b for c, b in zip(c_cm, b_arr)], common, 2000, seed=0) if common else None
        w_ds = sum(1 for c, b in zip(c_cm, b_arr) if c > b)
        l_ds = sum(1 for c, b in zip(c_cm, b_arr) if c < b)
        b_acc_s = f"{100*np.mean(b_arr):.2f}" if b_arr else "—"
        ci_s = f"{100*ci['mean']:+.2f}pp [{100*ci['lo']:+.2f}, {100*ci['hi']:+.2f}]" if ci else "—"
        wl_s = f"+{w_ds} / -{l_ds}" if common else "—"
        lines.append(
            f"| `{ds}` | {len(uids)} | {b_acc_s} | **{100*np.mean(c_arr):.2f}** | "
            f"{ci_s} | {wl_s} | {100*np.mean(f_arr):.1f} | {100*np.mean(fin_arr):.1f} |"
        )
        all_c.extend(c_cm)
        all_b.extend(b_arr)
        all_g.extend(f"{ds}:{u}" for u in common)
        all_f.extend(f_arr)
        all_fin.extend(fin_arr)
        all_w += w_ds
        all_l += l_ds

    if all_c:
        ci_all = paired_ci([c - b for c, b in zip(all_c, all_b)], all_g, 2000, seed=0)
        lines.append(
            f"| **`combined`** | {len(all_c)} | **{100*np.mean(all_b):.2f}** | **{100*np.mean(all_c):.2f}** | "
            f"**{100*ci_all['mean']:+.2f}pp [{100*ci_all['lo']:+.2f}, {100*ci_all['hi']:+.2f}]** | "
            f"+{all_w} / -{all_l} | {100*np.mean(all_f):.1f} | {100*np.mean(all_fin):.1f} |"
        )

    rep_path = out_dir / f"eval_{ckpt.parent.name}_ddim{args.steps}.md"
    text = "\n".join(lines) + "\n"
    _atomic_write(rep_path, text)
    print("\n" + text)
    log(f"[eval-ckpt] saved report to {rep_path}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="12-Hour 2x2-GPU LoRA Suite (fewstep_distill + diff_rft_dpo)")
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("run", help="Launch Phase 0 + both 2-GPU DDP arms")
    pr.add_argument("--run-name", default="lora_suite")
    pr.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    pr.add_argument("--arms", default="fewstep_distill,diff_rft_dpo")
    pr.add_argument("--hours", type=float, default=12.0)
    pr.add_argument("--w", type=float, default=3.0)
    pr.add_argument("--tau", type=float, default=0.3)
    pr.add_argument("--tau-explore", type=float, default=0.55)
    pr.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--lora-r", type=int, default=16)
    pr.add_argument("--lora-alpha", type=float, default=32.0)
    pr.add_argument("--lora-start-layer", type=int, default=0)
    pr.add_argument("--lr-distill", type=float, default=1e-4)
    pr.add_argument("--lr-dpo", type=float, default=3e-5)
    pr.add_argument("--dpo-beta", type=float, default=1.0)
    pr.add_argument("--rft-weight", type=float, default=0.25)
    pr.add_argument("--group-size", type=int, default=8)
    pr.add_argument("--max-steps-distill", type=int, default=4000)
    pr.add_argument("--max-steps-dpo", type=int, default=1500)
    pr.add_argument("--eval-every-distill", type=int, default=40)
    pr.add_argument("--eval-every-dpo", type=int, default=15)
    pr.add_argument("--eval-bs", type=int, default=16)
    pr.add_argument("--train-cap", type=int, default=640)
    pr.add_argument("--cap-code", type=int, default=512)
    pr.add_argument("--cap-math", type=int, default=1024)
    pr.add_argument("--exec-timeout", type=float, default=2.0)
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--smoke", action="store_true")
    pr.add_argument("--clean", action="store_true")

    p0 = sub.add_parser("phase0-worker")
    p0.add_argument("--spec", required=True)
    p0.add_argument("--rank", type=int, required=True)
    p0.add_argument("--world", type=int, required=True)

    pa = sub.add_parser("worker-arm")
    pa.add_argument("--spec", required=True)

    pe = sub.add_parser("eval-ckpt", help="Evaluate a saved LoRA checkpoint at any DDIM step count")
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    pe.add_argument("--baselines", default="")
    pe.add_argument("--steps", type=int, default=32)
    pe.add_argument("--panel", default="test", choices=("dev", "test"))
    pe.add_argument("--w", type=float, default=3.0)
    pe.add_argument("--tau", type=float, default=0.3)
    pe.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pe.add_argument("--lora-r", type=int, default=16)
    pe.add_argument("--lora-alpha", type=float, default=32.0)
    pe.add_argument("--lora-start-layer", type=int, default=0)
    pe.add_argument("--eval-bs", type=int, default=16)
    pe.add_argument("--cap-code", type=int, default=512)
    pe.add_argument("--cap-math", type=int, default=1024)
    pe.add_argument("--exec-timeout", type=float, default=2.0)
    pe.add_argument("--seed", type=int, default=1234)
    pe.add_argument("--smoke", action="store_true")

    pew = sub.add_parser("eval-ckpt-worker")
    pew.add_argument("--spec", required=True)
    pew.add_argument("--rank", type=int, required=True)
    pew.add_argument("--world", type=int, required=True)

    args = p.parse_args(argv)
    if args.cmd == "phase0-worker":
        run_phase0_worker(args)
    elif args.cmd == "worker-arm":
        run_arm(args)
    elif args.cmd == "eval-ckpt-worker":
        run_eval_ckpt_worker(args)
    elif args.cmd == "eval-ckpt":
        if not args.model_path:
            raise SystemExit("MODEL_PATH is required (pass --model-path or set MODEL_PATH)")
        run_eval_ckpt(args)
    elif args.cmd == "run":
        if not args.model_path:
            raise SystemExit("MODEL_PATH is required (pass --model-path or set MODEL_PATH)")
        run_orchestrator(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
