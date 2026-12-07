"""4-GPU Controlled Ablation Suite of `dpo_v2` on `distill-3B-nfe8` (`fresh_x0`, 8 steps, w=1.0, tau=1.0).

Runs 4 independent 1-GPU arms in parallel under identical seed, data stream, and compute budget:
  - GPU 0: `full_dpo_v2`   (Diffusion-DPO + RFT + self-conditioning: dpo=1.0, rft=0.25, p_sc=0.5)
  - GPU 1: `pure_rft`      (Positive-only RFT on ALL passing prompts:   dpo=0.0, rft=1.00, p_sc=0.5)
  - GPU 2: `pure_dpo`      (Pure contrastive Diffusion-DPO, no RFT:    dpo=1.0, rft=0.00, p_sc=0.5)
  - GPU 3: `no_selfcond`   (Diffusion-DPO + RFT without x_sc:          dpo=1.0, rft=0.25, p_sc=0.0)

Usage:
    bash run_dpo_ablation.sh --smoke     # ~3 min end-to-end 4-arm verification
    bash run_dpo_ablation.sh --hours 8   # 8-hour 4-GPU ablation suite
    bash run_dpo_ablation.sh --status    # live side-by-side comparison report
    touch runs/dpo_ablation/STOP         # graceful stop (runs final test on each best.pt)
"""
from __future__ import annotations

import argparse
import collections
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

from . import cfgv as V
from .code_data import ensure_apps, ensure_datasets
from .day1 import _find_gpus, encode, log, noise_seed
from .day2 import require_math_verify
from .dpo_v2 import (
    _fmt_ci,
    cosine_lr,
    evaluate_panel_multiseed,
    load_v2_eval_panels,
    load_v2_train_pools,
    paired_delta_per_ds,
    sample_dpo_timestep,
    update_diff_rft_dpo_v2,
)
from .ebm import attach_lora, lora_disabled, set_lora_enabled
from .elbo_rl import _sync_item_count
from .lora_suite import (
    _atomic_jdump,
    _atomic_torch_save,
    _atomic_write,
    _extract_block_and_mask,
    _masked_ce,
    build_dpo_pairs,
    forward_noise_block,
    generate_with_lora,
    grade_rows_mixed,
    load_lora_state_dict,
    lora_state_dict,
    prompt_text_of,
)
from .rl_pilot import append_jsonl, jload, read_jsonl_list
from .sigma import BlockSampler, load_model
from .step1 import barrier, dir_mb, gather_list, init_dist, jdump

ABLATION_ARMS = ("full_dpo_v2", "pure_rft", "pure_dpo", "no_selfcond")

ABLATION_CONFIGS: dict[str, dict] = {
    "full_dpo_v2": {
        "mode": "dpo_rft",
        "dpo_weight": 1.0,
        "rft_weight": 0.25,
        "p_selfcond": 0.5,
        "beta": 1.0,
        "label": "dpo=1.0, rft=0.25, p_sc=0.5",
    },
    "pure_rft": {
        "mode": "rft_only",
        "dpo_weight": 0.0,
        "rft_weight": 1.0,
        "p_selfcond": 0.5,
        "beta": 1.0,
        "label": "RFT-only (all pass), rft=1.0, p_sc=0.5",
    },
    "pure_dpo": {
        "mode": "dpo_rft",
        "dpo_weight": 1.0,
        "rft_weight": 0.0,
        "p_selfcond": 0.5,
        "beta": 1.0,
        "label": "dpo=1.0, rft=0.0, p_sc=0.5",
    },
    "no_selfcond": {
        "mode": "dpo_rft",
        "dpo_weight": 1.0,
        "rft_weight": 0.25,
        "p_selfcond": 0.0,
        "beta": 1.0,
        "label": "dpo=1.0, rft=0.25, p_sc=0.0",
    },
}


# ------------------------------------------------------------------ Pure RFT helpers
def build_rft_positives(prompt_ids_list: list[list[int]], group_size: int,
                        rollout_rows: list[dict], grades: list[dict],
                        max_pos_per_prompt: int = 3) -> tuple[list[dict], int, int]:
    """Collects passing trajectories across ALL prompts (including all-passing groups) for Pure RFT."""
    n_prompts = len(prompt_ids_list) // group_size
    positives: list[dict] = []
    n_with_pass = 0
    for pi in range(n_prompts):
        s, e = pi * group_size, (pi + 1) * group_size
        p_ids = prompt_ids_list[s]
        pos = [rollout_rows[i] for i in range(s, e) if grades[i]["passed"] and len(rollout_rows[i]["tokens"]) > 0]
        if not pos:
            continue
        n_with_pass += 1
        pos.sort(key=lambda r: (0 if r["finished"] else 1, len(r["tokens"])))
        seen: set[tuple[int, ...]] = set()
        taken = 0
        for r in pos:
            key = tuple(int(t) for t in r["tokens"])
            if key in seen:
                continue
            seen.add(key)
            positives.append({"p_ids": p_ids, "y_pos": r["tokens"]})
            taken += 1
            if taken >= max_pos_per_prompt:
                break
    return positives, n_with_pass, n_prompts


def update_pure_rft_v2(smp: BlockSampler, opt: torch.optim.Optimizer,
                       positives: list[dict], world: int = 1, *,
                       n_blocks_per_item: int = 3, m_timesteps: int = 2,
                       rft_weight: float = 1.0, p_selfcond: float = 0.5,
                       late_prob: float = 0.75, grad_accum: int = 4,
                       max_seq_len: int = 2048, rng_seed: int = 0) -> dict:
    """RFT-only positive denoising update matching `update_diff_rft_dpo_v2` block/timestep/x_sc mechanics."""
    model, dev, block, steps = smp.model, smp.device, smp.block, smp.steps
    pre_cap = max(64, max_seq_len - block)
    rng = random.Random(rng_seed)

    micro_items: list[dict] = []
    for pos in positives:
        nb_pos = max(1, math.ceil(len(pos["y_pos"]) / block))
        k_blk = min(n_blocks_per_item, nb_pos)
        for _ in range(k_blk):
            bp = rng.randrange(nb_pos)
            pre_p, tgt_p, vm_p = _extract_block_and_mask(pos["y_pos"], bp, block, smp.eos_set, smp.pad_id)
            for _ in range(m_timesteps):
                t_idx = sample_dpo_timestep(rng, steps, late_prob=late_prob)
                use_sc = (t_idx > 0) and (rng.random() < p_selfcond)
                micro_items.append({
                    "seq_p": (pos["p_ids"] + pre_p)[-pre_cap:],
                    "tgt_p": tgt_p,
                    "vm_p": vm_p,
                    "t_idx": t_idx,
                    "use_sc": use_sc,
                    "w": 1.0,
                })

    total_n, _ = _sync_item_count(len(micro_items), world)
    if total_n == 0:
        return {"updated": False, "n_items": 0}

    if not micro_items:
        dummy_tok = [int(smp.pad_id)] * block
        dummy_vm = [True] + [False] * (block - 1)
        micro_items = [{
            "seq_p": [int(smp.pad_id)],
            "tgt_p": dummy_tok,
            "vm_p": dummy_vm,
            "t_idx": 0,
            "use_sc": False,
            "w": 0.0,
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
            seqs = [it["seq_p"]]
            tgts = torch.tensor([it["tgt_p"]], dtype=torch.long, device=dev)
            vms = torch.tensor([it["vm_p"]], dtype=torch.bool, device=dev)
            gamma_t = smp.grid[it["t_idx"]:it["t_idx"] + 1]
            eps = torch.randn((1, block, smp.ed), device=dev, dtype=torch.float32, generator=gen)
            z_t = forward_noise_block(smp.E, tgts, gamma_t, eps)

            x_sc = None
            if it["use_sc"]:
                with torch.no_grad(), lora_disabled(model.encoder):
                    c_ref, kv_ref, pl_ref, _ = smp._encode_prompts(seqs)
                    bp_ref = pl_ref[:, None] + torch.arange(block, device=dev)[None]
                    _, _, cond_mean0, _ = model._denoise_block(z_t, gamma_t, c_ref, kv_ref, bp_ref, smp.E, None, 1.0)
                    x_sc = cond_mean0.detach().float()
                    del c_ref, kv_ref

            set_lora_enabled(model.encoder, True)
            with torch.no_grad():
                c_pol, kv_pol, pl_pol, _ = smp._encode_prompts(seqs)
                bp_pol = pl_pol[:, None] + torch.arange(block, device=dev)[None]
            with torch.enable_grad():
                lg_pol, _, _, _ = model._denoise_block(z_t, gamma_t, c_pol, kv_pol, bp_pol, smp.E, x_sc, 1.0)
                if not lg_pol.requires_grad:
                    raise RuntimeError("dpo_ablation: _denoise_block logits have requires_grad=False!")
                l_pol = _masked_ce(lg_pol, tgts, vms)
                loss = float(rft_weight) * l_pol[0]
                ((loss * it["w"]) / len(chunk)).backward()
                del c_pol, kv_pol, lg_pol

            if it["w"] > 0.0:
                stat_accum["rft_loss"].append(float(l_pol[0].detach().item()))
                stat_accum["sc_frac"].append(1.0 if it["use_sc"] else 0.0)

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


# ------------------------------------------------------------------ Shared Phase 0 baseline
def run_phase0_baseline(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rank, world, local_rank = init_dist()
    device = torch.device(f"cuda:{local_rank}" if torch.cuda.is_available() else "cpu")

    out_dir = Path(spec["out_dir"])
    base_file = out_dir / "baselines.json"
    if not base_file.exists():
        if rank == 0:
            log(f"[phase0] measuring frozen distill-3B-nfe8 ({spec['sampler']}-{spec['steps']}, "
                f"w={spec['w']}, tau={spec['tau']}) across {world} GPU(s)...")
        model, tok = load_model(spec["model_path"], device, allow_distilled=True)
        smp = BlockSampler(model, tok, steps=int(spec["steps"]), block=32,
                           sampler=str(spec["sampler"]), schedule="log_snr", check_finite=True)
        panels = load_v2_eval_panels(smoke=spec["smoke"], seed=spec["seed"])
        dev_seeds = (90000,) if spec["smoke"] else (90000, 90001)
        b_dev = evaluate_panel_multiseed(
            smp, panels["dev"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=dev_seeds, timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        b_test = evaluate_panel_multiseed(
            smp, panels["test"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            _atomic_jdump({"main": {"dev": b_dev, "test": b_test}}, base_file)
            log(f"[phase0] frozen dev={100*b_dev['combined']['acc']:.2f}%, test={100*b_test['combined']['acc']:.2f}%")
    barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


def _write_phase(arm_dir: Path, state: str, step: int = 0) -> None:
    _atomic_jdump({"state": state, "step": step, "ts": time.time()}, arm_dir / "phase.json")


# ------------------------------------------------------------------ 1-GPU Ablation Arm Worker
def run_ablation_arm(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    arm = spec["arm"]
    cfg = spec["cfg"]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    out_dir = Path(spec["out_dir"])
    arm_dir = out_dir / arm
    arm_dir.mkdir(parents=True, exist_ok=True)
    _write_phase(arm_dir, "loading", 0)

    model, tok = load_model(spec["model_path"], device, allow_distilled=True)
    attach_lora(model.encoder, r=int(spec["lora_r"]), alpha=float(spec["lora_alpha"]),
                dropout=0.0, start_layer=int(spec["lora_start_layer"]))
    n_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)

    panels = load_v2_eval_panels(smoke=spec["smoke"], seed=spec["seed"])
    pools = load_v2_train_pools(seed=spec["seed"])
    baselines = jload(out_dir / "baselines.json", {})

    smp = BlockSampler(model, tok, steps=int(spec["steps"]), block=32,
                       sampler=str(spec["sampler"]), schedule="log_snr", check_finite=True)
    dev_seeds = (90000,) if spec["smoke"] else (90000, 90001)

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=float(spec["lr_max"]), weight_decay=0.01)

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
        log(f"[{arm}] resumed from st={step}, trajs={trajs_done}, best_dev={100*best_dev:.2f}% (st {best_step})")

    log(f"[{arm}] started ({cfg['label']}) | LoRA={n_trainable/1e6:.1f}M | "
        f"{spec['sampler']}-{spec['steps']} w={spec['w']} tau={spec['tau']} | "
        f"coding={len(pools['coding'])}, math={len(pools['math'])} | budget={spec['hours']:.2f}h")

    t_start = time.time()
    reserve_s = 20.0 if spec["smoke"] else 1200.0
    train_deadline = t_start + max(45.0, spec["hours"] * 3600.0 - reserve_s)
    max_steps = int(spec["max_steps"])
    eval_every = int(spec["eval_every"])
    coding_pool = pools["coding"]
    math_pool = pools["math"]
    idx_code = step
    idx_math = step
    did_dev_eval = (best_step > 0)

    def _run_dev_eval(cur_step: int, cur_trajs: int) -> None:
        nonlocal best_dev, best_step, did_dev_eval
        did_dev_eval = True
        _write_phase(arm_dir, "eval_dev", cur_step)
        ev = evaluate_panel_multiseed(
            smp, panels["dev"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=True,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=dev_seeds, timeout=spec["exec_timeout"], rank=0, world=1,
        )
        deltas = paired_delta_per_ds(ev, baselines.get("main", {}).get("dev"))
        append_jsonl(evals_path, {
            "panel": "dev", "step": cur_step, "trajs": cur_trajs,
            "combined": ev["combined"], "by_ds": ev["by_ds"],
            "deltas": deltas, "elapsed_s": ev["elapsed_s"], "ts": time.time(),
        })
        score = ev["combined"]["acc"] + 1e-4 * ev["combined"]["frac"]
        if score > best_dev:
            best_dev = score
            best_step = cur_step
            _atomic_torch_save({
                "lora": lora_state_dict(model.encoder), "step": cur_step, "trajs": cur_trajs,
                "dev_acc": ev["combined"]["acc"], "best_dev": best_dev, "best_step": best_step,
            }, best_path)
        log(f"[{arm}] DEV st={cur_step}: comb={100*ev['combined']['acc']:.2f}% fin={100*ev['combined']['finished']:.1f}% "
            f"({_fmt_ci(deltas.get('combined'))}) in {ev['elapsed_s']:.0f}s | best_st={best_step}")

    while step < max_steps:
        if (time.time() >= train_deadline) or stop_file.exists():
            break

        step += 1
        _write_phase(arm_dir, "train", step)
        cur_lr = cosine_lr(
            step, lr_max=float(spec["lr_max"]), lr_min=float(spec["lr_min"]),
            warmup_steps=int(spec["warmup_steps"]), total_steps=int(spec["cosine_steps"]),
        )
        for pg in opt.param_groups:
            pg["lr"] = cur_lr

        t_step = time.time()
        K = 4 if spec["smoke"] else int(spec["group_size"])
        my_prompts = [
            coding_pool[idx_code % len(coding_pool)],
            math_pool[idx_math % len(math_pool)],
        ]
        idx_code += 1
        idx_math += 1

        exp_rows = [r for r in my_prompts for _ in range(K)]
        p_ids = [encode(tok, prompt_text_of(r), spec["add_bos"]) for r in exp_rows]
        seeds = [noise_seed(f"{r['uid']}#st{step}", k) for r in my_prompts for k in range(K)]

        t_roll0 = time.time()
        gen_rows = generate_with_lora(
            smp, p_ids, seeds, w=spec["w"], tau=float(spec["tau_explore"]),
            max_new_tokens=spec["train_cap"], use_lora=True,
        )
        grades = grade_rows_mixed(exp_rows, [g["text"] for g in gen_rows], timeout=spec["exec_timeout"])
        t_roll = time.time() - t_roll0

        t_upd0 = time.time()
        if cfg["mode"] == "rft_only":
            items_tr, n_active, n_pr = build_rft_positives(p_ids, K, gen_rows, grades, max_pos_per_prompt=3)
            upd = update_pure_rft_v2(
                smp, opt, items_tr, world=1,
                n_blocks_per_item=2 if spec["smoke"] else 3,
                m_timesteps=1 if spec["smoke"] else 2,
                rft_weight=float(cfg["rft_weight"]),
                p_selfcond=float(cfg["p_selfcond"]),
                late_prob=float(spec["late_prob"]),
                grad_accum=2 if spec["smoke"] else 4,
                rng_seed=step * 997,
            )
        else:
            items_tr, n_active, n_pr = build_dpo_pairs(p_ids, K, gen_rows, grades, max_pairs_per_prompt=3)
            upd = update_diff_rft_dpo_v2(
                smp, opt, items_tr, world=1,
                n_blocks_per_pair=2 if spec["smoke"] else 3,
                m_timesteps=1 if spec["smoke"] else 2,
                beta=float(cfg["beta"]),
                rft_weight=float(cfg["rft_weight"]),
                dpo_weight=float(cfg["dpo_weight"]),
                p_selfcond=float(cfg["p_selfcond"]),
                late_prob=float(spec["late_prob"]),
                grad_accum=2 if spec["smoke"] else 4,
                rng_seed=step * 997,
            )
        t_upd = time.time() - t_upd0

        all_rew = [1.0 if g["passed"] else 0.0 for g in grades]
        trajs_done += len(all_rew)

        mrec = {
            "step": step, "trajs": trajs_done, "lr": cur_lr,
            "train_acc": float(np.mean(all_rew)), "active": f"{n_active}/{n_pr}",
            "updated": bool(upd.get("updated", False)),
            "dpo_loss": upd.get("dpo_loss", float("nan")),
            "rft_loss": upd.get("rft_loss", float("nan")),
            "pref_acc": upd.get("pref_acc", float("nan")),
            "grad_norm": upd.get("grad_norm", float("nan")),
            "t_roll": round(t_roll, 1), "t_upd": round(t_upd, 1),
            "step_s": round(time.time() - t_step, 1), "ts": time.time(),
        }
        append_jsonl(metrics_path, mrec)
        if step % 10 == 0 or spec["smoke"]:
            log(f"[{arm}] st={step} trajs={trajs_done} rew={100*mrec['train_acc']:.1f}% "
                f"act={mrec['active']} dpo={mrec['dpo_loss']:.3f} rft={mrec['rft_loss']:.3f} ({mrec['step_s']:.0f}s)")

        if step % 10 == 0 or step == max_steps:
            _atomic_torch_save({
                "lora": lora_state_dict(model.encoder), "opt": opt.state_dict(),
                "step": step, "trajs": trajs_done, "best_dev": best_dev, "best_step": best_step,
            }, latest_path)

        if step % eval_every == 0:
            _run_dev_eval(step, trajs_done)

    if not did_dev_eval:
        _run_dev_eval(step, trajs_done)

    _atomic_torch_save({
        "lora": lora_state_dict(model.encoder), "opt": opt.state_dict(),
        "step": step, "trajs": trajs_done, "best_dev": best_dev, "best_step": best_step,
    }, latest_path)

    if best_path.exists():
        ck_best = torch.load(best_path, map_location="cpu", weights_only=False)
        load_lora_state_dict(model.encoder, ck_best["lora"])
        eval_st = int(ck_best.get("step", step))
    else:
        eval_st = step

    _write_phase(arm_dir, "eval_test_main", eval_st)
    ev_t = evaluate_panel_multiseed(
        smp, panels["test"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=True,
        eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
        seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=0, world=1,
    )
    deltas = paired_delta_per_ds(ev_t, baselines.get("main", {}).get("test"), n_boot=2000)
    append_jsonl(evals_path, {
        "panel": "test_main", "step": eval_st, "trajs": trajs_done,
        "combined": ev_t["combined"], "by_ds": ev_t["by_ds"],
        "deltas": deltas, "elapsed_s": ev_t["elapsed_s"], "ts": time.time(),
    })
    log(f"[{arm}] FINAL test_main (st={eval_st}): comb={100*ev_t['combined']['acc']:.2f}% "
        f"fin={100*ev_t['combined']['finished']:.1f}% ({_fmt_ci(deltas.get('combined'))})")
    _write_phase(arm_dir, "done", step)


# ------------------------------------------------------------------ Live Side-by-Side Report
def write_ablation_report(out_dir: Path, run_name: str, arms: list[str],
                          t0: float, hours_budget: float,
                          proc_states: dict[str, str] | None = None) -> None:
    elapsed_h = (time.time() - t0) / 3600.0
    sz_mb = dir_mb(out_dir)
    bl = jload(out_dir / "baselines.json", {})
    f_dev = bl.get("main", {}).get("dev", {}).get("combined", {}).get("acc", float("nan"))
    f_test = bl.get("main", {}).get("test", {}).get("combined", {}).get("acc", float("nan"))
    f_dev_s = f"{100*f_dev:.2f}" if not math.isnan(f_dev) else "—"
    f_test_s = f"{100*f_test:.2f}" if not math.isnan(f_test) else "—"

    lines = [
        f"# 4-GPU Controlled Ablation on `distill-3B-nfe8` (`fresh_x0-8`, w=1.0, tau=1.0) — {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | dir size: **{sz_mb:.1f} MB**",
        "",
        "## 1. Side-by-Side Overview (1 GPU/Arm)",
        "",
        "| arm | config | state | step | trajs | frozen dev % | best dev % | Δ dev [95% CI] | frozen test % | final test % | Δ test [95% CI] | wins/losses | test fin % |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|---:|",
    ]
    status_lines = [
        f"# STATUS {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | disk {sz_mb:.1f} MB",
        "",
    ]

    arm_data: dict[str, tuple[list[dict], list[dict]]] = {}
    for arm in arms:
        ad = out_dir / arm
        ms = read_jsonl_list(ad / "metrics.jsonl")
        es = read_jsonl_list(ad / "evals.jsonl")
        ph = jload(ad / "phase.json", {})
        arm_data[arm] = (ms, es)

        cfg = ABLATION_CONFIGS.get(arm, {})
        cfg_lbl = f"`{cfg.get('label', arm)}`"
        st_lbl = (proc_states or {}).get(arm) or ph.get("state", "init")
        last_m = ms[-1] if ms else {}
        cur_st = int(last_m.get("step", ph.get("step", 0)))
        cur_tr = int(last_m.get("trajs", 0))

        dev_es = [e for e in es if e.get("panel") == "dev"]
        best_e = max(dev_es, key=lambda e: e["combined"]["acc"]) if dev_es else None
        t_main = [e for e in es if e.get("panel") == "test_main"]

        b_dev_s = f"**{100*best_e['combined']['acc']:.2f}%** (st {best_e['step']})" if best_e else "—"
        b_dev_d = _fmt_ci((best_e.get("deltas") or {}).get("combined")) if best_e else "—"
        if t_main:
            te = t_main[-1]
            tc = (te.get("deltas") or {}).get("combined")
            t_s = f"**{100*te['combined']['acc']:.2f}%**"
            t_d = _fmt_ci(tc)
            t_wl = f"+{tc['wins']} / -{tc['losses']}" if tc else "—"
            t_fin = f"{100*te['combined'].get('finished', float('nan')):.1f}"
        else:
            t_s = t_d = t_wl = t_fin = "—"

        lines.append(
            f"| `{arm}` | {cfg_lbl} | {st_lbl} | {cur_st} | {cur_tr} | {f_dev_s} | {b_dev_s} | {b_dev_d} | "
            f"{f_test_s} | {t_s} | {t_d} | {t_wl} | {t_fin} |"
        )
        status_lines.append(
            f"- `{arm}` [{st_lbl}]: step={cur_st}, trajs={cur_tr}, "
            f"rew={100*last_m.get('train_acc', float('nan')):.1f}%, "
            f"dpo={last_m.get('dpo_loss', float('nan')):.3f}, rft={last_m.get('rft_loss', float('nan')):.3f}, "
            f"frozen_dev={f_dev_s}%, best_dev={b_dev_s}, test={t_s}"
        )

    any_test = any(any(e.get("panel") == "test_main" for e in arm_data[a][1]) for a in arms)
    if any_test:
        lines += ["", "## 2. Final Held-Out Test Breakdown by Dataset", ""]
        lines += ["| arm | dataset | frozen % | LoRA % | Δ [95% CI] | wins/losses | pass_frac % | fin % |",
                  "|---|---|---:|---:|---|---:|---:|---:|"]
        b_by = bl.get("main", {}).get("test", {}).get("by_ds", {})
        for arm in arms:
            _, es = arm_data[arm]
            tes = [e for e in es if e.get("panel") == "test_main"]
            if not tes:
                continue
            ev = tes[-1]
            deltas = ev.get("deltas") or {}
            for ds in sorted(ev["by_ds"]):
                d = deltas.get(ds)
                wl = f"+{d['wins']} / -{d['losses']}" if d else "—"
                ds_m = ev["by_ds"][ds]
                lines.append(
                    f"| `{arm}` | `{ds}` | {100*b_by.get(ds, {}).get('acc', float('nan')):.2f} | "
                    f"**{100*ds_m['acc']:.2f}** | {_fmt_ci(d)} | {wl} | "
                    f"{100*ds_m.get('frac', float('nan')):.1f} | {100*ds_m.get('finished', float('nan')):.1f} |"
                )

    lines += ["", "## 3. Dev Evaluation Trajectory", ""]
    lines += ["| arm | step | trajs | comb % | mbpp_val % | math_dev % | apps_val % | fin % | Δ vs frozen [95% CI] |",
              "|---|---:|---:|---:|---:|---:|---:|---:|---|"]
    for arm in arms:
        _, es = arm_data[arm]
        for e in es:
            if e.get("panel") != "dev":
                continue
            by = e.get("by_ds", {})
            ap = by.get("apps_val", {}).get("acc", float("nan"))
            ap_s = f"{100*ap:.1f}" if not math.isnan(ap) else "—"
            fin_s = f"{100*e['combined'].get('finished', float('nan')):.1f}"
            lines.append(
                f"| `{arm}` | {e['step']} | {e['trajs']} | **{100*e['combined']['acc']:.2f}** | "
                f"{100*by.get('mbpp_val', {}).get('acc', float('nan')):.1f} | "
                f"{100*by.get('math_dev', {}).get('acc', float('nan')):.1f} | {ap_s} | {fin_s} | "
                f"{_fmt_ci((e.get('deltas') or {}).get('combined'))} |"
            )

    _atomic_write(out_dir / "report.md", "\n".join(lines) + "\n")
    _atomic_write(out_dir / "STATUS.md", "\n".join(status_lines) + "\n")


# ------------------------------------------------------------------ Orchestrator
def run_orchestrator(args) -> None:
    require_math_verify()
    ensure_datasets(force=False)
    try:
        ensure_apps(force=False)
    except Exception as exc:
        log(f"[dpo_ablation] WARN: APPS unavailable ({exc}); continuing with MBPP+MATH.")

    mpath = args.model_path
    if not mpath or not Path(mpath).exists():
        raise SystemExit(f"Missing model path: {mpath!r}")

    run_name = f"{args.run_name}_smoke" if args.smoke and not args.run_name.endswith("smoke") else args.run_name
    out_dir = V.RUNS / run_name
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    gpus = _find_gpus()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    for a in arms:
        if a not in ABLATION_CONFIGS:
            raise SystemExit(f"Unknown ablation arm {a!r}; choices={sorted(ABLATION_CONFIGS)}")

    t0 = time.time()
    hours = 0.08 if args.smoke else float(args.hours)

    # Shared frozen baseline (reuse compatible dpo_models baseline when present, else run Phase 0 once)
    base_file = out_dir / "baselines.json"
    if not base_file.exists():
        reuse_src: Path | None = None
        if args.reuse_baselines:
            cand = Path(args.reuse_baselines)
            if cand.exists():
                reuse_src = cand
        elif (not args.smoke and not args.fresh_baseline
              and args.seed == 1234 and args.cap_code == 512 and args.cap_math == 1024):
            cand = V.RUNS / "dpo_models" / "distill_nfe8_dpo" / "baselines.json"
            if cand.exists():
                reuse_src = cand

        copied = False
        if reuse_src is not None:
            try:
                cand_bl = json.loads(reuse_src.read_text(encoding="utf-8"))
                if "main" in cand_bl and "dev" in cand_bl["main"] and "test" in cand_bl["main"]:
                    _atomic_jdump(cand_bl, base_file)
                    log(f"[dpo_ablation] reused frozen baseline from {reuse_src}")
                    copied = True
            except Exception as exc:
                log(f"[dpo_ablation] WARN: could not reuse {reuse_src} ({exc}); computing Phase 0.")

        if not copied:
            p0_spec = {
                "model_path": str(Path(mpath).resolve()),
                "out_dir": str(out_dir),
                "sampler": "fresh_x0",
                "steps": 8,
                "w": 1.0,
                "tau": 1.0,
                "add_bos": args.add_bos,
                "eval_bs": 4 if args.smoke else args.eval_bs,
                "cap_code": 128 if args.smoke else args.cap_code,
                "cap_math": 128 if args.smoke else args.cap_math,
                "exec_timeout": args.exec_timeout,
                "seed": args.seed,
                "smoke": args.smoke,
            }
            p0_path = out_dir / "phase0.spec.json"
            jdump(p0_spec, p0_path)
            p0_env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus))
            if len(gpus) > 1:
                p0_cmd = [
                    sys.executable, "-m", "torch.distributed.run",
                    "--standalone", "--nproc_per_node", str(len(gpus)),
                    "--master_port", str(args.master_port),
                    "-m", "ebcdlm.dpo_ablation", "phase0-baseline", "--spec", str(p0_path),
                ]
            else:
                p0_cmd = [sys.executable, "-m", "ebcdlm.dpo_ablation", "phase0-baseline", "--spec", str(p0_path)]
            with open(logs_dir / "phase0.log", "w", encoding="utf-8") as lf:
                rc = subprocess.call(p0_cmd, cwd=str(V.ROOT), env=p0_env, stdout=lf, stderr=subprocess.STDOUT)
            if rc != 0:
                raise SystemExit(f"phase0-baseline failed (exit {rc})")

    procs = []
    for ai, arm in enumerate(arms):
        spec_a = {
            "arm": arm,
            "cfg": ABLATION_CONFIGS[arm],
            "model_path": str(Path(mpath).resolve()),
            "sampler": "fresh_x0",
            "steps": 8,
            "w": 1.0,
            "tau": 1.0,
            "tau_explore": 1.0,
            "add_bos": args.add_bos,
            "out_dir": str(out_dir),
            "hours": hours,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_start_layer": args.lora_start_layer,
            "lr_max": args.lr_max,
            "lr_min": args.lr_min,
            "warmup_steps": 2 if args.smoke else args.warmup_steps,
            "cosine_steps": 4 if args.smoke else args.cosine_steps,
            "late_prob": args.late_prob,
            "group_size": args.group_size,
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
        sa_path = out_dir / f"{arm}.spec.json"
        jdump(spec_a, sa_path)

        gpu_id = gpus[ai % len(gpus)]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu_id))
        lf = open(logs_dir / f"{arm}.log", "w", encoding="utf-8")
        cmd = [sys.executable, "-m", "ebcdlm.dpo_ablation", "worker-arm", "--spec", str(sa_path)]
        p = subprocess.Popen(cmd, cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((arm, p, lf))
        log(f"[dpo_ablation] launched {arm} on GPU {gpu_id} (pid={p.pid})")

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
        write_ablation_report(out_dir, run_name, arms, t0, hours, proc_states=states)
        if not alive_any:
            break
        time.sleep(10.0 if args.smoke else 30.0)

    exit_codes = {}
    for arm, p, lf in procs:
        exit_codes[arm] = p.wait()
        lf.close()

    final_states = {arm: (f"done (exit {rc})" if rc == 0 else f"FAILED (exit {rc})") for arm, rc in exit_codes.items()}
    write_ablation_report(out_dir, run_name, arms, t0, hours, proc_states=final_states)
    log(f"[dpo_ablation] all arms exited: {exit_codes}")
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"))
    if any(rc != 0 for rc in exit_codes.values()):
        raise SystemExit(1)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="4-GPU Controlled Ablation Suite of dpo_v2 on distill-3B-nfe8")
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("run")
    pr.add_argument("--run-name", default="dpo_ablation")
    pr.add_argument("--model-path", default=os.environ.get("NFE8_MODEL_PATH", ""))
    pr.add_argument("--arms", default=",".join(ABLATION_ARMS))
    pr.add_argument("--hours", type=float, default=8.0)
    pr.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--lora-r", type=int, default=16)
    pr.add_argument("--lora-alpha", type=float, default=32.0)
    pr.add_argument("--lora-start-layer", type=int, default=0)
    pr.add_argument("--lr-max", type=float, default=2e-5)
    pr.add_argument("--lr-min", type=float, default=2e-6)
    pr.add_argument("--warmup-steps", type=int, default=20)
    pr.add_argument("--cosine-steps", type=int, default=1200)
    pr.add_argument("--late-prob", type=float, default=0.75)
    pr.add_argument("--group-size", type=int, default=8)
    pr.add_argument("--max-steps", type=int, default=2000)
    pr.add_argument("--eval-every", type=int, default=40)
    pr.add_argument("--eval-bs", type=int, default=16)
    pr.add_argument("--train-cap", type=int, default=640)
    pr.add_argument("--cap-code", type=int, default=512)
    pr.add_argument("--cap-math", type=int, default=1024)
    pr.add_argument("--exec-timeout", type=float, default=2.0)
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--master-port", type=int, default=29771)
    pr.add_argument("--reuse-baselines", default="")
    pr.add_argument("--fresh-baseline", action="store_true")
    pr.add_argument("--smoke", action="store_true")
    pr.add_argument("--clean", action="store_true")

    pp = sub.add_parser("phase0-baseline")
    pp.add_argument("--spec", required=True)

    pa = sub.add_parser("worker-arm")
    pa.add_argument("--spec", required=True)

    args = p.parse_args(argv)
    if args.cmd == "phase0-baseline":
        run_phase0_baseline(args)
    elif args.cmd == "worker-arm":
        run_ablation_arm(args)
    elif args.cmd == "run":
        run_orchestrator(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
