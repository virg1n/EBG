"""24-Hour 4-GPU DDP Upgraded Diffusion-DPO + RFT (`dpo_v2`) on Sigma-3B-instruct.

Upgrades over v1 (`lora_suite/diff_rft_dpo`):
  1. Large diverse coding pool: APPS introductory+interview (~2,200+ tasks) + MBPP train (374)
     paired with MATH L3-L5 (~6,000), eliminating 374-task MBPP overfitting.
  2. Self-conditioning (`x_sc`, p=0.5) inside the Rao-Blackwellized Diffusion-DPO + RFT loss,
     closing the train-inference mismatch with Sigma's DDIM sampler.
  3. Timestep-focused sampling (75% mid-to-late decision window t in [4, 15], 25% early [0, 3]).
  4. 4-GPU DDP (8 prompts x K=8 = 64 rollouts/step) + linear warmup + cosine LR decay (2e-5 -> 2e-6).
  5. 2-seed Dev evaluation (mbpp_val + math_dev + apps_val) for low-variance `best.pt` selection,
     plus automatic final paired Test evaluation at BOTH `DDIM-16` and `DDIM-32`.

Disk budget: < 500 MB (saves ONLY best.pt + latest.pt in fp32; no rollouts on disk).

Usage:
    bash run_dpo_v2.sh --smoke     # ~3 min end-to-end 4-GPU DDP check
    bash run_dpo_v2.sh             # 24-hour 4-GPU DDP training + DDIM-16 & DDIM-32 final test
    bash run_dpo_v2.sh --status    # live progress table at any time
    touch runs/dpo_v2/STOP         # graceful stop (runs final DDIM-16 & DDIM-32 test on best.pt)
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

from . import cfgv as V
from . import data as D
from .code_data import ensure_apps, ensure_apps_test, ensure_datasets, load_code_dataset, sample_code_rows
from .day1 import _find_gpus, encode, log, noise_seed
from .day2 import require_math_verify
from .ebm import attach_lora, lora_disabled, set_lora_enabled
from .elbo_rl import _sync_item_count
from .guide import paired_ci
from .lora_suite import (
    _atomic_jdump,
    _atomic_torch_save,
    _atomic_write,
    _extract_block_and_mask,
    _masked_ce,
    build_dpo_pairs,
    diffusion_dpo_rft_loss,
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


# ------------------------------------------------------------------ LR schedule & timestep sampling
def cosine_lr(step: int, *, lr_max: float = 2e-5, lr_min: float = 2e-6,
              warmup_steps: int = 20, total_steps: int = 1800) -> float:
    """Linear warmup followed by smooth cosine decay clamped at lr_min."""
    if step <= 0:
        return float(lr_max) / max(1, warmup_steps)
    if step <= warmup_steps:
        return float(lr_max) * (step / max(1, warmup_steps))
    if step >= total_steps:
        return float(lr_min)
    prog = (step - warmup_steps) / max(1, total_steps - warmup_steps)
    return float(lr_min) + 0.5 * (float(lr_max) - float(lr_min)) * (1.0 + math.cos(math.pi * prog))


def sample_dpo_timestep(rng: random.Random, steps: int, *, late_prob: float = 0.75) -> int:
    """Samples t in [0, steps-1], focusing `late_prob` mass on mid-to-late decision steps [steps//4, steps-1]."""
    split = max(1, steps // 4)
    if steps <= 2 or rng.random() >= late_prob:
        return rng.randrange(0, split) if steps > 2 else rng.randrange(0, steps)
    return rng.randrange(split, steps)


# ------------------------------------------------------------------ datasets
def load_v2_train_pools(seed: int = 0) -> dict[str, list[dict]]:
    """Loads unified coding pool (APPS intro+interview + MBPP train) and MATH L3-L5 train."""
    mbpp_tr = load_code_dataset("mbpp_train", auto_download=False)
    try:
        apps_tr = load_code_dataset("apps_train", auto_download=False)
    except FileNotFoundError:
        apps_tr = []
    coding = list(apps_tr) + list(mbpp_tr)

    dev_uids = {r["uid"] for r in D.dev_rows(500)}
    math_l35 = [
        r for r in D.load("math_train12k")
        if r["uid"].startswith("train/") and r["uid"] not in dev_uids and r["level"] in (3, 4, 5)
    ]
    coding.sort(key=lambda r: r["uid"])
    math_l35.sort(key=lambda r: r["uid"])
    random.Random(seed + 101).shuffle(coding)
    random.Random(seed + 202).shuffle(math_l35)
    return {"coding": coding, "math": math_l35, "n_apps": len(apps_tr), "n_mbpp": len(mbpp_tr)}


def load_v2_eval_panels(smoke: bool = False, seed: int = 1234) -> dict[str, dict[str, list[dict]]]:
    mbpp_val = load_code_dataset("mbpp_val", auto_download=False)
    try:
        apps_val = load_code_dataset("apps_val", auto_download=False)
    except FileNotFoundError:
        apps_val = []

    dev_all = D.dev_rows(500)
    by_lv: dict[int, list[dict]] = {3: [], 4: [], 5: []}
    for r in dev_all:
        if r["level"] in by_lv:
            by_lv[r["level"]].append(r)

    mbpp_test = load_code_dataset("mbpp_test", auto_download=False)
    humaneval = load_code_dataset("humaneval", auto_download=False)
    math500 = D.load("math500")

    if smoke:
        dev: dict[str, list[dict]] = {
            "mbpp_val": mbpp_val[:4],
            "math_dev": [by_lv[3][0], by_lv[4][0], by_lv[5][0], by_lv[3][1]],
        }
        if apps_val:
            dev["apps_val"] = apps_val[:4]
        test: dict[str, list[dict]] = {
            "mbpp_test": sample_code_rows(mbpp_test, 4, seed),
            "humaneval": sample_code_rows(humaneval, 4, seed),
            "math500": D.sample_rows(math500, 4, seed, stratify_level=True),
        }
        if apps_val:
            test["apps_val"] = apps_val[:4]
    else:
        math_dev = [r for lv in (3, 4, 5) for r in by_lv[lv][:30]]            # 90 L3-L5
        dev = {"mbpp_val": mbpp_val, "math_dev": math_dev}                     # 90 + 90
        if apps_val:
            dev["apps_val"] = sample_code_rows(apps_val, 90, seed)             # + 90 APPS val
        test = {
            "mbpp_test": sample_code_rows(mbpp_test, 200, seed),               # 200 MBPP test
            "humaneval": humaneval,                                            # 164 HumanEval (OOD)
            "math500": D.sample_rows(math500, 200, seed, stratify_level=True), # 200 MATH-500
        }
        if apps_val:
            test["apps_val"] = sample_code_rows(apps_val, 90, seed)            # 90 APPS val
    return {"dev": dev, "test": test}


# ------------------------------------------------------------------ upgraded Diffusion-DPO + RFT update
def update_diff_rft_dpo_v2(smp: BlockSampler, opt: torch.optim.Optimizer,
                           pairs: list[dict], world: int, *,
                           n_blocks_per_pair: int = 3, m_timesteps: int = 2,
                           beta: float = 1.0, rft_weight: float = 0.25,
                           dpo_weight: float = 1.0,
                           p_selfcond: float = 0.5, late_prob: float = 0.75,
                           grad_accum: int = 4, max_seq_len: int = 2048,
                           rng_seed: int = 0) -> dict:
    """4-GPU DDP Diffusion-DPO + RFT with self-conditioning (x_sc) and mid-to-late timestep focus."""
    model, dev, block, steps = smp.model, smp.device, smp.block, smp.steps
    pre_cap = max(64, max_seq_len - block)
    rng = random.Random(rng_seed)

    micro_items: list[dict] = []
    for pr in pairs:
        nb_pos = max(1, math.ceil(len(pr["y_pos"]) / block))
        nb_neg = max(1, math.ceil(len(pr["y_neg"]) / block))
        k_blk = min(n_blocks_per_pair, max(nb_pos, nb_neg))
        for _ in range(k_blk):
            bp = rng.randrange(nb_pos)
            bn = min(bp, nb_neg - 1) if rng.random() < 0.6 else rng.randrange(nb_neg)
            pre_p, tgt_p, vm_p = _extract_block_and_mask(pr["y_pos"], bp, block, smp.eos_set, smp.pad_id)
            pre_n, tgt_n, vm_n = _extract_block_and_mask(pr["y_neg"], bn, block, smp.eos_set, smp.pad_id)
            for _ in range(m_timesteps):
                t_idx = sample_dpo_timestep(rng, steps, late_prob=late_prob)
                use_sc = (t_idx > 0) and (rng.random() < p_selfcond)
                micro_items.append({
                    "seq_p": (pr["p_ids"] + pre_p)[-pre_cap:],
                    "tgt_p": tgt_p, "vm_p": vm_p,
                    "seq_n": (pr["p_ids"] + pre_n)[-pre_cap:],
                    "tgt_n": tgt_n, "vm_n": vm_n,
                    "t_idx": t_idx, "use_sc": use_sc, "w": 1.0,
                })

    total_n, _ = _sync_item_count(len(micro_items), world)
    if total_n == 0:
        return {"updated": False, "n_items": 0}

    if not micro_items:
        dummy_tok = [int(smp.pad_id)] * block
        dummy_vm = [True] + [False] * (block - 1)
        micro_items = [{
            "seq_p": [int(smp.pad_id)], "tgt_p": dummy_tok, "vm_p": dummy_vm,
            "seq_n": [int(smp.pad_id)], "tgt_n": dummy_tok, "vm_n": dummy_vm,
            "t_idx": 0, "use_sc": False, "w": 0.0,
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

            # 1. Frozen reference pass (LoRA disabled, guidance=1.0), optionally generating shared self-conditioning x_sc
            with torch.no_grad(), lora_disabled(model.encoder):
                c_ref, kv_ref, pl_ref, _ = smp._encode_prompts(seqs)
                bp_ref = pl_ref[:, None] + torch.arange(block, device=dev)[None]
                x_sc = None
                if it["use_sc"]:
                    _, _, cond_mean0, _ = model._denoise_block(z_t, gamma_t, c_ref, kv_ref, bp_ref, smp.E, None, 1.0)
                    x_sc = cond_mean0.detach().float()
                lg_ref, _, _, _ = model._denoise_block(z_t, gamma_t, c_ref, kv_ref, bp_ref, smp.E, x_sc, 1.0)
                l_ref = _masked_ce(lg_ref, tgts, vms)
                del c_ref, kv_ref, lg_ref

            # 2. Policy pass (LoRA enabled, guidance=1.0) on EXACT SAME (z_t, gamma_t, x_sc)
            set_lora_enabled(model.encoder, True)
            with torch.no_grad():
                c_pol, kv_pol, pl_pol, _ = smp._encode_prompts(seqs)
                bp_pol = pl_pol[:, None] + torch.arange(block, device=dev)[None]
            with torch.enable_grad():
                lg_pol, _, _, _ = model._denoise_block(z_t, gamma_t, c_pol, kv_pol, bp_pol, smp.E, x_sc, 1.0)
                if not lg_pol.requires_grad:
                    raise RuntimeError("dpo_v2: _denoise_block logits have requires_grad=False!")
                l_pol = _masked_ce(lg_pol, tgts, vms)
                wt = torch.tensor([it["w"]], dtype=torch.float32, device=dev)
                loss, st = diffusion_dpo_rft_loss(
                    l_pol[0:1], l_ref[0:1], l_pol[1:2], l_ref[1:2],
                    weights=wt, beta=beta, rft_weight=rft_weight, dpo_weight=dpo_weight,
                )
                ((loss * it["w"]) / len(chunk)).backward()
                del c_pol, kv_pol, lg_pol

            if it["w"] > 0.0:
                for sk, sv in st.items():
                    stat_accum[sk].append(sv)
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


# ------------------------------------------------------------------ multi-seed distributed evaluation
def evaluate_panel_multiseed(smp: BlockSampler, panel_by_ds: dict[str, list[dict]], add_bos: bool, *,
                             w: float = 3.0, tau: float = 0.3, use_lora: bool = True,
                             eval_bs: int = 16, cap_code: int = 512, cap_math: int = 1024,
                             seeds_offsets: tuple[int, ...] = (90000,), timeout: float = 2.0,
                             rank: int = 0, world: int = 1) -> dict:
    """Evaluates panel across 1 or more paired seeds sharded across `world` GPUs."""
    t0 = time.time()
    local_res: dict[str, dict[str, dict]] = {}

    for ds_name, rows in panel_by_ds.items():
        jobs = [(r, soff) for r in rows for soff in seeds_offsets]
        mine = jobs[rank::world]
        p_ids = [encode(smp.tok, prompt_text_of(r), add_bos) for r, _ in mine]
        order = sorted(range(len(mine)), key=lambda i: len(p_ids[i]))
        max_tok = cap_math if ds_name.startswith("math") else cap_code
        ds_map: dict[str, dict] = {}

        for s in range(0, len(order), eval_bs):
            idxs = order[s:s + eval_bs]
            bt_rows = [mine[i][0] for i in idxs]
            bt_soffs = [mine[i][1] for i in idxs]
            bt_pids = [p_ids[i] for i in idxs]
            bt_seeds = [noise_seed(r["uid"], soff) for r, soff in zip(bt_rows, bt_soffs)]
            gen_rows = generate_with_lora(
                smp, bt_pids, bt_seeds, w=w, tau=tau, max_new_tokens=max_tok, use_lora=use_lora
            )
            grades = grade_rows_mixed(bt_rows, [g["text"] for g in gen_rows], timeout=timeout)
            for r, soff, g, gd in zip(bt_rows, bt_soffs, gen_rows, grades):
                key = f"{r['uid']}#s{soff}" if len(seeds_offsets) > 1 else r["uid"]
                ds_map[key] = {
                    "uid": r["uid"],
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

    by_ds: dict[str, dict] = {}
    all_p, all_f, all_fin = [], [], []
    for ds, mp in merged.items():
        vals = list(mp.values())
        by_ds[ds] = {
            "n": len(vals),
            "acc": float(np.mean([v["passed"] for v in vals])) if vals else float("nan"),
            "frac": float(np.mean([v["pass_frac"] for v in vals])) if vals else float("nan"),
            "finished": float(np.mean([v["finished"] for v in vals])) if vals else float("nan"),
        }
        all_p.extend(v["passed"] for v in vals)
        all_f.extend(v["pass_frac"] for v in vals)
        all_fin.extend(v["finished"] for v in vals)

    return {
        "combined": {
            "n": len(all_p),
            "acc": float(np.mean(all_p)) if all_p else float("nan"),
            "frac": float(np.mean(all_f)) if all_f else float("nan"),
            "finished": float(np.mean(all_fin)) if all_fin else float("nan"),
        },
        "by_ds": by_ds,
        "per_key": merged,
        "elapsed_s": round(time.time() - t0, 1),
    }


def paired_delta_per_ds(eval_res: dict, base_eval: dict | None, n_boot: int = 1000) -> dict:
    """Computes paired CI + wins/losses per dataset AND combined (clustered by problem uid)."""
    if not base_eval:
        return {}
    per_c = eval_res.get("per_key") or {}
    per_b = base_eval.get("per_key") or {}
    out: dict[str, dict] = {}
    all_d, all_g = [], []
    all_w = all_l = 0

    for ds in sorted(set(per_c) & set(per_b)):
        diffs, groups = [], []
        w = l = 0
        for k in sorted(set(per_c[ds]) & set(per_b[ds])):
            cv = int(per_c[ds][k]["passed"])
            bv = int(per_b[ds][k]["passed"])
            u = str(per_c[ds][k].get("uid") or k)
            diffs.append(float(cv - bv))
            groups.append(f"{ds}:{u}")
            if cv > bv:
                w += 1
            elif cv < bv:
                l += 1
        if diffs:
            ci = paired_ci(diffs, groups, n_boot=n_boot, seed=0)
            ci["wins"], ci["losses"] = w, l
            out[ds] = ci
            all_d.extend(diffs)
            all_g.extend(groups)
            all_w += w
            all_l += l
    if all_d:
        ci_all = paired_ci(all_d, all_g, n_boot=n_boot, seed=0)
        ci_all["wins"], ci_all["losses"] = all_w, all_l
        out["combined"] = ci_all
    return out


# ------------------------------------------------------------------ live reporting
def _fmt_ci(d: dict | None) -> str:
    if not d or math.isnan(d.get("mean", float("nan"))):
        return "—"
    return f"{100*d['mean']:+.2f}pp [{100*d['lo']:+.2f}, {100*d['hi']:+.2f}]"


def write_v2_report(out_dir: Path, run_name: str, t0: float, hours_budget: float,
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
    test16 = [e for e in es if e.get("panel") == "test_ddim16"]
    test32 = [e for e in es if e.get("panel") == "test_ddim32"]

    best_s = f"**{100*best_e['combined']['acc']:.2f}%** (st {best_e['step']})" if best_e else "—"
    t16_s = f"**{100*test16[-1]['combined']['acc']:.2f}%**" if test16 else "—"
    t32_s = f"**{100*test32[-1]['combined']['acc']:.2f}%**" if test32 else "—"

    status_lines = [
        f"# STATUS {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | disk {sz_mb:.1f} MB | state={state}",
        "",
        f"- `diff_rft_dpo_v2`: step={cur_step}, trajs={cur_trajs}, lr={last_m.get('lr', float('nan')):.2e}, "
        f"rew={100*last_m.get('train_acc', float('nan')):.1f}%, dpo={last_m.get('dpo_loss', float('nan')):.3f}, "
        f"pref={100*last_m.get('pref_acc', float('nan')):.0f}%, dev_evals={len(dev_es)}, "
        f"best_dev={best_s}, test16={t16_s}, test32={t32_s}",
    ]
    _atomic_write(out_dir / "STATUS.md", "\n".join(status_lines) + "\n")

    lines = [
        f"# 24-Hour 4-GPU Diffusion-DPO + RFT v2 Report — {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | "
        f"state=`{state}` | dir size: **{sz_mb:.1f} MB**",
    ]
    if pool_info:
        lines.append(
            f"- Train pool: coding=`{pool_info.get('n_apps', 0)}` APPS + `{pool_info.get('n_mbpp', 0)}` MBPP, "
            f"math=`{pool_info.get('n_math', 0)}` L3–L5"
        )

    lines += ["", "## 0. Frozen `Sigma-3B-instruct` Baselines (`w=3.0, tau=0.3`)", ""]
    lines += ["| baseline | panel | comb % | mbpp % | math % | humaneval % | apps % |",
              "|---|---|---:|---:|---:|---:|---:|"]
    for bkey, pn in (("ddim_16", "dev"), ("ddim_16", "test"), ("ddim_32", "test")):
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
            f"| `{bkey}` | {pn} | **{100*b['combined']['acc']:.2f}** | {100*mb:.1f} | {100*ma:.1f} | {he_s} | {ap_s} |"
        )

    if test16 or test32:
        lines += ["", "## 1. Final Held-Out Test Comparison (`best.pt` vs Frozen Baselines)", ""]
        lines += ["| mode | dataset | frozen % | LoRA v2 % | Δ vs frozen [95% CI] | wins / losses |",
                  "|---|---|---:|---:|---|---:|"]
        for mode_label, ev_list, bkey in (("DDIM-16", test16, "ddim_16"), ("DDIM-32", test32, "ddim_32")):
            if not ev_list:
                continue
            ev = ev_list[-1]
            b_by = bl.get(bkey, {}).get("test", {}).get("by_ds", {})
            b_comb = bl.get(bkey, {}).get("test", {}).get("combined", {}).get("acc", float("nan"))
            deltas = ev.get("deltas") or {}
            for ds in sorted(ev["by_ds"]):
                d = deltas.get(ds)
                wl = f"+{d['wins']} / -{d['losses']}" if d else "—"
                b_acc = b_by.get(ds, {}).get("acc", float("nan"))
                lines.append(
                    f"| `{mode_label}` | `{ds}` | {100*b_acc:.2f} | **{100*ev['by_ds'][ds]['acc']:.2f}** | "
                    f"{_fmt_ci(d)} | {wl} |"
                )
            dc = deltas.get("combined")
            wlc = f"+{dc['wins']} / -{dc['losses']}" if dc else "—"
            lines.append(
                f"| **`{mode_label}`** | **`combined`** | **{100*b_comb:.2f}** | "
                f"**{100*ev['combined']['acc']:.2f}** | **{_fmt_ci(dc)}** | {wlc} |"
            )

    lines += ["", "## 2. Dev Trajectory (`DDIM-16`, 2-seed paired vs frozen `DDIM-16`)", ""]
    lines += ["| step | trajs | comb % | mbpp_val % | math_dev % | apps_val % | Δ vs DDIM-16 [95% CI] | wins/losses |",
              "|---:|---:|---:|---:|---:|---:|---|---:|"]
    for e in dev_es:
        by = e.get("by_ds", {})
        ap = by.get("apps_val", {}).get("acc", float("nan"))
        ap_s = f"{100*ap:.1f}" if not math.isnan(ap) else "—"
        dc = (e.get("deltas") or {}).get("combined")
        wl = f"+{dc['wins']} / -{dc['losses']}" if dc else "—"
        lines.append(
            f"| {e['step']} | {e['trajs']} | **{100*e['combined']['acc']:.2f}** | "
            f"{100*by.get('mbpp_val', {}).get('acc', float('nan')):.1f} | "
            f"{100*by.get('math_dev', {}).get('acc', float('nan')):.1f} | {ap_s} | {_fmt_ci(dc)} | {wl} |"
        )

    lines += ["", "## 3. Recent Training Steps (Last 8)", ""]
    lines += ["| step | trajs | lr | rew % | mixed | dpo | rft | pref % | sc % | step_s |",
              "|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for m in ms[-8:]:
        lines.append(
            f"| {m['step']} | {m['trajs']} | {m.get('lr', float('nan')):.1e} | "
            f"{100*m.get('train_acc', float('nan')):.1f} | {m.get('mixed', '—')} | "
            f"{m.get('dpo_loss', float('nan')):.3f} | {m.get('rft_loss', float('nan')):.3f} | "
            f"{100*m.get('pref_acc', float('nan')):.0f} | {100*m.get('sc_frac', float('nan')):.0f} | "
            f"{m.get('step_s', 0):.0f}s |"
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
    pools = load_v2_train_pools(seed=spec["seed"] + 41)
    pool_info = {"n_apps": pools["n_apps"], "n_mbpp": pools["n_mbpp"], "n_math": len(pools["math"])}

    smp16 = BlockSampler(model, tok, steps=16, block=32, sampler="ddim", schedule="log_snr", check_finite=True)
    smp32 = BlockSampler(model, tok, steps=32, block=32, sampler="ddim", schedule="log_snr", check_finite=True)
    dev_seeds = (90000,) if spec["smoke"] else (90000, 90001)
    t0 = time.time()

    # Phase 0: Frozen DDIM-16 (Dev 2-seed + Test 1-seed) & DDIM-32 (Test 1-seed), cached in baselines.json
    base_file = out_dir / "baselines.json"
    if not base_file.exists():
        if rank == 0:
            log(f"[phase 0] measuring frozen DDIM-16 & DDIM-32 baselines on {world} GPU(s)...")
            write_v2_report(out_dir, spec["run_name"], t0, spec["hours"], "phase0", pool_info)
        b16_dev = evaluate_panel_multiseed(
            smp16, panels["dev"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=dev_seeds, timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        b16_test = evaluate_panel_multiseed(
            smp16, panels["test"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        b32_test = evaluate_panel_multiseed(
            smp32, panels["test"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            _atomic_jdump({
                "ddim_16": {"dev": b16_dev, "test": b16_test},
                "ddim_32": {"test": b32_test},
            }, base_file)
            log(f"[phase 0] frozen DDIM-16: dev={100*b16_dev['combined']['acc']:.2f}%, "
                f"test={100*b16_test['combined']['acc']:.2f}% | "
                f"frozen DDIM-32: test={100*b32_test['combined']['acc']:.2f}%")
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
            log(f"[dpo_v2] resumed from step={step}, trajs={trajs_done}, best_dev={100*best_dev:.2f}% (st {best_step})")
    barrier()

    if rank == 0:
        log(f"[dpo_v2] started on {world} GPU(s) | LoRA={n_trainable/1e6:.2f}M | "
            f"coding={len(pools['coding'])} ({pools['n_apps']} APPS + {pools['n_mbpp']} MBPP), "
            f"math={len(pools['math'])} | budget={spec['hours']:.2f}h")
        write_v2_report(out_dir, spec["run_name"], t0, spec["hours"], "train", pool_info)

    # Reserve final 45 min (20s on smoke) for final DDIM-16 + DDIM-32 test evals
    reserve_s = 20.0 if spec["smoke"] else 2700.0
    train_deadline = t0 + max(60.0, spec["hours"] * 3600.0 - reserve_s)
    max_steps = int(spec["max_steps"])
    eval_every = int(spec["eval_every"])
    coding_pool = pools["coding"]
    math_pool = pools["math"]
    idx_code = step * world
    idx_math = step * world
    did_dev_eval = (best_step > 0)

    def _run_dev_eval(cur_step: int, cur_trajs: int) -> None:
        nonlocal best_dev, best_step, did_dev_eval
        did_dev_eval = True
        if rank == 0:
            write_v2_report(out_dir, spec["run_name"], t0, spec["hours"], "eval_dev", pool_info)
        ev = evaluate_panel_multiseed(
            smp16, panels["dev"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=True,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=dev_seeds, timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            deltas = paired_delta_per_ds(ev, baselines.get("ddim_16", {}).get("dev"))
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
            dc = deltas.get("combined")
            log(f"[dpo_v2] DEV st={cur_step}: comb={100*ev['combined']['acc']:.2f}% "
                f"({_fmt_ci(dc)}) in {ev['elapsed_s']:.0f}s | best_st={best_step}")
            write_v2_report(out_dir, spec["run_name"], t0, spec["hours"], "train", pool_info)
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

        t_step = time.time()
        K = 4 if spec["smoke"] else int(spec["group_size"])
        my_prompts = [
            coding_pool[(idx_code + rank) % len(coding_pool)],
            math_pool[(idx_math + rank) % len(math_pool)],
        ]
        idx_code += world
        idx_math += world

        exp_rows = [r for r in my_prompts for _ in range(K)]
        p_ids = [encode(tok, prompt_text_of(r), spec["add_bos"]) for r in exp_rows]
        seeds = [noise_seed(f"{r['uid']}#st{step}", k) for r in my_prompts for k in range(K)]

        t_roll0 = time.time()
        gen_rows = generate_with_lora(
            smp16, p_ids, seeds, w=spec["w"], tau=float(spec["tau_explore"]),
            max_new_tokens=spec["train_cap"], use_lora=True,
        )
        grades = grade_rows_mixed(exp_rows, [g["text"] for g in gen_rows], timeout=spec["exec_timeout"])
        t_roll = time.time() - t_roll0

        pairs, n_mixed, n_pr = build_dpo_pairs(p_ids, K, gen_rows, grades, max_pairs_per_prompt=3)
        t_upd0 = time.time()
        upd = update_diff_rft_dpo_v2(
            smp16, opt, pairs, world,
            n_blocks_per_pair=2 if spec["smoke"] else 3,
            m_timesteps=1 if spec["smoke"] else 2,
            beta=float(spec["dpo_beta"]), rft_weight=float(spec["rft_weight"]),
            p_selfcond=float(spec["p_selfcond"]), late_prob=float(spec["late_prob"]),
            grad_accum=2 if spec["smoke"] else 4,
            rng_seed=step * 997 + rank,
        )
        t_upd = time.time() - t_upd0

        all_rew = [x for sub in gather_list([1.0 if g["passed"] else 0.0 for g in grades], world) for x in sub]
        tot_mixed = sum(gather_list(n_mixed, world))
        tot_pr = sum(gather_list(n_pr, world))
        trajs_done += len(all_rew)

        if rank == 0:
            mrec = {
                "step": step, "trajs": trajs_done, "lr": cur_lr,
                "train_acc": float(np.mean(all_rew)), "mixed": f"{tot_mixed}/{tot_pr}",
                "updated": bool(upd.get("updated", False)),
                "dpo_loss": upd.get("dpo_loss", float("nan")),
                "rft_loss": upd.get("rft_loss", float("nan")),
                "pref_acc": upd.get("pref_acc", float("nan")),
                "sc_frac": upd.get("sc_frac", float("nan")),
                "grad_norm": upd.get("grad_norm", float("nan")),
                "t_roll": round(t_roll, 1), "t_upd": round(t_upd, 1),
                "step_s": round(time.time() - t_step, 1), "ts": time.time(),
            }
            append_jsonl(metrics_path, mrec)
            if step % 3 == 0 or spec["smoke"]:
                log(f"[dpo_v2] st={step} trajs={trajs_done} lr={cur_lr:.1e} rew={100*mrec['train_acc']:.1f}% "
                    f"mix={mrec['mixed']} dpo={mrec['dpo_loss']:.3f} pref={100*mrec['pref_acc']:.0f}% ({mrec['step_s']:.0f}s)")
            if step % 2 == 0 or spec["smoke"]:
                write_v2_report(out_dir, spec["run_name"], t0, spec["hours"], "train", pool_info)

        if rank == 0 and (step % 5 == 0 or step == max_steps):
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

    # Automatic final test eval at BOTH DDIM-16 and DDIM-32
    for mode_name, smp_use, bkey in (("test_ddim16", smp16, "ddim_16"), ("test_ddim32", smp32, "ddim_32")):
        if rank == 0:
            log(f"[dpo_v2] running final {mode_name} on best.pt (st={eval_st})...")
            write_v2_report(out_dir, spec["run_name"], t0, spec["hours"], f"eval_{mode_name}", pool_info)
        ev_t = evaluate_panel_multiseed(
            smp_use, panels["test"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=True,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            deltas = paired_delta_per_ds(ev_t, baselines.get(bkey, {}).get("test"), n_boot=2000)
            append_jsonl(evals_path, {
                "panel": mode_name, "step": eval_st, "trajs": trajs_done,
                "combined": ev_t["combined"], "by_ds": ev_t["by_ds"],
                "deltas": deltas, "elapsed_s": ev_t["elapsed_s"], "ts": time.time(),
            })
            dc = deltas.get("combined")
            log(f"[dpo_v2] FINAL {mode_name} (st={eval_st}): comb={100*ev_t['combined']['acc']:.2f}% ({_fmt_ci(dc)})")
        barrier()

    if rank == 0:
        write_v2_report(out_dir, spec["run_name"], t0, spec["hours"], "done", pool_info)
        print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"))
    barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ------------------------------------------------------------------ launcher
def run_orchestrator(args) -> None:
    require_math_verify()
    ensure_datasets(force=False)
    if not args.no_apps:
        try:
            ensure_apps(force=False)
        except Exception as exc:
            log(f"[dpo_v2] WARN: could not download APPS ({exc}); falling back to MBPP train only.")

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
        "w": args.w,
        "tau": args.tau,
        "tau_explore": args.tau_explore,
        "add_bos": args.add_bos,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_start_layer": args.lora_start_layer,
        "lr_max": args.lr_max,
        "lr_min": args.lr_min,
        "warmup_steps": 2 if args.smoke else args.warmup_steps,
        "cosine_steps": 4 if args.smoke else args.cosine_steps,
        "dpo_beta": args.dpo_beta,
        "rft_weight": args.rft_weight,
        "p_selfcond": args.p_selfcond,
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
    sp_path = out_dir / "spec.json"
    jdump(spec, sp_path)

    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus))
    if len(gpus) > 1:
        cmd = [
            sys.executable, "-m", "torch.distributed.run",
            "--standalone", "--nproc_per_node", str(len(gpus)),
            "--master_port", str(args.master_port),
            "-m", "ebcdlm.dpo_v2", "worker", "--spec", str(sp_path),
        ]
    else:
        cmd = [sys.executable, "-m", "ebcdlm.dpo_v2", "worker", "--spec", str(sp_path)]

    log(f"[dpo_v2] launching {len(gpus)}-GPU DDP on GPUs={gpus} (hours={spec['hours']:.2f})")
    rc = subprocess.call(cmd, cwd=str(V.ROOT), env=env)
    if rc != 0:
        raise SystemExit(rc)


def run_eval_apps_test_worker(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rank, world = int(args.rank), int(args.world)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(spec["model_path"], device,
                            allow_distilled=bool(spec.get("allow_distilled", False)))
    attach_lora(model.encoder, r=int(spec["lora_r"]), alpha=float(spec["lora_alpha"]),
                dropout=0.0, start_layer=int(spec["lora_start_layer"]))
    ck = torch.load(spec["ckpt_path"], map_location="cpu", weights_only=False)
    load_lora_state_dict(model.encoder, ck["lora"])

    all_rows = {r["uid"]: r for r in load_code_dataset("apps_test", auto_download=False)}
    rows = [all_rows[u] for u in spec["uids"]]
    mine = rows[rank::world]
    p_ids = [encode(tok, prompt_text_of(r), spec["add_bos"]) for r in mine]
    order = sorted(range(len(mine)), key=lambda i: len(p_ids[i]))

    sampler = str(spec.get("sampler", "ddim"))
    steps_list = [int(s) for s in spec.get("steps_list", [16, 32])]
    res_local: dict[str, dict[str, dict]] = {}
    for steps in steps_list:
        smp = BlockSampler(model, tok, steps=steps, block=32, sampler=sampler,
                           schedule="log_snr", check_finite=True)
        for mode_label, use_lora in ((f"frozen_{sampler}_{steps}", False), (f"lora_{sampler}_{steps}", True)):
            mp: dict[str, dict] = {}
            for s in range(0, len(order), spec["eval_bs"]):
                idxs = order[s:s + spec["eval_bs"]]
                bt_r = [mine[i] for i in idxs]
                bt_p = [p_ids[i] for i in idxs]
                bt_s = [noise_seed(r["uid"], 90000) for r in bt_r]
                gen = generate_with_lora(smp, bt_p, bt_s, w=spec["w"], tau=spec["tau"],
                                         max_new_tokens=spec["cap_code"], use_lora=use_lora)
                gds = grade_rows_mixed(bt_r, [g["text"] for g in gen], timeout=spec["exec_timeout"])
                for r, g, gd in zip(bt_r, gen, gds):
                    mp[r["uid"]] = {
                        "difficulty": r["difficulty"],
                        "passed": int(bool(gd["passed"])),
                        "pass_frac": float(gd["pass_frac"]),
                        "syntax_ok": int(bool(gd["syntax_ok"])),
                        "finished": int(bool(g["finished"])),
                    }
            res_local[mode_label] = mp
        log(f"[eval-apps-test r{rank}] finished {sampler}-{steps} (frozen + LoRA)")

    jdump(res_local, Path(spec["out_dir"]) / f"eval_apps_test_r{rank}.json")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_eval_apps_test(args) -> None:
    ensure_apps_test(force=False)
    ckpt = Path(args.ckpt).resolve()
    if not ckpt.exists():
        raise SystemExit(f"Checkpoint not found: {ckpt}")
    out_dir = ckpt.parent
    ck_meta = torch.load(ckpt, map_location="cpu", weights_only=False)
    ck_step = int(ck_meta.get("step", -1))
    del ck_meta

    rows_all = load_code_dataset("apps_test", auto_download=False)
    intro = [r for r in rows_all if r["difficulty"] == "introductory"]
    inter = [r for r in rows_all if r["difficulty"] == "interview"]
    n_intro = 4 if args.smoke else min(int(args.n_intro), len(intro))
    n_inter = 4 if args.smoke else min(int(args.n_inter), len(inter))
    selected = sample_code_rows(intro, n_intro, args.seed) + sample_code_rows(inter, n_inter, args.seed + 1)

    sampler = str(args.sampler)
    steps_list = [int(x.strip()) for x in str(args.steps_list).split(",") if x.strip()]
    gpus = _find_gpus()
    t0 = time.time()
    spec = {
        "model_path": args.model_path,
        "ckpt_path": str(ckpt),
        "out_dir": str(out_dir),
        "uids": [r["uid"] for r in selected],
        "sampler": sampler,
        "steps_list": steps_list,
        "allow_distilled": bool(args.allow_distilled),
        "w": args.w,
        "tau": args.tau,
        "add_bos": args.add_bos,
        "lora_r": args.lora_r,
        "lora_alpha": args.lora_alpha,
        "lora_start_layer": args.lora_start_layer,
        "eval_bs": 4 if args.smoke else args.eval_bs,
        "cap_code": 128 if args.smoke else args.cap_code,
        "exec_timeout": args.exec_timeout,
    }
    sp_path = out_dir / "eval_apps_test.spec.json"
    jdump(spec, sp_path)
    log(f"[eval-apps-test] evaluating frozen vs {ckpt.name} (st={ck_step}, {sampler} {steps_list}) "
        f"on {len(selected)} unseen apps_test ({n_intro} intro + {n_inter} interview) across {len(gpus)} GPU(s)...")

    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)
    procs = []
    for r, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(logs_dir / f"eval_apps_test.r{r}.log", "w", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, "-m", "ebcdlm.dpo_v2", "eval-apps-test-worker",
             "--spec", str(sp_path), "--rank", str(r), "--world", str(len(gpus))],
            cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
        )
        procs.append((p, lf, r))
    for p, lf, r in procs:
        code = p.wait()
        lf.close()
        if code != 0:
            raise RuntimeError(f"eval-apps-test worker r{r} failed (exit {code})")

    merged: dict[str, dict[str, dict]] = {}
    for r in range(len(gpus)):
        fp = out_dir / f"eval_apps_test_r{r}.json"
        if fp.exists():
            part = json.loads(fp.read_text(encoding="utf-8"))
            for mk, mp in part.items():
                merged.setdefault(mk, {}).update(mp)
            fp.unlink(missing_ok=True)

    lines = [
        f"# Strictly Unseen `apps_test` Paired Eval — `{ckpt.parent.name}/{ckpt.name}` (step {ck_step})",
        "",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {(time.time() - t0)/60:.1f} min | "
        f"n={len(selected)} ({n_intro} introductory + {n_inter} interview) | "
        f"sampler=`{sampler}` {steps_list}, `w={args.w}`, `tau={args.tau}`, `cap={spec['cap_code']}`",
        "",
        "| mode | split | n | frozen % | LoRA v2 % | Δ vs frozen [95% CI] | wins / losses | frac % (base→v2) | syntax ok % | fin % |",
        "|---|---|---:|---:|---:|---|---:|---|---:|---:|",
    ]
    summary_rows: list[dict] = []
    for steps in steps_list:
        mode_lbl = f"DDIM-{steps}" if sampler == "ddim" else f"{sampler}-{steps}"
        bm = merged[f"frozen_{sampler}_{steps}"]
        lm = merged[f"lora_{sampler}_{steps}"]
        for sp_name, pred in (("introductory", lambda d: d == "introductory"),
                              ("interview", lambda d: d == "interview"),
                              ("all", lambda d: True)):
            uids = sorted(u for u in bm if u in lm and pred(bm[u]["difficulty"]))
            if not uids:
                continue
            b_arr = [float(bm[u]["passed"]) for u in uids]
            l_arr = [float(lm[u]["passed"]) for u in uids]
            ci = paired_ci([l - b for l, b in zip(l_arr, b_arr)], uids, 2000, seed=0)
            w_n = sum(1 for l, b in zip(l_arr, b_arr) if l > b)
            l_n = sum(1 for l, b in zip(l_arr, b_arr) if l < b)
            bf = 100.0 * float(np.mean([bm[u]["pass_frac"] for u in uids]))
            lf_v = 100.0 * float(np.mean([lm[u]["pass_frac"] for u in uids]))
            syn = 100.0 * float(np.mean([lm[u]["syntax_ok"] for u in uids]))
            fin = 100.0 * float(np.mean([lm[u]["finished"] for u in uids]))
            b_m = 100.0 * float(np.mean(b_arr))
            l_m = 100.0 * float(np.mean(l_arr))
            b_s = f"**{b_m:.2f}**" if sp_name == "all" else f"{b_m:.2f}"
            l_s = f"**{l_m:.2f}**"
            ci_s = f"**{_fmt_ci(ci)}**" if sp_name == "all" else _fmt_ci(ci)
            lines.append(
                f"| `{mode_lbl}` | `{sp_name}` | {len(uids)} | {b_s} | {l_s} | {ci_s} | "
                f"+{w_n} / -{l_n} | {bf:.1f} → {lf_v:.1f} | {syn:.1f} | {fin:.1f} |"
            )
            summary_rows.append({
                "mode": mode_lbl, "split": sp_name, "n": len(uids),
                "frozen_acc": b_m / 100.0, "lora_acc": l_m / 100.0,
                "ci": ci, "wins": w_n, "losses": l_n,
                "frozen_frac": bf / 100.0, "lora_frac": lf_v / 100.0,
                "syntax_ok": syn / 100.0, "finished": fin / 100.0,
            })

    rep_path = out_dir / "eval_apps_test.md"
    txt = "\n".join(lines) + "\n"
    _atomic_write(rep_path, txt)
    _atomic_jdump({
        "arm": ckpt.parent.name, "ckpt": str(ckpt), "step": ck_step,
        "sampler": sampler, "steps_list": steps_list, "w": args.w, "tau": args.tau,
        "n_selected": len(selected), "rows": summary_rows, "ts": time.time(),
    }, out_dir / "eval_apps_test.json")
    print("\n" + txt)
    log(f"[eval-apps-test] saved report to {rep_path}")


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="24-Hour 4-GPU DDP Diffusion-DPO + RFT v2")
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("run")
    pr.add_argument("--run-name", default="dpo_v2")
    pr.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    pr.add_argument("--hours", type=float, default=24.0)
    pr.add_argument("--w", type=float, default=3.0)
    pr.add_argument("--tau", type=float, default=0.3)
    pr.add_argument("--tau-explore", type=float, default=0.55)
    pr.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--lora-r", type=int, default=16)
    pr.add_argument("--lora-alpha", type=float, default=32.0)
    pr.add_argument("--lora-start-layer", type=int, default=0)
    pr.add_argument("--lr-max", type=float, default=2e-5)
    pr.add_argument("--lr-min", type=float, default=2e-6)
    pr.add_argument("--warmup-steps", type=int, default=20)
    pr.add_argument("--cosine-steps", type=int, default=1800)
    pr.add_argument("--dpo-beta", type=float, default=1.0)
    pr.add_argument("--rft-weight", type=float, default=0.25)
    pr.add_argument("--p-selfcond", type=float, default=0.5)
    pr.add_argument("--late-prob", type=float, default=0.75)
    pr.add_argument("--group-size", type=int, default=8)
    pr.add_argument("--max-steps", type=int, default=2400)
    pr.add_argument("--eval-every", type=int, default=25)
    pr.add_argument("--eval-bs", type=int, default=16)
    pr.add_argument("--train-cap", type=int, default=640)
    pr.add_argument("--cap-code", type=int, default=512)
    pr.add_argument("--cap-math", type=int, default=1024)
    pr.add_argument("--exec-timeout", type=float, default=2.0)
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--master-port", type=int, default=29731)
    pr.add_argument("--no-apps", action="store_true")
    pr.add_argument("--smoke", action="store_true")
    pr.add_argument("--clean", action="store_true")

    pw = sub.add_parser("worker")
    pw.add_argument("--spec", required=True)

    pe = sub.add_parser("eval-apps-test", help="Paired frozen vs LoRA eval on unseen apps_test")
    pe.add_argument("--ckpt", required=True)
    pe.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    pe.add_argument("--sampler", default="ddim", choices=("ddim", "fresh_x0"))
    pe.add_argument("--steps-list", default="16,32")
    pe.add_argument("--allow-distilled", action="store_true")
    pe.add_argument("--n-intro", type=int, default=150)
    pe.add_argument("--n-inter", type=int, default=100)
    pe.add_argument("--w", type=float, default=3.0)
    pe.add_argument("--tau", type=float, default=0.3)
    pe.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pe.add_argument("--lora-r", type=int, default=16)
    pe.add_argument("--lora-alpha", type=float, default=32.0)
    pe.add_argument("--lora-start-layer", type=int, default=0)
    pe.add_argument("--eval-bs", type=int, default=16)
    pe.add_argument("--cap-code", type=int, default=512)
    pe.add_argument("--exec-timeout", type=float, default=2.0)
    pe.add_argument("--seed", type=int, default=1234)
    pe.add_argument("--smoke", action="store_true")

    pew = sub.add_parser("eval-apps-test-worker")
    pew.add_argument("--spec", required=True)
    pew.add_argument("--rank", type=int, required=True)
    pew.add_argument("--world", type=int, required=True)

    args = p.parse_args(argv)
    if args.cmd == "worker":
        run_ddp_worker(args)
    elif args.cmd == "eval-apps-test-worker":
        run_eval_apps_test_worker(args)
    elif args.cmd == "eval-apps-test":
        if not args.model_path:
            raise SystemExit("MODEL_PATH is required (pass --model-path or set MODEL_PATH)")
        run_eval_apps_test(args)
    elif args.cmd == "run":
        if not args.model_path:
            raise SystemExit("MODEL_PATH is required (pass --model-path or set MODEL_PATH)")
        run_orchestrator(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
