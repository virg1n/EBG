"""2x2-GPU DDP Diffusion-DPO + RFT v2 Suite on Two New Sigma-3B Checkpoints:

  GPUs 0,1 (DDP): distill_nfe8_dpo  `nvidia/Nemotron-Labs-Sigma-distill-3B-nfe8`
                                    Native Phased-DMD `fresh_x0` (steps=8, w=1.0, tau=1.0)
  GPUs 2,3 (DDP): sigma_base_dpo    `nvidia/Nemotron-Labs-Sigma-3B` (non-instruct base)
                                    DDIM-16 (w=3.0, tau_explore=0.55, tau_eval=0.3) + DDIM-32 test

Both arms run Phase 0 frozen baselines on their own 2 GPUs in parallel, then train `dpo_v2`
(Self-Conditioned, Timestep-Focused Rao-Blackwellized Diffusion-DPO + RFT) on APPS + MBPP + MATH L3-L5,
and finally evaluate `best.pt` on held-out Test (`mbpp_test`, `humaneval` OOD, `math500`, `apps_val`).

Usage:
    bash run_dpo_models.sh --smoke     # ~3-4 min end-to-end verification of both 2-GPU arms
    bash run_dpo_models.sh             # 16-hour 2x2-GPU suite (override with --hours 24)
    bash run_dpo_models.sh --status    # live side-by-side report
    touch runs/dpo_models/STOP         # graceful stop (runs final test on best.pt first)
"""
from __future__ import annotations

import argparse
import json
import math
import os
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
    update_diff_rft_dpo_v2,
)
from .ebm import attach_lora
from .lora_suite import (
    _atomic_jdump,
    _atomic_torch_save,
    _atomic_write,
    build_dpo_pairs,
    generate_with_lora,
    grade_rows_mixed,
    load_lora_state_dict,
    lora_state_dict,
    prompt_text_of,
)
from .rl_pilot import append_jsonl, jload, read_jsonl_list
from .sigma import BlockSampler, load_model
from .step1 import barrier, dir_mb, gather_list, init_dist, jdump

MODEL_ARMS = ("distill_nfe8_dpo", "sigma_base_dpo")


def _write_phase(arm_dir: Path, rank: int, state: str, step: int = 0) -> None:
    if rank == 0:
        _atomic_jdump({"state": state, "step": step, "ts": time.time()}, arm_dir / "phase.json")


# ------------------------------------------------------------------ 2-GPU DDP Arm Worker
def run_arm_worker(args) -> None:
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
    model, tok = load_model(spec["model_path"], device, allow_distilled=bool(spec["allow_distilled"]))
    attach_lora(model.encoder, r=int(spec["lora_r"]), alpha=float(spec["lora_alpha"]),
                dropout=0.0, start_layer=int(spec["lora_start_layer"]))
    n_trainable = sum(p.numel() for p in model.encoder.parameters() if p.requires_grad)

    panels = load_v2_eval_panels(smoke=spec["smoke"], seed=spec["seed"])
    pools = load_v2_train_pools(seed=spec["seed"] + (19 if arm == "distill_nfe8_dpo" else 47))

    sampler_kind = str(spec["sampler"])
    train_steps = int(spec["steps"])
    smp_main = BlockSampler(model, tok, steps=train_steps, block=32, sampler=sampler_kind,
                            schedule="log_snr", check_finite=True)
    smp_extra = None
    if spec.get("extra_test_steps"):
        smp_extra = BlockSampler(model, tok, steps=int(spec["extra_test_steps"]), block=32,
                                 sampler=sampler_kind, schedule="log_snr", check_finite=True)

    dev_seeds = (90000,) if spec["smoke"] else (90000, 90001)
    base_file = arm_dir / "baselines.json"
    if not base_file.exists():
        _write_phase(arm_dir, rank, "phase0", 0)
        if rank == 0:
            log(f"[{arm}] measuring frozen baseline ({sampler_kind}-{train_steps}, w={spec['w']}, tau={spec['tau']}) on {world} GPU(s)...")
        b_dev = evaluate_panel_multiseed(
            smp_main, panels["dev"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=dev_seeds, timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        b_test = evaluate_panel_multiseed(
            smp_main, panels["test"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=False,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        bl_obj = {"main": {"dev": b_dev, "test": b_test}}
        if smp_extra is not None:
            b_ex = evaluate_panel_multiseed(
                smp_extra, panels["test"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=False,
                eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
                seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
            )
            bl_obj["extra"] = {"test": b_ex}
        if rank == 0:
            _atomic_jdump(bl_obj, base_file)
            ex_s = f" | extra({spec['extra_test_steps']}): {100*bl_obj['extra']['test']['combined']['acc']:.2f}%" if "extra" in bl_obj else ""
            log(f"[{arm}] frozen {sampler_kind}-{train_steps}: dev={100*b_dev['combined']['acc']:.2f}%, "
                f"test={100*b_test['combined']['acc']:.2f}%{ex_s}")
    barrier()
    baselines = jload(base_file, {})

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
        if rank == 0:
            log(f"[{arm}] resumed from st={step}, trajs={trajs_done}, best_dev={100*best_dev:.2f}% (st {best_step})")
    barrier()

    if rank == 0:
        log(f"[{arm}] started on {world} GPU(s) | LoRA={n_trainable/1e6:.1f}M | "
            f"{sampler_kind}-{train_steps} w={spec['w']} tau={spec['tau']} (explore={spec['tau_explore']}) | "
            f"coding={len(pools['coding'])}, math={len(pools['math'])} | budget={spec['hours']:.2f}h")

    t_start = time.time()
    reserve_s = 20.0 if spec["smoke"] else 2100.0
    train_deadline = t_start + max(60.0, spec["hours"] * 3600.0 - reserve_s)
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
        _write_phase(arm_dir, rank, "eval_dev", cur_step)
        ev = evaluate_panel_multiseed(
            smp_main, panels["dev"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=True,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=dev_seeds, timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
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
            log(f"[{arm}] DEV st={cur_step}: comb={100*ev['combined']['acc']:.2f}% "
                f"({_fmt_ci(deltas.get('combined'))}) in {ev['elapsed_s']:.0f}s | best_st={best_step}")
        barrier()

    while step < max_steps:
        should_stop = (time.time() >= train_deadline) or stop_file.exists()
        if any(gather_list(should_stop, world)):
            break

        step += 1
        _write_phase(arm_dir, rank, "train", step)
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
            smp_main, p_ids, seeds, w=spec["w"], tau=float(spec["tau_explore"]),
            max_new_tokens=spec["train_cap"], use_lora=True,
        )
        grades = grade_rows_mixed(exp_rows, [g["text"] for g in gen_rows], timeout=spec["exec_timeout"])
        t_roll = time.time() - t_roll0

        pairs, n_mixed, n_pr = build_dpo_pairs(p_ids, K, gen_rows, grades, max_pairs_per_prompt=3)
        t_upd0 = time.time()
        upd = update_diff_rft_dpo_v2(
            smp_main, opt, pairs, world,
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
                "grad_norm": upd.get("grad_norm", float("nan")),
                "t_roll": round(t_roll, 1), "t_upd": round(t_upd, 1),
                "step_s": round(time.time() - t_step, 1), "ts": time.time(),
            }
            append_jsonl(metrics_path, mrec)
            if step % 5 == 0 or spec["smoke"]:
                log(f"[{arm}] st={step} trajs={trajs_done} lr={cur_lr:.1e} rew={100*mrec['train_acc']:.1f}% "
                    f"mix={mrec['mixed']} dpo={mrec['dpo_loss']:.3f} pref={100*mrec['pref_acc']:.0f}% ({mrec['step_s']:.0f}s)")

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

    # Final held-out test eval on main mode (and extra DDIM-32 for sigma_base_dpo)
    test_modes = [("test_main", smp_main, "main")]
    if smp_extra is not None:
        test_modes.append(("test_extra", smp_extra, "extra"))

    for panel_tag, smp_use, bkey in test_modes:
        _write_phase(arm_dir, rank, f"eval_{panel_tag}", eval_st)
        ev_t = evaluate_panel_multiseed(
            smp_use, panels["test"], spec["add_bos"], w=spec["w"], tau=spec["tau"], use_lora=True,
            eval_bs=spec["eval_bs"], cap_code=spec["cap_code"], cap_math=spec["cap_math"],
            seeds_offsets=(90000,), timeout=spec["exec_timeout"], rank=rank, world=world,
        )
        if rank == 0:
            deltas = paired_delta_per_ds(ev_t, baselines.get(bkey, {}).get("test"), n_boot=2000)
            append_jsonl(evals_path, {
                "panel": panel_tag, "step": eval_st, "trajs": trajs_done,
                "combined": ev_t["combined"], "by_ds": ev_t["by_ds"],
                "deltas": deltas, "elapsed_s": ev_t["elapsed_s"], "ts": time.time(),
            })
            log(f"[{arm}] FINAL {panel_tag} (st={eval_st}): comb={100*ev_t['combined']['acc']:.2f}% "
                f"({_fmt_ci(deltas.get('combined'))})")
        barrier()

    _write_phase(arm_dir, rank, "done", step)
    barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


# ------------------------------------------------------------------ live side-by-side report
def write_models_report(out_dir: Path, run_name: str, arms: list[str],
                        t0: float, hours_budget: float,
                        proc_states: dict[str, str] | None = None) -> None:
    elapsed_h = (time.time() - t0) / 3600.0
    sz_mb = dir_mb(out_dir)

    lines = [
        f"# 2x2-GPU Diffusion-DPO + RFT v2 Suite (`distill-3B-nfe8` & `Sigma-3B-base`) — {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | dir size: **{sz_mb:.1f} MB**",
        "",
        "## 1. Side-by-Side Overview (2 GPUs/Arm, DDP)",
        "",
        "| arm | model & sampler | state | step | trajs | frozen dev % | best dev % | Δ dev [95% CI] | frozen test % | final test % | Δ test [95% CI] | wins/losses |",
        "|---|---|---|---:|---:|---:|---:|---|---:|---:|---|---:|",
    ]
    status_lines = [
        f"# STATUS {run_name}",
        "",
        f"updated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_h:.2f}h / {hours_budget:.1f}h | disk {sz_mb:.1f} MB",
        "",
    ]

    arm_data = {}
    for arm in arms:
        ad = out_dir / arm
        bl = jload(ad / "baselines.json", {})
        ms = read_jsonl_list(ad / "metrics.jsonl")
        es = read_jsonl_list(ad / "evals.jsonl")
        ph = jload(ad / "phase.json", {})
        arm_data[arm] = (bl, ms, es)

        st_lbl = (proc_states or {}).get(arm) or ph.get("state", "init")
        last_m = ms[-1] if ms else {}
        cur_st = int(last_m.get("step", ph.get("step", 0)))
        cur_tr = int(last_m.get("trajs", 0))
        desc = "`nfe8` (`fresh_x0-8`)" if arm == "distill_nfe8_dpo" else "`Sigma-3B-base` (`ddim-16`)"

        f_dev = bl.get("main", {}).get("dev", {}).get("combined", {}).get("acc", float("nan"))
        f_test = bl.get("main", {}).get("test", {}).get("combined", {}).get("acc", float("nan"))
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
        else:
            t_s = t_d = t_wl = "—"

        f_dev_s = f"{100*f_dev:.2f}" if not math.isnan(f_dev) else "—"
        f_test_s = f"{100*f_test:.2f}" if not math.isnan(f_test) else "—"
        lines.append(
            f"| `{arm}` | {desc} | {st_lbl} | {cur_st} | {cur_tr} | {f_dev_s} | {b_dev_s} | {b_dev_d} | "
            f"{f_test_s} | {t_s} | {t_d} | {t_wl} |"
        )
        status_lines.append(
            f"- `{arm}` [{st_lbl}]: step={cur_st}, trajs={cur_tr}, "
            f"rew={100*last_m.get('train_acc', float('nan')):.1f}%, "
            f"dpo={last_m.get('dpo_loss', float('nan')):.3f}, "
            f"frozen_dev={f_dev_s}%, best_dev={b_dev_s}, test={t_s}"
        )

    # Per-dataset final test breakdown whenever available
    any_test = any(any(e.get("panel", "").startswith("test_") for e in arm_data[a][2]) for a in arms)
    if any_test:
        lines += ["", "## 2. Final Held-Out Test Breakdown by Dataset", ""]
        lines += ["| arm | mode | dataset | frozen % | LoRA v2 % | Δ [95% CI] | wins/losses |",
                  "|---|---|---|---:|---:|---|---:|"]
        for arm in arms:
            bl, _, es = arm_data[arm]
            for panel_tag, bkey in (("test_main", "main"), ("test_extra", "extra")):
                tes = [e for e in es if e.get("panel") == panel_tag]
                if not tes:
                    continue
                ev = tes[-1]
                b_by = bl.get(bkey, {}).get("test", {}).get("by_ds", {})
                deltas = ev.get("deltas") or {}
                for ds in sorted(ev["by_ds"]):
                    d = deltas.get(ds)
                    wl = f"+{d['wins']} / -{d['losses']}" if d else "—"
                    lines.append(
                        f"| `{arm}` | `{panel_tag}` | `{ds}` | {100*b_by.get(ds, {}).get('acc', float('nan')):.2f} | "
                        f"**{100*ev['by_ds'][ds]['acc']:.2f}** | {_fmt_ci(d)} | {wl} |"
                    )

    lines += ["", "## 3. Dev Evaluation Trajectory", ""]
    lines += ["| arm | step | trajs | comb % | mbpp_val % | math_dev % | apps_val % | Δ vs frozen [95% CI] |",
              "|---|---:|---:|---:|---:|---:|---:|---|"]
    for arm in arms:
        _, _, es = arm_data[arm]
        for e in es:
            if e.get("panel") != "dev":
                continue
            by = e.get("by_ds", {})
            ap = by.get("apps_val", {}).get("acc", float("nan"))
            ap_s = f"{100*ap:.1f}" if not math.isnan(ap) else "—"
            lines.append(
                f"| `{arm}` | {e['step']} | {e['trajs']} | **{100*e['combined']['acc']:.2f}** | "
                f"{100*by.get('mbpp_val', {}).get('acc', float('nan')):.1f} | "
                f"{100*by.get('math_dev', {}).get('acc', float('nan')):.1f} | {ap_s} | "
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
        log(f"[dpo_models] WARN: APPS unavailable ({exc}); continuing with MBPP+MATH.")

    run_name = f"{args.run_name}_smoke" if args.smoke and not args.run_name.endswith("smoke") else args.run_name
    out_dir = V.RUNS / run_name
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    gpus = _find_gpus()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    gpu_map: dict[str, list[str]] = {}
    if len(arms) == 2 and len(gpus) >= 4:
        gpu_map[arms[0]] = [gpus[0], gpus[1]]
        gpu_map[arms[1]] = [gpus[2], gpus[3]]
    else:
        for i, arm in enumerate(arms):
            gpu_map[arm] = [gpus[i % len(gpus)]]

    t0 = time.time()
    hours = 0.08 if args.smoke else float(args.hours)
    ports = {"distill_nfe8_dpo": 29751, "sigma_base_dpo": 29752}
    procs = []

    for ai, arm in enumerate(arms):
        is_nfe8 = (arm == "distill_nfe8_dpo")
        mpath = args.nfe8_model_path if is_nfe8 else args.base_model_path
        if not mpath or not Path(mpath).exists():
            raise SystemExit(f"Missing model path for {arm}: {mpath!r}")
        spec_a = {
            "arm": arm,
            "model_path": str(Path(mpath).resolve()),
            "allow_distilled": is_nfe8,
            "sampler": "fresh_x0" if is_nfe8 else "ddim",
            "steps": 8 if is_nfe8 else 16,
            "extra_test_steps": None if is_nfe8 else 32,
            "w": 1.0 if is_nfe8 else 3.0,
            "tau": 1.0 if is_nfe8 else 0.3,
            "tau_explore": 1.0 if is_nfe8 else args.tau_explore,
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
            "dpo_beta": args.dpo_beta,
            "rft_weight": args.rft_weight,
            "p_selfcond": args.p_selfcond,
            "late_prob": args.late_prob,
            "group_size": args.group_size,
            "max_steps": 2 if args.smoke else args.max_steps,
            "eval_every": 1 if args.smoke else (args.eval_every_nfe8 if is_nfe8 else args.eval_every_base),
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

        arm_gpus = gpu_map[arm]
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(arm_gpus))
        lf = open(logs_dir / f"{arm}.log", "w", encoding="utf-8")
        if len(arm_gpus) > 1:
            cmd = [
                sys.executable, "-m", "torch.distributed.run",
                "--standalone", "--nproc_per_node", str(len(arm_gpus)),
                "--master_port", str(ports.get(arm, 29760 + ai)),
                "-m", "ebcdlm.dpo_models_suite", "worker-arm", "--spec", str(sa_path),
            ]
        else:
            cmd = [sys.executable, "-m", "ebcdlm.dpo_models_suite", "worker-arm", "--spec", str(sa_path)]

        p = subprocess.Popen(cmd, cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((arm, p, lf))
        log(f"[dpo_models] launched {arm} on GPUs {arm_gpus} (pid={p.pid})")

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
        write_models_report(out_dir, run_name, arms, t0, hours, proc_states=states)
        if not alive_any:
            break
        time.sleep(10.0 if args.smoke else 30.0)

    exit_codes = {}
    for arm, p, lf in procs:
        exit_codes[arm] = p.wait()
        lf.close()

    final_states = {arm: (f"done (exit {rc})" if rc == 0 else f"FAILED (exit {rc})") for arm, rc in exit_codes.items()}
    write_models_report(out_dir, run_name, arms, t0, hours, proc_states=final_states)
    log(f"[dpo_models] all arms exited: {exit_codes}")
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"))
    if any(rc != 0 for rc in exit_codes.values()):
        raise SystemExit(1)


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="2x2-GPU DDP dpo_v2 Suite on distill-3B-nfe8 & Sigma-3B-base")
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("run")
    pr.add_argument("--run-name", default="dpo_models")
    pr.add_argument("--nfe8-model-path", default=os.environ.get("NFE8_MODEL_PATH", ""))
    pr.add_argument("--base-model-path", default=os.environ.get("BASE_MODEL_PATH", ""))
    pr.add_argument("--arms", default="distill_nfe8_dpo,sigma_base_dpo")
    pr.add_argument("--hours", type=float, default=16.0)
    pr.add_argument("--tau-explore", type=float, default=0.55)
    pr.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--lora-r", type=int, default=16)
    pr.add_argument("--lora-alpha", type=float, default=32.0)
    pr.add_argument("--lora-start-layer", type=int, default=0)
    pr.add_argument("--lr-max", type=float, default=2e-5)
    pr.add_argument("--lr-min", type=float, default=2e-6)
    pr.add_argument("--warmup-steps", type=int, default=20)
    pr.add_argument("--cosine-steps", type=int, default=1200)
    pr.add_argument("--dpo-beta", type=float, default=1.0)
    pr.add_argument("--rft-weight", type=float, default=0.25)
    pr.add_argument("--p-selfcond", type=float, default=0.5)
    pr.add_argument("--late-prob", type=float, default=0.75)
    pr.add_argument("--group-size", type=int, default=8)
    pr.add_argument("--max-steps", type=int, default=2000)
    pr.add_argument("--eval-every-nfe8", type=int, default=30)
    pr.add_argument("--eval-every-base", type=int, default=20)
    pr.add_argument("--eval-bs", type=int, default=16)
    pr.add_argument("--train-cap", type=int, default=640)
    pr.add_argument("--cap-code", type=int, default=512)
    pr.add_argument("--cap-math", type=int, default=1024)
    pr.add_argument("--exec-timeout", type=float, default=2.0)
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--smoke", action="store_true")
    pr.add_argument("--clean", action="store_true")

    pa = sub.add_parser("worker-arm")
    pa.add_argument("--spec", required=True)

    args = p.parse_args(argv)
    if args.cmd == "worker-arm":
        run_arm_worker(args)
    elif args.cmd == "run":
        run_orchestrator(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
