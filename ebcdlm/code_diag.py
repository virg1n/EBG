"""15-20 Minute Coding Diagnostic Gate for Frozen Sigma-3B-instruct.

Validates two questions BEFORE running multi-hour RL on coding:
  1. Headroom (Phase 1): What are Sigma-3B DDIM-32 pass@1, pass@4, pass@8, and mixed-group %
     on MBPP test and HumanEval?
  2. Mechanism & Baselines (Phases 2 & 3, paired seed-0, NO RL):
     - Compute-matched DDIM-40 (+25% NFE) and DDIM-48 (+50% NFE)
     - Entropy-guided continuous partial re-noising across i_start in {16, 20, 24}
     - Binary mask ablation (binary=True at i_start=20)

Writes concise markdown + JSON summary to runs/code_diag/{report.md,results.json} (< 5 MB total).

Usage:
    bash run_code_diag.sh --smoke
    bash run_code_diag.sh
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from importlib import import_module
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from . import cfgv as V
from .code_data import code_user_text, ensure_datasets, load_code_dataset, sample_code_rows
from .code_eval import grade_batch, pass_at_k
from .day1 import _find_gpus, encode, log, noise_seed
from .guide import paired_ci
from .sigma import BlockSampler, build_prompt, load_model
from .step1 import dir_mb, jdump


# ------------------------------------------------------------------ entropy heuristic & engine
def entropy_partial_mask(
    logits: torch.Tensor,
    ent_thresh: float = 0.5,
    ent_scale: float = 1.5,
    binary: bool = False,
    min_m: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Computes per-token partial re-noising strengths m in [0, 1] and row trigger bools [B]."""
    lg = logits.float()
    logp = F.log_softmax(lg, dim=-1)
    ent = -(logp.exp() * logp).sum(dim=-1)                     # [B, T]
    trigger = ent.max(dim=-1).values > float(ent_thresh)       # [B] bool
    if binary:
        m = (ent > float(ent_thresh)).float()
    else:
        m = ((ent - 0.5 * float(ent_thresh)).clamp_min(0.0) / max(float(ent_scale), 1e-6)).clamp(float(min_m), 1.0)
    return m, trigger


class HeuristicRenoiseEngine:
    """DDIM block sampler with optional entropy-guided RePaint-style partial re-noising."""

    def __init__(self, model, tok, *, steps: int = 32, block: int = 32,
                 schedule: str = "log_snr", w: float = 3.0, tau: float = 0.3):
        self.smp = BlockSampler(model, tok, steps=steps, block=block, sampler="ddim",
                                schedule=schedule, check_finite=True)
        self.model = model
        self.tok = tok
        self.device = self.smp.device
        self.steps = int(steps)
        self.block = int(block)
        self.w = float(w)
        self.tau = float(tau)
        with torch.no_grad():
            self.e_rms = float(self.smp.E.float().pow(2).mean().sqrt().item())

    def _slice_cache(self, cache, idx_t: torch.Tensor):
        mod = import_module(type(self.model).__module__)
        sub = mod.KVCache(len(cache.keys))
        for li in range(len(cache.keys)):
            sub.keys[li] = cache.keys[li].index_select(0, idx_t)
            sub.values[li] = cache.values[li].index_select(0, idx_t)
        return sub

    @torch.no_grad()
    def generate(
        self,
        prompt_ids_list: list[list[int]],
        seeds: list[int],
        *,
        max_new_tokens: int = 512,
        i_start: int | None = None,
        ent_thresh: float = 0.5,
        ent_scale: float = 1.5,
        binary: bool = False,
        min_m: float = 0.0,
        stop_at_eos: bool = True,
    ) -> tuple[list[dict], dict]:
        smp, model, block, steps = self.smp, self.model, self.block, self.steps
        B = len(prompt_ids_list)
        assert len(seeds) == B

        cache, key_valid, prompt_lengths, ctx_len = smp._encode_prompts(prompt_ids_list)
        num_blocks = math.ceil(max_new_tokens / block)
        alive = list(range(B))
        out_toks: list[list[int]] = [[] for _ in range(B)]
        done = [False] * B
        nblk = [0] * B

        cfg_mult = 1 if float(self.w) == 1.0 else 2
        row_blocks = 0
        refined_blocks = 0
        flipped_tokens = 0
        refined_tokens = 0
        m_sum = 0.0
        m_count = 0
        total_nfe = 0

        use_renoise = (i_start is not None) and (0 < int(i_start) <= steps)

        for block_idx in range(num_blocks):
            cur = len(alive)
            block_pos = prompt_lengths[:, None] + block_idx * block + torch.arange(block, device=self.device)[None]
            z = smp._row_noise([seeds[i] for i in alive], block_idx)
            x_selfcond = None

            for i in range(steps + 1):
                gamma_t = smp.grid[i:i + 1]
                logits, x_rec, cond_mean, _ = model._denoise_block(
                    z, gamma_t, cache, key_valid, block_pos, smp.E, x_selfcond, self.w
                )
                total_nfe += cur * cfg_mult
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

            if use_renoise:
                m, trigger = entropy_partial_mask(
                    logits, ent_thresh=ent_thresh, ent_scale=ent_scale, binary=binary, min_m=min_m
                )
                ref_idx = torch.where(trigger)[0].tolist()
                if ref_idx:
                    refined_blocks += len(ref_idx)
                    idx_t = torch.tensor(ref_idx, device=self.device, dtype=torch.long)
                    cache_sub = self._slice_cache(cache, idx_t)
                    kv_sub = key_valid.index_select(0, idx_t)
                    bpos_sub = block_pos.index_select(0, idx_t)
                    old_toks = token_ids.index_select(0, idx_t)
                    x0 = smp.E[old_toks].float()
                    m_sub = m.index_select(0, idx_t).unsqueeze(-1).float()       # [R, T, 1]

                    m_sum += float(m_sub.sum().item())
                    m_count += int(m_sub.numel())

                    xi_list, eps_list = [], []
                    for r_idx in ref_idx:
                        g_ref = torch.Generator(device=self.device)
                        g_ref.manual_seed(
                            (int(seeds[alive[r_idx]]) * 1000003 + block_idx * 7919 + 99991) % (2 ** 63 - 1)
                        )
                        xi_list.append(torch.randn(block, smp.ed, device=self.device, dtype=torch.float32, generator=g_ref))
                        eps_list.append(torch.randn(block, smp.ed, device=self.device, dtype=torch.float32, generator=g_ref))
                    xi = torch.stack(xi_list, dim=0)
                    eps_init = torch.stack(eps_list, dim=0)

                    start_idx = int(i_start)
                    gamma_start = smp.grid[start_idx:start_idx + 1]
                    alpha_start = torch.sigmoid(-gamma_start).sqrt()
                    sigma_start = torch.sigmoid(gamma_start).sqrt()
                    x0_pert = (1.0 - m_sub.pow(2)).clamp_min(0.0).sqrt() * x0 + m_sub * self.e_rms * xi
                    z_ref = alpha_start * x0_pert.double() + sigma_start * eps_init.double()
                    x_sc = x0.clone()

                    for i in range(start_idx, steps + 1):
                        gamma_t = smp.grid[i:i + 1]
                        logits_r, x_rec_r, cond_mean_r, _ = model._denoise_block(
                            z_ref, gamma_t, cache_sub, kv_sub, bpos_sub, smp.E, x_sc, self.w
                        )
                        total_nfe += len(ref_idx) * cfg_mult
                        if i == steps:
                            new_toks = logits_r.argmax(dim=-1)
                            flipped_tokens += int((new_toks != old_toks).sum().item())
                            refined_tokens += int(old_toks.numel())
                            token_ids[idx_t] = new_toks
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
            keep = [r_idx for r_idx, orig in enumerate(alive) if not done[orig]] if stop_at_eos else list(range(cur))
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
            })
        stats = {
            "row_blocks": row_blocks,
            "refined_blocks": refined_blocks,
            "refine_frac": float(refined_blocks / max(1, row_blocks)),
            "flipped_tokens": flipped_tokens,
            "refined_tokens": refined_tokens,
            "token_flip_rate": float(flipped_tokens / max(1, refined_tokens)) if refined_tokens > 0 else 0.0,
            "m_sum": m_sum,
            "m_count": m_count,
            "mean_m": float(m_sum / max(1, m_count)) if m_count > 0 else 0.0,
            "total_nfe": total_nfe,
            "nfe_per_block": float(total_nfe / max(1, row_blocks * cfg_mult)),
            "nfe_ratio": float(total_nfe / max(1, row_blocks * cfg_mult * 33.0)),
        }
        return rows, stats


# ------------------------------------------------------------------ config definitions
def build_eval_configs(smoke: bool = False) -> list[dict]:
    """Returns ordered list of evaluation configs."""
    k_headroom = 2 if smoke else 8
    cfgs = [
        {
            "name": "ddim_32",
            "steps": 32,
            "k": k_headroom,
            "i_start": None,
            "binary": False,
            "ent_thresh": 0.5,
            "ent_scale": 1.5,
            "min_m": 0.0,
            "desc": f"Baseline DDIM-32 (w=3.0, tau=0.3, K={k_headroom} headroom)",
        },
        {
            "name": "ddim_40",
            "steps": 40,
            "k": 1,
            "i_start": None,
            "binary": False,
            "ent_thresh": 0.5,
            "ent_scale": 1.5,
            "min_m": 0.0,
            "desc": "Compute-matched DDIM-40 (+24% NFE, seed-0)",
        },
        {
            "name": "ddim_48",
            "steps": 48,
            "k": 1,
            "i_start": None,
            "binary": False,
            "ent_thresh": 0.5,
            "ent_scale": 1.5,
            "min_m": 0.0,
            "desc": "Compute-matched DDIM-48 (+48% NFE, seed-0)",
        },
        {
            "name": "renoise_cont_i16",
            "steps": 32,
            "k": 1,
            "i_start": 16,
            "binary": False,
            "ent_thresh": 0.5,
            "ent_scale": 1.5,
            "min_m": 0.0,
            "desc": "Entropy partial re-noising (cont, i_start=16)",
        },
        {
            "name": "renoise_cont_i20",
            "steps": 32,
            "k": 1,
            "i_start": 20,
            "binary": False,
            "ent_thresh": 0.5,
            "ent_scale": 1.5,
            "min_m": 0.0,
            "desc": "Entropy partial re-noising (cont, i_start=20)",
        },
    ]
    if not smoke:
        cfgs.extend([
            {
                "name": "renoise_cont_i24",
                "steps": 32,
                "k": 1,
                "i_start": 24,
                "binary": False,
                "ent_thresh": 0.5,
                "ent_scale": 1.5,
                "min_m": 0.0,
                "desc": "Entropy partial re-noising (cont, i_start=24)",
            },
            {
                "name": "renoise_bin_i20",
                "steps": 32,
                "k": 1,
                "i_start": 20,
                "binary": True,
                "ent_thresh": 0.5,
                "ent_scale": 1.5,
                "min_m": 0.0,
                "desc": "Entropy partial re-noising (binary m in {0,1}, i_start=20)",
            },
        ])
    return cfgs


# ------------------------------------------------------------------ worker
def run_worker(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rank = int(args.rank)
    world = int(args.world)
    shards_dir = Path(spec["out_dir"]) / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    rows_by_ds: dict[str, list[dict]] = {}
    row_lookup: dict[tuple[str, str], dict] = {}
    pid_lookup: dict[tuple[str, str], list[int]] = {}

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(spec["model_path"], device)

    for ds_name, uids in spec["datasets"].items():
        all_rows = {r["uid"]: r for r in load_code_dataset(ds_name, auto_download=False)}
        selected = [all_rows[u] for u in uids]
        rows_by_ds[ds_name] = selected
        for r in selected:
            key = (ds_name, r["uid"])
            row_lookup[key] = r
            prompt_str = build_prompt(tok, code_user_text(r), enable_thinking=False)
            pid_lookup[key] = encode(tok, prompt_str, spec["add_bos"])

    engines: dict[int, HeuristicRenoiseEngine] = {}
    bs = int(spec["batch_size"])
    max_tok = int(spec["max_new_tokens"])
    timeout = float(spec["exec_timeout"])

    for cfg in spec["configs"]:
        cname = cfg["name"]
        shard_path = shards_dir / f"{cname}_r{rank}.json"
        if shard_path.exists():
            continue

        steps = int(cfg["steps"])
        if steps not in engines:
            engines[steps] = HeuristicRenoiseEngine(
                model, tok, steps=steps, block=int(spec["block"]),
                schedule=spec["schedule"], w=float(spec["w"]), tau=float(spec["tau"]),
            )
        eng = engines[steps]

        jobs_by_ds: dict[str, list[tuple[str, str, int]]] = {}
        for ds_name, uids in spec["datasets"].items():
            ds_jobs = [(ds_name, uid, sample_idx) for uid in uids for sample_idx in range(int(cfg["k"]))]
            my_ds_jobs = ds_jobs[rank::world]
            my_ds_jobs.sort(key=lambda it: len(pid_lookup[(it[0], it[1])]))
            jobs_by_ds[ds_name] = my_ds_jobs

        t0 = time.time()
        records = []
        stats_by_ds: dict[str, dict] = {}
        empty_st = lambda: {
            "row_blocks": 0, "refined_blocks": 0,
            "flipped_tokens": 0, "refined_tokens": 0,
            "m_sum": 0.0, "m_count": 0, "total_nfe": 0,
        }
        agg_stats = empty_st()

        for ds_name, my_jobs in jobs_by_ds.items():
            ds_st = empty_st()
            for s in range(0, len(my_jobs), bs):
                chunk = my_jobs[s:s + bs]
                pids = [pid_lookup[(ds, u)] for ds, u, _ in chunk]
                seeds = [noise_seed(u, samp) for _, u, samp in chunk]
                gen_rows, st = eng.generate(
                    pids, seeds, max_new_tokens=max_tok,
                    i_start=cfg["i_start"], ent_thresh=cfg["ent_thresh"],
                    ent_scale=cfg["ent_scale"], binary=cfg["binary"], min_m=cfg["min_m"],
                )
                for k_st in agg_stats:
                    agg_stats[k_st] += st[k_st]
                    ds_st[k_st] += st[k_st]

                meta_rows = [row_lookup[(ds, u)] for ds, u, _ in chunk]
                texts = [gr["text"] for gr in gen_rows]
                grades = grade_batch(meta_rows, texts, timeout=timeout)

                for (ds, u, samp), seed, gr, gd in zip(chunk, seeds, gen_rows, grades):
                    records.append({
                        "dataset": ds,
                        "uid": u,
                        "sample": samp,
                        "seed": seed,
                        "passed": bool(gd["passed"]),
                        "pass_frac": float(gd["pass_frac"]),
                        "n_passed": int(gd["n_passed"]),
                        "n_total": int(gd["n_total"]),
                        "syntax_ok": bool(gd["syntax_ok"]),
                        "finished": bool(gr["finished"]),
                        "blocks": int(gr["blocks"]),
                        "n_tokens": len(gr["tokens"]),
                        "error": gd["error"],
                    })
            stats_by_ds[ds_name] = ds_st

        jdump({
            "config": cname,
            "rank": rank,
            "elapsed_s": round(time.time() - t0, 2),
            "stats": agg_stats,
            "stats_by_ds": stats_by_ds,
            "records": records,
        }, shard_path)
        log(f"[worker r{rank}] finished {cname}: {len(records)} gens in {time.time() - t0:.1f}s")

    del engines, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ aggregation & reporting
def _summarize_headroom(records: list[dict], k: int) -> dict:
    by_uid: dict[str, list[dict]] = {}
    for r in records:
        by_uid.setdefault(r["uid"], []).append(r)
    uids = sorted(by_uid)
    n_probs = len(uids)
    p1_list, p4_list, pk_list = [], [], []
    seed0_pass = []
    mixed_bin = 0
    mixed_frac = 0

    for u in uids:
        rs = sorted(by_uid[u], key=lambda x: x["sample"])
        n = len(rs)
        c = sum(1 for x in rs if x["passed"])
        p1_list.append(pass_at_k(n, c, 1))
        if n >= min(4, k):
            p4_list.append(pass_at_k(n, c, min(4, n)))
        pk_list.append(pass_at_k(n, c, min(k, n)))
        seed0_pass.append(1.0 if rs[0]["passed"] else 0.0)
        if 0 < c < n:
            mixed_bin += 1
        fracs = [x["pass_frac"] for x in rs]
        if float(np.std(fracs)) > 1e-6:
            mixed_frac += 1

    return {
        "n_problems": n_probs,
        "k": k,
        "pass_at_1": float(np.mean(p1_list)) if p1_list else float("nan"),
        "seed0_pass": float(np.mean(seed0_pass)) if seed0_pass else float("nan"),
        "pass_at_4": float(np.mean(p4_list)) if p4_list else float("nan"),
        "pass_at_k": float(np.mean(pk_list)) if pk_list else float("nan"),
        "mean_frac_pass": float(np.mean([r["pass_frac"] for r in records])) if records else float("nan"),
        "syntax_ok": float(np.mean([r["syntax_ok"] for r in records])) if records else float("nan"),
        "finished": float(np.mean([r["finished"] for r in records])) if records else float("nan"),
        "mean_blocks": float(np.mean([r["blocks"] for r in records])) if records else float("nan"),
        "mean_tokens": float(np.mean([r["n_tokens"] for r in records])) if records else float("nan"),
        "mixed_binary_pct": float(mixed_bin / max(1, n_probs)),
        "mixed_frac_pct": float(mixed_frac / max(1, n_probs)),
    }


def _summarize_paired(records: list[dict], base_records: list[dict], stats: dict, w: float = 3.0) -> dict:
    # Restrict base_records to sample == 0 for paired seed-0 comparison
    b_map = {r["uid"]: r for r in base_records if int(r["sample"]) == 0}
    c_map = {r["uid"]: r for r in records if int(r["sample"]) == 0}
    common = sorted(set(b_map) & set(c_map))
    b_arr = [1.0 if b_map[u]["passed"] else 0.0 for u in common]
    c_arr = [1.0 if c_map[u]["passed"] else 0.0 for u in common]

    diffs = [c - b for c, b in zip(c_arr, b_arr)]
    delta = paired_ci(diffs, common, 2000) if common else None
    wins = sum(1 for c, b in zip(c_arr, b_arr) if c > b)
    losses = sum(1 for c, b in zip(c_arr, b_arr) if c < b)

    # Also track fractional unit-test delta
    bf_arr = [b_map[u]["pass_frac"] for u in common]
    cf_arr = [c_map[u]["pass_frac"] for u in common]
    diffs_f = [c - b for c, b in zip(cf_arr, bf_arr)]
    delta_frac = paired_ci(diffs_f, common, 2000) if common else None

    rb = int(stats.get("row_blocks", 0))
    ref_b = int(stats.get("refined_blocks", 0))
    fl_t = int(stats.get("flipped_tokens", 0))
    ref_t = int(stats.get("refined_tokens", 0))
    m_cnt = int(stats.get("m_count", 0))
    nfe = int(stats.get("total_nfe", 0))
    cfg_mult = 1 if float(w) == 1.0 else 2
    nfe_ratio = float(nfe / max(1, rb * cfg_mult * 33.0))

    c_list = list(c_map.values())
    return {
        "n": len(common),
        "pass_at_1": float(np.mean(c_arr)) if c_arr else float("nan"),
        "delta": delta,
        "delta_frac": delta_frac,
        "wins": wins,
        "losses": losses,
        "mean_frac_pass": float(np.mean(cf_arr)) if cf_arr else float("nan"),
        "syntax_ok": float(np.mean([r["syntax_ok"] for r in c_list])) if c_list else float("nan"),
        "finished": float(np.mean([r["finished"] for r in c_list])) if c_list else float("nan"),
        "mean_blocks": float(np.mean([r["blocks"] for r in c_list])) if c_list else float("nan"),
        "refine_frac": float(ref_b / max(1, rb)),
        "token_flip_rate": float(fl_t / max(1, ref_t)) if ref_t > 0 else 0.0,
        "mean_m": float(stats.get("m_sum", 0.0) / max(1, m_cnt)) if m_cnt > 0 else 0.0,
        "nfe_ratio": nfe_ratio,
    }


def _gate_verdict(headroom: dict[str, dict], paired: dict[str, dict[str, dict]]) -> tuple[str, list[str]]:
    reasons = []
    # 1. Headroom gate on any dataset
    best_hr_ds = None
    best_gap = -1.0
    for ds, hr in headroom.items():
        p1 = hr["pass_at_1"]
        pk = hr["pass_at_k"]
        gap = pk - p1
        if 0.20 <= p1 <= 0.78 and gap >= 0.12 and hr["mixed_frac_pct"] >= 0.20:
            if gap > best_gap:
                best_gap = gap
                best_hr_ds = ds
    if best_hr_ds is None:
        reasons.append("Headroom weak: no dataset meets pass@1 in [20%, 78%], pass@K-pass@1 >= 12pp, and mixed_frac >= 20%.")
    else:
        hr = headroom[best_hr_ds]
        reasons.append(
            f"Headroom PASS on `{best_hr_ds}`: pass@1={100*hr['pass_at_1']:.1f}% -> "
            f"pass@{hr['k']}={100*hr['pass_at_k']:.1f}% (+{100*best_gap:.1f}pp), "
            f"mixed_frac={100*hr['mixed_frac_pct']:.1f}%."
        )

    # 2. Mechanism health across renoise configs on combined
    comb = paired.get("combined", {})
    base_syn = comb.get("ddim_32", {}).get("syntax_ok", 1.0)
    renoise_names = [k for k in comb if k.startswith("renoise_")]
    healthy = []
    for rn in renoise_names:
        st = comb[rn]
        if (0.01 <= st["token_flip_rate"] <= 0.45
                and st["syntax_ok"] >= base_syn - 0.05
                and st["wins"] > 0):
            healthy.append((rn, st))
    if not healthy:
        reasons.append("Mechanism FAIL/WARN: no renoise config showed healthy token flips (1-45%), preserved syntax (<=5pp drop), and positive wins > 0.")
        verdict = "NO-GO"
    else:
        best_rn, best_st = max(healthy, key=lambda kv: kv[1]["wins"] - kv[1]["losses"])
        d_pp = 100 * best_st["delta"]["mean"] if best_st["delta"] else 0.0
        reasons.append(
            f"Mechanism HEALTHY (`{best_rn}`): refine={100*best_st['refine_frac']:.1f}%, "
            f"flip={100*best_st['token_flip_rate']:.1f}%, syntax={100*best_st['syntax_ok']:.1f}%, "
            f"+{best_st['wins']}/-{best_st['losses']} ({d_pp:+.2f}pp vs DDIM-32)."
        )
        verdict = "GO" if best_hr_ds is not None else "CAUTION"
    return verdict, reasons


def build_report(out_dir: Path, spec: dict, world: int, elapsed_s: float) -> dict:
    shards_dir = out_dir / "shards"
    all_records: dict[str, list[dict]] = {}
    all_stats: dict[str, dict] = {}
    all_stats_by_ds: dict[str, dict[str, dict]] = {}
    ds_names = list(spec["datasets"].keys())

    empty_st = lambda: {
        "row_blocks": 0, "refined_blocks": 0,
        "flipped_tokens": 0, "refined_tokens": 0,
        "m_sum": 0.0, "m_count": 0, "total_nfe": 0,
    }

    for cfg in spec["configs"]:
        cname = cfg["name"]
        recs = []
        st_sum = empty_st()
        st_ds = {ds: empty_st() for ds in ds_names}
        for r in range(world):
            sp = shards_dir / f"{cname}_r{r}.json"
            if sp.exists():
                obj = json.loads(sp.read_text(encoding="utf-8"))
                recs.extend(obj["records"])
                for k_st in st_sum:
                    st_sum[k_st] += obj["stats"][k_st]
                for ds, ds_obj in (obj.get("stats_by_ds") or {}).items():
                    dst = st_ds.setdefault(ds, empty_st())
                    for k_st in dst:
                        dst[k_st] += ds_obj[k_st]
        all_records[cname] = recs
        all_stats[cname] = st_sum
        all_stats_by_ds[cname] = st_ds

    k_hr = int(spec["configs"][0]["k"])
    headroom: dict[str, dict] = {}
    paired: dict[str, dict[str, dict]] = {}
    w_cfg = float(spec.get("w", 3.0))

    for ds in ds_names:
        base_ds = [r for r in all_records["ddim_32"] if r["dataset"] == ds]
        headroom[ds] = _summarize_headroom(base_ds, k_hr)
        paired[ds] = {}
        for cfg in spec["configs"]:
            cname = cfg["name"]
            ds_recs = [r for r in all_records[cname] if r["dataset"] == ds]
            paired[ds][cname] = _summarize_paired(ds_recs, base_ds, all_stats_by_ds[cname][ds], w=w_cfg)

    paired["combined"] = {}
    for cfg in spec["configs"]:
        cname = cfg["name"]
        paired["combined"][cname] = _summarize_paired(all_records[cname], all_records["ddim_32"], all_stats[cname], w=w_cfg)

    verdict, reasons = _gate_verdict(headroom, paired)

    lines = [
        f"# Coding Diagnostic Gate — {spec['run_name']}",
        "",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_s / 60:.1f} min | "
        f"recipe: `ddim`, `w={spec['w']}`, `tau={spec['tau']}`, `cap={spec['max_new_tokens']}` | "
        f"GPUs={world} | dir size: **{dir_mb(out_dir):.1f} MB**",
        "",
        f"## Gate Verdict: **{verdict}**",
        "",
    ]
    for rsn in reasons:
        lines.append(f"- {rsn}")

    lines += [
        "",
        f"## 1. Phase 1 — RL Headroom (`DDIM-32`, `K={k_hr}` per problem)",
        "",
        "| dataset | n | pass@1 % | seed-0 % | pass@4 % | pass@K % | frac pass % | syntax ok % | finished % | mean blk | mixed bin % | mixed frac % |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for ds in ds_names:
        h = headroom[ds]
        lines.append(
            f"| `{ds}` | {h['n_problems']} | **{100*h['pass_at_1']:.2f}** | {100*h['seed0_pass']:.2f} | "
            f"{100*h['pass_at_4']:.2f} | **{100*h['pass_at_k']:.2f}** | {100*h['mean_frac_pass']:.2f} | "
            f"{100*h['syntax_ok']:.1f} | {100*h['finished']:.1f} | {h['mean_blocks']:.1f} | "
            f"{100*h['mixed_binary_pct']:.1f} | {100*h['mixed_frac_pct']:.1f} |"
        )

    for scope in ds_names + ["combined"]:
        lines += [
            "",
            f"## 2. Paired Seed-0 Sweep — `{scope}` (vs `ddim_32`)",
            "",
            "| config | steps | i_start | mask | pass@1 % | Δ vs DDIM-32 [95% CI] | wins / losses | frac pass % | syntax ok % | refine % | flip % | NFE ratio |",
            "|---|---:|---:|---|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cfg in spec["configs"]:
            cname = cfg["name"]
            st = paired[scope][cname]
            d = st["delta"]
            d_s = f"{100*d['mean']:+.2f}pp [{100*d['lo']:+.2f}, {100*d['hi']:+.2f}]" if d and cname != "ddim_32" else "—"
            wl = f"+{st['wins']} / -{st['losses']}" if cname != "ddim_32" else "—"
            ist = str(cfg["i_start"]) if cfg["i_start"] is not None else "—"
            msk = "—" if cfg["i_start"] is None else ("binary" if cfg["binary"] else "cont")
            lines.append(
                f"| `{cname}` | {cfg['steps']} | {ist} | {msk} | **{100*st['pass_at_1']:.2f}** | "
                f"{d_s} | {wl} | {100*st['mean_frac_pass']:.2f} | {100*st['syntax_ok']:.1f} | "
                f"{100*st['refine_frac']:.1f} | {100*st['token_flip_rate']:.1f} | {st['nfe_ratio']:.2f}x |"
            )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {
        "verdict": verdict,
        "reasons": reasons,
        "elapsed_s": elapsed_s,
        "headroom": headroom,
        "paired": paired,
    }
    jdump(summary, out_dir / "results.json")
    return summary


# ------------------------------------------------------------------ orchestrator
def run_orchestrator(args) -> None:
    log("[code_diag] ensuring MBPP + HumanEval datasets are present under data/...")
    ensure_datasets(force=args.refresh_data)

    run_name = f"{args.run_name}_smoke" if args.smoke and not args.run_name.endswith("smoke") else args.run_name
    out_dir = V.RUNS / run_name
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    n_mbpp = 8 if args.smoke else args.n_mbpp
    n_he = 8 if args.smoke else args.n_humaneval
    max_tok = 128 if args.smoke else args.max_new_tokens
    bs = 4 if args.smoke else args.batch_size

    mbpp_rows = sample_code_rows(load_code_dataset("mbpp_test"), n_mbpp, args.seed)
    he_rows = sample_code_rows(load_code_dataset("humaneval"), n_he, args.seed)
    configs = build_eval_configs(smoke=args.smoke)

    spec = {
        "run_name": run_name,
        "model_path": args.model_path,
        "out_dir": str(out_dir),
        "datasets": {
            "mbpp_test": [r["uid"] for r in mbpp_rows],
            "humaneval": [r["uid"] for r in he_rows],
        },
        "configs": configs,
        "w": args.w,
        "tau": args.tau,
        "add_bos": args.add_bos,
        "block": 32,
        "schedule": "log_snr",
        "batch_size": bs,
        "max_new_tokens": max_tok,
        "exec_timeout": args.exec_timeout,
    }
    spec_path = out_dir / "spec.json"
    jdump(spec, spec_path)

    gpus = _find_gpus()
    world = len(gpus)
    log(f"[code_diag] launching {world} GPU worker(s) on GPUs={gpus} | "
        f"mbpp={len(mbpp_rows)}, humaneval={len(he_rows)}, configs={len(configs)}, cap={max_tok}")

    t0 = time.time()
    procs = []
    for r, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(logs_dir / f"worker.r{r}.log", "w", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, "-m", "ebcdlm.code_diag", "worker",
             "--spec", str(spec_path), "--rank", str(r), "--world", str(world)],
            cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
        )
        procs.append((p, lf, r))

    for p, lf, r in procs:
        code = p.wait()
        lf.close()
        if code != 0:
            raise RuntimeError(f"Worker rank {r} failed with exit code {code}; see {logs_dir / f'worker.r{r}.log'}")

    elapsed = time.time() - t0
    summary = build_report(out_dir, spec, world, elapsed)
    if not args.keep_shards and (out_dir / "shards").exists():
        shutil.rmtree(out_dir / "shards")

    log(f"[code_diag] DONE in {elapsed / 60:.1f}m | verdict={summary['verdict']} | report={out_dir / 'report.md'}")
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="15-20 min Coding Diagnostic Gate for Sigma-3B")
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("run", help="Run full multi-GPU coding diagnostic gate")
    pr.add_argument("--run-name", default="code_diag")
    pr.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    pr.add_argument("--n-mbpp", type=int, default=200)
    pr.add_argument("--n-humaneval", type=int, default=164)
    pr.add_argument("--max-new-tokens", type=int, default=512)
    pr.add_argument("--batch-size", type=int, default=16)
    pr.add_argument("--w", type=float, default=3.0)
    pr.add_argument("--tau", type=float, default=0.3)
    pr.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--exec-timeout", type=float, default=2.0)
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--smoke", action="store_true")
    pr.add_argument("--clean", action="store_true")
    pr.add_argument("--refresh-data", action="store_true")
    pr.add_argument("--keep-shards", action="store_true")

    pw = sub.add_parser("worker", help="Single-GPU worker subprocess")
    pw.add_argument("--spec", required=True)
    pw.add_argument("--rank", type=int, required=True)
    pw.add_argument("--world", type=int, required=True)

    args = p.parse_args(argv)
    if args.cmd == "worker":
        run_worker(args)
    elif args.cmd == "run":
        if not args.model_path:
            raise SystemExit("MODEL_PATH is required (pass --model-path or set MODEL_PATH)")
        run_orchestrator(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
