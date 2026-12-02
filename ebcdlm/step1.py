"""Step 1: LoRA-Sigma EBM training & Gate-2 evaluation on existing Day-2 / Day-3 / Vac data.

Runs on 1-4 GPUs (automatic PyTorch DDP when launched via torchrun / run_step1.sh).
Saves ONLY trainable checkpoints (LoRA + readout + latent adapter: ~50-60 MB each, < 250 MB total).

Stages:
  1. clean_mc   LoRA-Sigma EBM trained only on MC-labeled branching pairs (runs/vac/br + runs/day3/br)
  2. clean_all  LoRA-Sigma EBM trained on MC pairs (upsampled) + mixed Day-2 pairs
  3. latent_all Continuous-latent LoRA-Sigma EBM warm-started from the best clean checkpoint,
                trained on forward-noised MC blocks + real Day-2 denoiser snapshots (xg, z, step),
                and verified for Gate 2 + end-to-end gradient flow d(logit)/d(x_est), d(logit)/d(z_t).

Usage:
    bash run_step1.sh
    bash run_step1.sh --smoke
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import time
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

from . import cfg2 as C2
from . import cfgv as V
from . import data as D
from .day1 import encode
from .ebm import SigmaEBM, lora_disabled
from .head import _gens, _rewards, _shards, within_auc


# ------------------------------------------------------------------ distributed helpers
def dist_info():
    if "RANK" in os.environ and "WORLD_SIZE" in os.environ:
        rank = int(os.environ["RANK"])
        world = int(os.environ["WORLD_SIZE"])
        local = int(os.environ.get("LOCAL_RANK", rank))
        return rank, world, local
    return 0, 1, 0


def init_dist():
    rank, world, local = dist_info()
    if world > 1:
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        if torch.cuda.is_available():
            torch.cuda.set_device(local)
            try:
                dist.init_process_group(backend=backend, device_id=torch.device(f"cuda:{local}"))
            except TypeError:
                dist.init_process_group(backend=backend)
        else:
            dist.init_process_group(backend=backend)
    return rank, world, local


def barrier():
    if dist.is_available() and dist.is_initialized():
        dist.barrier()


def gather_list(obj, world):
    if world == 1:
        return [obj]
    out = [None] * world
    dist.all_gather_object(out, obj)
    return out


def is_val(uid: str) -> bool:
    return (zlib.crc32(f"{C2.SEED}|{uid}".encode()) % 10000) < C2.VAL_FRAC * 10000


def jdump(obj, path: Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=1, default=float)
    os.replace(tmp, path)


def dir_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    tot = 0
    for root, _, files in os.walk(path):
        for fn in files:
            try:
                tot += os.path.getsize(os.path.join(root, fn))
            except OSError:
                pass
    return tot / 1e6


# ------------------------------------------------------------------ data loading
def load_mc_labels(vac_dir: Path, d3_dir: Path, min_m: int = 4):
    """Loads MC rollout labels and (pos, neg) branching pairs from vac/br and day3/br."""
    out: dict[tuple[str, int], list[int]] = {}
    raw_pairs = []
    srcs = [(vac_dir / "br", vac_dir / "br_rewards.jsonl", None),
            (d3_dir / "br", d3_dir / "br_rewards.jsonl", d3_dir / "selection.json")]
    for gen_dir, rew_file, sel_file in srcs:
        if not gen_dir.exists() or not rew_file.exists():
            continue
        rew = {}
        with open(rew_file, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                    rew[r["key"]] = int(r["reward"])
                except (json.JSONDecodeError, KeyError):
                    pass
        items = None
        if sel_file is not None and sel_file.exists():
            items = {it["item"]: it for it in json.load(open(sel_file, encoding="utf-8"))["items"]}
        for fp in sorted(gen_dir.glob("*.jsonl")):
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    try:
                        r = json.loads(line)
                    except json.JSONDecodeError:
                        continue
                    if r["key"] not in rew:
                        continue
                    if items is not None:
                        it = items.get(r["item"])
                        if it is None:
                            continue
                        tk, b = it["key"], int(it["blk"])
                        pk = (it["uid"], b, "d3", int(it["label"]), tk)
                    else:
                        tk, b = r["traj"], int(r["blk"])
                        pk = (r["uid"], b, f"r{r['round']}", int(r["label"]), tk)
                    out.setdefault((tk, b), []).append(rew[r["key"]])
                    raw_pairs.append(pk)
    labels = {k: float(np.mean(v)) for k, v in out.items() if len(v) >= min_m}
    grp: dict[tuple[str, int, str], dict[int, str]] = {}
    for uid, b, rd, lab, tk in set(raw_pairs):
        grp.setdefault((uid, b, rd), {})[lab] = tk
    pairs = sorted((u, b, g[1], g[0]) for (u, b, rd), g in grp.items() if 0 in g and 1 in g)
    return labels, pairs


def load_real_snapshots(d2_dir: Path, keep_keys: set[str], blocks: set[int]):
    """Loads ONLY (xg, z, step) from Day-2 snapshot shards (skips 1.2GB PCA h.npy!)."""
    gens = _gens(d2_dir)
    snaps: dict[tuple[str, int], tuple[np.ndarray, np.ndarray, int]] = {}
    for p in _shards(d2_dir):
        keys = np.load(p / "key.npy").tolist()
        blks = np.load(p / "blk.npy").tolist()
        keep = []
        for i, (k, b) in enumerate(zip(keys, blks)):
            if k not in keep_keys or b not in blocks or (k, b) in snaps:
                continue
            g = gens.get(k)
            if g is None or g.get("shard") != p.name:
                continue
            keep.append(i)
        if not keep:
            continue
        idx = np.array(keep, dtype=np.int64)
        xg = np.load(p / "xg.npy")[idx]
        zt = np.load(p / "z.npy")[idx]
        st = np.load(p / "step.npy")[idx].tolist()
        for q, orig in enumerate(keep):
            snaps[(keys[orig], int(blks[orig]))] = (xg[q], zt[q], int(st[q]))
    return snaps


def build_datasets(d2_dir: Path, vac_dir: Path, d3_dir: Path, tok, add_bos: bool,
                   block: int, blocks: list[int], max_seq_len: int,
                   mc_upsample: int = 3, max_bin_pairs_per_group: int = 4,
                   min_dt: float = 0.25, seed: int = 0):
    """Builds clean & latent train pairs + held-out validation panels from existing runs."""
    base = json.load(open(d2_dir / "baseline.json", encoding="utf-8"))
    from .day2 import expected_keys
    want = expected_keys(base)
    rew = _rewards(d2_dir)
    trajs = {k: dict(g, reward=int(rew[k]["reward"])) for k, g in _gens(d2_dir).items() if k in want and k in rew}
    math_rows = {r["uid"]: r for r in D.load("math_train12k")}
    mc_v, br_pairs = load_mc_labels(vac_dir, d3_dir, min_m=max(1, V.BR_M // 2))

    # Encode every referenced prompt once
    uids_needed = {g["uid"] for g in trajs.values()}
    prompt_ids = {}
    for u in sorted(uids_needed):
        if u in math_rows:
            prompt_ids[u] = encode(tok, D.user_text(math_rows[u]), add_bos)

    def make_seq(uid: str, traj_tokens: list[int], n_blocks: int, max_len: int | None = None) -> list[int]:
        cap = max_seq_len if max_len is None else max_len
        p = prompt_ids[uid]
        resp = traj_tokens[:n_blocks * block]
        seq = p + resp
        if len(seq) > cap:
            keep_p = max(32, cap - len(resp))
            seq = p[:keep_p] + resp[-(cap - keep_p):]
        return seq

    def has_blocks(traj: dict, n_blocks: int) -> bool:
        return traj["blocks"] > n_blocks and len(traj["tokens"]) >= n_blocks * block

    # Group trajectories by prompt (mixed prompts only for Day-2 supervision)
    by_uid: dict[str, list[str]] = {}
    for k, g in trajs.items():
        if g["uid"] in prompt_ids:
            by_uid.setdefault(g["uid"], []).append(k)
    mixed_uids = {u for u, ks in by_uid.items()
                  if len(ks) >= 2 and 0 < sum(trajs[k]["reward"] for k in ks) < len(ks)}

    rng = random.Random(seed)

    # 1. MC-labeled training pairs (both from br_pairs AND all valid within-(uid, blk) MC contrasts)
    mc_by_grp: dict[tuple[str, int], list[tuple[str, float]]] = {}
    for (tk, b), v in mc_v.items():
        if tk in trajs and trajs[tk]["uid"] in prompt_ids and has_blocks(trajs[tk], b) and b >= 1:
            mc_by_grp.setdefault((trajs[tk]["uid"], b), []).append((tk, v))

    train_mc_pairs = []
    for (u, b), entries in sorted(mc_by_grp.items()):
        if is_val(u) or len(entries) < 2:
            continue
        entries.sort(key=lambda x: x[0])
        for i in range(len(entries)):
            for j in range(i + 1, len(entries)):
                k1, v1 = entries[i]
                k2, v2 = entries[j]
                if abs(v1 - v2) < min_dt:
                    continue
                if v1 < v2:
                    k1, v1, k2, v2 = k2, v2, k1, v1
                train_mc_pairs.append({
                    "uid": u, "blk": b, "k_pos": k1, "k_neg": k2,
                    "t_pos": v1, "t_neg": v2, "weight": 3.0, "src": "mc",
                })

    # 2. Mixed Day-2 training pairs (excluding pairs already covered by MC)
    mc_pair_keys = {(p["uid"], p["blk"], p["k_pos"], p["k_neg"]) for p in train_mc_pairs}
    train_bin_pairs = []
    val_d2_items = []
    block_set = set(blocks)
    for u in sorted(mixed_uids):
        ks = sorted(by_uid[u])
        pos_ks = [k for k in ks if trajs[k]["reward"] == 1]
        neg_ks = [k for k in ks if trajs[k]["reward"] == 0]
        for b in blocks:
            p_ok = [k for k in pos_ks if has_blocks(trajs[k], b)]
            n_ok = [k for k in neg_ks if has_blocks(trajs[k], b)]
            if not p_ok or not n_ok:
                continue
            if is_val(u):
                for k in p_ok + n_ok:
                    val_d2_items.append({"uid": u, "blk": b, "key": k, "y": trajs[k]["reward"]})
                continue
            cand = [(kp, kn) for kp in p_ok for kn in n_ok
                    if (u, b, kp, kn) not in mc_pair_keys and (u, b, kn, kp) not in mc_pair_keys]
            rng.shuffle(cand)
            for kp, kn in cand[:max_bin_pairs_per_group]:
                tp = mc_v.get((kp, b), 1.0)
                tn = mc_v.get((kn, b), 0.0)
                if tp - tn < min_dt:
                    continue
                train_bin_pairs.append({
                    "uid": u, "blk": b, "k_pos": kp, "k_neg": kn,
                    "t_pos": tp, "t_neg": tn, "weight": 1.0, "src": "d2",
                })

    # 3. Held-out validation branching pairs (EXACT same set as vac/report.md)
    val_br_pairs = [
        (u, b, kp, kn) for (u, b, kp, kn) in br_pairs
        if is_val(u) and kp in trajs and kn in trajs and u in prompt_ids
        and has_blocks(trajs[kp], b) and has_blocks(trajs[kn], b) and b >= 1
    ]
    val_mc_items = sorted({
        (trajs[tk]["uid"], b, tk, v)
        for (tk, b), v in mc_v.items()
        if tk in trajs and is_val(trajs[tk]["uid"]) and trajs[tk]["uid"] in prompt_ids
        and has_blocks(trajs[tk], b) and b >= 1
    })
    # Include every trajectory referenced in val_br_pairs in val_mc_keys for scoring
    val_br_keys = sorted({(trajs[k]["uid"], b, k) for (u, b, kp, kn) in val_br_pairs for k in (kp, kn)}
                         | {(u, b, tk) for (u, b, tk, _) in val_mc_items})

    # 4. Real Day-2 snapshots (xg, z, step) for latent training + held-out snapshot evaluation
    snap_keys = {k for u in mixed_uids for k in by_uid[u]}
    real_snaps = load_real_snapshots(d2_dir, snap_keys, block_set)
    train_snap_pairs = []
    val_snap_items = []
    for u in sorted(mixed_uids):
        ks = sorted(by_uid[u])
        pos_ks = [k for k in ks if trajs[k]["reward"] == 1]
        neg_ks = [k for k in ks if trajs[k]["reward"] == 0]
        for b in blocks:
            p_ok = [k for k in pos_ks if (k, b) in real_snaps and has_blocks(trajs[k], b)]
            n_ok = [k for k in neg_ks if (k, b) in real_snaps and has_blocks(trajs[k], b)]
            if not p_ok or not n_ok:
                continue
            if is_val(u):
                for k in p_ok + n_ok:
                    _, _, st = real_snaps[(k, b)]
                    val_snap_items.append({"uid": u, "blk": b, "key": k, "y": trajs[k]["reward"], "step": st})
                continue
            cand = [(kp, kn) for kp in p_ok for kn in n_ok]
            rng.shuffle(cand)
            for kp, kn in cand[:max_bin_pairs_per_group]:
                train_snap_pairs.append({
                    "uid": u, "blk": b, "k_pos": kp, "k_neg": kn,
                    "t_pos": 1.0, "t_neg": 0.0, "weight": 1.0, "src": "snap",
                })

    return {
        "trajs": trajs,
        "prompt_ids": prompt_ids,
        "make_seq": make_seq,
        "mc_v": mc_v,
        "train_mc_pairs": train_mc_pairs,
        "train_all_pairs": train_mc_pairs * max(1, mc_upsample) + train_bin_pairs,
        "train_snap_pairs": train_snap_pairs,
        "val_br_pairs": val_br_pairs,
        "val_br_keys": val_br_keys,
        "val_mc_items": val_mc_items,
        "val_d2_items": val_d2_items,
        "real_snaps": real_snaps,
        "val_snap_items": val_snap_items,
        "stats": {
            "total_trajs": len(trajs),
            "mixed_prompts": len(mixed_uids),
            "mixed_val_prompts": sum(1 for u in mixed_uids if is_val(u)),
            "mc_labels": len(mc_v),
            "train_mc_pairs": len(train_mc_pairs),
            "train_bin_pairs": len(train_bin_pairs),
            "train_snap_pairs": len(train_snap_pairs),
            "val_br_pairs": len(val_br_pairs),
            "val_d2_items": len(val_d2_items),
            "val_snap_items": len(val_snap_items),
        },
    }


# ------------------------------------------------------------------ collation + noise synthesis
def pad_left(seqs: list[list[int]], pad_id: int, device: torch.device):
    L = max(len(s) for s in seqs)
    B = len(seqs)
    ids = torch.full((B, L), pad_id, dtype=torch.long, device=device)
    kv = torch.zeros((B, L), dtype=torch.bool, device=device)
    for i, s in enumerate(seqs):
        n = len(s)
        ids[i, L - n:] = torch.tensor(s, dtype=torch.long, device=device)
        kv[i, L - n:] = True
    return ids, kv


@torch.no_grad()
def synth_noisy_block(tok_ids: torch.Tensor, E16: torch.Tensor, grid: torch.Tensor,
                      steps: torch.Tensor, clean_prob: float = 0.25,
                      gen: torch.Generator | None = None):
    """Synthesizes continuous (x_est, z_t, gamma_t) from clean block token IDs [B, 32].

    Simulates Sigma's forward diffusion z_t = alpha_t * x_0 + sigma_t * eps, plus a realistic
    denoiser estimate x_est = x_0 + c * sigma_t * eps_est (covering clean to noisy steps).
    """
    B, T = tok_ids.shape
    dev = tok_ids.device
    x0 = E16[tok_ids]                                                  # [B, T, 16] fp32
    gamma = grid[steps].float()                                        # [B]
    alpha = torch.sigmoid(-gamma).sqrt()[:, None, None]
    sigma = torch.sigmoid(gamma).sqrt()[:, None, None]
    eps_z = torch.randn(x0.shape, device=dev, dtype=torch.float32, generator=gen)
    eps_x = torch.randn(x0.shape, device=dev, dtype=torch.float32, generator=gen)
    z_t = alpha * x0 + sigma * eps_z
    # Residual estimation noise scales with sigma_t (0 at clean steps, up to ~0.6*sigma_t at noisy)
    c = torch.rand((B, 1, 1), device=dev, generator=gen) * 0.6
    x_est = x0 + c * sigma * eps_x
    if clean_prob > 0:
        is_clean = torch.rand((B,), device=dev, generator=gen) < clean_prob
        if is_clean.any():
            g_min = grid[-1].float()
            gamma = torch.where(is_clean, g_min.expand_as(gamma), gamma)
            m = is_clean[:, None, None]
            x_est = torch.where(m, x0, x_est)
            z_t = torch.where(m, x0, z_t)
    return x_est, z_t, gamma


# ------------------------------------------------------------------ metrics + prompt bootstrap
def prompt_bootstrap_pair_auc(records: list[tuple[str, float]], n_boot: int = 1000, seed: int = 0):
    """records: [(uid, score_in_0_1_or_half)]. Resamples whole prompts for 95% CI."""
    if not records:
        return float("nan"), float("nan"), float("nan"), 0
    by: dict[str, list[float]] = {}
    for u, a in records:
        by.setdefault(u, []).append(a)
    uids = sorted(by)
    sums = np.array([sum(by[u]) for u in uids], dtype=np.float64)
    cnts = np.array([len(by[u]) for u in uids], dtype=np.float64)
    mean = float(sums.sum() / cnts.sum())
    if len(uids) < 2:
        return mean, mean, mean, len(uids)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(uids), size=(n_boot, len(uids)))
    vals = sums[idx].sum(1) / cnts[idx].sum(1)
    lo, hi = np.quantile(vals, [0.025, 0.975])
    return mean, float(lo), float(hi), len(uids)


def eval_branching_scores(score_map: dict[tuple[str, int], float], data: dict, n_boot: int = 1000):
    """Evaluates a (traj_key, blk) -> logit map on the exact held-out vac branching pairs."""
    mc_v = data["mc_v"]
    recs, orc_recs = [], []
    by_b: dict[int, list[tuple[str, float, float]]] = {}
    agree_num = agree_den = 0
    for u, b, kp, kn in data["val_br_pairs"]:
        if (kp, b) not in score_map or (kn, b) not in score_map:
            continue
        sp, sn = score_map[(kp, b)], score_map[(kn, b)]
        vp, vn = mc_v.get((kp, b), float("nan")), mc_v.get((kn, b), float("nan"))
        a = float((sp > sn) + 0.5 * (sp == sn))
        o = float((vp > vn) + 0.5 * (vp == vn)) if (vp == vp and vn == vn) else 0.5
        recs.append((u, a))
        orc_recs.append((u, o))
        by_b.setdefault(int(b), []).append((u, a, o))
        if vp == vp and vn == vn and vp != vn:
            agree_den += 1
            if (sp > sn and vp > vn) or (sp < sn and vp < vn):
                agree_num += 1
            elif sp == sn:
                agree_num += 0.5
    mean, lo, hi, n_prompts = prompt_bootstrap_pair_auc(recs, n_boot=n_boot)
    orc_mean = float(np.mean([x[1] for x in orc_recs])) if orc_recs else float("nan")
    by_block = {}
    for b, xs in sorted(by_b.items()):
        bm, blo, bhi, bp = prompt_bootstrap_pair_auc([(u, a) for u, a, _ in xs], n_boot=n_boot)
        by_block[str(b)] = {
            "pair_auc": bm, "lo": blo, "hi": bhi, "oracle": float(np.mean([o for _, _, o in xs])),
            "pairs": len(xs), "prompts": bp,
        }
    # Correlation & MSE against MC V on all held-out MC prefixes
    probs, targets = [], []
    for _, b, tk, v in data["val_mc_items"]:
        if (tk, b) in score_map:
            s = score_map[(tk, b)]
            probs.append(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, s)))))
            targets.append(v)
    if len(probs) > 2 and np.std(probs) > 0 and np.std(targets) > 0:
        corr_v = float(np.corrcoef(probs, targets)[0, 1])
        mse_v = float(np.mean((np.array(probs) - np.array(targets)) ** 2))
    else:
        corr_v = mse_v = float("nan")
    return {
        "pair_auc": mean, "lo": lo, "hi": hi, "oracle": orc_mean,
        "pairs": len(recs), "prompts": n_prompts,
        "agrees_oracle": float(agree_num / agree_den) if agree_den else float("nan"),
        "agrees_n": int(agree_den),
        "corr_V": corr_v, "mse_V": mse_v, "n_mc_val": len(probs),
        "by_block": by_block,
    }


def eval_d2_within(score_map: dict[tuple[str, int], float], items: list[dict], by_step: bool = False):
    """Within-prompt AUC on held-out mixed Day-2 groups (overall, by block, optionally by step bin)."""
    ys, ss, grps, blks, steps = [], [], [], [], []
    for it in items:
        k = (it["key"], it["blk"])
        if k not in score_map:
            continue
        ys.append(it["y"])
        ss.append(score_map[k])
        grps.append(f"{it['uid']}|{it['blk']}")
        blks.append(it["blk"])
        steps.append(it.get("step", -1))
    if not ys:
        return {"within": float("nan"), "pairs": 0, "by_block": {}}
    y = np.array(ys, dtype=np.float32)
    s = np.array(ss, dtype=np.float64)
    g = np.array(grps)
    b = np.array(blks)
    w_all, pairs, ng = within_auc(y, s, g)
    out = {"within": float(w_all), "pairs": int(pairs), "groups": int(ng), "by_block": {}}
    for bv in sorted(set(blks)):
        w, n, _ = within_auc(y, s, g, b == bv)
        out["by_block"][str(bv)] = {"within": float(w), "pairs": int(n)}
    if by_step:
        st = np.array(steps)
        out["by_step"] = {}
        for name, lo, hi in (("0-7 (noisy)", 0, 7), ("8-15", 8, 15), ("16-23", 16, 23), ("24-31 (clean)", 24, 31)):
            m = (st >= lo) & (st <= hi)
            if m.any():
                w, n, _ = within_auc(y, s, g, m)
                out["by_step"][name] = {"within": float(w), "pairs": int(n)}
    return out


# ------------------------------------------------------------------ distributed evaluation
@torch.no_grad()
def score_clean_items(ebm: SigmaEBM, keys_list: list[tuple[str, int, str]], data: dict,
                      pad_id: int, batch_size: int, device: torch.device,
                      rank: int, world: int) -> dict[tuple[str, int], float]:
    ebm.eval()
    trajs, make_seq = data["trajs"], data["make_seq"]
    mine = keys_list[rank::world]
    mine.sort(key=lambda x: len(data["prompt_ids"][x[0]]) + x[1] * ebm.block)
    local_map: dict[tuple[str, int], float] = {}
    for i in range(0, len(mine), batch_size):
        bt = mine[i:i + batch_size]
        seqs = [make_seq(u, trajs[k]["tokens"], b) for (u, b, k) in bt]
        ids, kv = pad_left(seqs, pad_id, device)
        lg = ebm.forward_clean(ids, kv).float().cpu().tolist()
        for (_, b, k), s in zip(bt, lg):
            local_map[(k, b)] = float(s)
    merged: dict[tuple[str, int], float] = {}
    for d in gather_list(local_map, world):
        merged.update(d)
    return merged


@torch.no_grad()
def score_latent_prefix_items(ebm: SigmaEBM, keys_list: list[tuple[str, int, str]], data: dict,
                              grid: torch.Tensor, step_fixed: int | None,
                              pad_id: int, batch_size: int, device: torch.device,
                              rank: int, world: int) -> dict[tuple[str, int], float]:
    """Scores (uid, blk, traj_key) by feeding [prompt, blk_0..blk_{b-2}] clean + block b-1 continuous.

    step_fixed=None -> exact clean E16[tok_{b-1}] at gamma_min.
    step_fixed=int  -> forward-noised block b-1 at that denoising step (deterministic per key).
    """
    ebm.eval()
    trajs, make_seq = data["trajs"], data["make_seq"]
    B_tok = ebm.block
    mine = keys_list[rank::world]
    mine.sort(key=lambda x: len(data["prompt_ids"][x[0]]) + x[1] * B_tok)
    local_map: dict[tuple[str, int], float] = {}
    for i in range(0, len(mine), batch_size):
        bt = mine[i:i + batch_size]
        pre_seqs = [make_seq(u, trajs[k]["tokens"], b - 1, max_len=max(64, 2048 - B_tok)) for (u, b, k) in bt]
        blk_toks = [trajs[k]["tokens"][(b - 1) * B_tok:b * B_tok] for (_, b, k) in bt]
        ids, kv = pad_left(pre_seqs, pad_id, device)
        bt_t = torch.tensor(blk_toks, dtype=torch.long, device=device)
        if step_fixed is None:
            x0 = ebm.E16[bt_t]
            gamma = grid[-1].float().expand(len(bt))
            x_est, z_t = x0, x0
        else:
            gen = torch.Generator(device=device).manual_seed(12345 + rank * 997 + i)
            st = torch.full((len(bt),), int(step_fixed), dtype=torch.long, device=device)
            x_est, z_t, gamma = synth_noisy_block(bt_t, ebm.E16, grid, st, clean_prob=0.0, gen=gen)
        lg = ebm.forward_latent(ids, kv, x_est, z_t, gamma).float().cpu().tolist()
        for (_, b, k), s in zip(bt, lg):
            local_map[(k, b)] = float(s)
    merged: dict[tuple[str, int], float] = {}
    for d in gather_list(local_map, world):
        merged.update(d)
    return merged


@torch.no_grad()
def score_real_snapshots(ebm: SigmaEBM, snap_items: list[dict], data: dict, grid: torch.Tensor,
                         pad_id: int, batch_size: int, device: torch.device,
                         rank: int, world: int) -> dict[tuple[str, int], float]:
    """Scores real Day-2 denoiser snapshots: clean prefix [0..b-1] + real (xg, z, step) of block b."""
    ebm.eval()
    trajs, make_seq, snaps = data["trajs"], data["make_seq"], data["real_snaps"]
    mine = snap_items[rank::world]
    mine.sort(key=lambda it: len(data["prompt_ids"][it["uid"]]) + it["blk"] * ebm.block)
    local_map: dict[tuple[str, int], float] = {}
    for i in range(0, len(mine), batch_size):
        bt = mine[i:i + batch_size]
        pre_seqs = [make_seq(it["uid"], trajs[it["key"]]["tokens"], it["blk"]) for it in bt]
        ids, kv = pad_left(pre_seqs, pad_id, device)
        xgs, zs, sts = [], [], []
        for it in bt:
            xg, zt, st = snaps[(it["key"], it["blk"])]
            xgs.append(xg)
            zs.append(zt)
            sts.append(st)
        x_est = torch.from_numpy(np.stack(xgs).astype(np.float32)).to(device)
        z_t = torch.from_numpy(np.stack(zs).astype(np.float32)).to(device)
        gamma = grid[torch.tensor(sts, dtype=torch.long, device=device)].float()
        lg = ebm.forward_latent(ids, kv, x_est, z_t, gamma).float().cpu().tolist()
        for it, s in zip(bt, lg):
            local_map[(it["key"], it["blk"])] = float(s)
    merged: dict[tuple[str, int], float] = {}
    for d in gather_list(local_map, world):
        merged.update(d)
    return merged


def gradient_sanity_check(ebm: SigmaEBM, data: dict, grid: torch.Tensor,
                          pad_id: int, device: torch.device, n_samples: int = 16) -> dict:
    """Verifies end-to-end differentiability of SigmaEBM w.r.t. x_est and z_t (no h.detach!)."""
    ebm.eval()
    ebm.set_grad_checkpointing(False)
    items = data["val_snap_items"][:n_samples]
    use_synth = not items
    if use_synth:
        items = [{"uid": u, "blk": b, "key": k} for (u, b, k) in data["val_br_keys"][:n_samples]]
    if not items:
        return {"n": 0}
    trajs, make_seq, snaps = data["trajs"], data["make_seq"], data["real_snaps"]
    B_tok = ebm.block
    gx_norms, gz_norms, ascents, finites = [], [], [], []
    eps_step = 1e-2
    gen = torch.Generator(device=device).manual_seed(42)
    for it in items:
        if use_synth:
            b = it["blk"]
            pre = make_seq(it["uid"], trajs[it["key"]]["tokens"], b - 1)
            blk_t = torch.tensor(trajs[it["key"]]["tokens"][(b - 1) * B_tok:b * B_tok],
                                 dtype=torch.long, device=device).unsqueeze(0)
            st_t = torch.tensor([min(12, len(grid) - 1)], dtype=torch.long, device=device)
            xe, zt, gamma = synth_noisy_block(blk_t, ebm.E16, grid, st_t, clean_prob=0.0, gen=gen)
            x_est = xe.detach().requires_grad_(True)
            z_t = zt.detach().requires_grad_(True)
        else:
            pre = make_seq(it["uid"], trajs[it["key"]]["tokens"], it["blk"])
            xg, zt, st = snaps[(it["key"], it["blk"])]
            x_est = torch.from_numpy(xg.astype(np.float32)).unsqueeze(0).to(device).requires_grad_(True)
            z_t = torch.from_numpy(zt.astype(np.float32)).unsqueeze(0).to(device).requires_grad_(True)
            gamma = grid[torch.tensor([st], dtype=torch.long, device=device)].float()
        ids, kv = pad_left([pre], pad_id, device)
        lg0 = ebm.forward_latent(ids, kv, x_est, z_t, gamma)
        gx, gz = torch.autograd.grad(lg0.sum(), (x_est, z_t))
        ok = bool(torch.isfinite(gx).all() and torch.isfinite(gz).all())
        finites.append(ok)
        if not ok:
            continue
        nx = float(gx.norm().item())
        nz = float(gz.norm().item())
        gx_norms.append(nx)
        gz_norms.append(nz)
        with torch.no_grad():
            x_nudged = x_est.detach() + eps_step * gx / max(1e-12, nx)
            lg1 = ebm.forward_latent(ids, kv, x_nudged, z_t.detach(), gamma)
            ascents.append(float((lg1 - lg0).item()))
    return {
        "n": len(items),
        "finite_frac": float(np.mean(finites)),
        "grad_x_norm_mean": float(np.mean(gx_norms)) if gx_norms else float("nan"),
        "grad_x_norm_min": float(np.min(gx_norms)) if gx_norms else float("nan"),
        "grad_z_norm_mean": float(np.mean(gz_norms)) if gz_norms else float("nan"),
        "ascent_positive_frac": float(np.mean([a > 0 for a in ascents])) if ascents else float("nan"),
        "ascent_delta_mean": float(np.mean(ascents)) if ascents else float("nan"),
    }


# ------------------------------------------------------------------ training loop
def make_optimizer(ebm: SigmaEBM, lr_lora: float, lr_head: float, weight_decay: float):
    lora_p, head_p = [], []
    for name, p in ebm.named_parameters():
        if not p.requires_grad:
            continue
        if "lora_" in name:
            lora_p.append(p)
        else:
            head_p.append(p)
    groups = []
    if lora_p:
        groups.append({"params": lora_p, "lr": lr_lora, "weight_decay": weight_decay})
    if head_p:
        groups.append({"params": head_p, "lr": lr_head, "weight_decay": weight_decay})
    return torch.optim.AdamW(groups)


def train_stage(stage_name: str, mode: str, ebm: SigmaEBM, pairs: list[dict], data: dict,
                grid: torch.Tensor, pad_id: int, args, device: torch.device,
                rank: int, world: int, out_dir: Path,
                snap_pairs: list[dict] | None = None):
    """Trains one stage ('clean' or 'latent') with DDP, evaluates every epoch, saves best trainable ckpt."""
    assert mode in ("clean", "latent")
    if mode == "latent":
        all_pairs = list(pairs) + list(snap_pairs or [])
    else:
        all_pairs = list(pairs)
    if args.smoke:
        all_pairs = all_pairs[:max(4, world * args.batch_pairs * 2)]

    ebm.set_grad_checkpointing(args.grad_ckpt)
    ddp = torch.nn.parallel.DistributedDataParallel(
        ebm, device_ids=[device.index] if device.type == "cuda" else None,
        find_unused_parameters=False,
    ) if world > 1 else ebm

    epochs = 1 if args.smoke else (args.epochs_mc if stage_name == "clean_mc" else args.epochs)
    bs = args.batch_pairs
    grad_accum = args.grad_accum
    # Steps per epoch (padded to multiple of world * bs * grad_accum)
    unit = world * bs * grad_accum
    n_padded = max(unit, math.ceil(len(all_pairs) / unit) * unit)
    opt_steps_ep = n_padded // unit
    total_opt_steps = max(1, opt_steps_ep * epochs)
    opt = make_optimizer(ebm, args.lr_lora, args.lr_head, args.weight_decay)
    warm = max(1, min(50, total_opt_steps // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / total_opt_steps)))
    )

    trajs, make_seq, snaps = data["trajs"], data["make_seq"], data["real_snaps"]
    B_tok = ebm.block
    val_d2_keys = [(it["uid"], it["blk"], it["key"]) for it in data["val_d2_items"]]
    if args.smoke:
        val_br_keys = data["val_br_keys"][:16]
        val_d2_keys = val_d2_keys[:16]
        val_snap_items = data["val_snap_items"][:16]
    else:
        val_br_keys = data["val_br_keys"]
        val_snap_items = data["val_snap_items"]

    best_metric = -1.0
    best_state = None
    history = []
    t_stage = time.time()

    if rank == 0:
        print(f"\n[{stage_name}] mode={mode} pairs={len(all_pairs)} epochs={epochs} "
              f"world={world} bs_pairs={bs}x{grad_accum} opt_steps/ep={opt_steps_ep} "
              f"trainable={ebm.num_trainable_params() / 1e6:.2f}M", flush=True)

    pre_cap = max(64, args.max_seq_len - B_tok)
    for ep in range(epochs):
        t0 = time.time()
        rng = np.random.default_rng(args.seed + 1009 * ep + (17 if mode == "latent" else 0))
        order = rng.permutation(len(all_pairs)).tolist()
        if len(order) < n_padded:
            order += order[:n_padded - len(order)]
        # Length-bucketed mini-batches within chunks of 64 * world * bs to cut padding waste
        chunk_sz = min(len(order), 64 * world * bs)
        bucketed = []
        for s in range(0, len(order), chunk_sz):
            ch = order[s:s + chunk_sz]
            ch.sort(key=lambda idx: len(data["prompt_ids"][all_pairs[idx]["uid"]]) + all_pairs[idx]["blk"] * B_tok)
            # Shuffle pairs of micro-batches so step sequence stays stochastic
            micro = [ch[j:j + world * bs] for j in range(0, len(ch), world * bs)]
            rng.shuffle(micro)
            for m in micro:
                bucketed.extend(m)
        my_idx = bucketed[rank::world]

        ddp.train()
        ebm.set_grad_checkpointing(args.grad_ckpt)
        opt.zero_grad(set_to_none=True)
        loss_sum = rank_sum = bce_sum = 0.0
        n_micro = 0
        noise_gen = torch.Generator(device=device).manual_seed(args.seed + 7919 * (ep + 1) + rank)

        for mi in range(0, len(my_idx), bs):
            bt = [all_pairs[j] for j in my_idx[mi:mi + bs]]
            nb = len(bt)
            # Accumulate sync only on the last microbatch of each grad_accum step
            is_last = ((mi // bs + 1) % grad_accum == 0) or (mi + bs >= len(my_idx))
            ctx = ddp.no_sync() if (world > 1 and not is_last) else torch.enable_grad()
            with ctx:
                if mode == "clean":
                    seqs = ([make_seq(p["uid"], trajs[p["k_pos"]]["tokens"], p["blk"]) for p in bt]
                            + [make_seq(p["uid"], trajs[p["k_neg"]]["tokens"], p["blk"]) for p in bt])
                    ids, kv = pad_left(seqs, pad_id, device)
                    logits = ddp("clean", ids, kv)
                else:
                    # Unified latent batch: MC/d2 pairs use block b-1 + synth noise; snap pairs use real (xg, z, step) of block b
                    pre_seqs = []
                    x_list, z_list, g_list = [], [], []
                    # Sample one shared step per synthetic pair so pos & neg share identical noise level
                    synth_steps = torch.randint(0, len(grid) - 1, (nb,), device=device, generator=noise_gen)
                    for side in ("k_pos", "k_neg"):
                        for qi, p in enumerate(bt):
                            k = p[side]
                            b = p["blk"]
                            if p["src"] == "snap":
                                pre_seqs.append(make_seq(p["uid"], trajs[k]["tokens"], b, max_len=pre_cap))
                                xg, zt, st = snaps[(k, b)]
                                x_list.append(torch.from_numpy(xg.astype(np.float32)).to(device))
                                z_list.append(torch.from_numpy(zt.astype(np.float32)).to(device))
                                g_list.append(grid[st].float())
                            else:
                                pre_seqs.append(make_seq(p["uid"], trajs[k]["tokens"], b - 1, max_len=pre_cap))
                                blk_t = torch.tensor(trajs[k]["tokens"][(b - 1) * B_tok:b * B_tok],
                                                     dtype=torch.long, device=device).unsqueeze(0)
                                xe, zt, gm = synth_noisy_block(
                                    blk_t, ebm.E16, grid, synth_steps[qi:qi + 1],
                                    clean_prob=args.latent_clean_prob, gen=noise_gen,
                                )
                                x_list.append(xe[0])
                                z_list.append(zt[0])
                                g_list.append(gm[0])
                    ids, kv = pad_left(pre_seqs, pad_id, device)
                    x_est = torch.stack(x_list, dim=0)
                    z_t = torch.stack(z_list, dim=0)
                    gamma_t = torch.stack(g_list, dim=0)
                    logits = ddp("latent", ids, kv, x_est, z_t, gamma_t)

                s_pos, s_neg = logits[:nb], logits[nb:]
                t_pos = torch.tensor([p["t_pos"] for p in bt], dtype=torch.float32, device=device)
                t_neg = torch.tensor([p["t_neg"] for p in bt], dtype=torch.float32, device=device)
                pw = torch.tensor([p["weight"] for p in bt], dtype=torch.float32, device=device)
                dt = (t_pos - t_neg).clamp_min(0.05)
                l_rank = (pw * dt * F.softplus(-(s_pos - s_neg))).sum() / (pw * dt).sum().clamp_min(1e-6)
                l_bce = (pw * 0.5 * (
                    F.binary_cross_entropy_with_logits(s_pos, t_pos, reduction="none")
                    + F.binary_cross_entropy_with_logits(s_neg, t_neg, reduction="none")
                )).sum() / pw.sum().clamp_min(1e-6)
                loss = l_rank + args.bce_w * l_bce
                (loss / grad_accum).backward()

            loss_sum += float(loss.detach())
            rank_sum += float(l_rank.detach())
            bce_sum += float(l_bce.detach())
            n_micro += 1
            if is_last:
                torch.nn.utils.clip_grad_norm_([p for p in ebm.parameters() if p.requires_grad], 1.0)
                opt.step()
                sched.step()
                opt.zero_grad(set_to_none=True)

        # Validation
        barrier()
        if mode == "clean":
            br_scores = score_clean_items(ebm, val_br_keys, data, pad_id, args.eval_bs, device, rank, world)
            d2_scores = score_clean_items(ebm, val_d2_keys, data, pad_id, args.eval_bs, device, rank, world)
            br_res = eval_branching_scores(br_scores, data, n_boot=200 if args.smoke else args.n_boot)
            d2_res = eval_d2_within(d2_scores, data["val_d2_items"])
            extra_eval = {}
            sel_metric = br_res["pair_auc"]
        else:
            br_clean = score_latent_prefix_items(ebm, val_br_keys, data, grid, None, pad_id, args.eval_bs, device, rank, world)
            br_res = eval_branching_scores(br_clean, data, n_boot=200 if args.smoke else args.n_boot)
            noisy_eval = {}
            for st_eval in (4, 12, 20, 28):
                if st_eval < len(grid):
                    sm = score_latent_prefix_items(ebm, val_br_keys, data, grid, st_eval, pad_id, args.eval_bs, device, rank, world)
                    noisy_eval[str(st_eval)] = eval_branching_scores(sm, data, n_boot=200 if args.smoke else args.n_boot)
            snap_scores = score_real_snapshots(ebm, val_snap_items, data, grid, pad_id, args.eval_bs, device, rank, world)
            d2_res = eval_d2_within(snap_scores, val_snap_items, by_step=True)
            extra_eval = {"noisy_branching": noisy_eval}
            # Select by average of clean-latent & noisy-step-12 pair AUC
            m12 = noisy_eval.get("12", {}).get("pair_auc", br_res["pair_auc"])
            sel_metric = 0.5 * (br_res["pair_auc"] + (m12 if m12 == m12 else br_res["pair_auc"]))

        ep_rec = {
            "epoch": ep + 1,
            "train_loss": loss_sum / max(1, n_micro),
            "train_rank": rank_sum / max(1, n_micro),
            "train_bce": bce_sum / max(1, n_micro),
            "secs": time.time() - t0,
            "branching": br_res,
            "d2_within": d2_res,
            "sel_metric": float(sel_metric),
            **extra_eval,
        }
        history.append(ep_rec)
        if rank == 0:
            msg = (f"[{stage_name}] ep {ep + 1}/{epochs} ({ep_rec['secs']:.0f}s) "
                   f"loss={ep_rec['train_loss']:.4f} (rank={ep_rec['train_rank']:.4f} bce={ep_rec['train_bce']:.4f}) | "
                   f"pair_AUC={br_res['pair_auc']:.3f} [{br_res['lo']:.3f},{br_res['hi']:.3f}] "
                   f"(oracle {br_res['oracle']:.3f}) corrV={br_res['corr_V']:.3f} | "
                   f"d2_within={d2_res['within']:.3f}")
            if mode == "latent" and "12" in extra_eval.get("noisy_branching", {}):
                n12 = extra_eval["noisy_branching"]["12"]["pair_auc"]
                n4 = extra_eval["noisy_branching"].get("4", {}).get("pair_auc", float("nan"))
                msg += f" | noisy(t=4:{n4:.3f}, t=12:{n12:.3f})"
            print(msg, flush=True)
            if best_state is None or (sel_metric == sel_metric and sel_metric >= best_metric):
                best_metric = float(sel_metric) if sel_metric == sel_metric else best_metric
                best_state = ebm.trainable_state_dict()
                ckpt = {
                    "stage": stage_name, "mode": mode, "epoch": ep + 1,
                    "lora_cfg": dict(ebm.lora_cfg),
                    "g_lo": ebm.g_lo, "g_hi": ebm.g_hi,
                    "metrics": ep_rec,
                    "state": {k: v.to(torch.bfloat16) for k, v in best_state.items()},
                }
                torch.save(ckpt, out_dir / f"{stage_name}.pt")
        barrier()

    # Load best checkpoint back onto all ranks
    ckpt_path = out_dir / f"{stage_name}.pt"
    if ckpt_path.exists():
        ck = torch.load(ckpt_path, map_location="cpu")
        ebm.load_trainable_state_dict(ck["state"], strict=True)
    grad_check = None
    if mode == "latent" and rank == 0:
        grad_check = gradient_sanity_check(ebm, data, grid, pad_id, device, n_samples=8 if args.smoke else 32)
        print(f"[{stage_name}] gradient check: {grad_check}", flush=True)
    barrier()

    del ddp, opt, sched
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    best_ep = max(history, key=lambda h: h["sel_metric"] if h["sel_metric"] == h["sel_metric"] else -1.0)
    return {
        "stage": stage_name, "mode": mode, "best_epoch": best_ep["epoch"],
        "best": best_ep, "history": history, "grad_check": grad_check,
        "total_secs": time.time() - t_stage,
        "ckpt_mb": (ckpt_path.stat().st_size / 1e6) if ckpt_path.exists() else 0.0,
    }


# ------------------------------------------------------------------ report writer
def write_report(out_dir: Path, res: dict) -> None:
    st = res["data_stats"]
    lines = [
        f"# Step 1 Report — {res['run_name']} (LoRA-Sigma EBM)",
        "",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')} | GPUs: {res['world']} | "
        f"trainable params: {res['trainable_clean_m']:.2f}M (clean), {res['trainable_latent_m']:.2f}M (latent) | "
        f"output dir size: {dir_mb(out_dir):.1f} MB",
        "",
        "## 0. Setup & Data",
        "",
        f"- base model (100% frozen): `{res['model_path']}` (LoRA disabled parity max abs diff: `{res['parity_diff']:.2e}`)",
        f"- LoRA config: `r={res['cfg']['lora_r']}`, `alpha={res['cfg']['lora_alpha']}`, "
        f"`start_layer={res['cfg']['start_layer']}`, `lr_lora={res['cfg']['lr_lora']}`, "
        f"`lr_head={res['cfg']['lr_head']}`, `bce_w={res['cfg']['bce_w']}`",
        f"- data: {st['total_trajs']} Day-2 trajectories, {st['mixed_prompts']} mixed prompts "
        f"({st['mixed_val_prompts']} held-out val), {st['mc_labels']} MC-labeled prefixes",
        f"- training pairs: {st['train_mc_pairs']} MC pairs, {st['train_bin_pairs']} mixed Day-2 pairs, "
        f"{st['train_snap_pairs']} real-snapshot pairs",
        f"- held-out validation: {st['val_br_pairs']} branching pairs (same split as `runs/vac/report.md`), "
        f"{st['val_d2_items']} mixed Day-2 items, {st['val_snap_items']} real Day-2 snapshots",
        "",
        "## 1. Gate 2 Comparison (Held-Out Branching Pairs)",
        "",
        "Reference from `runs/vac/report.md`: `day2b = 0.579`, `c1_r2 = 0.579`, `c2_r2 = 0.553` (oracle ≈ 0.857). "
        "Gate 2 target: **pair AUC ≥ 0.75**.",
        "",
        "| model | best ep | pair AUC [95% CI] | oracle | agrees sign(ΔV) | corr with V | MSE vs V | d2 within AUC | time | ckpt MB |",
        "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for name in ("clean_mc", "clean_all", "latent_all"):
        if name not in res["stages"]:
            continue
        r = res["stages"][name]
        b = r["best"]["branching"]
        d = r["best"]["d2_within"]
        lines.append(
            f"| **{name}** | {r['best_epoch']} | **{b['pair_auc']:.3f}** [{b['lo']:.3f}, {b['hi']:.3f}] | "
            f"{b['oracle']:.3f} | {b['agrees_oracle']:.3f} ({b['agrees_n']}) | "
            f"{b['corr_V']:.3f} | {b['mse_V']:.4f} | {d['within']:.3f} | "
            f"{r['total_secs'] / 60:.1f}m | {r['ckpt_mb']:.1f} |"
        )

    lines += ["", "## 2. Pair AUC by Block (Held-Out Branching Pairs)", ""]
    all_blks = sorted({int(k) for r in res["stages"].values() for k in r["best"]["branching"]["by_block"]})
    if all_blks:
        lines.append("| model | " + " | ".join(f"block {b}" for b in all_blks) + " |")
        lines.append("|---|" + "|".join("---" for _ in all_blks) + "|")
        for name in ("clean_mc", "clean_all", "latent_all"):
            if name not in res["stages"]:
                continue
            bb = res["stages"][name]["best"]["branching"]["by_block"]
            cells = []
            for b in all_blks:
                x = bb.get(str(b))
                cells.append(f"{x['pair_auc']:.3f} (orc {x['oracle']:.3f}, n={x['pairs']})" if x else "—")
            lines.append(f"| {name} | " + " | ".join(cells) + " |")

    if "latent_all" in res["stages"]:
        lr = res["stages"]["latent_all"]
        nb = lr["best"].get("noisy_branching", {})
        lines += ["", "## 3. Continuous-Latent EBM (`latent_all`) Across Noise Steps", ""]
        lines += ["| eval noise step | pair AUC [95% CI] | oracle | corr with V |", "|---|---:|---:|---:|"]
        b0 = lr["best"]["branching"]
        lines.append(f"| clean E16 (t=clean) | {b0['pair_auc']:.3f} [{b0['lo']:.3f}, {b0['hi']:.3f}] | {b0['oracle']:.3f} | {b0['corr_V']:.3f} |")
        for st_k in ("4", "12", "20", "28"):
            if st_k in nb:
                x = nb[st_k]
                lines.append(f"| noisy step t={st_k} | {x['pair_auc']:.3f} [{x['lo']:.3f}, {x['hi']:.3f}] | {x['oracle']:.3f} | {x['corr_V']:.3f} |")

        by_step = lr["best"]["d2_within"].get("by_step", {})
        if by_step:
            lines += ["", "### Real Day-2 Snapshots `(xg, z, step)` Within-Prompt AUC by Denoising Step", ""]
            lines += ["| step bin | within-prompt AUC | pairs |", "|---|---:|---:|"]
            for k, v in by_step.items():
                lines.append(f"| {k} | {v['within']:.3f} | {v['pairs']} |")

        gc_res = lr.get("grad_check")
        if gc_res and gc_res.get("n", 0) > 0:
            lines += [
                "",
                "### End-to-End Gradient Check (`d(logit)/d(x_est)` & `d(logit)/d(z_t)` on real snapshots)",
                "",
                f"- samples: {gc_res['n']}, finite fraction: **{gc_res['finite_frac']:.3f}**",
                f"- `||d logit / d x_est||`: mean `{gc_res['grad_x_norm_mean']:.4f}`, min `{gc_res['grad_x_norm_min']:.4f}`",
                f"- `||d logit / d z_t||`: mean `{gc_res['grad_z_norm_mean']:.4f}`",
                f"- local gradient ascent (`eps=1e-2`): positive Δlogit fraction **{gc_res['ascent_positive_frac']:.3f}**, "
                f"mean Δlogit `{gc_res['ascent_delta_mean']:+.5f}`",
            ]

    best_clean = max(
        (res["stages"][n]["best"]["branching"]["pair_auc"] for n in ("clean_mc", "clean_all") if n in res["stages"]),
        default=float("nan"),
    )
    lat_auc = res["stages"]["latent_all"]["best"]["branching"]["pair_auc"] if "latent_all" in res["stages"] else float("nan")
    verdict = "PASS" if (best_clean >= 0.75 or lat_auc >= 0.75) else ("PROMISING" if best_clean >= 0.68 else "BELOW_GATE")
    lines += [
        "",
        "## 4. Gate 2 Verdict",
        "",
        f"**{verdict}** — best clean pair AUC = `{best_clean:.3f}`, latent pair AUC = `{lat_auc:.3f}` "
        f"(baseline `c1_r2 = 0.579`, oracle ≈ `{res['stages'][next(iter(res['stages']))]['best']['branching']['oracle']:.3f}`).",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="tiny fast end-to-end verification run")
    p.add_argument("--run-name", type=str, default=os.environ.get("STEP1_RUN", "step1"))
    p.add_argument("--d2-dir", type=Path, default=V.D2_DIR)
    p.add_argument("--d3-dir", type=Path, default=V.D3_DIR)
    p.add_argument("--vac-dir", type=Path, default=V.RUNS / os.environ.get("VAC_SRC", "vac"))
    p.add_argument("--model-path", type=str, default=V.MODEL_PATH)
    p.add_argument("--lora-r", type=int, default=4)
    p.add_argument("--lora-alpha", type=float, default=8.0)
    p.add_argument("--lora-dropout", type=float, default=0.15)
    p.add_argument("--start-layer", type=int, default=20, help="first encoder layer to attach LoRA")
    p.add_argument("--lr-lora", type=float, default=5e-5)
    p.add_argument("--lr-head", type=float, default=2e-4)
    p.add_argument("--weight-decay", type=float, default=0.05)
    p.add_argument("--bce-w", type=float, default=0.25)
    p.add_argument("--epochs-mc", type=int, default=4)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch-pairs", type=int, default=8, help="pairs per GPU microbatch (= 2*bs sequences)")
    p.add_argument("--grad-accum", type=int, default=1)
    p.add_argument("--eval-bs", type=int, default=16)
    p.add_argument("--max-seq-len", type=int, default=2048)
    p.add_argument("--mc-upsample", type=int, default=2)
    p.add_argument("--max-bin-pairs", type=int, default=2)
    p.add_argument("--latent-clean-prob", type=float, default=0.25)
    p.add_argument("--no-grad-ckpt", dest="grad_ckpt", action="store_false", default=True)
    p.add_argument("--stages", type=str, default="clean_mc,clean_all")
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--seed", type=int, default=0)
    return p.parse_args()


def main():
    args = parse_args()
    if args.smoke:
        args.lora_r = min(args.lora_r, 8)
        args.batch_pairs = min(args.batch_pairs, 2)
        args.grad_accum = 1
        args.eval_bs = min(args.eval_bs, 4)

    rank, world, local = init_dist()
    device = torch.device(f"cuda:{local}" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    out_dir = V.RUNS / (f"{args.run_name}_smoke" if args.smoke and not args.run_name.endswith("smoke") else args.run_name)
    if rank == 0:
        out_dir.mkdir(parents=True, exist_ok=True)
        print(f"[step1] out={out_dir} world={world} device={device} model={args.model_path}", flush=True)
    barrier()

    from .sigma import load_model
    model, tok = load_model(args.model_path, device)
    pad_id = model.config.pad_token_id if model.config.pad_token_id is not None else 0
    with torch.no_grad():
        g0, g1 = model.gamma_bounds()
        grid = model._log_snr_gamma_grid(C2.STEPS, g0, g1, device)

    base_info = json.load(open(args.d2_dir / "baseline.json", encoding="utf-8"))
    blocks = [2, 4, 6, 9, 13, 19]
    data = build_datasets(
        args.d2_dir, args.vac_dir, args.d3_dir, tok, base_info["add_bos"],
        C2.BLOCK, blocks, args.max_seq_len,
        mc_upsample=args.mc_upsample, max_bin_pairs_per_group=args.max_bin_pairs, seed=args.seed,
    )
    if rank == 0:
        print(f"[step1] data stats: {data['stats']}", flush=True)

    # Parity check: reference encoder output before attaching LoRA
    parity_diff = 0.0
    if rank == 0:
        test_ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]], dtype=torch.long, device=device)
        test_kv = torch.ones_like(test_ids, dtype=torch.bool)
        q = torch.arange(test_ids.shape[1], device=device)
        m = (q[None, :, None] >= q[None, None, :])
        with torch.no_grad():
            ref_h = model.encoder(model.encoder.embed_tokens(test_ids), position_ids=q[None],
                                  storage_positions=q, attn_mask=m.unsqueeze(1), cache=None, cache_mode=None).float()

    args.start_layer = min(max(0, args.start_layer), max(0, len(model.encoder.layers) - 1))
    ebm = SigmaEBM(
        model, r=args.lora_r, alpha=args.lora_alpha, dropout=args.lora_dropout,
        start_layer=args.start_layer, block=C2.BLOCK, with_latent=False, grad_ckpt=args.grad_ckpt,
    )
    if rank == 0:
        with torch.no_grad(), lora_disabled(model.encoder):
            got_h = model.encoder(model.encoder.embed_tokens(test_ids), position_ids=q[None],
                                  storage_positions=q, attn_mask=m.unsqueeze(1), cache=None, cache_mode=None).float()
        parity_diff = float((ref_h - got_h).abs().max().item())
        assert parity_diff == 0.0, f"LoRA disabled parity broken: {parity_diff}"

    trainable_clean_m = ebm.num_trainable_params() / 1e6
    wanted = [s.strip() for s in args.stages.split(",") if s.strip()]
    stages_res = {}

    if "clean_mc" in wanted:
        ebm.reset_trainable()
        stages_res["clean_mc"] = train_stage(
            "clean_mc", "clean", ebm, data["train_mc_pairs"], data, grid, pad_id,
            args, device, rank, world, out_dir,
        )

    if "clean_all" in wanted:
        ebm.reset_trainable()
        stages_res["clean_all"] = train_stage(
            "clean_all", "clean", ebm, data["train_all_pairs"], data, grid, pad_id,
            args, device, rank, world, out_dir,
        )

    trainable_latent_m = trainable_clean_m
    if "latent_all" in wanted:
        # Warm-start from the better clean checkpoint if available
        best_clean_name = None
        best_clean_auc = -1.0
        for cname in ("clean_all", "clean_mc"):
            if cname in stages_res:
                a = stages_res[cname]["best"]["branching"]["pair_auc"]
            elif (out_dir / f"{cname}.pt").exists():
                ck_prev = torch.load(out_dir / f"{cname}.pt", map_location="cpu")
                a = ck_prev.get("metrics", {}).get("branching", {}).get("pair_auc", float("nan"))
            else:
                continue
            if a == a and a > best_clean_auc:
                best_clean_auc = a
                best_clean_name = cname
        ebm.ensure_latent()
        trainable_latent_m = ebm.num_trainable_params() / 1e6
        if best_clean_name and (out_dir / f"{best_clean_name}.pt").exists():
            ck = torch.load(out_dir / f"{best_clean_name}.pt", map_location="cpu")
            ebm.load_trainable_state_dict(ck["state"], strict=False)
            if rank == 0:
                print(f"[latent_all] warm-started from {best_clean_name} (pair_AUC={best_clean_auc:.3f})", flush=True)
        stages_res["latent_all"] = train_stage(
            "latent_all", "latent", ebm, data["train_all_pairs"], data, grid, pad_id,
            args, device, rank, world, out_dir, snap_pairs=data["train_snap_pairs"],
        )

    if rank == 0:
        res = {
            "run_name": out_dir.name,
            "world": world,
            "model_path": args.model_path,
            "parity_diff": parity_diff,
            "trainable_clean_m": trainable_clean_m,
            "trainable_latent_m": trainable_latent_m,
            "cfg": {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()},
            "data_stats": data["stats"],
            "stages": stages_res,
        }
        jdump(res["cfg"], out_dir / "config.json")
        jdump(res, out_dir / "metrics.json")
        write_report(out_dir, res)
        print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"), flush=True)

    barrier()
    if dist.is_available() and dist.is_initialized():
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
