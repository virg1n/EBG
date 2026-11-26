"""Value head over Day-2 snapshots: data loading, model, training, offline metrics.

    python -m ebcdlm.head train      train variants a/b/c on runs/<D2_RUN> -> heads/*.pt, heads/metrics.json

Snapshot = one (trajectory, block, step) state: per token of the 32-token block
  h   PCA-projected last hidden states of the conditional pass (stop-grad context features)
  eh  clean-embedding estimate after CFG and score temperature (what guidance will move)
  z   the noisy latent, xsc/xg are stored too (self-cond input, guided estimate before temperature)
Target: the trajectory's final reward. All K samples of a prompt are snapshotted at the same
(block, step), so a group (prompt, block) compares states that differ only in the trajectory.

Variants: (a) BCE; (b) BCE + within-group pairwise ranking; (c) as (b) without h.
Main metric: within-prompt AUC (pairs of the same group with different rewards). Overall AUC is
mostly prompt difficulty, which has zero gradient with respect to the latents.
"""
from __future__ import annotations

import json
import math
import time
import zlib
from pathlib import Path

import numpy as np

BLOCK_BINS = [("0", 0, 0), ("1-2", 1, 2), ("3-9", 3, 9), ("10-27", 10, 27), ("28+", 28, 10 ** 6)]
STEP_BINS = [("0-7 (noisy)", 0, 7), ("8-15", 8, 15), ("16-23", 16, 23), ("24-31 (clean)", 24, 31)]
MID = (3, 27)                                    # "middle of the trajectory" for Gate 2


# ------------------------------------------------------------------ shards
def _gens(run_dir):
    out = {}
    for f in sorted((Path(run_dir) / "gen").glob("G.*.jsonl")):
        with open(f, encoding="utf-8") as h:
            for line in h:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out.setdefault(r["key"], r)
    return out


def _rewards(run_dir):
    out = {}
    p = Path(run_dir) / "rewards.jsonl"
    if p.exists():
        for line in open(p, encoding="utf-8"):
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except json.JSONDecodeError:
                pass
    return out


def _shards(run_dir):
    d = Path(run_dir) / "snap"
    return sorted(p for p in d.iterdir() if p.is_dir() and not p.name.endswith(".tmp")) if d.exists() else []


def scan(run_dir):
    """Consistency of shards vs trajectories. A trajectory owns the snapshots of the shard its record
    names; entries elsewhere (a kill between shard and jsonl writes, then a regeneration) are orphans."""
    gens = _gens(run_dir)
    shards = {p.name: p for p in _shards(run_dir)}
    missing = sum(1 for g in gens.values() if g.get("shard") and g["shard"] not in shards)
    n = orphans = dup = 0
    seen = set()
    per_blk = {}
    for name, p in shards.items():
        keys = np.load(p / "key.npy")
        blks = np.load(p / "blk.npy")
        for k, b in zip(keys.tolist(), blks.tolist()):
            n += 1
            g = gens.get(k)
            if g is None or g.get("shard") != name:
                orphans += 1
                continue
            if (k, b) in seen:
                dup += 1
            seen.add((k, b))
            per_blk[b] = per_blk.get(b, 0) + 1
    gb = sum(f.stat().st_size for p in shards.values() for f in p.iterdir()) / 1e9
    return {"shards": len(shards), "snapshots": n, "owned": len(seen), "orphans": orphans, "dup": dup,
            "missing_shards": missing, "gb": gb, "per_block": dict(sorted(per_blk.items()))}


def load(run_dir, use_h=True, keys=None):
    """Arrays for every owned snapshot of a graded trajectory (only `keys`, if given)."""
    gens, rew = _gens(run_dir), _rewards(run_dir)
    if keys is not None:
        gens = {k: g for k, g in gens.items() if k in keys}
    cols = {k: [] for k in ("x", "step", "blk", "y", "uid", "key")}
    seen = set()
    for p in _shards(run_dir):
        keys = np.load(p / "key.npy").tolist()
        blks = np.load(p / "blk.npy")
        keep = []
        for i, (k, b) in enumerate(zip(keys, blks.tolist())):
            g = gens.get(k)
            if g is None or g.get("shard") != p.name or k not in rew or (k, b) in seen:
                continue
            seen.add((k, b))
            keep.append(i)
        if not keep:
            continue
        keep = np.array(keep)
        parts = []
        if use_h and (p / "h.npy").exists():
            parts.append(np.load(p / "h.npy")[keep])
        parts += [np.load(p / "eh.npy")[keep], np.load(p / "z.npy")[keep]]
        cols["x"].append(np.concatenate(parts, axis=-1).astype(np.float16))
        cols["step"].append(np.load(p / "step.npy")[keep].astype(np.int64))
        cols["blk"].append(blks[keep].astype(np.int64))
        cols["y"].append(np.array([rew[keys[i]]["reward"] for i in keep], dtype=np.float32))
        cols["uid"] += [gens[keys[i]]["uid"] for i in keep]
        cols["key"] += [keys[i] for i in keep]
    if not cols["x"]:
        return None
    out = {k: (np.concatenate(v) if k in ("x", "step", "blk", "y") else np.array(v)) for k, v in cols.items()}
    return out


# ------------------------------------------------------------------ metrics
def auc(y, s):
    y, s = np.asarray(y), np.asarray(s, dtype=np.float64)
    npos, nneg = int(y.sum()), int(len(y) - y.sum())
    if npos == 0 or nneg == 0:
        return float("nan")
    _, inv, cnt = np.unique(s, return_inverse=True, return_counts=True)
    starts = np.cumsum(cnt) - cnt
    ranks = (starts + (cnt + 1) / 2.0)[inv]                  # average ranks, 1-based
    return float((ranks[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg))


def within_auc(y, s, groups, mask=None):
    """Pooled pairwise accuracy over (positive, negative) pairs of the same group (ties = 1/2)."""
    y, s = np.asarray(y), np.asarray(s)
    idx = np.arange(len(y)) if mask is None else np.nonzero(mask)[0]
    by = {}
    for i in idx:
        by.setdefault(groups[i], []).append(i)
    num = den = 0.0
    ng = 0
    for ii in by.values():
        ii = np.array(ii)
        pos, neg = s[ii][y[ii] == 1], s[ii][y[ii] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        ng += 1
        d = pos[:, None] - neg[None, :]
        num += (d > 0).sum() + 0.5 * (d == 0).sum()
        den += d.size
    return (num / den if den else float("nan")), int(den), ng


def ece(y, p, bins=10):
    y, p = np.asarray(y), np.asarray(p)
    e = 0.0
    for b in range(bins):
        m = (p >= b / bins) & (p < (b + 1) / bins if b < bins - 1 else p <= 1)
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def metrics(y, s, blk, step, groups, uid):
    p = 1 / (1 + np.exp(-s))
    w_all, pairs, ng = within_auc(y, s, groups)
    mid = (blk >= MID[0]) & (blk <= MID[1])
    w_mid, pairs_mid, _ = within_auc(y, s, groups, mid)
    out = {"n": int(len(y)), "acc": float(y.mean()), "auc": auc(y, s), "within": w_all, "within_pairs": pairs,
           "mixed_groups": ng, "within_mid": w_mid, "within_mid_pairs": pairs_mid, "ece": ece(y, p),
           "by_block": {}, "by_step": {}}
    for name, lo, hi in BLOCK_BINS:
        m = (blk >= lo) & (blk <= hi)
        if m.any():
            w, n, _ = within_auc(y, s, groups, m)
            out["by_block"][name] = {"n": int(m.sum()), "auc": auc(y[m], s[m]), "within": w, "pairs": n}
    for name, lo, hi in STEP_BINS:
        m = (step >= lo) & (step <= hi)
        if m.any():
            w, n, _ = within_auc(y, s, groups, m)
            out["by_step"][name] = {"n": int(m.sum()), "auc": auc(y[m], s[m]), "within": w, "pairs": n}
    return out


def loo_difficulty_auc(y, uid, key):
    """Reference: overall AUC of 'mean reward of the OTHER samples of this prompt' (difficulty only)."""
    tr = {}
    for k, u, r in zip(key, uid, y):
        tr.setdefault(u, {})[k] = r
    s = []
    for k, u in zip(key, uid):
        others = [v for kk, v in tr[u].items() if kk != k]
        s.append(sum(others) / len(others) if others else 0.5)
    return auc(y, np.array(s))


# ------------------------------------------------------------------ model
def build_head(d_in, d=256, layers=2, heads=4, steps=32, max_blk=64, block=32):
    import torch
    from torch import nn

    class ValueHead(nn.Module):
        def __init__(self):
            super().__init__()
            self.cfg = {"d_in": d_in, "d": d, "layers": layers, "heads": heads, "steps": steps,
                        "max_blk": max_blk, "block": block}
            self.register_buffer("mu", torch.zeros(d_in))
            self.register_buffer("sd", torch.ones(d_in))
            self.inp = nn.Linear(d_in, d)
            self.pos = nn.Parameter(torch.zeros(block, d))
            self.step_emb = nn.Embedding(steps, d)
            self.blk_emb = nn.Embedding(max_blk, d)
            layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
            self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
            self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

        def forward(self, x, step, blk):
            """x [B, 32, d_in] raw features -> logit of P(correct)."""
            x = (x - self.mu) / self.sd
            h = self.inp(x) + self.pos + self.step_emb(step)[:, None] + self.blk_emb(blk.clamp(max=self.cfg["max_blk"] - 1))[:, None]
            return self.out(self.enc(h).mean(1)).squeeze(-1)

    return ValueHead()


def _split(uids, frac, seed=0):
    return np.array([(zlib.crc32(f"{seed}|{u}".encode()) % 10000) < frac * 10000 for u in uids])


def train_variant(data, variant, cfg, device, log=print):
    import torch
    import torch.nn.functional as F
    use_h = variant in ("a", "b")
    rank_w = cfg["rank_w"] if variant in ("b", "c") else 0.0
    x_all = data["x"] if use_h else data["x"][..., -2 * data["ed"]:]
    val = data["val"]
    tr_idx, va_idx = np.nonzero(~val)[0], np.nonzero(val)[0]
    groups = np.array([f"{u}|{b}" for u, b in zip(data["uid"], data["blk"])])
    torch.manual_seed(cfg["seed"])
    model = build_head(x_all.shape[-1], d=cfg["d"], layers=cfg["layers"], steps=cfg["steps"]).to(device)
    sub = tr_idx if len(tr_idx) <= 20000 else np.sort(np.random.default_rng(cfg["seed"]).choice(tr_idx, 20000, replace=False))
    xt = torch.from_numpy(x_all[sub].astype(np.float32)).reshape(-1, x_all.shape[-1])
    model.mu.copy_(xt.mean(0).to(device))
    model.sd.copy_(xt.std(0).clamp(min=1e-4).to(device))
    del xt
    X = torch.from_numpy(x_all).to(device)                     # fp16 on the GPU
    STEP = torch.from_numpy(data["step"]).to(device)
    BLK = torch.from_numpy(data["blk"]).to(device)
    Y = torch.from_numpy(data["y"]).to(device)
    gtr = {}
    for i in tr_idx:
        gtr.setdefault(groups[i], []).append(i)
    glist = list(gtr.values())
    steps_per_epoch = max(1, math.ceil(len(glist) / cfg["groups"]))
    total = steps_per_epoch * cfg["epochs"]
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["lr"], weight_decay=0.01)
    warm = max(1, min(100, total // 10))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / max(1, total)))))
    rng = np.random.default_rng(cfg["seed"])
    hist = []
    step_i = 0
    for ep in range(cfg["epochs"]):
        model.train()
        order = rng.permutation(len(glist))
        t0, tl, tr_n = time.time(), 0.0, 0
        for st in range(steps_per_epoch):
            gs = [glist[g] for g in order[st * cfg["groups"]:(st + 1) * cfg["groups"]]]
            if not gs:
                continue
            idx = torch.tensor(np.concatenate(gs), device=device)
            gid = torch.cat([torch.full((len(g),), n, device=device) for n, g in enumerate(gs)])
            s = model(X[idx].float(), STEP[idx], BLK[idx])
            y = Y[idx]
            loss = F.binary_cross_entropy_with_logits(s, y)
            if rank_w > 0:
                m = (gid[:, None] == gid[None, :]) & (y[:, None] > 0.5) & (y[None, :] < 0.5)
                if m.any():
                    loss = loss + rank_w * F.softplus(-(s[:, None] - s[None, :]))[m].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            step_i += 1
            tl += loss.item()
            tr_n += 1
        sv = predict(model, X, STEP, BLK, va_idx, device)
        m = metrics(data["y"][va_idx], sv, data["blk"][va_idx], data["step"][va_idx], groups[va_idx], data["uid"][va_idx])
        m.update(epoch=ep + 1, train_loss=tl / max(1, tr_n), secs=time.time() - t0)
        hist.append(m)
        log(f"[{variant}] epoch {ep + 1}: loss {m['train_loss']:.4f} | val auc {m['auc']:.3f} within {m['within']:.3f} "
            f"within-mid {m['within_mid']:.3f} ece {m['ece']:.3f} ({m['secs']:.0f}s)")
    return model, hist


def predict(model, X, STEP, BLK, idx, device, bs=2048):
    import torch
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(idx), bs):
            j = torch.tensor(idx[i:i + bs], device=device)
            out.append(model(X[j].float(), STEP[j], BLK[j]).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def train_all():
    import torch
    from . import cfg2 as C2
    run_dir = C2.RUN_DIR
    out_dir = run_dir / "heads"
    out_dir.mkdir(exist_ok=True)

    def log(*a):
        print(time.strftime("%H:%M:%S"), *a, flush=True)

    t0 = time.time()
    for f in out_dir.glob("*"):          # a failed run must not leave the previous heads looking current
        f.unlink()
    from .day2 import expected_keys
    keys = expected_keys()
    data = load(run_dir, use_h=True, keys=keys)
    if data is None:
        raise SystemExit("no graded snapshots to train on")
    proj = torch.load(run_dir / "proj.pt") if (run_dir / "proj.pt").exists() else None
    data["ed"] = 16
    data["val"] = _split(data["uid"], C2.VAL_FRAC, C2.SEED)
    blocks = sorted(set(data["blk"].tolist()))
    assert set(blocks) <= set(C2.SNAP_BLOCKS), (blocks, C2.SNAP_BLOCKS)
    log(f"loaded {len(data['y'])} snapshots of {len(set(data['key'].tolist()))} trajectories, "
        f"{len(set(data['uid'].tolist()))} prompts in {time.time() - t0:.0f}s; features {data['x'].shape[-1]}; "
        f"val prompts {len(set(data['uid'][data['val']].tolist()))}")
    va = data["val"]
    cfg = {"d": C2.HEAD_D, "layers": C2.HEAD_LAYERS, "epochs": C2.HEAD_EPOCHS, "lr": C2.HEAD_LR,
           "groups": C2.HEAD_GROUPS, "rank_w": C2.RANK_W, "seed": C2.SEED, "steps": C2.STEPS}
    device = "cuda" if (C2.DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
    res = {"cfg": cfg, "n": int(len(data["y"])), "n_val": int(va.sum()),
           "prompts": len(set(data["uid"].tolist())), "val_prompts": len(set(data["uid"][va].tolist())),
           "loo_difficulty_auc_val": loo_difficulty_auc(data["y"][va], data["uid"][va], data["key"][va]),
           "pca_var": (proj or {}).get("var_ratio"), "variants": {}}
    for v in ("a", "b", "c"):
        model, hist = train_variant(data, v, cfg, device, log)
        torch.save({"state": model.state_dict(), "cfg": model.cfg, "variant": v, "uses_h": v in ("a", "b"),
                    "features": ("h", "eh", "z") if v in ("a", "b") else ("eh", "z")}, out_dir / f"{v}.pt")
        res["variants"][v] = hist
        json.dump(res, open(out_dir / "metrics.json", "w"), indent=1)
    log(f"heads trained in {(time.time() - t0) / 60:.1f} min -> {out_dir}")


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "train":
        train_all()
    else:
        raise SystemExit(__doc__)
