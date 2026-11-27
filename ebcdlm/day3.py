"""Day 3: why did Gate 2 fail? Diagnostics on the Day-2 data (see cfg3.py for the three phases).

    python -m ebcdlm.day3 run       select -> LP (CPU) -> FH (GPU, minutes) -> BR (GPU, hours) -> report
    python -m ebcdlm.day3 report    rebuild runs/day3/report.md from what exists

Everything is resumable; `touch runs/day3/STOP` ends the branching phase gracefully (live rows finish,
then the analysis runs on what exists).
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

from . import cfg2 as C2
from . import cfg3 as C3
from . import data as D
from .day1 import _find_gpus, encode, log, noise_seed
from .head import BLOCK_BINS, _gens, _rewards, _shards, _split, auc

LOGS = C3.RUN_DIR / "logs"
STOP = C3.RUN_DIR / "STOP"
BR_GEN = C3.RUN_DIR / "br"
BR_REW = C3.RUN_DIR / "br_rewards.jsonl"
FH_DIR = C3.RUN_DIR / "fh"


def _dump(obj, name):
    json.dump(obj, open(C3.RUN_DIR / name, "w", encoding="utf-8"), indent=1, default=float)


def _load(name, default=None):
    p = C3.RUN_DIR / name
    return json.load(open(p, encoding="utf-8")) if p.exists() else default


def status(txt):
    (C3.RUN_DIR / "STATUS.md").write_text(f"# STATUS {C3.RUN_NAME}\n\nupdated {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{txt}\n",
                                          encoding="utf-8")
    log(txt)


# ------------------------------------------------------------------ Day-2 data
def baseline():
    return json.load(open(C3.D2_DIR / "baseline.json", encoding="utf-8"))


def d2_data():
    """Every owned snapshot of a graded Day-2 trajectory of the Day-2 config, token-level arrays (fp16)."""
    from .day2 import expected_keys
    want = expected_keys(baseline())
    gens = {k: g for k, g in _gens(C3.D2_DIR).items() if k in want}
    rew = _rewards(C3.D2_DIR)
    cols = {k: [] for k in ("key", "blk", "step", "h", "eh", "z", "xg", "xsc")}
    seen = set()
    for p in _shards(C3.D2_DIR):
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
        cols["key"] += [keys[i] for i in keep]
        cols["blk"].append(blks[keep].astype(np.int64))
        cols["step"].append(np.load(p / "step.npy")[keep].astype(np.int64))
        for n in ("h", "eh", "z", "xg", "xsc"):
            cols[n].append(np.load(p / f"{n}.npy")[keep])
    if not cols["key"]:
        raise SystemExit(f"no graded snapshots in {C3.D2_DIR}")
    out = {k: (np.concatenate(v) if k != "key" else np.array(v)) for k, v in cols.items()}
    out["uid"] = np.array([gens[k]["uid"] for k in out["key"].tolist()])
    out["y"] = np.array([rew[k]["reward"] for k in out["key"].tolist()], dtype=np.float32)
    out["val"] = _split(out["uid"], C2.VAL_FRAC, C2.SEED)                 # the Day-2 head split
    out["group"] = np.array([f"{u}|{b}" for u, b in zip(out["uid"].tolist(), out["blk"].tolist())])
    return out, gens, rew


def pooled(a):
    """[n, 32, d] -> [n, 2d] float32: mean and std over the block's tokens."""
    a = a.astype(np.float32)
    return np.concatenate([a.mean(1), a.std(1)], axis=1)


# ------------------------------------------------------------------ within-prompt AUC with prompt bootstrap
def within_counts(y, s, groups, uids, mask=None):
    """Per prompt: (correctly ordered pos/neg pairs, pairs) summed over its groups."""
    idx = np.arange(len(y)) if mask is None else np.nonzero(mask)[0]
    by = {}
    for i in idx:
        by.setdefault(groups[i], []).append(i)
    per = {}
    for ii in by.values():
        ii = np.asarray(ii)
        pos, neg = s[ii][y[ii] == 1], s[ii][y[ii] == 0]
        if len(pos) == 0 or len(neg) == 0:
            continue
        d = pos[:, None] - neg[None, :]
        u = uids[ii[0]]
        a = per.setdefault(u, [0.0, 0.0])
        a[0] += float((d > 0).sum() + 0.5 * (d == 0).sum())
        a[1] += float(d.size)
    return per


def boot_ratio(per, n_boot, seed=0):
    vals = list(per.values())
    if not vals:
        return float("nan"), float("nan"), float("nan"), 0, 0
    num, den = sum(v[0] for v in vals), sum(v[1] for v in vals)
    rng = random.Random(seed)
    ms = []
    for _ in range(n_boot):
        a = b = 0.0
        for _ in range(len(vals)):
            v = vals[rng.randrange(len(vals))]
            a += v[0]
            b += v[1]
        ms.append(a / b if b else float("nan"))
    ms.sort()
    return num / den, ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot) - 1], int(den), len(vals)


def within_table(y, s, groups, uids, blk, n_boot):
    """Overall, blocks 3-27, and per block bin: (auc, lo, hi, pairs, prompts)."""
    out = {"all": boot_ratio(within_counts(y, s, groups, uids), n_boot),
           "mid": boot_ratio(within_counts(y, s, groups, uids, (blk >= 3) & (blk <= 27)), n_boot)}
    for name, lo, hi in BLOCK_BINS:
        m = (blk >= lo) & (blk <= hi)
        if m.any():
            out[name] = boot_ratio(within_counts(y, s, groups, uids, m), n_boot)
    return out


# ------------------------------------------------------------------ prompt-centred ridge probe
def _centre(X, y, groups):
    _, inv = np.unique(groups, return_inverse=True)
    n = np.bincount(inv).astype(np.float64)
    Xs = np.zeros((len(n), X.shape[1]))
    np.add.at(Xs, inv, X)
    ys = np.bincount(inv, weights=y)
    return X - (Xs / n[:, None])[inv], y - (ys / n)[inv]


def _mixed(y, groups):
    _, inv = np.unique(groups, return_inverse=True)
    s = np.bincount(inv, weights=y)
    n = np.bincount(inv)
    return ((s > 0) & (s < n))[inv]


def ridge_probe(X, y, groups, uids, val, lambdas, folds, seed=0):
    """Ridge on prompt-centred, standardised features and targets of mixed groups (difficulty removed).
    lambda by `folds`-fold CV over training prompts (within-prompt AUC). Returns scores for every row."""
    X = X.astype(np.float64)
    tr = (~val) & _mixed(y, groups)
    mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6
    Z = (X - mu) / sd
    Xc, yc = _centre(Z[tr], y[tr], groups[tr])
    fold = np.array([zlib.crc32(f"{seed}|{u}".encode()) % folds for u in uids[tr]])

    def fit(A, b, n, lam):
        return np.linalg.solve(A / n + lam * np.eye(A.shape[0]), b / n)

    Ztr = Z[tr]
    gram = {}
    for f in range(folds):
        a = fold != f
        if a.any() and (fold == f).any():
            gram[f] = (Xc[a].T @ Xc[a], Xc[a].T @ yc[a], int(a.sum()))
    cv = {}
    for lam in lambdas:
        per = {}
        for f, (A, b, n) in gram.items():
            v = fold == f
            s = Ztr[v] @ fit(A, b, n, lam)
            per.update(within_counts(y[tr][v], s, groups[tr][v], uids[tr][v]))
        num, den = sum(p[0] for p in per.values()), sum(p[1] for p in per.values())
        cv[lam] = num / den if den else float("nan")
    lam = max(cv, key=lambda k: (cv[k] if cv[k] == cv[k] else -1))
    w = fit(Xc.T @ Xc, Xc.T @ yc, len(yc), lam)
    return Z @ w, {"lambda": lam, "cv": cv, "n_train": int(tr.sum())}


# ------------------------------------------------------------------ phase LP
def head_scores(dd, rows, variant, device="cpu"):
    import torch
    from .head import build_head
    p = C3.D2_DIR / "heads" / f"{variant}.pt"
    if not p.exists():
        return None
    ck = torch.load(p, map_location="cpu")
    c = ck["cfg"]
    m = build_head(c["d_in"], d=c["d"], layers=c["layers"], heads=c["heads"], steps=c["steps"],
                   max_blk=c["max_blk"], block=c["block"])
    m.load_state_dict(ck["state"])
    m.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(rows), 1024):
            r = rows[i:i + 1024]
            parts = ([dd["h"][r]] if ck["uses_h"] else []) + [dd["eh"][r], dd["z"][r]]
            x = torch.from_numpy(np.concatenate(parts, axis=-1).astype(np.float32))
            out.append(m(x, torch.from_numpy(dd["step"][r]), torch.from_numpy(dd["blk"][r])).numpy())
    return np.concatenate(out)


def run_lp(dd):
    res = _load("lp.json")
    if res:
        return res
    t0 = time.time()
    y, g, u, blk, val = dd["y"], dd["group"], dd["uid"], dd["blk"], dd["val"]
    feats = {"h (PCA-128), mean+std": pooled(dd["h"]),
             "latents eh, z, xg, xsc, mean+std": np.concatenate([pooled(dd[k]) for k in ("eh", "z", "xg", "xsc")], 1)}
    feats["all of the above"] = np.concatenate(list(feats.values()), 1)
    res = {"n": int(len(y)), "n_val": int(val.sum()), "probes": {}, "heads": {}}
    for name, X in feats.items():
        s, info = ridge_probe(X, y, g, u, val, C3.LP_LAMBDAS, C3.LP_FOLDS, C3.SEED)
        res["probes"][name] = dict(info, dim=int(X.shape[1]),
                                   val=within_table(y[val], s[val], g[val], u[val], blk[val], C3.N_BOOT))
        log(f"LP {name}: within mid {res['probes'][name]['val']['mid'][:3]}")
    vrows = np.nonzero(val)[0]
    for v in ("a", "b", "c"):
        s = head_scores(dd, vrows, v)
        if s is not None:
            res["heads"][v] = within_table(y[vrows], s, g[vrows], u[vrows], blk[vrows], C3.N_BOOT)
            res["heads"][v]["overall_auc"] = auc(y[vrows], s)
    res["secs"] = time.time() - t0
    _dump(res, "lp.json")
    return res


# ------------------------------------------------------------------ selection (branching items + FH subset)
def select(dd, gens, rew):
    sel = _load("selection.json")
    if sel:
        return sel
    by = {}
    for k, g in gens.items():
        if k in rew:
            by.setdefault(g["uid"], []).append(k)
    full = {u: ks for u, ks in by.items() if len(ks) >= C2.K}
    mixed = {u: ks for u, ks in full.items() if 0 < sum(rew[k]["reward"] for k in ks) < len(ks)}
    val = set(dd["uid"][dd["val"]].tolist())
    items = []
    for b in C3.BR_BLOCKS:
        rng = random.Random(f"{C3.SEED}|{b}")
        cand = []
        for u in sorted(mixed):
            pos = [k for k in mixed[u] if rew[k]["reward"] == 1 and gens[k]["blocks"] > b]
            neg = [k for k in mixed[u] if rew[k]["reward"] == 0 and gens[k]["blocks"] > b]
            if pos and neg:
                cand.append((u, pos, neg))
        rng.shuffle(cand)
        cand.sort(key=lambda c: c[0] not in val)                     # held-out prompts first
        for u, pos, neg in cand[:C3.BR_PROMPTS]:
            for kk, lab in ((rng.choice(sorted(pos)), 1), (rng.choice(sorted(neg)), 0)):
                items.append({"item": len(items), "uid": u, "blk": b, "key": kk, "label": lab, "val": u in val,
                              "pass_k": sum(rew[k]["reward"] for k in mixed[u]) / len(mixed[u])})
    # FH subset: held-out snapshots of mixed groups, a training sample of mixed groups, the branch snapshots
    mix = _mixed(dd["y"], dd["group"])
    vrows = np.nonzero(dd["val"] & mix)[0]
    trows = np.nonzero(~dd["val"] & mix)[0]
    rng = np.random.default_rng(C3.SEED)
    if len(trows) > C3.FH_TRAIN:                         # whole groups, so centring still works
        grp = np.unique(dd["group"][trows])
        rng.shuffle(grp)
        keep, n = set(), 0
        size = {gg: c for gg, c in zip(*np.unique(dd["group"][trows], return_counts=True))}
        for gg in grp:
            if n >= C3.FH_TRAIN:
                break
            keep.add(gg)
            n += size[gg]
        trows = trows[np.isin(dd["group"][trows], list(keep))]
    pos = {(k, b): i for i, (k, b) in enumerate(zip(dd["key"].tolist(), dd["blk"].tolist()))}
    brows = [pos[(it["key"], it["blk"])] for it in items if (it["key"], it["blk"]) in pos]
    fh = sorted(set(vrows.tolist()) | set(trows.tolist()) | set(brows))
    sel = {"items": items, "fh_keys": [[dd["key"][i], int(dd["blk"][i])] for i in fh],
           "n_mixed_prompts": len(mixed), "n_full_prompts": len(full)}
    _dump(sel, "selection.json")
    return sel


def _rows_of(dd, pairs):
    pos = {(k, b): i for i, (k, b) in enumerate(zip(dd["key"].tolist(), dd["blk"].tolist()))}
    return np.array([pos[(k, b)] for k, b in pairs if (k, b) in pos], dtype=np.int64)


# ------------------------------------------------------------------ GPU workers
_GPUS = None


def gpus():
    global _GPUS
    if _GPUS is None:
        _GPUS = _find_gpus()
    return _GPUS


def spawn(phase, spec, n):
    spec_file = C3.RUN_DIR / f"spec_{phase}.json"
    json.dump(spec, open(spec_file, "w", encoding="utf-8"))
    procs = []
    for r, g in enumerate(gpus()[:n]):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(LOGS / f"{phase}.rank{r}.log", "a")
        procs.append((subprocess.Popen([sys.executable, "-m", "ebcdlm.day3", f"worker-{phase}", str(spec_file), str(r), str(n)],
                                       cwd=str(C3.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
    return procs


def wait(procs, poll=None, every=60):
    last = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(5)
        if poll is not None and time.time() - last > every:
            last = time.time()
            poll()
    for _, lf in procs:
        lf.close()
    return [p.returncode for p, _ in procs]


class _Feat:
    """Recomputes, for a snapshot (prompt + first b committed blocks, z_t, self-cond input, step), the
    clean-prefix encoder states and the conditional-pass hidden states / guided estimate."""

    def __init__(self, model, tok, w):
        from .sigma import BlockSampler
        self.s = BlockSampler(model, tok, steps=C3.STEPS, block=C3.BLOCK, sampler=C3.SAMPLER, schedule=C3.SCHEDULE)
        self.model, self.w = model, float(w)
        self._want, self._h = False, None
        self._hook = model.encoder.register_forward_hook(self._grab, with_kwargs=True)

    def _grab(self, module, args, kwargs, out):
        if self._want and kwargs.get("cache_mode") == "read":
            self._h = out

    def batch(self, ids_list, z, xsc, step):
        import torch
        from importlib import import_module
        model, dev = self.model, self.s.device
        mod = import_module(type(model).__module__)
        b, L = len(ids_list), max(len(p) for p in ids_list)
        ids = torch.full((b, L), self.s.pad_id, dtype=torch.long, device=dev)
        kv = torch.zeros(b, L, dtype=torch.bool, device=dev)
        for i, p in enumerate(ids_list):
            ids[i, L - len(p):] = torch.tensor(p, dtype=torch.long, device=dev)
            kv[i, L - len(p):] = True
        pos = (kv.long().cumsum(1) - 1).clamp_min(0)
        q = torch.arange(L, device=dev)
        mask = ((q[None, :, None] >= q[None, None, :]) & kv[:, None, :]) | torch.eye(L, dtype=torch.bool, device=dev)[None]
        cache = mod.KVCache(model.config.num_hidden_layers)
        hid = model.encoder(model.encoder.embed_tokens(ids), position_ids=pos, storage_positions=q,
                            attn_mask=mask.unsqueeze(1), cache=cache, cache_mode="write")
        lengths = kv.long().sum(1)
        last = hid[:, -1].float()
        tail = kv[:, -C3.BLOCK:].float()
        blkmean = (hid[:, -C3.BLOCK:].float() * tail[..., None]).sum(1) / tail.sum(1, keepdim=True).clamp(min=1)
        block_pos = lengths[:, None] + torch.arange(C3.BLOCK, device=dev)[None]
        zt = torch.from_numpy(z.astype(np.float64)).to(dev)
        xs = None if step == 0 else torch.from_numpy(xsc.astype(np.float32)).to(dev)
        self._want = True
        try:
            _, xg, _, _ = model._denoise_block(zt, self.s.grid[step:step + 1], cache, kv, block_pos, self.s.E, xs, self.w)
            h = self._h
        finally:
            self._want, self._h = False, None
        return last, blkmean, h, xg


def worker_fh(spec_file, rank, world):
    import torch
    from .sigma import load_model
    spec = json.load(open(spec_file, encoding="utf-8"))
    with np.load(spec["input"]) as z:
        inp = {k: z[k] for k in z.files}              # into memory: npz members are re-read on every access
    rows = json.load(open(spec["rows"], encoding="utf-8"))[rank::world]
    model, tok = load_model(C3.MODEL_PATH, C3.DEVICE)
    proj = torch.load(C3.D2_DIR / "proj.pt")
    pm, pc = proj["mean"].to(model.diffusion_head.weight.device), proj["comp"].to(model.diffusion_head.weight.device)
    f = _Feat(model, tok, spec["w"])
    prompts = {}
    for r in rows:
        if r["uid"] not in prompts:
            prompts[r["uid"]] = encode(tok, r["user"], spec["add_bos"])
    out = {k: [] for k in ("row", "h_mean", "clean_last", "clean_blk", "cos_xg", "cos_h")}
    by_step = {}
    for r in rows:
        by_step.setdefault(r["step"], []).append(r)
    t0, done = time.time(), 0
    with torch.no_grad():
        for step, rs in sorted(by_step.items()):
            rs.sort(key=lambda r: len(prompts[r["uid"]]) + len(r["prefix"]))
            for i in range(0, len(rs), C3.FH_BATCH):
                bt = rs[i:i + C3.FH_BATCH]
                j = np.array([r["i"] for r in bt])
                ids = [prompts[r["uid"]] + r["prefix"] for r in bt]
                last, blkmean, h, xg = f.batch(ids, inp["z"][j], inp["xsc"][j], step)
                xg_ref = torch.from_numpy(inp["xg"][j].astype(np.float32)).to(xg.device)
                cos_xg = torch.nn.functional.cosine_similarity(xg.float(), xg_ref, dim=-1).mean(1)
                hp = (h.float() - pm) @ pc
                h_ref = torch.from_numpy(inp["h"][j].astype(np.float32)).to(hp.device)
                cos_h = torch.nn.functional.cosine_similarity(hp, h_ref, dim=-1).mean(1)
                out["row"].append(j)
                out["h_mean"].append(h.float().mean(1).half().cpu().numpy())
                out["clean_last"].append(last.half().cpu().numpy())
                out["clean_blk"].append(blkmean.half().cpu().numpy())
                out["cos_xg"].append(cos_xg.cpu().numpy())
                out["cos_h"].append(cos_h.cpu().numpy())
                done += len(bt)
            log(f"[rank {rank}] step {step}: {done}/{len(rows)} snapshots, {time.time() - t0:.0f}s")
    np.savez(FH_DIR / f"fh{rank}.npz", **{k: np.concatenate(v) if v else np.zeros(0) for k, v in out.items()})


class _BRWriter:
    def __init__(self, path, decode):
        self.path, self.decode, self.buf, self.n = path, decode, [], 0

    def add(self, o):
        j = o["job"]
        rec = {k: j[k] for k in ("key", "item", "uid", "blk", "m", "gold")}
        rec.update(n_tok=len(o["tokens"]), finished=o["finished"],
                   text=self.decode(j["prefix"] + o["tokens"]))
        self.buf.append(rec)
        if len(self.buf) >= 16:
            self.flush()

    def flush(self):
        if self.buf:
            with open(self.path, "a", encoding="utf-8") as f:
                for r in self.buf:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self.n += len(self.buf)
            self.buf = []


def worker_br(spec_file, rank, world):
    from .sigma import load_model
    from .stream import StreamSampler
    spec = json.load(open(spec_file, encoding="utf-8"))
    jobs = json.load(open(spec["jobs"], encoding="utf-8"))[rank::world]
    model, tok = load_model(C3.MODEL_PATH, C3.DEVICE)
    prompts = {}
    for j in jobs:
        if j["uid"] not in prompts:
            prompts[j["uid"]] = encode(tok, j["user"], spec["add_bos"])
        j["ids"] = prompts[j["uid"]] + j["prefix"]
    smp = StreamSampler(model, tok, steps=C3.STEPS, block=C3.BLOCK, sampler=C3.SAMPLER, schedule=C3.SCHEDULE,
                        guidance=spec["w"], score_temp=spec["tau"], slots=spec["slots"], refill=True,
                        check_finite=True, seed=rank)
    w = _BRWriter(Path(spec["out"]) / f"br{rank}.jsonl", smp.decode)
    deadline = spec["deadline"]
    log(f"[rank {rank}] {len(jobs)} continuations")
    smp.run(jobs, w.add, stop=lambda: time.time() > deadline or STOP.exists())
    w.flush()
    smp.close()
    log(f"[rank {rank}] done: {w.n} continuations, {dict(smp.stats)}")


# ------------------------------------------------------------------ phase FH
def run_fh(dd, sel, base):
    if (FH_DIR / "done.json").exists():
        return
    FH_DIR.mkdir(parents=True, exist_ok=True)
    rows = _rows_of(dd, sel["fh_keys"])
    gens = _gens(C3.D2_DIR)
    recs = []
    for n, i in enumerate(rows.tolist()):
        k, b, u = dd["key"][i], int(dd["blk"][i]), dd["uid"][i]
        recs.append({"i": n, "row": int(i), "uid": u, "step": int(dd["step"][i]),
                     "prefix": gens[k]["tokens"][:C3.BLOCK * b]})
    allrows = {r["uid"]: r for r in D.load("math_train12k")}
    for r in recs:
        r["user"] = D.user_text(allrows[r["uid"]])
    np.savez(FH_DIR / "input.npz", z=dd["z"][rows], xsc=dd["xsc"][rows], xg=dd["xg"][rows], h=dd["h"][rows])
    json.dump(recs, open(FH_DIR / "rows.json", "w", encoding="utf-8"))
    n = len(gpus())
    status(f"phase FH: recomputing features of {len(recs)} snapshots on GPUs {gpus()}")
    t0 = time.time()
    codes = wait(spawn("fh", {"input": str(FH_DIR / "input.npz"), "rows": str(FH_DIR / "rows.json"),
                              "w": base["w"], "add_bos": base["add_bos"]}, n))
    if any(codes):
        raise SystemExit(f"phase FH: workers exited {codes}; see {LOGS}")
    (FH_DIR / "input.npz").unlink()
    _dump({"secs": time.time() - t0, "n": len(recs)}, "fh/done.json")


def fh_features(dd, sel):
    """Recomputed features aligned to the FH subset rows (in the order of selection fh_keys)."""
    rows = _rows_of(dd, sel["fh_keys"])
    parts = [np.load(f) for f in sorted(FH_DIR.glob("fh*.npz"))]
    if not parts:
        return None
    idx = np.concatenate([p["row"] for p in parts])
    order = np.argsort(idx)
    out = {k: np.concatenate([p[k] for p in parts])[order] for k in ("h_mean", "clean_last", "clean_blk", "cos_xg", "cos_h")}
    assert len(idx) == len(rows) and (np.sort(idx) == np.arange(len(rows))).all(), "FH outputs incomplete"
    out["rows"] = rows
    return out


def run_fh_probes(dd, sel):
    res = _load("fh.json")
    if res:
        return res
    fh = fh_features(dd, sel)
    if fh is None:
        return None
    r = fh["rows"]
    y, g, u, blk, val = dd["y"][r], dd["group"][r], dd["uid"][r], dd["blk"][r], dd["val"][r]
    res = {"n": int(len(r)), "n_val": int(val.sum()),
           "align": {"cos_xg": [float(np.percentile(fh["cos_xg"], q)) for q in (1, 50)],
                     "cos_h": [float(np.percentile(fh["cos_h"], q)) for q in (1, 50)]},
           "probes": {}}
    feats = {"stored h PCA-128, mean (control, same rows)": dd["h"][r].astype(np.float32).mean(1),
             "full h 3072, mean over the noisy block": fh["h_mean"],
             "clean prefix: last committed token 3072": fh["clean_last"],
             "clean prefix: mean of the last committed block 3072": fh["clean_blk"]}
    for name, X in feats.items():
        s, info = ridge_probe(X.astype(np.float32), y, g, u, val, C3.LP_LAMBDAS, C3.LP_FOLDS, C3.SEED)
        res["probes"][name] = dict(info, dim=int(X.shape[1]), val=within_table(y[val], s[val], g[val], u[val], blk[val], C3.N_BOOT))
        res["probes"][name]["scores"] = {f"{k}|{b}": float(x) for k, b, x in
                                         zip(dd["key"][r].tolist(), blk.tolist(), s.tolist())}
        log(f"FH {name}: within mid {res['probes'][name]['val']['mid'][:3]}")
    _dump(res, "fh.json")
    return res


# ------------------------------------------------------------------ phase BR
def br_jobs(sel, gens):
    allrows = {r["uid"]: r for r in D.load("math_train12k")}
    jobs = []
    for it in sel["items"]:
        g = gens[it["key"]]
        prefix = g["tokens"][:C3.BLOCK * it["blk"]]
        for m in range(C3.BR_M):
            jobs.append({"key": f"{it['key']}|br{it['blk']}|m{m}", "item": it["item"], "uid": it["uid"], "blk": it["blk"],
                         "m": m, "gold": g["gold"], "seed": noise_seed(f"{it['key']}|br{it['blk']}", m),
                         "maxtok": max(C3.BLOCK, (C3.BR_CAP or C3.MAXTOK) - C3.BLOCK * it["blk"]), "prefix": prefix,
                         "user": D.user_text(allrows[it["uid"]])})
    return jobs


def br_records():
    out = {}
    for f in sorted(BR_GEN.glob("br*.jsonl")) if BR_GEN.exists() else []:
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            out.setdefault(r["key"], r)
    return out


def grade_br():
    from .day2 import require_math_verify, reward_of
    require_math_verify()
    have = {}
    if BR_REW.exists():
        for line in open(BR_REW, encoding="utf-8"):
            try:
                r = json.loads(line)
                have[r["key"]] = r
            except json.JSONDecodeError:
                pass
    new = [r for k, r in br_records().items() if k not in have]
    with open(BR_REW, "a", encoding="utf-8") as f:
        for r in new:
            x = reward_of(r["text"], r["gold"])
            x["key"] = r["key"]
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
            have[r["key"]] = x
    return have


def run_br(sel, base, gens):
    BR_GEN.mkdir(parents=True, exist_ok=True)
    jobs = br_jobs(sel, gens)
    have = set(br_records())
    todo = [j for j in jobs if j["key"] not in have]
    if not todo:
        return "complete"
    if STOP.exists():
        STOP.unlink()
    jf = C3.RUN_DIR / "jobs_br.json"
    json.dump(todo, open(jf, "w", encoding="utf-8"))
    deadline = time.time() + 3600 * C3.BR_HOURS
    n = len(gpus())
    t0, last = time.time(), time.time()

    def poll():
        nonlocal last
        done = len(br_records())
        el = time.time() - t0
        new = done - len(have)
        eta = el / new * (len(jobs) - done) / 3600 if new > 0 else float("nan")
        status(f"phase BR: {done}/{len(jobs)} continuations ({len(sel['items'])} prefixes x M={C3.BR_M}), "
               f"+{new} in {el / 3600:.2f} h, ETA {eta:.1f} h, deadline in {(deadline - time.time()) / 3600:.1f} h")
        if time.time() - last > 60 * C3.REPORT_EVERY_MIN:
            last = time.time()
            try:
                grade_br()
                write_report()
            except Exception as e:      # noqa: BLE001
                log(f"interim report failed: {e!r}")

    status(f"phase BR: {len(todo)} of {len(jobs)} continuations to do on GPUs {gpus()}")
    codes = wait(spawn("br", {"jobs": str(jf), "out": str(BR_GEN), "w": base["w"], "tau": base["tau"],
                              "add_bos": base["add_bos"], "slots": C3.BR_SLOTS, "deadline": deadline}, n),
                 poll, every=20 if C3.SMOKE else 60)
    poll()
    left = [j for j in todo if j["key"] not in br_records()]
    if not left:
        return "complete"
    if STOP.exists() or time.time() > deadline:
        return "STOP file" if STOP.exists() else "deadline"
    raise SystemExit(f"phase BR: workers exited {codes} with {len(left)} continuations left; see {LOGS}")


def br_analysis(sel, dd=None):
    """Per block: V(prefix) of the correct (pos) and wrong (neg) trajectory of each prompt."""
    rew = {}
    if BR_REW.exists():
        for line in open(BR_REW, encoding="utf-8"):
            try:
                r = json.loads(line)
                rew[r["key"]] = r
            except json.JSONDecodeError:
                pass
    recs = br_records()
    vals = {}
    for k, r in recs.items():
        if k in rew:
            vals.setdefault(r["item"], []).append(rew[k]["reward"])
    items = {it["item"]: it for it in sel["items"]}
    lp = _load("fh.json") or {}
    probe_scores = {n: p.get("scores", {}) for n, p in lp.get("probes", {}).items()}
    hs = {}
    if dd is not None:
        brows = _rows_of(dd, [[it["key"], it["blk"]] for it in sel["items"]])
        for v in ("a", "b", "c"):
            s = head_scores(dd, brows, v)
            if s is not None:
                hs[f"Day-2 head ({v})"] = {f"{dd['key'][i]}|{int(dd['blk'][i])}": float(x) for i, x in zip(brows.tolist(), s.tolist())}
    scorers = dict(hs, **probe_scores)
    out = {}
    minm = max(1, C3.BR_M // 2)
    for b in C3.BR_BLOCKS:
        pairs = {}
        for it in items.values():
            if it["blk"] == b and len(vals.get(it["item"], [])) >= minm:
                pairs.setdefault(it["uid"], {})[it["label"]] = it
        pairs = {u: p for u, p in pairs.items() if 0 in p and 1 in p}
        if not pairs:
            continue
        V = {lab: np.array([np.mean(vals[p[lab]["item"]]) for p in pairs.values()]) for lab in (0, 1)}
        pk = np.array([p[1]["pass_k"] for p in pairs.values()])
        dv = V[1] - V[0]
        rng = np.random.default_rng(0)
        bs = [dv[rng.integers(0, len(dv), len(dv))].mean() for _ in range(C3.N_BOOT)]
        var_within = float(np.mean(dv * pk * (1 - pk)))          # Var_within(V) = (E[V|y=1]-E[V|y=0]) p(1-p)
        oracle = float(np.mean((V[1] > V[0]) + 0.5 * (V[1] == V[0])))
        row = {"pairs": len(dv), "V_pos": float(V[1].mean()), "V_neg": float(V[0].mean()), "dV": float(dv.mean()),
               "dV_lo": float(np.percentile(bs, 2.5)), "dV_hi": float(np.percentile(bs, 97.5)),
               "sd_within": float(np.sqrt(max(var_within, 0.0))), "oracle_pair_auc": oracle,
               "pass_k": float(pk.mean()), "scorers": {}}
        for name, sc in scorers.items():
            ok = n = agree = nag = 0.0
            for u, p in pairs.items():
                if not p[1]["val"]:
                    continue                                       # held-out prompts only
                a, c = sc.get(f"{p[1]['key']}|{b}"), sc.get(f"{p[0]['key']}|{b}")
                if a is None or c is None:
                    continue
                n += 1
                ok += (a > c) + 0.5 * (a == c)
                dvv = np.mean(vals[p[1]["item"]]) - np.mean(vals[p[0]["item"]])
                if dvv != 0:
                    nag += 1
                    agree += (np.sign(a - c) == np.sign(dvv))
            if n:
                vpairs = [(np.mean(vals[p[1]["item"]]) > np.mean(vals[p[0]["item"]])) + 0.5 * (
                    np.mean(vals[p[1]["item"]]) == np.mean(vals[p[0]["item"]])) for p in pairs.values() if p[1]["val"]]
                row["scorers"][name] = {"n": int(n), "pair_auc": ok / n, "oracle_same_pairs": float(np.mean(vpairs)),
                                        "sign_agree_with_dV": (agree / nag) if nag else float("nan"), "n_dV": int(nag)}
        out[b] = row
    return out


# ------------------------------------------------------------------ report
def _f(x, nd=3):
    return "—" if x is None or x != x else f"{x:.{nd}f}"


def _ci(t):
    if not t:
        return "—"
    a, lo, hi, pairs, prompts = t
    return f"{_f(a)} [{_f(lo)}, {_f(hi)}] ({prompts} p)"


def write_report(final=False):
    L = [f"# Day 3 report — {C3.RUN_NAME}{' (SMOKE)' if C3.SMOKE else ''}",
         f"\ngenerated {time.strftime('%Y-%m-%d %H:%M:%S')}{'' if final else ' (in progress)'}\n",
         f"Day-2 data: `{C3.D2_DIR}`. Within-prompt AUC = pairs (correct, wrong) of the same prompt and block; "
         "brackets: 95% CI resampling whole held-out prompts (the Day-2 head split); `p` = prompts.", ""]
    bins = ["mid"] + [b[0] for b in BLOCK_BINS]
    head = "| | " + " | ".join(["blocks 3–27"] + [f"block {b}" for b in bins[1:]]) + " |"
    sep = "|---|" + "---|" * len(bins)
    lp = _load("lp.json")
    L += ["## 1. Linear probes on the stored snapshots (prompt-centred ridge, λ by CV over training prompts)", ""]
    if lp:
        L += [f"{lp['n']} snapshots, {lp['n_val']} held out.", "", head, sep]
        for v, t in lp["heads"].items():
            L.append(f"| Day-2 head ({v}), overall AUC {_f(t.get('overall_auc'))} | " + " | ".join(_ci(t.get(b)) for b in bins) + " |")
        for n, p in lp["probes"].items():
            L.append(f"| probe: {n} [{p['dim']} dims, λ={p['lambda']:g}] | " + " | ".join(_ci(p["val"].get(b)) for b in bins) + " |")
    fh = _load("fh.json")
    L += ["", "## 2. Recomputed features (subset of snapshots)", ""]
    if fh:
        a = fh["align"]
        L += [f"{fh['n']} snapshots ({fh['n_val']} held out). **Alignment check** (recomputed from tokens + stored z / self-cond "
              f"vs stored): cosine of the guided estimate p1 {_f(a['cos_xg'][0])}, median {_f(a['cos_xg'][1])}; cosine of "
              f"PCA-projected hidden states p1 {_f(a['cos_h'][0])}, median {_f(a['cos_h'][1])} (≈1 means the snapshots belong "
              "to the right rows and steps; bf16 noise keeps it slightly below 1).", "", head, sep]
        for n, p in fh["probes"].items():
            L.append(f"| {n} [λ={p['lambda']:g}] | " + " | ".join(_ci(p["val"].get(b)) for b in bins) + " |")
    br = _load("br.json")
    L += ["", "## 3. Branching: V(prefix) from fresh continuations", ""]
    if br:
        L += [f"Per prompt: one correct (pos) and one wrong (neg) Day-2 trajectory, cut after block b, M={C3.BR_M} "
              "continuations each. ΔV = V(pos prefix) − V(neg prefix). SD within = implied spread of the true V inside a "
              "prompt, √(ΔV·p(1−p)). Oracle pair AUC = how often V̂(pos) > V̂(neg) with M continuations: a LOWER bound of "
              "the best within-prompt AUC any value head can reach at that block against single outcomes.", "",
              "| block b | pairs | pass@1 of the prompts | V pos | V neg | **ΔV** [95% CI] | SD within | oracle pair AUC |",
              "|---|---|---|---|---|---|---|---|"]
        for b, r in br.items():
            L.append(f"| {b} | {r['pairs']} | {_f(r['pass_k'])} | {_f(r['V_pos'])} | {_f(r['V_neg'])} | "
                     f"**{_f(r['dV'])}** [{_f(r['dV_lo'])}, {_f(r['dV_hi'])}] | {_f(r['sd_within'])} | {_f(r['oracle_pair_auc'])} |")
        L += ["", "Scorers on the same pairs (held-out prompts only): pair AUC vs the oracle on those pairs, and how often the "
              "scorer orders the two prefixes like V̂ does (pairs with V̂ pos ≠ V̂ neg).", "",
              "| block | scorer | pairs | scorer pair AUC | oracle, same pairs | agrees with sign(ΔV̂) |", "|---|---|---|---|---|---|"]
        for b, r in br.items():
            for n, s in r["scorers"].items():
                L.append(f"| {b} | {n} | {s['n']} | {_f(s['pair_auc'])} | {_f(s['oracle_same_pairs'])} | "
                         f"{_f(s['sign_agree_with_dV'])} ({s['n_dV']}) |")
    log_ = _load("br_log.json")
    if log_:
        L.append(f"\nBranching run: {log_}")
    L += ["", "## 4. How to read this", "",
          "- ΔV small at b=4–9 (oracle pair AUC ≲ 0.6): the outcome is decided later; no value head trained on single "
          "outcomes can pass a 0.6 gate there, and guidance at early blocks has little to steer.",
          "- ΔV large but heads/probes ≈ 0.5: the signal exists and the features or the training miss it; section 2 shows "
          "whether full h or the clean-prefix state carries it.",
          "- Alignment cosines far from 1: the Day-2 snapshots are misaligned (a bug), the head result is void.",
          "", "## 5. Config", "", "```json", json.dumps(C3.as_dict(), indent=1, default=str), "```"]
    (C3.RUN_DIR / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ main
def run():
    for d in (C3.RUN_DIR, LOGS):
        d.mkdir(parents=True, exist_ok=True)
    from .day2 import require_math_verify
    require_math_verify()
    base = baseline()
    json.dump(C3.as_dict(), open(C3.RUN_DIR / "config.json", "w"), indent=1)
    status(f"loading Day-2 snapshots from {C3.D2_DIR}")
    dd, gens, rew = d2_data()
    sel = select(dd, gens, rew)
    log(f"{len(dd['y'])} snapshots; {sel['n_mixed_prompts']} mixed prompts; {len(sel['items'])} branch prefixes; "
        f"{len(sel['fh_keys'])} snapshots for FH")
    status("phase LP: linear probes on the stored snapshots (CPU)")
    run_lp(dd)
    write_report()
    run_fh(dd, sel, base)
    run_fh_probes(dd, sel)
    write_report()
    t0 = time.time()
    reason = run_br(sel, base, gens)
    grade_br()
    _dump({"reason": reason, "hours": (time.time() - t0) / 3600, "continuations": len(br_records())}, "br_log.json")
    _dump(br_analysis(sel, dd), "br.json")
    write_report(final=True)
    status(f"DONE ({reason}). report: {C3.RUN_DIR / 'report.md'}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    try:
        if cmd == "run":
            run()
        elif cmd == "worker-fh":
            worker_fh(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        elif cmd == "worker-br":
            worker_br(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
        elif cmd == "report":
            dd, gens, rew = d2_data()
            sel = _load("selection.json")
            if sel and BR_GEN.exists():
                grade_br()
                _dump(br_analysis(sel, dd), "br.json")
            write_report(final=True)
            print(C3.RUN_DIR / "report.md")
        else:
            raise SystemExit(__doc__)
    except SystemExit:
        raise
    except Exception:
        traceback.print_exc()
        raise


if __name__ == "__main__":
    main()
