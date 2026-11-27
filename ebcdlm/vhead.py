"""Value heads for the vacation queue (stage C) and the scorer used inside the samplers.

  prefix summaries  per Day-2 trajectory: [mean(prompt), mean(response block 0), mean(block 1), ...] of
                    the residual stream at a middle layer, a 3/4 layer and the final (normed) output,
                    PCA-projected (worker 'summ'); a layer sweep picks the layer with prompt-centred probes
  C1                the Day-2 snapshot head architecture with the new target: V(prefix) from branching
                    where it exists, the trajectory outcome elsewhere (soft BCE + within-prompt ranking)
  C2                prefix head: a transformer over [prefix summaries ; current block tokens]
  evaluation        held-out prompts: within-prompt AUC against outcomes (prompt bootstrap) and pair AUC on
                    the (correct, wrong) branching pairs against the oracle V on the same pairs
  selection         best of {Day-2 head (b), previous best, C1, C2} by pair AUC -> runs/vac/best.json

    python -m ebcdlm.vhead train <round>      (on one GPU)
"""
from __future__ import annotations

import json
import math
import sys
import time
import zlib

import numpy as np
import torch
from torch import nn

from . import cfgv as V


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ------------------------------------------------------------------ models
class PrefixHead(nn.Module):
    def __init__(self, d_in, d_p, d=256, layers=2, heads=4, steps=32, max_blk=64, block=32):
        super().__init__()
        self.cfg = {"d_in": d_in, "d_p": d_p, "d": d, "layers": layers, "heads": heads, "steps": steps,
                    "max_blk": max_blk, "block": block}
        self.register_buffer("mu", torch.zeros(d_in))
        self.register_buffer("sd", torch.ones(d_in))
        self.register_buffer("pmu", torch.zeros(d_p))
        self.register_buffer("psd", torch.ones(d_p))
        self.xin = nn.Linear(d_in, d)
        self.pin = nn.Linear(d_p, d)
        self.pos = nn.Parameter(torch.zeros(block, d))
        self.ppos = nn.Embedding(max_blk + 2, d)
        self.step_emb = nn.Embedding(steps, d)
        self.blk_emb = nn.Embedding(max_blk, d)
        layer = nn.TransformerEncoderLayer(d, heads, 4 * d, dropout=0.1, batch_first=True, norm_first=True)
        self.enc = nn.TransformerEncoder(layer, layers, enable_nested_tensor=False)
        self.out = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))

    def forward(self, x, step, blk, P, pmask):
        """x [B,32,d_in], P [B,NP,d_p] (row 0 = prompt), pmask [B,NP] True = valid."""
        mb = self.cfg["max_blk"]
        x = (x - self.mu) / self.sd
        hx = self.xin(x) + self.pos + self.step_emb(step)[:, None] + self.blk_emb(blk.clamp(max=mb - 1))[:, None]
        P = (P - self.pmu) / self.psd
        pi = torch.arange(P.shape[1], device=P.device).clamp(max=mb + 1)
        hp = self.pin(P) + self.ppos(pi)[None]
        seq = torch.cat([hp, hx], 1)
        pad = torch.cat([~pmask, torch.zeros(x.shape[0], x.shape[1], dtype=torch.bool, device=x.device)], 1)
        h = self.enc(seq, src_key_padding_mask=pad)
        return self.out(h[:, P.shape[1]:].mean(1)).squeeze(-1)


def _snap_head(cfg):
    from .head import build_head
    return build_head(cfg["d_in"], d=cfg["d"], layers=cfg["layers"], heads=cfg["heads"], steps=cfg["steps"],
                      max_blk=cfg["max_blk"], block=cfg["block"])


class Scorer:
    """Logit of a head from sampler-side quantities: h = conditional-pass hidden states [B,32,H] (raw),
    eh = clean estimate after temperature [B,32,16] (may require grad), z [B,32,16], step, blk,
    psum = per row raw prefix summaries [n_prefix_rows, H] (prefix heads only)."""

    def __init__(self, spec, device):
        self.spec = spec
        ck = torch.load(spec["path"], map_location="cpu")
        self.kind = ck.get("kind", "snap")
        self.uses_h = ck.get("uses_h", True)
        pr = torch.load(V.D2_DIR / "proj.pt", map_location="cpu")
        self.pm, self.pc = pr["mean"].to(device).float(), pr["comp"].to(device).float()
        if self.kind == "snap":
            self.model = _snap_head(ck["cfg"])
            self.needs_prefix, self.layer = False, None
        else:
            c = ck["cfg"]
            self.model = PrefixHead(c["d_in"], c["d_p"], d=c["d"], layers=c["layers"], heads=c["heads"],
                                    steps=c["steps"], max_blk=c["max_blk"], block=c["block"])
            self.needs_prefix, self.layer = True, ck["layer"]
            self.sm, self.sc = ck["summ_pca"]["mean"].to(device).float(), ck["summ_pca"]["comp"].to(device).float()
        self.model.load_state_dict(ck["state"])
        self.model.to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = device

    def logit(self, h, eh, z, step, blk, psum=None):
        parts = ([(h.float() - self.pm) @ self.pc] if self.uses_h else []) + [eh, z.float()]
        x = torch.cat(parts, -1)
        if self.kind == "snap":
            return self.model(x, step, blk)
        P = [(p.float() - self.sm) @ self.sc for p in psum]
        n = max(p.shape[0] for p in P)
        Pt = torch.zeros(len(P), n, P[0].shape[1], device=x.device)
        mask = torch.zeros(len(P), n, dtype=torch.bool, device=x.device)
        for i, p in enumerate(P):
            Pt[i, :p.shape[0]] = p
            mask[i, :p.shape[0]] = True
        return self.model(x, step, blk, Pt, mask)


# ------------------------------------------------------------------ prefix summaries (GPU worker)
def worker_summ(spec_file):
    from .day1 import encode
    from .guide import LayerTap, layer_ids, summaries_from
    from .sigma import load_model
    spec = json.load(open(spec_file, encoding="utf-8"))
    trajs = json.load(open(spec["trajs"], encoding="utf-8"))
    model, tok = load_model(V.MODEL_PATH, V.DEVICE)
    dev = model.diffusion_head.weight.device
    ids_l = layer_ids(model.config.num_hidden_layers, V.LAYER_FRACS)
    tap = LayerTap(model, ids_l)
    prompts = {}
    for t in trajs:
        if t["uid"] not in prompts:
            prompts[t["uid"]] = encode(tok, t["user"], spec["add_bos"])
        nfull = (len(t["tokens"]) // V.BLOCK) * V.BLOCK
        t["ids"] = prompts[t["uid"]] + t["tokens"][:nfull]
        t["n_prompt"] = len(prompts[t["uid"]])

    @torch.no_grad()
    def run(batch):
        L = max(len(t["ids"]) for t in batch)
        ids = torch.full((len(batch), L), 0, dtype=torch.long, device=dev)
        kv = torch.zeros(len(batch), L, dtype=torch.bool, device=dev)
        for i, t in enumerate(batch):
            ids[i, L - len(t["ids"]):] = torch.tensor(t["ids"], device=dev)
            kv[i, L - len(t["ids"]):] = True
        pos = (kv.long().cumsum(1) - 1).clamp_min(0)
        q = torch.arange(L, device=dev)
        mask = ((q[None, :, None] >= q[None, None, :]) & kv[:, None, :]) | torch.eye(L, dtype=torch.bool, device=dev)[None]
        tap.start()
        model.encoder(model.encoder.embed_tokens(ids), position_ids=pos, storage_positions=q,
                      attn_mask=mask.unsqueeze(1), cache=None, cache_mode=None)
        out = tap.stop()
        return [{n: summaries_from(out[n][i], len(t["ids"]), t["n_prompt"], V.BLOCK) for n in tap.names}
                for i, t in enumerate(batch)]

    def batches(ts, budget=12000):
        ts = sorted(ts, key=lambda t: len(t["ids"]))
        cur, mx = [], 0
        for t in ts:
            mx2 = max(mx, len(t["ids"]))
            if cur and mx2 * (len(cur) + 1) > budget:
                yield cur
                cur, mx2 = [], len(t["ids"])
            cur.append(t)
            mx = mx2
        if cur:
            yield cur

    # phase 1: PCA per layer on a sample
    rng = np.random.default_rng(V.SEED)
    sample = [trajs[i] for i in rng.choice(len(trajs), min(V.SUMM_PCA_TRAJ, len(trajs)), replace=False)]
    raw = {n: [] for n in tap.names}
    for b in batches(sample):
        for r in run(b):
            for n in tap.names:
                raw[n].append(r[n])
    pca = {}
    for n in tap.names:
        X = torch.cat(raw[n]).double()
        mean = X.mean(0)
        cov = (X - mean).T @ (X - mean) / max(1, X.shape[0] - 1)
        ev, vec = torch.linalg.eigh(cov)
        ev, vec = ev.flip(0), vec.flip(1)
        d = min(V.SUMM_DIM, X.shape[1])
        pca[n] = {"mean": mean.float().cpu(), "comp": vec[:, :d].float().contiguous().cpu(),
                  "var": float(ev[:d].clamp(min=0).sum() / ev.clamp(min=0).sum())}
    torch.save(pca, spec["pca"])
    log(f"summ PCA: {[(n, round(p['var'], 3)) for n, p in pca.items()]}")
    # phase 2: every trajectory, projected
    pm = {n: (pca[n]["mean"].to(dev), pca[n]["comp"].to(dev)) for n in tap.names}
    res = {}
    t0 = time.time()
    for bi, b in enumerate(batches(trajs)):
        for t, r in zip(b, run(b)):
            res[t["key"]] = torch.stack([(r[n] - pm[n][0]) @ pm[n][1] for n in tap.names], 1).half().cpu().numpy()
        if bi % 50 == 0:
            log(f"summ: {len(res)}/{len(trajs)} trajectories, {time.time() - t0:.0f}s")
    keys = sorted(res)
    off = np.cumsum([0] + [res[k].shape[0] for k in keys])
    np.savez(spec["out"], keys=np.array(keys), off=off, data=np.concatenate([res[k] for k in keys]),
             layers=np.array(tap.names))
    tap.remove()


def load_summ(path):
    z = np.load(path)
    return {"keys": {k: i for i, k in enumerate(z["keys"].tolist())}, "off": z["off"], "data": z["data"],
            "layers": z["layers"].tolist()}


# ------------------------------------------------------------------ labels and pairs
def mc_labels():
    """(trajectory key, block) -> [continuation rewards], from this queue's branching and Day 3's."""
    out, pairs = {}, []
    srcs = [(V.RUN_DIR / "br", V.RUN_DIR / "br_rewards.jsonl", None),
            (V.D3_DIR / "br", V.D3_DIR / "br_rewards.jsonl", V.D3_DIR / "selection.json")]
    for gen_dir, rew_file, sel_file in srcs:
        if not gen_dir.exists() or not rew_file.exists():
            continue
        rew = {}
        for line in open(rew_file, encoding="utf-8"):
            try:
                r = json.loads(line)
                rew[r["key"]] = r["reward"]
            except json.JSONDecodeError:
                pass
        items = None
        if sel_file is not None and sel_file.exists():
            items = {it["item"]: it for it in json.load(open(sel_file, encoding="utf-8"))["items"]}
        for f in sorted(gen_dir.glob("*.jsonl")):
            for line in open(f, encoding="utf-8"):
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
                    tk, b = it["key"], it["blk"]
                    pk = (it["uid"], b, "d3", it["label"], tk)
                else:
                    tk, b = r["traj"], r["blk"]
                    pk = (r["uid"], b, f"r{r['round']}", r["label"], tk)
                out.setdefault((tk, b), []).append(rew[r["key"]])
                pairs.append(pk)
    # pairs: (uid, b, round) with one label-1 and one label-0 trajectory
    grp = {}
    for uid, b, rd, lab, tk in set(pairs):
        grp.setdefault((uid, b, rd), {})[lab] = tk
    pair_list = [(u, b, g[1], g[0]) for (u, b, rd), g in grp.items() if 0 in g and 1 in g]
    return out, pair_list


# ------------------------------------------------------------------ training
def _gather_P(S, off_rows, blk, maxlen, dev):
    ar = torch.arange(maxlen, device=dev)
    idx = off_rows[:, None] + ar[None]
    mask = ar[None] <= blk[:, None]
    idx = torch.where(mask, idx, off_rows[:, None])
    return S[idx], mask


def train_head(kind, dd, T, X, dev, S=None, off_rows=None, log_=log):
    """kind 'snap' (C1) or 'prefix' (C2). T: targets in [0,1] for every snapshot. Returns (model, scores)."""
    from .head import build_head
    val = dd["val"]
    tr = np.nonzero(~val)[0]
    torch.manual_seed(V.SEED)
    if kind == "snap":
        model = build_head(X.shape[-1], d=V.HEAD_D, layers=V.HEAD_LAYERS, steps=V.STEPS)
    else:
        model = PrefixHead(X.shape[-1], S.shape[-1], d=V.HEAD_D, layers=V.HEAD_LAYERS, steps=V.STEPS)
    model.to(dev)
    sub = tr if len(tr) <= 20000 else np.random.default_rng(V.SEED).choice(tr, 20000, replace=False)
    xs = torch.from_numpy(X[sub].astype(np.float32)).reshape(-1, X.shape[-1])
    model.mu.copy_(xs.mean(0))
    model.sd.copy_(xs.std(0).clamp(min=1e-4))
    Xg = torch.from_numpy(X).to(dev)
    ST = torch.from_numpy(dd["step"]).to(dev)
    BK = torch.from_numpy(dd["blk"]).to(dev)
    TT = torch.from_numpy(T.astype(np.float32)).to(dev)
    OF = torch.from_numpy(off_rows).to(dev) if off_rows is not None else None
    if kind == "prefix":
        Sg = torch.from_numpy(S).to(dev)
        model.pmu.copy_(Sg.float().mean(0))
        model.psd.copy_(Sg.float().std(0).clamp(min=1e-4))
    groups = {}
    for i in tr:
        groups.setdefault(dd["group"][i], []).append(i)
    glist = list(groups.values())
    per_batch = max(1, V.HEAD_BATCH // max(1, int(np.mean([len(g) for g in glist]))))
    steps_ep = max(1, math.ceil(len(glist) / per_batch))
    total = steps_ep * V.HEAD_EPOCHS
    opt = torch.optim.AdamW(model.parameters(), lr=V.HEAD_LR, weight_decay=0.01)
    warm = max(1, min(100, total // 10))
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    rng = np.random.default_rng(V.SEED)

    def fwd(idx):
        x = Xg[idx].float()
        if kind == "snap":
            return model(x, ST[idx], BK[idx])
        mx = int(BK[idx].max()) + 1
        P, m = _gather_P(Sg, OF[idx], BK[idx], mx, dev)
        return model(x, ST[idx], BK[idx], P.float(), m)

    t0 = time.time()
    for ep in range(V.HEAD_EPOCHS):
        model.train()
        order = rng.permutation(len(glist))
        tl = 0.0
        for st in range(steps_ep):
            gs = [glist[g] for g in order[st * per_batch:(st + 1) * per_batch]]
            if not gs:
                continue
            idx = torch.tensor(np.concatenate(gs), device=dev)
            gid = torch.cat([torch.full((len(g),), n, device=dev) for n, g in enumerate(gs)])
            s = fwd(idx)
            t = TT[idx]
            loss = nn.functional.binary_cross_entropy_with_logits(s, t)
            m = (gid[:, None] == gid[None, :]) & (t[:, None] - t[None, :] > 0.25)
            if m.any():
                loss = loss + nn.functional.softplus(-(s[:, None] - s[None, :]))[m].mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sch.step()
            tl += loss.item()
        log_(f"[{kind}] epoch {ep + 1}/{V.HEAD_EPOCHS}: loss {tl / max(1, steps_ep):.4f} ({time.time() - t0:.0f}s)")
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(T), 2048):
            out.append(fwd(torch.arange(i, min(len(T), i + 2048), device=dev)).float().cpu().numpy())
    return model, np.concatenate(out)


def evaluate(scores, dd, pairs, labels, rowpos):
    """Held-out metrics of one scorer's per-snapshot scores."""
    from .day3 import within_table
    val = dd["val"]
    vi = np.nonzero(val)[0]
    res = {"within": within_table(dd["y"][vi], scores[vi], dd["group"][vi], dd["uid"][vi], dd["blk"][vi], V.N_BOOT)}
    valu = set(dd["uid"][vi].tolist())
    ok = orc = n = 0.0
    by_b = {}
    for u, b, kp, kn in pairs:
        if u not in valu or (kp, b) not in rowpos or (kn, b) not in rowpos:
            continue
        sp, sn = scores[rowpos[(kp, b)]], scores[rowpos[(kn, b)]]
        vp, vn = np.mean(labels.get((kp, b), [np.nan])), np.mean(labels.get((kn, b), [np.nan]))
        a = float((sp > sn) + 0.5 * (sp == sn))
        o = float((vp > vn) + 0.5 * (vp == vn)) if vp == vp and vn == vn else 0.5
        n += 1
        ok += a
        orc += o
        e = by_b.setdefault(int(b), [0.0, 0.0, 0])
        e[0] += a
        e[1] += o
        e[2] += 1
    res["pairs"] = int(n)
    res["pair_auc"] = ok / n if n else float("nan")
    res["oracle"] = orc / n if n else float("nan")
    res["pair_by_block"] = {b: {"pair_auc": e[0] / e[2], "oracle": e[1] / e[2], "n": e[2]} for b, e in sorted(by_b.items())}
    lab = [(rowpos[k], np.mean(v)) for k, v in labels.items() if k in rowpos and val[rowpos[k]]]
    if len(lab) > 2:
        p = 1 / (1 + np.exp(-scores[[i for i, _ in lab]]))
        t = np.array([v for _, v in lab])
        res["mse_V"] = float(np.mean((p - t) ** 2))
        res["corr_V"] = float(np.corrcoef(p, t)[0, 1]) if np.std(p) > 0 and np.std(t) > 0 else float("nan")
    return res


def metric_of(res):
    if res.get("pairs", 0) >= 20 and res["pair_auc"] == res["pair_auc"]:
        return res["pair_auc"]
    w = res["within"]["mid"][0]
    return w if w == w else 0.0


def train_round(rnd):
    from .day3 import d2_data, head_scores, ridge_probe, within_table
    out_dir = V.RUN_DIR / f"heads_r{rnd}"
    out_dir.mkdir(parents=True, exist_ok=True)
    dev = "cuda" if (V.DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
    t0 = time.time()
    dd, gens, rew = d2_data()
    rowpos = {(k, int(b)): i for i, (k, b) in enumerate(zip(dd["key"].tolist(), dd["blk"].tolist()))}
    labels, pairs = mc_labels()
    minm = max(1, V.BR_M // 2)
    labels = {k: v for k, v in labels.items() if len(v) >= minm}
    T = dd["y"].astype(np.float64).copy()
    nlab = 0
    for k, v in labels.items():
        if k in rowpos:
            T[rowpos[k]] = float(np.mean(v))
            nlab += 1
    log(f"round {rnd}: {len(T)} snapshots, {nlab} with MC labels, {len(pairs)} branching pairs")
    X = np.concatenate([dd["h"], dd["eh"], dd["z"]], -1).astype(np.float16)
    res = {"round": rnd, "n": int(len(T)), "n_mc_labels": nlab, "pairs_total": len(pairs), "heads": {}}
    # Day-2 head (b) as reference, scored on every row (CPU)
    sb = head_scores(dd, np.arange(len(T)), "b")
    if sb is not None:
        res["heads"]["day2b"] = evaluate(sb, dd, pairs, labels, rowpos)
    # C1
    m1, s1 = train_head("snap", dd, T, X, dev)
    torch.save({"kind": "snap", "state": m1.state_dict(), "cfg": m1.cfg, "uses_h": True}, out_dir / "c1.pt")
    res["heads"]["c1"] = evaluate(s1, dd, pairs, labels, rowpos)
    log(f"C1: {res['heads']['c1']['pair_auc']:.3f} pair AUC, within mid {res['heads']['c1']['within']['mid'][0]:.3f}")
    # layer sweep on the summary of the last committed block, then C2 on the best layer
    summ_path = V.RUN_DIR / "summ.npz"
    if summ_path.exists():
        sm = load_summ(summ_path)
        spca = torch.load(V.RUN_DIR / "summ_pca.pt")
        have = np.array([k in sm["keys"] for k in dd["key"].tolist()])
        off_rows = np.array([sm["off"][sm["keys"][k]] if h else 0 for k, h in zip(dd["key"].tolist(), have)], dtype=np.int64)
        sweep = {}
        m = have & (dd["blk"] >= 1)
        for li, name in enumerate(sm["layers"]):
            Xl = sm["data"][off_rows[m] + dd["blk"][m], li].astype(np.float32)
            s, info = ridge_probe(Xl, dd["y"][m], dd["group"][m], dd["uid"][m], dd["val"][m], [1e-3, 1e-2, 1e-1, 1.0], 5)
            vm = dd["val"][m]
            sweep[name] = {"cv": max(v for v in info["cv"].values() if v == v) if info["cv"] else float("nan"),
                           "val": within_table(dd["y"][m][vm], s[vm], dd["group"][m][vm], dd["uid"][m][vm], dd["blk"][m][vm], V.N_BOOT)}
            log(f"layer {name}: CV within {sweep[name]['cv']:.3f}, held-out mid {sweep[name]['val']['mid'][0]:.3f}")
        res["layer_sweep"] = sweep
        best_layer = max(sweep, key=lambda n: sweep[n]["cv"] if sweep[n]["cv"] == sweep[n]["cv"] else -1)
        li = sm["layers"].index(best_layer)
        keep = np.nonzero(have)[0]
        sub = {k: (v[keep] if isinstance(v, np.ndarray) and len(v) == len(T) else v) for k, v in dd.items()}
        S = np.ascontiguousarray(sm["data"][:, li])
        m2, s2k = train_head("prefix", sub, T[keep], X[keep], dev, S=S, off_rows=off_rows[keep])
        s2 = np.full(len(T), -1e9)
        s2[keep] = s2k
        torch.save({"kind": "prefix", "state": m2.state_dict(), "cfg": m2.cfg, "uses_h": True, "layer": best_layer,
                    "summ_pca": spca[best_layer]}, out_dir / "c2.pt")
        res["heads"]["c2"] = evaluate(s2, dd, pairs, labels, rowpos)
        res["c2_layer"] = best_layer
        res["c2_coverage"] = float(have.mean())
        log(f"C2 ({best_layer}): {res['heads']['c2']['pair_auc']:.3f} pair AUC")
    # previous best, re-evaluated on today's data
    prev = json.load(open(V.RUN_DIR / "best.json")) if (V.RUN_DIR / "best.json").exists() else None
    cands = {"day2b": {"type": "day2b", "path": str(V.D2_DIR / "heads" / "b.pt")},
             "c1": {"type": "c1", "path": str(out_dir / "c1.pt")}}
    if "c2" in res["heads"]:
        cands["c2"] = {"type": "c2", "path": str(out_dir / "c2.pt")}
    if prev and prev["name"] not in cands and prev["type"] != "day2b":
        sc = _score_all(prev, dd, dev)
        res["heads"]["prev:" + prev["name"]] = evaluate(sc, dd, pairs, labels, rowpos)
        cands["prev:" + prev["name"]] = prev
    scored = {n: metric_of(res["heads"][n]) for n in cands if n in res["heads"]}
    best = max(scored, key=scored.get)
    if V.SMOKE:                       # exercise the new heads downstream (smoke metrics are meaningless)
        best = "c2" if ("c2" in cands and rnd % 2 == 0) else "c1"
    spec = dict(cands[best])
    spec.update(name=best if not best.startswith("prev:") else prev["name"], round=rnd if not best.startswith("prev:") else prev["round"],
                metric=scored[best], pair_auc=res["heads"][best]["pair_auc"], gate=bool(scored[best] >= V.GATE_PAIR),
                changed=(prev is None or spec.get("path") != prev.get("path")))
    res["best"] = spec
    res["secs"] = time.time() - t0
    json.dump(res, open(out_dir / "metrics.json", "w"), indent=1, default=float)
    json.dump(spec, open(V.RUN_DIR / "best.json", "w"), indent=1, default=float)
    log(f"best head: {spec}")


def _score_all(spec, dd, dev):
    """Scores of a saved head (any kind) on every Day-2 snapshot (used for a previous best)."""
    sc = Scorer(spec, dev)
    if sc.needs_prefix:
        sm = load_summ(V.RUN_DIR / "summ.npz")
        li = sm["layers"].index(sc.layer)
    out = np.full(len(dd["y"]), -1e9)
    with torch.no_grad():
        for i in range(0, len(out), 1024):
            r = np.arange(i, min(len(out), i + 1024))
            x = torch.from_numpy(np.concatenate([dd["h"][r], dd["eh"][r], dd["z"][r]], -1).astype(np.float32)).to(dev)
            step, blk = torch.from_numpy(dd["step"][r]).to(dev), torch.from_numpy(dd["blk"][r]).to(dev)
            if not sc.needs_prefix:
                out[r] = sc.model(x if sc.uses_h else x[..., -32:], step, blk).float().cpu().numpy()
                continue
            ok = [j for j, k in enumerate(dd["key"][r].tolist()) if k in sm["keys"]]
            if not ok:
                continue
            P = []
            for j in ok:
                o = sm["off"][sm["keys"][dd["key"][r[j]]]]
                P.append(torch.from_numpy(sm["data"][o:o + int(dd["blk"][r[j]]) + 1, li].astype(np.float32)).to(dev))
            n = max(p.shape[0] for p in P)
            Pt = torch.zeros(len(P), n, P[0].shape[1], device=dev)
            mask = torch.zeros(len(P), n, dtype=torch.bool, device=dev)
            for q, p in enumerate(P):
                Pt[q, :p.shape[0]] = p
                mask[q, :p.shape[0]] = True
            oi = torch.tensor(ok, device=dev)
            out[r[ok]] = sc.model(x[oi], step[oi], blk[oi], Pt, mask).float().cpu().numpy()
    return out


def _uid_val(uid):
    from . import cfg2 as C2
    return (zlib.crc32(f"{C2.SEED}|{uid}".encode()) % 10000) < C2.VAL_FRAC * 10000


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "train":
        train_round(int(sys.argv[2]))
    elif len(sys.argv) > 2 and sys.argv[1] == "summ":
        worker_summ(sys.argv[2])
    else:
        raise SystemExit(__doc__)
