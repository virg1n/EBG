"""Latent interventions: state restoration, the +g / -g / random pilot, scoring of candidate prefixes,
and a streaming sampler with value-gradient guidance.

State restoration. Day-2 trajectories were sampled with per-row noise keyed by (row seed, block), and
DDIM is deterministic inside a block, so the state of trajectory k at (block b, step t) is recovered
from its token prefix and its seed: encode prompt + first b blocks, draw the block-b noise with the
trajectory's seed, run steps 0..t-1. Arm "0" then reproduces the original block b (up to bf16
batch numerics; measured and gated).

Intervention at step t*: the clean estimate after CFG and score temperature (what drives the DDIM
update) moves by  alpha * ||x|| * d / ||d||,  d = grad of the head's logit (+g), its negative (-g),
or a random direction of the same norm; eps is recomputed from z so the step stays consistent.

shift_seed(seed, off) gives a seed whose row noise for block j equals the original seed's noise for
block j + off: a continuation that starts at block b+1 keeps the original future noise (common random
numbers between arms; arm 0 continues the original trajectory).
"""
from __future__ import annotations


import numpy as np
import torch

from .stream import StreamSampler

_P = 2 ** 63 - 1
_INV = pow(1000003, -1, _P)


def shift_seed(seed, off):
    """Seed s' with  s' * 1000003 = s * 1000003 + off * 7919  (mod 2^63 - 1): BlockSampler._row_noise of s'
    at block j equals that of s at block j + off."""
    return (int(seed) + int(off) * 7919 * _INV) % _P


class LayerTap:
    """Captures the residual stream after given decoder layers and the final (normed) encoder output, for
    the encoder calls made while `on` is set."""

    def __init__(self, model, layer_ids):
        self.names, self.out, self.on, self._hooks = [], {}, False, []
        enc = model.encoder
        for li in layer_ids:
            if li == "final":
                self._hooks.append(enc.register_forward_hook(self._mk("final")))
            else:
                self._hooks.append(enc.layers[int(li)].register_forward_hook(self._mk(f"L{int(li) + 1}")))
            self.names.append("final" if li == "final" else f"L{int(li) + 1}")

    def _mk(self, name):
        def hook(module, args, out):
            if self.on:
                self.out[name] = out
        return hook

    def start(self):
        self.out, self.on = {}, True

    def stop(self):
        self.on = False
        return self.out

    def remove(self):
        for h in self._hooks:
            h.remove()


def layer_ids(n_layers, fracs):
    ids = sorted({max(0, min(n_layers - 2, int(round(f * n_layers)) - 1)) for f in fracs})
    return ids + ["final"]


def summaries_from(hid, valid_len, n_prompt, block):
    """hid [L, H] of one left-padded row whose last `valid_len` positions are prompt + response:
    rows = [mean(prompt), mean(response block 0), mean(block 1), ...] (full blocks only)."""
    x = hid[hid.shape[0] - valid_len:].float()
    out = [x[:n_prompt].mean(0)]
    resp = x[n_prompt:]
    for i in range(resp.shape[0] // block):
        out.append(resp[i * block:(i + 1) * block].mean(0))
    return torch.stack(out)


# ------------------------------------------------------------------ restoration + intervention
@torch.no_grad()
def restore_block(smp, scorer, rows, t_star, arms, tap=None, w=3.0, tau=0.3, n_arms_rng=0,
                  state_features=False):
    """rows: dicts {ids, n_prompt, seed, blk, rseed}. arms: [(kind, alpha)] with kind in '0', '+g', '-g', 'rnd'.
    Restores block `blk` of every row, applies each arm at step t_star, finishes the block.
    Returns per row: {"tokens": [A][32], "logit": head logit at t*, "xnorm", "gnorm"}."""
    model = smp.model
    dev = smp.device
    B, A = len(rows), len(arms)
    if tap is not None:
        tap.start()
    cache, kv, plen, L = smp._encode_prompts([r["ids"] for r in rows])
    psum = None
    if tap is not None:
        out = tap.stop()
        if scorer is not None and scorer.needs_prefix:
            hid = out[scorer.layer]
            psum = [summaries_from(hid[i], len(r["ids"]), r["n_prompt"], smp.block) for i, r in enumerate(rows)]
    block_pos = plen[:, None] + torch.arange(smp.block, device=dev)[None]
    z = torch.cat([smp._row_noise([r["seed"]], r["blk"]) for r in rows])
    blk = torch.tensor([r["blk"] for r in rows], device=dev)
    xsc = None
    res = [{"logit": None, "xnorm": None, "gnorm": None} for _ in rows]
    expanded = False
    want = {"on": False, "h": None}

    def grab(module, args, kwargs, out):
        if want["on"] and kwargs.get("cache_mode") == "read":
            want["h"] = out

    hk = model.encoder.register_forward_hook(grab, with_kwargs=True)
    try:
        for i in range(smp.steps + 1):
            gamma_t = smp.grid[i:i + 1]
            want["on"] = (i == t_star)
            logits, x_rec, cond_mean, _ = model._denoise_block(z, gamma_t, cache, kv, block_pos, smp.E, xsc, w)
            want["on"] = False
            if i == smp.steps:
                tokens = logits.argmax(-1)
                break
            alpha_sq_t = torch.sigmoid(-gamma_t)
            sigma_t = torch.sigmoid(gamma_t).sqrt()
            alpha_t = alpha_sq_t.sqrt()
            x64 = x_rec.double()
            eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
            if tau != 1.0:
                eps = eps / tau
                x64 = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
            if i == t_star:
                g = None
                if scorer is not None:
                    step = torch.full((B,), i, device=dev, dtype=torch.long)
                    with torch.enable_grad():
                        eh = x64.float().detach().requires_grad_(True)
                        lg = scorer.logit(want["h"].detach(), eh, z.float(), step, blk, psum)
                        lg.sum().backward()
                    g = eh.grad.double()
                    for r in range(B):
                        res[r]["logit"] = float(lg[r].detach())
                        res[r]["gnorm"] = float(g[r].norm())
                    if state_features:
                        # Available before choosing an action; no candidate tokens or outcomes.
                        hp = (want["h"].detach().float() - scorer.pm) @ scorer.pc
                        pieces = [hp.mean(1), eh.detach().mean(1), z.float().mean(1),
                                  g.float().mean(1), lg.detach()[:, None],
                                  g.flatten(1).norm(dim=1).float().log1p()[:, None]]
                        for result, features in zip(res, torch.cat(pieces, dim=1).cpu().tolist()):
                            result["features"] = features
                xn = x64.flatten(1).norm(dim=1)
                for r in range(B):
                    res[r]["xnorm"] = float(xn[r])
                deltas = []
                for ai, (kind, alpha) in enumerate(arms):
                    if kind == "0" or alpha == 0:
                        d = torch.zeros_like(x64)
                    elif kind in ("+g", "-g"):
                        d = g / g.flatten(1).norm(dim=1).clamp(min=1e-12)[:, None, None]
                        d = d if kind == "+g" else -d
                    elif kind == "rnd":
                        d = torch.stack([torch.randn(x64.shape[1:], dtype=torch.float64, device=dev,
                                                     generator=torch.Generator(dev).manual_seed(int(r_["rseed"]) * 1009 + ai + n_arms_rng))
                                         for r_ in rows])
                        d = d / d.flatten(1).norm(dim=1)[:, None, None]
                    else:
                        raise ValueError(kind)
                    deltas.append(float(alpha) * xn[:, None, None] * d)
                # expand: row-major (row r, arm a) -> r * A + a
                x64 = torch.stack([x64 + d for d in deltas], 1).flatten(0, 1)
                z = z.repeat_interleave(A, 0)
                eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
                cond_mean = cond_mean.repeat_interleave(A, 0)
                for li in range(len(cache.keys)):
                    cache.keys[li] = cache.keys[li].repeat_interleave(A, 0)
                    cache.values[li] = cache.values[li].repeat_interleave(A, 0)
                kv = kv.repeat_interleave(A, 0)
                block_pos = block_pos.repeat_interleave(A, 0)
                expanded = True
            xsc = cond_mean.detach().float()
            gamma_s = smp.grid[i + 1:i + 2]
            alpha_s = torch.sigmoid(-gamma_s).sqrt()
            sigma_s = torch.sigmoid(gamma_s).sqrt()
            z = alpha_s * x64 + sigma_s * eps
    finally:
        hk.remove()
    assert expanded, "t_star must be < steps"
    tok = tokens.view(B, A, -1).tolist()
    for r in range(B):
        res[r]["tokens"] = tok[r]
    return res


@torch.no_grad()
def score_prefixes(smp, scorer, rows, t_star, tap=None, w=3.0, tau=0.3):
    """Head logit of each row's prefix: the state of its next block (row noise of `seed` at `blk`) at t*."""
    return [r["logit"] for r in restore_block(smp, scorer, rows, t_star, [("0", 0.0)], tap=tap, w=w, tau=tau)]


# ------------------------------------------------------------------ guided streaming sampler
class GuidedStreamSampler(StreamSampler):
    """StreamSampler that, for jobs with job['guide'], moves the clean estimate along the head gradient
    at step t_star of blocks lo..hi (alpha * ||x|| * g / ||g||). Jobs without it run unchanged in the same
    batches (paired baseline)."""

    def __init__(self, model, tok, *, scorer, alpha, t_star, blocks, tap=None, **kw):
        super().__init__(model, tok, **kw)
        self.scorer, self.alpha, self.t_star = scorer, float(alpha), int(t_star)
        self.blo, self.bhi = int(blocks[0]), int(blocks[-1])
        self.tap = tap

    def _add(self, jobs):
        n0 = len(self.rows)
        if self.tap is not None:
            self.tap.start()
        try:
            super()._add(jobs)
        finally:
            out = self.tap.stop() if self.tap is not None else {}
        if self.tap is not None and self.scorer.needs_prefix:
            hid = out[self.scorer.layer]
            for i, r in enumerate(self.rows[n0:]):
                x = hid[i, hid.shape[1] - r.plen:].float()
                r.job["_psum"] = [x.mean(0)]

    def _advance(self, token_ids, block_pos, emit):
        if self.tap is not None:
            self.tap.start()
        try:
            super()._advance(token_ids, block_pos, emit)
        finally:
            out = self.tap.stop() if self.tap is not None else {}
        if self.tap is not None:
            if self.scorer.needs_prefix and self.scorer.layer in out and self.rows:
                hid = out[self.scorer.layer]
                if hid.shape[0] == len(self.rows) and hid.shape[1] == self.block:
                    for i, r in enumerate(self.rows):
                        r.job.setdefault("_psum", []).append(hid[i].float().mean(0))

    def _block(self):
        model, steps = self.model, self.steps
        block_pos = self._block_pos()
        z = torch.cat([self._row_noise([r.seed], r.nblk) for r in self.rows])
        gi = [i for i, r in enumerate(self.rows) if r.job.get("guide") and self.blo <= r.nblk <= self.bhi]
        x_selfcond = None
        for i in range(steps + 1):
            gamma_t = self.grid[i:i + 1]
            self._want_h = bool(gi) and i == self.t_star
            try:
                logits, x_rec, cond_mean, _ = model._denoise_block(
                    z, gamma_t, self.cache, self.kv, block_pos, self.E, x_selfcond, self.w)
                h = self._h
            finally:
                self._want_h, self._h = False, None
            self.stats["nfe"] += len(self.rows) * (1 if self.w == 1.0 else 2)
            if self.check_finite and not torch.isfinite(x_rec).all():
                raise FloatingPointError(f"non-finite embedding estimate (step {i})")
            if i == steps:
                return logits.argmax(dim=-1), block_pos
            alpha_sq_t = torch.sigmoid(-gamma_t)
            sigma_t = torch.sigmoid(gamma_t).sqrt()
            alpha_t = alpha_sq_t.sqrt()
            x64 = x_rec.double()
            eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
            if self.tau != 1.0:
                eps = eps / self.tau
                x64 = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
            if gi and i == self.t_star:
                idx = torch.tensor(gi, device=self.device)
                psum = [torch.stack(self.rows[j].job["_psum"]) for j in gi] if self.scorer.needs_prefix else None
                step = torch.full((len(gi),), i, device=self.device, dtype=torch.long)
                blk = torch.tensor([self.rows[j].nblk for j in gi], device=self.device)
                with torch.enable_grad():
                    eh = x64[idx].float().detach().requires_grad_(True)
                    lg = self.scorer.logit(h[idx].detach(), eh, z[idx].float(), step, blk, psum)
                    lg.sum().backward()
                g = eh.grad.double()
                d = g / g.flatten(1).norm(dim=1).clamp(min=1e-12)[:, None, None]
                xs = x64[idx]
                x64 = x64.clone()
                x64[idx] = xs + self.alpha * xs.flatten(1).norm(dim=1)[:, None, None] * d
                eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
                self.stats["guided_rows"] += len(gi)
            x_selfcond = cond_mean.detach().float()
            gamma_s = self.grid[i + 1:i + 2]
            alpha_s = torch.sigmoid(-gamma_s).sqrt()
            sigma_s = torch.sigmoid(gamma_s).sqrt()
            z = alpha_s * x64 + sigma_s * eps


# ------------------------------------------------------------------ pilot analysis
ARM_NAMES = ("0", "+g", "-g", "rnd")


def pilot_arms(alphas):
    arms = [("0", 0.0)]
    for a in alphas:
        arms += [("+g", a), ("-g", a), ("rnd", a)]
    return arms


def arm_label(kind, alpha):
    return "0" if kind == "0" else f"{kind}@{alpha:.3g}"


def paired_ci(diffs, groups, n_boot, seed=0):
    from .day2 import cluster_ci
    if not diffs:
        return {"n": 0, "mean": float("nan"), "lo": float("nan"), "hi": float("nan")}
    lo, hi = cluster_ci(diffs, groups, n_boot=n_boot, seed=seed)
    return {"n": len(diffs), "mean": float(np.mean(diffs)), "lo": lo, "hi": hi}


def analyse_pilot(items, blocks_recs, gen_recs, rewards, alphas, M, n_boot):
    """Only items with a reward for EVERY (arm, m) enter the contrasts, and each contrast pairs the same m
    (common random numbers); CIs resample prompts, `prompts` counts the independent ones."""
    arms = pilot_arms(alphas)
    labels = [arm_label(k, a) for k, a in arms]
    R = {}
    for k, r in gen_recs.items():
        if k in rewards:
            R[(r["item"], r["arm"], int(r["m"]))] = rewards[k]["reward"]
    it = {x["item"]: x for x in items}
    seen = {i for (i, _, _) in R}
    done = sorted(i for i in seen if i in it and all((i, l, m) in R for l in labels for m in range(M)))
    out = {"items": len(done), "items_partial": len(seen) - len(done), "prompts": len({it[i]["uid"] for i in done}),
           "alphas": alphas, "M": M, "arms": {}, "contrasts": {}, "contrasts_val": {}, "by_block": {}}
    br = {(b["item"], b["arm"]): b for b in blocks_recs}
    a0 = [br[(i, "0")] for i in done if (i, "0") in br]
    out["repro_token_agree"] = float(np.mean([b["agree_orig"] for b in a0])) if a0 else float("nan")
    out["repro_identical"] = float(np.mean([b["agree_orig"] == 1.0 for b in a0])) if a0 else float("nan")
    out["orig_reward"] = float(np.mean([it[i]["orig_reward"] for i in done])) if done else float("nan")
    # arm 0, m=0 continues with the original future noise (shift_seed): it should reproduce the whole trajectory
    same = [r["text"] == it[r["item"]].get("orig_text") for r in gen_recs.values()
            if r["arm"] == "0" and int(r["m"]) == 0 and r["item"] in done and it[r["item"]].get("orig_text") is not None]
    out["repro_traj_identical"] = float(np.mean(same)) if same else float("nan")
    for l in labels:
        vals = [np.mean([R[(i, l, m)] for m in range(M)]) for i in done]
        ch = [1 - br[(i, l)]["agree0"] for i in done if (i, l) in br]
        out["arms"][l] = {"V": float(np.mean(vals)) if vals else float("nan"),
                          "change": float(np.mean(ch)) if ch else float("nan")}

    def contrast(sel, a, b):
        d = [np.mean([R[(i, a, m)] - R[(i, b, m)] for m in range(M)]) for i in sel]
        c = paired_ci(d, [it[i]["uid"] for i in sel], n_boot)
        c["prompts"] = len({it[i]["uid"] for i in sel})
        return c

    val = [i for i in done if it[i].get("val")]
    for a in alphas:
        s = f"{a:.3g}"
        for key, sel in (("contrasts", done), ("contrasts_val", val)):
            out[key][s] = {"+g-0": contrast(sel, f"+g@{s}", "0"), "+g-rnd": contrast(sel, f"+g@{s}", f"rnd@{s}"),
                           "+g--g": contrast(sel, f"+g@{s}", f"-g@{s}"), "-g-0": contrast(sel, f"-g@{s}", "0"),
                           "rnd-0": contrast(sel, f"rnd@{s}", "0")}
        for b in sorted({it[i]["blk"] for i in done}):
            sel = [i for i in done if it[i]["blk"] == b]
            out["by_block"].setdefault(str(b), {})[s] = {"+g-0": contrast(sel, f"+g@{s}", "0"),
                                                         "+g--g": contrast(sel, f"+g@{s}", f"-g@{s}")}
    return out
