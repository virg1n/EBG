"""Continuous-batching block sampler with state snapshots (Day 2 and later).

`StreamSampler.run(jobs, emit, stop)` keeps up to `slots` rows in flight. When a row finishes (EOS
or the token cap) it is emitted and dropped at the next block boundary, and a pending job takes its
place. Day-1 static batching waited for the longest row of every batch; with a ~4% rate of
cap-length answers almost every batch of 64 had one.

Same arithmetic as `BlockSampler.generate` (and so the released `generate()`):
  * per-row noise keyed by (row seed, the row's own block index, step), so a row's noise does not
    depend on when it joined the batch (bf16 numerics still do: never rely on replaying a seed);
  * rows share the cache column space. A row that joins later is left-padded with invalid
    columns; all rows write their block at the same columns. Each row's valid keys are a
    contiguous suffix, so leading columns that no row uses are sliced off after every block.
    This keeps the storage positions (they drive the model's long-context query scaling,
    floor(pos / 16384)) bounded by the longest live row.
  * snapshots: at scheduled (block, step) pairs the sampler records the denoiser inputs
    (z_t, self-cond), the guided estimate, the clean estimate after score temperature (the
    quantity that drives the DDIM update, i.e. what guidance will move), and the PCA-projected
    last hidden states of the conditional pass.
  * out-of-memory anywhere in a block: every live row goes back to the queue (it restarts from
    scratch; nothing partial is kept) and the number of slots shrinks to 3/4.
"""
from __future__ import annotations

import collections
import random
import time

import torch

from .sigma import BlockSampler

MAX_STORAGE_POS = 16384          # the model's llama4 query scaling changes past this storage position


class _Row:
    __slots__ = ("job", "seed", "plen", "nblk", "tokens", "done", "snaps", "cur", "maxtok")

    def __init__(self, job, plen):
        self.job, self.seed, self.plen = job, int(job["seed"]), int(plen)
        self.maxtok = int(job["maxtok"])
        self.nblk, self.tokens, self.done, self.snaps, self.cur = 0, [], False, [], []


class StreamSampler(BlockSampler):
    def __init__(self, model, tok, *, steps=32, block=32, sampler="ddim", schedule="log_snr", guidance=3.0,
                 score_temp=0.3, slots=64, refill=True, snap_blocks=(), snap_step=None, proj=None,
                 hidden_sample=0, check_finite=False, force_oom_once=False, seed=0):
        super().__init__(model, tok, steps=steps, block=block, sampler=sampler, schedule=schedule,
                         check_finite=check_finite)
        self.w, self.tau = float(guidance), float(score_temp)
        self.slots, self.refill = int(slots), bool(refill)
        self.snap_blocks = set(int(b) for b in snap_blocks)
        self.snap_step = snap_step                 # (uid, block) -> step index in [0, steps)
        self.proj = proj                           # {"mean": [H], "comp": [H, d]} or None
        if proj is not None:
            self.proj = {k: proj[k].to(self.device, torch.float32) for k in ("mean", "comp")}
        self.hidden_sample = int(hidden_sample)    # PCA fitting: number of hidden vectors to keep
        self.hbuf, self._hn = [], 0
        self.force_oom_once = bool(force_oom_once)
        self.rng = random.Random(seed)
        self.stats = collections.Counter()
        self._oom_streak = 0
        self._want_h, self._h = False, None
        self._hook = model.encoder.register_forward_hook(self._grab, with_kwargs=True)
        self.rows, self.cache, self.kv, self.C = [], None, None, 0

    def close(self):
        self._hook.remove()

    def _grab(self, module, args, kwargs, out):
        if self._want_h and kwargs.get("cache_mode") == "read":     # the conditional pass only
            self._h = out

    # ------------------------------------------------------------------ batch membership
    def _reset(self):
        self.rows, self.cache, self.kv, self.C = [], None, None, 0

    def _add(self, jobs):
        cache, kv, plen, L = self._encode_prompts([j["ids"] for j in jobs])
        rows = [_Row(j, p) for j, p in zip(jobs, plen.tolist())]
        if self.cache is None:
            self.cache, self.kv, self.C = cache, kv, L
        else:
            C = max(self.C, L)
            old_k, old_v, old_kv = self._lpad(self.cache, self.kv, C - self.C)
            new_k, new_v, new_kv = self._lpad(cache, kv, C - L)
            for li in range(len(old_k)):
                self.cache.keys[li] = torch.cat([old_k[li], new_k[li]], dim=0)
                self.cache.values[li] = torch.cat([old_v[li], new_v[li]], dim=0)
            self.kv, self.C = torch.cat([old_kv, new_kv], dim=0), C
        self.rows += rows
        self.stats["refills"] += 1

    @staticmethod
    def _lpad(cache, kv, n):
        if n == 0:
            return list(cache.keys), list(cache.values), kv
        ks, vs = [], []
        for k, v in zip(cache.keys, cache.values):
            z = torch.zeros(k.shape[0], k.shape[1], n, k.shape[3], dtype=k.dtype, device=k.device)
            ks.append(torch.cat([z, k], dim=2))
            vs.append(torch.cat([z, v], dim=2))
        pad = torch.zeros(kv.shape[0], n, dtype=torch.bool, device=kv.device)
        return ks, vs, torch.cat([pad, kv], dim=1)

    def _select(self, keep):
        idx = torch.tensor(keep, device=self.device)
        for li in range(len(self.cache.keys)):
            self.cache.keys[li] = self.cache.keys[li].index_select(0, idx)
            self.cache.values[li] = self.cache.values[li].index_select(0, idx)
        self.kv = self.kv.index_select(0, idx)
        self.rows = [self.rows[i] for i in keep]

    def _compact(self):
        used = max(r.plen + r.nblk * self.block for r in self.rows)
        lead = self.C - used
        if lead > 0:
            for li in range(len(self.cache.keys)):
                self.cache.keys[li] = self.cache.keys[li][:, :, lead:]
                self.cache.values[li] = self.cache.values[li][:, :, lead:]
            self.kv = self.kv[:, lead:]
            self.C = used
        assert bool(self.kv[:, 0].any()), "compaction left an all-invalid leading column"

    # ------------------------------------------------------------------ one block for every live row
    def _block_pos(self):
        base = torch.tensor([r.plen + r.nblk * self.block for r in self.rows], device=self.device)
        return base[:, None] + torch.arange(self.block, device=self.device)[None]

    def _snap_plan(self):
        plan = collections.defaultdict(list)
        if self.snap_blocks and self.snap_step is not None:
            for ri, r in enumerate(self.rows):
                if r.nblk in self.snap_blocks:
                    plan[int(self.snap_step(r.job["uid"], r.nblk))].append(ri)
        return plan

    def _project(self, h):
        return ((h.float() - self.proj["mean"]) @ self.proj["comp"]).half().cpu()

    def _block(self):
        model, steps = self.model, self.steps
        assert self.C + self.block < MAX_STORAGE_POS, self.C
        block_pos = self._block_pos()
        z = torch.cat([self._row_noise([r.seed], r.nblk) for r in self.rows])
        for r in self.rows:
            r.cur = []
        plan = self._snap_plan()
        x_selfcond = None
        token_ids = None
        for i in range(steps + 1):
            gamma_t = self.grid[i:i + 1]
            want = plan.get(i) if i < steps else None
            sample_h = (self.hidden_sample and self._hn < self.hidden_sample and i < steps
                        and self.rng.random() < 0.1)
            self._want_h = bool(want) or bool(sample_h)
            try:
                logits, x_rec, cond_mean, _ = model._denoise_block(
                    z, gamma_t, self.cache, self.kv, block_pos, self.E, x_selfcond, self.w)
                h = self._h
            finally:
                self._want_h, self._h = False, None
            self.stats["nfe"] += len(self.rows) * (1 if self.w == 1.0 else 2)
            if self.check_finite and not torch.isfinite(x_rec).all():
                raise FloatingPointError(f"non-finite embedding estimate (step {i})")
            if sample_h:
                self._sample_hidden(h)
            if i == steps:
                token_ids = logits.argmax(dim=-1)
                break
            alpha_sq_t = torch.sigmoid(-gamma_t)
            sigma_t = torch.sigmoid(gamma_t).sqrt()
            alpha_t = alpha_sq_t.sqrt()
            x64 = x_rec.double()
            eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
            if self.tau != 1.0:
                eps = eps / self.tau
                x64 = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
            if want:
                hp = self._project(h[want]) if self.proj is not None else None
                for n, ri in enumerate(want):
                    xs = x_selfcond[ri] if x_selfcond is not None else torch.zeros_like(cond_mean[ri])
                    self.rows[ri].cur.append({
                        "blk": self.rows[ri].nblk, "step": i,
                        "h": hp[n] if hp is not None else None,
                        "z": z[ri].half().cpu(), "xsc": xs.half().cpu(), "xg": x_rec[ri].half().cpu(),
                        "eh": x64[ri].half().cpu()})
            x_selfcond = cond_mean.detach().float()
            gamma_s = self.grid[i + 1:i + 2]
            alpha_sq_s = torch.sigmoid(-gamma_s)
            alpha_s = alpha_sq_s.sqrt()
            sigma_s = torch.sigmoid(gamma_s).sqrt()
            if self.sampler == "ddpm":
                c = -torch.expm1(gamma_s - gamma_t)
                nz = torch.cat([self._row_noise([r.seed], r.nblk, step=i) for r in self.rows])
                z = ((1.0 - c) * (alpha_sq_s / alpha_sq_t).sqrt() * z + c * alpha_s * x64
                     + (c * (1.0 - alpha_sq_s)).clamp(min=0).sqrt() * nz)
            else:
                z = alpha_s * x64 + sigma_s * eps
        return token_ids, block_pos

    def _sample_hidden(self, h):
        b, L, _ = h.shape
        n = min(16, self.hidden_sample - self._hn)
        ri = torch.randint(0, b, (n,), generator=torch.Generator().manual_seed(self.rng.randrange(2 ** 31)))
        pi = torch.randint(0, L, (n,), generator=torch.Generator().manual_seed(self.rng.randrange(2 ** 31)))
        self.hbuf.append(h[ri.to(h.device), pi.to(h.device)].half().cpu())
        self._hn += n

    def _advance(self, token_ids, block_pos, emit):
        tok_cpu = token_ids.tolist()
        keep, out = [], []
        for ri, r in enumerate(self.rows):
            r.nblk += 1
            if not r.done:
                for t in tok_cpu[ri]:
                    r.tokens.append(t)
                    if t in self.eos_set:
                        r.done = True
                        break
            r.snaps += r.cur
            r.cur = []
            (out if (r.done or r.nblk * self.block >= r.maxtok) else keep).append(ri)
        self.stats["row_blocks"] += len(self.rows)
        for ri in out:
            r = self.rows[ri]
            emit({"job": r.job, "tokens": r.tokens[:r.maxtok], "blocks": r.nblk, "snaps": r.snaps,
                  "finished": bool(r.done) and len(r.tokens) <= r.maxtok})
        self.stats["emitted"] += len(out)
        if out:
            self._oom_streak = 0
        if not keep:
            self._reset()
            return
        if out:
            idx = torch.tensor(keep, device=self.device)
            token_ids, block_pos = token_ids.index_select(0, idx), block_pos.index_select(0, idx)
            self._select(keep)
        self.kv = torch.cat([self.kv, torch.ones(len(self.rows), self.block, dtype=torch.bool,
                                                 device=self.device)], dim=1)
        self.model._encode_clean(token_ids, self.C, block_pos, self.kv, self.cache)
        self.C += self.block
        self._compact()

    def _oom(self, pending, attempted=None):
        """attempted: rows the failed step tried to hold (live + the ones being added); the new slot
        count is 3/4 of it, so an OOM while filling an empty batch still shrinks it."""
        n = len(self.rows) if attempted is None else int(attempted)
        self._oom_streak += 1
        if n <= 1 or self._oom_streak >= 8:
            raise RuntimeError(f"out of memory with {n} live row(s), {self._oom_streak} OOMs in a row without a "
                               f"finished row: the configuration cannot run on this GPU")
        live = len(self.rows)
        for r in reversed(self.rows):
            pending.appendleft(r.job)
        self._reset()
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        self.slots = max(1, n * 3 // 4)
        self.stats["oom"] += 1
        self.stats["oom_restarted_rows"] += live

    # ------------------------------------------------------------------ main loop
    @torch.no_grad()
    def run(self, jobs, emit, stop=lambda: False, on_block=None, hard_stop=False):
        """jobs: dicts with ids, seed, maxtok, uid (+ anything; returned in emit's 'job').
        emit(result) is called once per finished row. Once stop() is true no new row starts; the
        live rows finish (hard_stop=True: they are dropped). Returns the jobs never finished."""
        pending = collections.deque(jobs)
        self._reset()
        min_refill = max(1, self.slots // 16)
        while True:
            stopping = stop()
            if stopping and hard_stop:
                return [r.job for r in self.rows] + list(pending)
            free = self.slots - len(self.rows)
            want_refill = (not stopping and pending and free > 0
                           and (not self.rows or (self.refill and free >= min(min_refill, len(pending)))))
            if want_refill:
                new = [pending.popleft() for _ in range(min(free, len(pending)))]
                try:
                    self._add(new)
                except torch.cuda.OutOfMemoryError:
                    pending.extendleft(reversed(new))
                    self._oom(pending, attempted=len(self.rows) + len(new))
                    continue
            if not self.rows:
                break
            t = time.time()
            n_rows = len(self.rows)
            try:
                if self.force_oom_once and n_rows >= 2 and self.stats["row_blocks"] > 0:
                    self.force_oom_once = False
                    raise torch.cuda.OutOfMemoryError("forced by the smoke test")
                token_ids, block_pos = self._block()
                self._advance(token_ids, block_pos, emit)
            except torch.cuda.OutOfMemoryError:
                self._oom(pending)
                continue
            if on_block is not None:
                on_block(n_rows, time.time() - t, self.C)
        return list(pending)

    # ------------------------------------------------------------------ memory stress test
    @torch.no_grad()
    def stress(self, rows, ctx):
        """Peak memory of one block at `rows` x `ctx` cache columns (what a cap-length straggler
        forces on every row): two denoiser calls with CFG and one clean-block encode."""
        from importlib import import_module
        mod = import_module(type(self.model).__module__)
        cfg = self.model.config
        dt = self.model._enc_dtype
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
        cache = mod.KVCache(cfg.num_hidden_layers)
        shape = (rows, cfg.num_key_value_heads, ctx, cfg.head_dim)
        cache.keys = [torch.randn(shape, dtype=dt, device=self.device) * 0.1 for _ in range(cfg.num_hidden_layers)]
        cache.values = [torch.randn(shape, dtype=dt, device=self.device) * 0.1 for _ in range(cfg.num_hidden_layers)]
        kv = torch.ones(rows, ctx, dtype=torch.bool, device=self.device)
        pos = ctx + torch.arange(self.block, device=self.device)[None].expand(rows, -1)
        z = torch.randn(rows, self.block, self.ed, dtype=torch.float64, device=self.device)
        xs = torch.randn(rows, self.block, self.ed, device=self.device) * 0.1
        self._want_h = self.proj is not None
        self.model._denoise_block(z, self.grid[:1], cache, kv, pos, self.E, xs, self.w)
        self._want_h, self._h = False, None
        tok = torch.randint(0, 1000, (rows, self.block), device=self.device)
        kv2 = torch.cat([kv, torch.ones(rows, self.block, dtype=torch.bool, device=self.device)], dim=1)
        self.model._encode_clean(tok, ctx, pos, kv2, cache)
        self.model._denoise_block(z, self.grid[1:2], cache, kv2, pos + self.block, self.E, xs, self.w)
        peak = torch.cuda.max_memory_allocated() / 2 ** 30 if self.device.type == "cuda" else 0.0
        del cache, kv, kv2
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return peak
