"""Loading and batched block-diffusion sampling for Nemotron-Labs-Sigma.

`BlockSampler.generate` re-implements the released `model.generate()` loop on top of the model's own
`_denoise_block` / `_encode_clean`, with the same arithmetic, plus what the experiments need:
  * per-row noise from a per-row seed, both the block's initial noise and every DDPM transition
    (keyed by row seed, block and step; results do not depend on batch composition, and
    every (w, tau) config sees the same noise for the same (prompt, sample) -> paired comparisons);
  * per-row EOS stopping: finished rows are dropped from the batch (and the KV cache) at block
    boundaries, so one long answer does not keep the whole batch busy;
  * a NaN-safe prompt encoding for left-padded batches (a padded query with no visible key gives
    NaN in SDPA, which leaks into real rows through 0 * NaN);
  * `noise="shared"` reproduces the released generate() bit for bit (checked in the smoke run).

`load_model` is ported from dlm24/src/sigma_ops.py (fixes needed for the released checkpoint).
"""
from __future__ import annotations

import glob
import json
import math
import os

import torch

FP32_MODULES = ("gamma_bounds.", "noise_schedule.", "replaid_embedding_matrix.", "replaid_input_linear.",
                "replaid_selfcond_linear.", "replaid_gamma_linear.")


# ------------------------------------------------------------------ loading
def _checkpoint_tensors(path, prefixes):
    out = {}
    if not os.path.isdir(str(path)):
        return out
    from safetensors import safe_open
    idx = os.path.join(str(path), "model.safetensors.index.json")
    if os.path.exists(idx):
        wm = json.load(open(idx, encoding="utf-8"))["weight_map"]
        files = {}
        for k, f in wm.items():
            if k.startswith(prefixes):
                files.setdefault(f, []).append(k)
    else:
        files = {os.path.basename(f): None for f in glob.glob(os.path.join(str(path), "*.safetensors"))}
    for f, keys in files.items():
        with safe_open(os.path.join(str(path), f), "pt") as h:
            for k in (keys if keys is not None else h.keys()):
                if k.startswith(prefixes):
                    out[k] = h.get_tensor(k)
    return out


def load_model(path, device, dtype=None, allow_distilled=False):
    """Returns (model, tokenizer); the model is frozen, in eval mode, on `device`."""
    from transformers import AutoConfig, AutoModel, AutoTokenizer
    device = torch.device(device)
    if dtype is None:
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    kw = {"trust_remote_code": True}
    tok = AutoTokenizer.from_pretrained(path, **kw)
    cfg = AutoConfig.from_pretrained(path, **kw)
    ckpt = _checkpoint_tensors(path, FP32_MODULES)
    # The released config does not name the schedule parameterization; the weights hold the
    # MS-SUSReg one. Without this the legacy modules are built and the trained gamma bounds are
    # silently replaced by the defaults (-3, 6): every noise level of the sampler would be wrong.
    if "gamma_bounds.endpoint_values" in ckpt:
        cfg.schedule_parameterization = "projected_bernstein"
        if "noise_schedule.increment_values" in ckpt:
            cfg.schedule_degree = int(ckpt["noise_schedule.increment_values"].numel())
    try:
        model, info = AutoModel.from_pretrained(path, config=cfg, dtype=dtype, output_loading_info=True, **kw)
    except TypeError:                                                    # transformers < 4.56
        model, info = AutoModel.from_pretrained(path, config=cfg, torch_dtype=dtype, output_loading_info=True, **kw)
    missing = [k for k in info.get("missing_keys", []) if not k.startswith("ar_head")]
    if missing:
        raise RuntimeError(f"weights missing from the checkpoint (they would be random): {missing[:8]}")
    # Non-persistent RoPE buffers are left uninitialised by transformers 5 (meta-device init and a
    # no-op _init_weights): the model then emits only <unk>. Recompute them from the config.
    rot = model.encoder.rotary_emb
    fresh = type(rot)(model.config)
    rot.inv_freq = fresh.inv_freq.to(rot.inv_freq.device if rot.inv_freq.device.type != "meta" else "cpu")
    rot.attention_scaling = fresh.attention_scaling
    # Small diffusion modules in fp32 with the exact checkpoint values (bf16 shifts the noise levels).
    for name in FP32_MODULES:
        mod = getattr(model, name.rstrip("."), None)
        if mod is not None:
            mod.float()
    with torch.no_grad():
        params = dict(model.named_parameters())
        for k, t in ckpt.items():
            if k in params:
                params[k].data = t.to(params[k].device, torch.float32)
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    assert torch.isfinite(model.encoder.rotary_emb.inv_freq).all()
    if "gamma_bounds.endpoint_values" in ckpt:
        got = torch.stack(list(model.gamma_bounds())).float().cpu()
        assert torch.allclose(got, ckpt["gamma_bounds.endpoint_values"].float(), atol=1e-4), got
    if not allow_distilled:
        assert getattr(model.config, "native_family", None) is None, "distilled variants are not supported"
    return model, tok


def eos_ids(tok):
    ids = {int(tok.eos_token_id)}
    for t in ("<|im_end|>", "</s>"):
        i = tok.convert_tokens_to_ids(t)
        if isinstance(i, int) and i != tok.unk_token_id:
            ids.add(i)
    return sorted(ids)


def build_prompt(tok, user_text, enable_thinking=False):
    msgs = [{"role": "system", "content": ""}, {"role": "user", "content": user_text}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                   enable_thinking=enable_thinking)


# ------------------------------------------------------------------ sampler
class BlockSampler:
    def __init__(self, model, tok, steps=32, block=32, sampler="ddim", schedule="log_snr", time_rho=7.0,
                 check_finite=False):
        assert sampler in ("ddim", "ddpm", "fresh_x0")
        self.model, self.tok = model, tok
        self.steps, self.block, self.sampler = int(steps), int(block), sampler
        self.device = model.diffusion_head.weight.device
        self.ed = model.config.embed_dim
        self.eos = torch.tensor(eos_ids(tok), device=self.device)
        self.eos_set = set(self.eos.tolist())
        self.pad_id = model.config.pad_token_id if model.config.pad_token_id is not None else 0
        self.check_finite = check_finite
        with torch.no_grad():
            g0, g1 = model.gamma_bounds()
            if schedule == "log_snr":
                self.grid = model._log_snr_gamma_grid(self.steps, g0, g1, self.device)
            else:
                self.grid = model._edm_sigma_gamma_grid(self.steps, g0, g1, time_rho, self.device)
            self.E = model.replaid_embedding_matrix().float()

    # -- helpers ------------------------------------------------------------
    def _encode_prompts(self, prompts):
        """Left-pads, encodes the prompts into a fresh KV cache. Returns (cache, key_valid, lengths, L)."""
        from importlib import import_module
        mod = import_module(type(self.model).__module__)
        b = len(prompts)
        L = max(len(p) for p in prompts)
        ids = torch.full((b, L), self.pad_id, dtype=torch.long, device=self.device)
        key_valid = torch.zeros(b, L, dtype=torch.bool, device=self.device)
        for i, p in enumerate(prompts):
            ids[i, L - len(p):] = torch.tensor(p, dtype=torch.long, device=self.device)
            key_valid[i, L - len(p):] = True
        pos = (key_valid.long().cumsum(dim=1) - 1).clamp_min(0)
        cache = mod.KVCache(self.model.config.num_hidden_layers)
        q = torch.arange(L, device=self.device)
        mask = (q[None, :, None] >= q[None, None, :]) & key_valid[:, None, :]
        mask = mask | torch.eye(L, dtype=torch.bool, device=self.device)[None]   # padded rows see themselves
        self.model.encoder(self.model.encoder.embed_tokens(ids), position_ids=pos, storage_positions=q,
                           attn_mask=mask.unsqueeze(1), cache=cache, cache_mode="write")
        return cache, key_valid, key_valid.long().sum(dim=1), L

    def _row_noise(self, seeds, block_idx, step=None):
        """Noise of each row as a function of (row seed, block, step) only: independent of the batch
        composition, the GPU count and when other rows stop. step=None: the block's initial noise;
        step=i: the DDPM transition noise after denoiser call i."""
        zs = []
        for s in seeds:
            g = torch.Generator(device=self.device)
            extra = 0 if step is None else (int(step) + 1) * 104729
            g.manual_seed((int(s) * 1000003 + block_idx * 7919 + extra + 17) % (2 ** 63 - 1))
            zs.append(torch.randn(self.block, self.ed, device=self.device, dtype=torch.float64, generator=g))
        return torch.stack(zs)

    # -- main ---------------------------------------------------------------
    @torch.no_grad()
    def generate(self, prompts, seeds=None, guidance=3.0, score_temp=0.3, max_new_tokens=1024,
                 stop_at_eos=True, noise="per_row", generator=None):
        """prompts: list of token-id lists. Returns (rows, stats).

        rows[i] = {"tokens": generated ids up to and including the first EOS (or the cap),
                   "finished": EOS seen, "blocks": blocks computed for this row}
        stats = {"row_blocks": sum of blocks over rows, "nfe": denoiser forward rows*calls}
        """
        model, block, steps = self.model, self.block, self.steps
        b = len(prompts)
        if noise == "per_row":
            assert seeds is not None and len(seeds) == b
        cache, key_valid, prompt_lengths, L = self._encode_prompts(prompts)
        num_blocks = math.ceil(max_new_tokens / block)
        alive = list(range(b))                  # original row index of each current batch row
        out = [[] for _ in range(b)]
        done = [False] * b
        nblk = [0] * b
        row_blocks = 0
        nfe = 0
        cfg_mult = 1 if float(guidance) == 1.0 else 2
        ctx_len = L                             # current cache length (same for all rows)
        for block_idx in range(num_blocks):
            cur = len(alive)
            block_pos = prompt_lengths[:, None] + block_idx * block + torch.arange(block, device=self.device)[None]
            if noise == "per_row":
                z = self._row_noise([seeds[i] for i in alive], block_idx)
            else:
                z = torch.randn(cur, block, self.ed, device=self.device, dtype=torch.float64, generator=generator)
            x_selfcond = None
            for i in range(steps + 1):
                gamma_t = self.grid[i:i + 1]
                logits, x_reconst, cond_mean, _ = model._denoise_block(
                    z, gamma_t, cache, key_valid, block_pos, self.E, x_selfcond, guidance)
                nfe += cur * cfg_mult
                if self.check_finite and not torch.isfinite(x_reconst).all():
                    raise FloatingPointError(f"non-finite embedding estimate (block {block_idx}, step {i})")
                if i == steps:
                    token_ids = logits.argmax(dim=-1)
                    break
                x_selfcond = cond_mean.detach().float()
                alpha_sq_t = torch.sigmoid(-gamma_t)
                sigma_t = torch.sigmoid(gamma_t).sqrt()
                alpha_t = alpha_sq_t.sqrt()
                x64 = x_reconst.double()
                eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
                if score_temp != 1.0:
                    eps = eps / float(score_temp)
                    x64 = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
                gamma_s = self.grid[i + 1:i + 2]
                alpha_sq_s = torch.sigmoid(-gamma_s)
                alpha_s = alpha_sq_s.sqrt()
                sigma_s = torch.sigmoid(gamma_s).sqrt()
                if self.sampler == "ddpm":
                    c = -torch.expm1(gamma_s - gamma_t)
                    if noise == "per_row":
                        nz = self._row_noise([seeds[r] for r in alive], block_idx, step=i)
                    else:
                        nz = torch.randn(z.shape, device=self.device, dtype=z.dtype, generator=generator)
                    z = ((1.0 - c) * (alpha_sq_s / alpha_sq_t).sqrt() * z + c * alpha_s * x64
                         + (c * (1.0 - alpha_sq_s)).clamp(min=0).sqrt() * nz)
                elif self.sampler == "fresh_x0":
                    if noise == "per_row":
                        nz = self._row_noise([seeds[r] for r in alive], block_idx, step=i)
                    else:
                        nz = torch.randn(z.shape, device=self.device, dtype=z.dtype, generator=generator)
                    z = alpha_s * x64 + sigma_s * nz
                else:
                    z = alpha_s * x64 + sigma_s * eps
            # bookkeeping per row
            row_blocks += cur
            tok_cpu = token_ids.tolist()
            for r, orig in enumerate(alive):
                nblk[orig] += 1
                if not done[orig]:
                    toks = tok_cpu[r]
                    for t in toks:
                        out[orig].append(t)
                        if t in self.eos_set:
                            done[orig] = True
                            break
            if block_idx + 1 >= num_blocks:
                break
            keep = list(range(cur))
            if stop_at_eos:
                keep = [r for r, orig in enumerate(alive) if not done[orig]]
                if not keep:
                    break
            if len(keep) < cur:                  # drop finished rows from batch and cache
                idx = torch.tensor(keep, device=self.device)
                for li in range(len(cache.keys)):
                    cache.keys[li] = cache.keys[li].index_select(0, idx)
                    cache.values[li] = cache.values[li].index_select(0, idx)
                key_valid = key_valid.index_select(0, idx)
                prompt_lengths = prompt_lengths.index_select(0, idx)
                block_pos = block_pos.index_select(0, idx)
                token_ids = token_ids.index_select(0, idx)
                alive = [alive[r] for r in keep]
            key_valid = torch.cat([key_valid, torch.ones(len(alive), block, dtype=torch.bool,
                                                         device=self.device)], dim=1)
            model._encode_clean(token_ids, ctx_len, block_pos, key_valid, cache)
            ctx_len += block
        rows = []
        for i in range(b):
            toks = out[i][:max_new_tokens]
            rows.append({"tokens": toks, "finished": bool(done[i]) and len(out[i]) <= max_new_tokens,
                         "blocks": nblk[i]})
        return rows, {"row_blocks": row_blocks, "nfe": nfe}

    def decode(self, tokens):
        cut = [t for t in tokens if t not in self.eos_set]
        return self.tok.decode(cut, skip_special_tokens=True)
