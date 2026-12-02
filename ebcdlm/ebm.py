"""LoRA-Sigma Energy-Based Model (Step 1: Gate 2 verifier + Step 2/3 end-to-end latent EBM).

Design goals:
  * Keeps the base Sigma-3B weights 100% frozen (zero extra base-model VRAM).
  * Pure-PyTorch LoRA adapters on `model.encoder.layers` with a fast `ebm_mode(enabled)` toggle:
      - enabled=False -> bit-for-bit identical to frozen Sigma for generation;
      - enabled=True  -> evaluates EBM logit s = -E_phi(...) with full transformer attention over
                         the prompt, committed prefix, and current block.
  * Two unified forward modes sharing the same backbone + LoRA + EnergyReadout:
      1. `forward_clean(ids, key_valid)`: full clean token sequence [prompt, blk_0, ..., blk_{b-1}].
      2. `forward_latent(prefix_ids, prefix_valid, x_est, z_t, gamma_t)`: clean prefix tokens +
         32-token continuous block embedded via differentiable soft-lookup into Sigma's token
         embeddings (using `replaid_embedding_matrix` and `encoder.embed_tokens`) plus a
         zero-initialized residual MLP over (x_est, z_t, gamma_t). Gradients d(logit)/d(x_est)
         and d(logit)/d(z_t) flow end-to-end through all encoder layers (no `h.detach()`).
  * Saves ONLY trainable parameters (~50-100 MB per checkpoint), never the frozen 3B weights.
"""
from __future__ import annotations

import contextlib
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ LoRA + checkpointing
class LoRALinear(nn.Module):
    """Drop-in wrapper for a frozen nn.Linear with toggleable low-rank residual (fp32 master weights)."""

    def __init__(self, base: nn.Linear, r: int = 16, alpha: float = 32.0, dropout: float = 0.05):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.r = int(r)
        self.alpha = float(alpha)
        self.scale = self.alpha / max(1, self.r)
        self.enabled = True
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev = base.weight.device
        self.lora_A = nn.Parameter(torch.empty(self.r, base.in_features, device=dev, dtype=torch.float32))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, self.r, device=dev, dtype=torch.float32))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.base(x)
        if not self.enabled:
            return out
        dt = x.dtype
        h = F.linear(self.drop(x), self.lora_A.to(dt))
        delta = F.linear(h, self.lora_B.to(dt)) * self.scale
        return out + delta


class _CheckpointedLayer(nn.Module):
    """Transparent gradient-checkpointing wrapper for a transformer block when cache is None."""

    def __init__(self, layer: nn.Module):
        super().__init__()
        self.layer = layer
        self.grad_ckpt = False

    def forward(self, *args, **kwargs):
        has_cache = kwargs.get("cache") is not None or any(hasattr(a, "keys") and hasattr(a, "values") for a in args)
        if self.grad_ckpt and self.training and not has_cache:
            from torch.utils.checkpoint import checkpoint
            return checkpoint(self.layer, *args, use_reentrant=False, **kwargs)
        return self.layer(*args, **kwargs)


def attach_lora(encoder: nn.Module, r: int = 16, alpha: float = 32.0, dropout: float = 0.05,
                targets: tuple[str, ...] | None = None, start_layer: int = 0) -> list[LoRALinear]:
    """Wraps nn.Linear modules inside `encoder.layers[start_layer:]` with LoRALinear.

    Idempotent: never double-wraps an existing LoRALinear or its `.base` linear layer.
    If `targets` is None, wraps every nn.Linear in those layers (attention + MLP projections).
    """
    layers = encoder.layers
    created: list[LoRALinear] = []

    def _walk(parent: nn.Module) -> None:
        for child_name, child in list(parent.named_children()):
            if isinstance(child, LoRALinear):
                created.append(child)
                continue
            if isinstance(child, nn.Linear):
                if targets is None or child_name in targets:
                    wrapped = LoRALinear(child, r=r, alpha=alpha, dropout=dropout)
                    setattr(parent, child_name, wrapped)
                    created.append(wrapped)
            else:
                _walk(child)

    for li in range(max(0, int(start_layer)), len(layers)):
        layer = layers[li]
        root = layer.layer if isinstance(layer, _CheckpointedLayer) else layer
        _walk(root)
    return created


def enable_grad_checkpointing(encoder: nn.Module, enabled: bool = True, start_layer: int = 0) -> None:
    layers = encoder.layers
    for i in range(len(layers)):
        if not isinstance(layers[i], _CheckpointedLayer):
            layers[i] = _CheckpointedLayer(layers[i])
        layers[i].grad_ckpt = bool(enabled) and (i >= int(start_layer))


def set_lora_enabled(encoder: nn.Module, enabled: bool) -> None:
    for mod in encoder.modules():
        if isinstance(mod, LoRALinear):
            mod.enabled = bool(enabled)


@contextlib.contextmanager
def lora_disabled(encoder: nn.Module):
    prev = [(m, m.enabled) for m in encoder.modules() if isinstance(m, LoRALinear)]
    for m, _ in prev:
        m.enabled = False
    try:
        yield
    finally:
        for m, st in prev:
            m.enabled = st


# ------------------------------------------------------------------ readout + latent input
class EnergyReadout(nn.Module):
    """Maps final-block hidden states [B, T, H] -> scalar logit s = -E_phi(state).

    Combines learned attention pooling over the last block with the final valid token so the head
    captures both fine-grained local tokens (numbers/signs/equations) and the causal end summary.
    """

    def __init__(self, hidden_size: int, dropout: float = 0.1, mlp_dim: int = 256):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.attn_score = nn.Linear(hidden_size, 1)
        self.mlp = nn.Sequential(
            nn.Linear(2 * hidden_size, mlp_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(mlp_dim, 1),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    def forward(self, tail_h: torch.Tensor, tail_valid: torch.Tensor | None = None) -> torch.Tensor:
        """tail_h: [B, T, H], tail_valid: [B, T] bool (True = valid, last position always valid)."""
        h = self.norm(tail_h.float())
        a = self.attn_score(h).squeeze(-1)
        if tail_valid is not None:
            a = a.masked_fill(~tail_valid, -1e9)
        w = torch.softmax(a, dim=-1)
        pooled = (h * w.unsqueeze(-1)).sum(dim=1)
        last = h[:, -1]
        return self.mlp(torch.cat([pooled, last], dim=-1)).squeeze(-1)


class LatentBlockEmbedder(nn.Module):
    """Smoothly embeds a 32-token continuous block (x_est, z_t, gamma_t) into Sigma's encoder space H.

    Uses two complementary paths:
      1. Differentiable soft-lookup from x_est [B, 32, D] into Sigma's frozen 16D token table E_16
         and frozen encoder embedding table W_tok: at clean x_0 = E_16[w], this aligns directly
         with Sigma's pretrained token manifold, while remaining smooth w.r.t. x_est.
      2. Zero-initialized residual MLP over (x_est, z_t, Fourier(gamma_norm)) so gradients never
         vanish near discrete vertices and the model can use noise level + z_t directly.
    """

    def __init__(self, hidden_size: int, embed_dim: int, g_lo: float, g_hi: float,
                 init_temp: float = 1.0, gamma_dim: int = 32, hidden_mlp: int = 512):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.embed_dim = int(embed_dim)
        self.g_lo = float(g_lo)
        self.g_hi = float(g_hi)
        self.gamma_dim = int(gamma_dim)
        self.log_temp = nn.Parameter(torch.tensor(math.log(max(1e-3, float(init_temp))), dtype=torch.float32))
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), gamma_dim // 2, dtype=torch.float32))
        self.register_buffer("gamma_freqs", freqs)
        in_dim = 2 * embed_dim + gamma_dim
        self.mlp = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, hidden_mlp),
            nn.SiLU(),
            nn.Linear(hidden_mlp, hidden_size),
        )
        nn.init.normal_(self.mlp[-1].weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.mlp[-1].bias)

    @staticmethod
    @torch.no_grad()
    def estimate_init_temp(E16: torch.Tensor) -> float:
        """Calibrates initial soft-lookup temperature from median nearest-neighbor squared distance."""
        E = E16.float()
        n = E.shape[0]
        if n <= 2:
            return 1.0
        idx = torch.linspace(0, n - 1, min(256, n), device=E.device).long()
        sub = E[idx]
        d2 = (sub.pow(2).sum(1, keepdim=True) + E.pow(2).sum(1)[None] - 2.0 * (sub @ E.T)).clamp_min(0.0)
        d2[torch.arange(len(idx), device=E.device), idx] = float("inf")
        nn_d2 = d2.min(dim=1).values.median().item()
        return float(max(0.05, min(10.0, 0.5 * nn_d2)))

    def _gamma_feat(self, gamma_t: torch.Tensor, B: int, T: int) -> torch.Tensor:
        g = gamma_t.float().reshape(-1)
        if g.numel() == 1:
            g = g.expand(B)
        span = max(1e-4, self.g_hi - self.g_lo)
        gn = (2.0 * (g - self.g_lo) / span - 1.0).clamp(-2.0, 2.0)
        ang = gn[:, None] * self.gamma_freqs[None, :] * math.pi
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return feat[:, None, :].expand(B, T, -1)

    def forward(self, x_est: torch.Tensor, z_t: torch.Tensor, gamma_t: torch.Tensor,
                E16: torch.Tensor, W_tok: torch.Tensor) -> torch.Tensor:
        """x_est, z_t: [B, T, D]; gamma_t: [B] or [1]; E16: [V, D] fp32; W_tok: [V, H]."""
        B, T, D = x_est.shape
        x_f = x_est.float()
        E_f = E16.float()
        E_sq = E_f.pow(2).sum(dim=-1)                                   # [V]
        temp = self.log_temp.exp().clamp(min=1e-3, max=100.0)
        # Chunk over batch if large to keep [chunk*T, V] memory bounded
        chunk = max(1, 512 // max(1, T))
        soft_parts = []
        for s in range(0, B, chunk):
            xf = x_f[s:s + chunk].reshape(-1, D)
            d2 = (xf.pow(2).sum(dim=-1, keepdim=True) + E_sq[None, :] - 2.0 * (xf @ E_f.T)).clamp_min(0.0)
            probs = torch.softmax(-d2 / temp, dim=-1)
            emb = probs.to(W_tok.dtype) @ W_tok
            soft_parts.append(emb.view(-1, T, W_tok.shape[-1]))
        soft_emb = torch.cat(soft_parts, dim=0)
        gf = self._gamma_feat(gamma_t, B, T)
        delta = self.mlp(torch.cat([x_f, z_t.float(), gf], dim=-1)).to(W_tok.dtype)
        return soft_emb + delta


# ------------------------------------------------------------------ full EBM wrapper
class SigmaEBM(nn.Module):
    """Frozen Sigma-3B encoder + LoRA adapters + EnergyReadout (+ optional LatentBlockEmbedder).

    Output is the scalar value logit `s = -E_phi(state)` (higher = higher probability of success).
    """

    def __init__(self, base_model: nn.Module, *, r: int = 16, alpha: float = 32.0, dropout: float = 0.05,
                 start_layer: int = 0, targets: tuple[str, ...] | None = None, block: int = 32,
                 with_latent: bool = False, grad_ckpt: bool = True):
        super().__init__()
        self.base = base_model
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.block = int(block)
        self.hidden_size = int(base_model.config.hidden_size)
        self.embed_dim = int(base_model.config.embed_dim)
        self.lora_cfg = {"r": int(r), "alpha": float(alpha), "dropout": float(dropout),
                         "start_layer": int(start_layer), "targets": list(targets) if targets else None,
                         "block": self.block, "with_latent": bool(with_latent)}
        self.lora_modules = attach_lora(self.base.encoder, r=r, alpha=alpha, dropout=dropout,
                                        targets=targets, start_layer=start_layer)
        enable_grad_checkpointing(self.base.encoder, grad_ckpt, start_layer=0 if with_latent else start_layer)
        dev = self.base.encoder.embed_tokens.weight.device
        self.readout = EnergyReadout(self.hidden_size, dropout=dropout).to(dev)
        with torch.no_grad():
            g0, g1 = self.base.gamma_bounds()
            g_lo, g_hi = float(min(g0, g1)), float(max(g0, g1))
            E16 = self.base.replaid_embedding_matrix().detach().float().to(dev)
        self.register_buffer("E16", E16, persistent=False)
        self.g_lo, self.g_hi = g_lo, g_hi
        if with_latent:
            init_temp = LatentBlockEmbedder.estimate_init_temp(E16)
            self.latent_in = LatentBlockEmbedder(
                self.hidden_size, self.embed_dim, g_lo, g_hi, init_temp=init_temp
            ).to(dev)
        else:
            self.latent_in = None

    def set_grad_checkpointing(self, enabled: bool) -> None:
        sl = 0 if self.latent_in is not None else self.lora_cfg["start_layer"]
        enable_grad_checkpointing(self.base.encoder, enabled, start_layer=sl)

    def ensure_latent(self) -> None:
        if self.latent_in is None:
            dev = self.base.encoder.embed_tokens.weight.device
            init_temp = LatentBlockEmbedder.estimate_init_temp(self.E16)
            self.latent_in = LatentBlockEmbedder(
                self.hidden_size, self.embed_dim, self.g_lo, self.g_hi, init_temp=init_temp
            ).to(dev)
            self.lora_cfg["with_latent"] = True

    def reset_trainable(self) -> None:
        for m in self.lora_modules:
            m.reset_parameters()
        dev = self.base.encoder.embed_tokens.weight.device
        self.readout = EnergyReadout(self.hidden_size, dropout=self.lora_cfg["dropout"]).to(dev)
        if self.latent_in is not None:
            init_temp = LatentBlockEmbedder.estimate_init_temp(self.E16)
            self.latent_in = LatentBlockEmbedder(
                self.hidden_size, self.embed_dim, self.g_lo, self.g_hi, init_temp=init_temp
            ).to(dev)

    def trainable_state_dict(self) -> dict[str, torch.Tensor]:
        """Returns ONLY the trainable parameters (LoRA + readout + latent_in) on CPU."""
        return {k: v.detach().cpu() for k, v in self.named_parameters() if v.requires_grad}

    def load_trainable_state_dict(self, state: dict[str, torch.Tensor], strict: bool = True) -> None:
        cur = dict(self.named_parameters())
        missing = [k for k, p in cur.items() if p.requires_grad and k not in state]
        unexpected = [k for k in state if k not in cur]
        if strict and (missing or unexpected):
            raise RuntimeError(f"trainable state mismatch: missing={missing[:5]}, unexpected={unexpected[:5]}")
        with torch.no_grad():
            for k, t in state.items():
                if k in cur:
                    cur[k].copy_(t.to(cur[k].device, cur[k].dtype))

    def num_trainable_params(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    @staticmethod
    def _causal_mask(kv: torch.Tensor) -> torch.Tensor:
        L = kv.shape[1]
        q = torch.arange(L, device=kv.device)
        mask = (q[None, :, None] >= q[None, None, :]) & kv[:, None, :]
        return mask | torch.eye(L, dtype=torch.bool, device=kv.device)[None]

    @staticmethod
    def _prefix_plus_block_mask(prefix_kv: torch.Tensor, block_len: int) -> torch.Tensor:
        """Causal mask on prefix positions + full bidirectional attention inside the trailing block."""
        B, Lp = prefix_kv.shape
        dev = prefix_kv.device
        L = Lp + block_len
        kv = torch.cat([prefix_kv, torch.ones(B, block_len, dtype=torch.bool, device=dev)], dim=1)
        q = torch.arange(L, device=dev)
        causal = q[None, :, None] >= q[None, None, :]
        in_block = (q[None, :, None] >= Lp) & (q[None, None, :] >= Lp)
        mask = (causal | in_block) & kv[:, None, :]
        return mask | torch.eye(L, dtype=torch.bool, device=dev)[None]

    def forward_clean(self, ids: torch.Tensor, kv: torch.Tensor) -> torch.Tensor:
        """Left-padded clean token IDs [B, L] + bool key_valid [B, L] -> logits [B]."""
        set_lora_enabled(self.base.encoder, True)
        L = ids.shape[1]
        pos = (kv.long().cumsum(dim=1) - 1).clamp_min(0)
        q = torch.arange(L, device=ids.device)
        mask = self._causal_mask(kv)
        emb = self.base.encoder.embed_tokens(ids)
        # Only force requires_grad on input when layer 0 has LoRA AND grad checkpointing is active;
        # when start_layer > 0, frozen bottom layers skip autograd completely (~3-4x faster!).
        if self.training and self.lora_cfg["start_layer"] == 0:
            emb = emb.detach().requires_grad_(True)
        hid = self.base.encoder(emb, position_ids=pos, storage_positions=q,
                                attn_mask=mask.unsqueeze(1), cache=None, cache_mode=None)
        tail = min(self.block, L)
        return self.readout(hid[:, -tail:], kv[:, -tail:])

    def forward_latent(self, prefix_ids: torch.Tensor, prefix_kv: torch.Tensor,
                       x_est: torch.Tensor, z_t: torch.Tensor, gamma_t: torch.Tensor) -> torch.Tensor:
        """Left-padded clean prefix [B, Lp] + continuous block (x_est, z_t [B, T, 16], gamma_t) -> logits [B].

        Gradients w.r.t. x_est and z_t flow end-to-end through the LoRA-Sigma encoder.
        """
        assert self.latent_in is not None, "SigmaEBM was built with with_latent=False"
        set_lora_enabled(self.base.encoder, True)
        B, Lp = prefix_ids.shape
        T = x_est.shape[1]
        L = Lp + T
        dev = prefix_ids.device
        W_tok = self.base.encoder.embed_tokens.weight
        blk_emb = self.latent_in(x_est, z_t, gamma_t, self.E16, W_tok)
        if Lp > 0:
            pre_emb = self.base.encoder.embed_tokens(prefix_ids).detach()
            emb = torch.cat([pre_emb, blk_emb], dim=1)
            kv = torch.cat([prefix_kv, torch.ones(B, T, dtype=torch.bool, device=dev)], dim=1)
            mask = self._prefix_plus_block_mask(prefix_kv, T)
        else:
            emb = blk_emb
            kv = torch.ones(B, T, dtype=torch.bool, device=dev)
            mask = torch.ones(B, T, T, dtype=torch.bool, device=dev)
        pos = (kv.long().cumsum(dim=1) - 1).clamp_min(0)
        q = torch.arange(L, device=dev)
        hid = self.base.encoder(emb, position_ids=pos, storage_positions=q,
                                attn_mask=mask.unsqueeze(1), cache=None, cache_mode=None)
        return self.readout(hid[:, -T:], None)

    def forward(self, mode: str, *args, **kwargs) -> torch.Tensor:
        if mode == "clean":
            return self.forward_clean(*args, **kwargs)
        if mode == "latent":
            return self.forward_latent(*args, **kwargs)
        raise ValueError(f"unknown mode: {mode}")
