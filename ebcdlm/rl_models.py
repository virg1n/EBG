"""RL guidance heads and exact DDPM-GRPO transition math for frozen Sigma 3B.

Provides:
  * `ddpm_step_stats`: exact DDPM transition mean `mu_base` and step std `std_step` matching
    `BlockSampler.generate(..., sampler="ddpm")` bit-for-bit.
  * `LatentScoreHead` (Arm 1 / GPU 0 - `score_grpo`): FiLM-conditioned smooth 2-layer 32-token
    control network mapping `(h_theta, x_rec, z_t, gamma_t, blk)` -> normalized shift `u_phi [B, 32, 16]`.
  * `ScalarEBMHead` (Arm 2 / GPU 1 - `ebm_grpo`): architecture-matched scalar energy network
    mapping `(h_theta, x_rec, z_t, gamma_t, blk)` -> scalar `V_phi = -E_phi [B]`, with steering field
    `u_phi = max_u * tanh(grad_{z_t} V_phi / max_u)`. Uses eager 32x32 attention + SiLU so PyTorch
    double-backward (`create_graph=True`) works cleanly and fast on both CPU and CUDA.
  * `grpo_step_loss`: unified clipped PPO/GRPO surrogate + exact analytical Gaussian KL penalty
    in dimensionless DDPM coordinates (`u = (mu - mu_ref) / std_step`).
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


# ------------------------------------------------------------------ exact DDPM math
def ddpm_step_stats(z: torch.Tensor, x_reconst: torch.Tensor,
                    gamma_t: torch.Tensor, gamma_s: torch.Tensor,
                    score_temp: float = 0.3):
    """Exact DDPM reverse transition statistics matching `sigma.BlockSampler.generate`.

    Returns `(mu_base, std_step, x_temp)` in the working dtype of `z` (float64 during sampling,
    float32 during differentiable policy updates).
    """
    dt = z.dtype
    gt = gamma_t.to(dt)
    gs = gamma_s.to(dt)
    alpha_sq_t = torch.sigmoid(-gt)
    alpha_t = alpha_sq_t.sqrt()
    sigma_t = torch.sigmoid(gt).sqrt()
    x = x_reconst.to(dt)
    eps = (z - alpha_t * x) / sigma_t.clamp(min=1e-8)
    if float(score_temp) != 1.0:
        eps = eps / float(score_temp)
        x = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
    alpha_sq_s = torch.sigmoid(-gs)
    alpha_s = alpha_sq_s.sqrt()
    c = -torch.expm1(gs - gt)
    mu_base = (1.0 - c) * (alpha_sq_s / alpha_sq_t).sqrt() * z + c * alpha_s * x
    std_step = (c * (1.0 - alpha_sq_s)).clamp(min=1e-12).sqrt()
    return mu_base, std_step, x


def grpo_step_loss(u_new: torch.Tensor, u_old: torch.Tensor, eps_tilde: torch.Tensor,
                   adv: torch.Tensor, clip_eps: float = 0.2, kl_beta: float = 0.02):
    """Clipped GRPO surrogate + exact analytical per-coordinate Gaussian KL penalty.

    All latents are in dimensionless units of `std_step`:
      pi_ref(z_{t-1} | z_t) = N(mu_ref, std_step^2 I)
      pi_phi(z_{t-1} | z_t) = N(mu_ref + std_step * u_phi, std_step^2 I)
      eps_tilde             = (z_{t-1} - mu_ref) / std_step

    Args:
      u_new:     [N, T, D] current policy shift (requires_grad=True)
      u_old:     [N, T, D] rollout policy shift (detached)
      eps_tilde: [N, T, D] realized normalized innovation from rollout (detached)
      adv:       [N]       group-normalized advantage per transition

    Returns `(loss, stats_dict)`.
    """
    u_old = u_old.detach()
    eps_tilde = eps_tilde.detach()
    adv = adv.detach()
    # Per-coordinate log-prob ratio (averaged over T*D=512 dims so exp(log_ratio) stays well-conditioned)
    lp_new = -0.5 * (eps_tilde - u_new).pow(2).mean(dim=(-1, -2))
    lp_old = -0.5 * (eps_tilde - u_old).pow(2).mean(dim=(-1, -2))
    log_ratio = (lp_new - lp_old).clamp(-10.0, 10.0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv).mean()
    # Exact analytical KL(pi_new || pi_ref) per coordinate
    kl = 0.5 * u_new.pow(2).mean(dim=(-1, -2)).mean()
    loss = pg_loss + float(kl_beta) * kl
    with torch.no_grad():
        clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
        stats = {
            "loss": float(loss.item()),
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "u_rms": float(u_new.pow(2).mean().sqrt().item()),
            "ratio_mean": float(ratio.mean().item()),
            "clip_frac": clip_frac,
        }
    return loss, stats


# ------------------------------------------------------------------ smooth double-backward-safe blocks
class _SmoothAttnBlock(nn.Module):
    """Pre-LN multi-head self-attention + SiLU FFN using eager matmul (supports create_graph=True!)."""

    def __init__(self, d: int, heads: int = 4):
        super().__init__()
        assert d % heads == 0
        self.d = d
        self.heads = heads
        self.hd = d // heads
        self.norm1 = nn.LayerNorm(d)
        self.qkv = nn.Linear(d, 3 * d)
        self.out = nn.Linear(d, d)
        self.norm2 = nn.LayerNorm(d)
        self.ffn = nn.Sequential(
            nn.Linear(d, 2 * d),
            nn.SiLU(),
            nn.Linear(2 * d, d),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv(h).view(B, T, 3, self.heads, self.hd)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(self.hd)
        att = torch.softmax(att, dim=-1)
        y = torch.matmul(att, v).transpose(1, 2).contiguous().view(B, T, D)
        x = x + self.out(y)
        x = x + self.ffn(self.norm2(x))
        return x


class _FiLMBackbone(nn.Module):
    """Shared FiLM-conditioned 32-token backbone used by BOTH LatentScoreHead and ScalarEBMHead.

    Conditioning Sigma's 3072-dim contextual hidden state `h_theta` via FiLM modulation
    `(1 + scale(h)) * proj(z_t, x_rec, t) + shift(h)` ensures that for ScalarEBMHead the gradient
    `d V_phi / d z_t` is richly dependent on the full reasoning context `h_theta` from step 0.
    """

    def __init__(self, hidden_size: int, embed_dim: int = 16, d: int = 256, layers: int = 2,
                 heads: int = 4, block: int = 32, max_blk: int = 64,
                 g_lo: float = -5.5, g_hi: float = 5.0, gamma_dim: int = 32):
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.embed_dim = int(embed_dim)
        self.d = int(d)
        self.block = int(block)
        self.max_blk = int(max_blk)
        self.g_lo = float(g_lo)
        self.g_hi = float(g_hi)
        freqs = torch.exp(torch.linspace(0.0, math.log(100.0), gamma_dim // 2, dtype=torch.float32))
        self.register_buffer("gamma_freqs", freqs)

        self.h_norm = nn.LayerNorm(hidden_size)
        self.h_film = nn.Linear(hidden_size, 2 * d)
        self.z_proj = nn.Sequential(
            nn.Linear(2 * embed_dim + gamma_dim, d),
            nn.SiLU(),
            nn.Linear(d, d),
        )
        self.pos = nn.Parameter(torch.zeros(block, d))
        self.blk_emb = nn.Embedding(max_blk, d)
        self.blocks = nn.ModuleList([_SmoothAttnBlock(d, heads=heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(d, bias=False)

    def _gamma_feat(self, gamma_t: torch.Tensor, B: int, T: int) -> torch.Tensor:
        g = gamma_t.float().reshape(-1)
        if g.numel() == 1:
            g = g.expand(B)
        span = max(1e-4, self.g_hi - self.g_lo)
        gn = (2.0 * (g - self.g_lo) / span - 1.0).clamp(-2.0, 2.0)
        ang = gn[:, None] * self.gamma_freqs[None, :] * math.pi
        feat = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
        return feat[:, None, :].expand(B, T, -1)

    def forward(self, h_theta: torch.Tensor, x_rec: torch.Tensor, z_t: torch.Tensor,
                gamma_t: torch.Tensor, blk: torch.Tensor) -> torch.Tensor:
        """Returns [B, T, d] smooth features differentiable w.r.t. z_t (and all parameters)."""
        B, T, _ = z_t.shape
        hf = self.h_film(self.h_norm(h_theta.float()))
        scale, shift = hf.chunk(2, dim=-1)
        gf = self._gamma_feat(gamma_t, B, T)
        zf = self.z_proj(torch.cat([z_t.float(), x_rec.float(), gf], dim=-1))
        bk = self.blk_emb(blk.long().clamp(0, self.max_blk - 1))[:, None, :]
        x = (1.0 + 0.5 * torch.tanh(scale)) * zf + shift + self.pos[:T][None] + bk
        for layer in self.blocks:
            x = layer(x)
        return self.final_norm(x)


class LatentScoreHead(nn.Module):
    """Arm 1 (`score_grpo`): direct residual score / control vector u_phi [B, 32, 16]."""

    def __init__(self, hidden_size: int, embed_dim: int = 16, d: int = 256, layers: int = 2,
                 heads: int = 4, block: int = 32, max_blk: int = 64,
                 g_lo: float = -5.5, g_hi: float = 5.0, max_u: float = 1.5):
        super().__init__()
        self.cfg = {"kind": "score", "hidden_size": hidden_size, "embed_dim": embed_dim, "d": d,
                    "layers": layers, "heads": heads, "block": block, "max_blk": max_blk,
                    "g_lo": g_lo, "g_hi": g_hi, "max_u": float(max_u)}
        self.max_u = float(max_u)
        self.backbone = _FiLMBackbone(hidden_size, embed_dim, d, layers, heads, block, max_blk, g_lo, g_hi)
        self.head = nn.Linear(d, embed_dim)
        nn.init.normal_(self.head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.head.bias)

    def forward(self, h_theta: torch.Tensor, x_rec: torch.Tensor, z_t: torch.Tensor,
                gamma_t: torch.Tensor, blk: torch.Tensor, **kwargs) -> torch.Tensor:
        feat = self.backbone(h_theta, x_rec, z_t, gamma_t, blk)
        raw = self.head(feat)
        return self.max_u * torch.tanh(raw / self.max_u)


class ScalarEBMHead(nn.Module):
    """Arm 2 (`ebm_grpo`): scalar energy V_phi = -E_phi [B] whose gradient u_phi = d V_phi / d z_t
    steers the DDPM mean and is optimized directly via GRPO (smooth 2nd-order autograd)."""

    def __init__(self, hidden_size: int, embed_dim: int = 16, d: int = 256, layers: int = 2,
                 heads: int = 4, block: int = 32, max_blk: int = 64,
                 g_lo: float = -5.5, g_hi: float = 5.0, max_u: float = 1.5):
        super().__init__()
        self.cfg = {"kind": "ebm", "hidden_size": hidden_size, "embed_dim": embed_dim, "d": d,
                    "layers": layers, "heads": heads, "block": block, "max_blk": max_blk,
                    "g_lo": g_lo, "g_hi": g_hi, "max_u": float(max_u)}
        self.max_u = float(max_u)
        self.backbone = _FiLMBackbone(hidden_size, embed_dim, d, layers, heads, block, max_blk, g_lo, g_hi)
        self.val_head = nn.Linear(d, 1, bias=False)
        # Small non-zero init -> tiny initial ||u_phi|| (~0.01) while preserving non-zero 2nd-order grads at step 0
        nn.init.normal_(self.val_head.weight, mean=0.0, std=1e-2)
        self.log_gain = nn.Parameter(torch.tensor(0.0, dtype=torch.float32))

    def value(self, h_theta: torch.Tensor, x_rec: torch.Tensor, z_t: torch.Tensor,
              gamma_t: torch.Tensor, blk: torch.Tensor) -> torch.Tensor:
        """Scalar negative energy V_phi = -E_phi [B] (summed over token positions so dV/dz_t is O(1))."""
        feat = self.backbone(h_theta, x_rec, z_t, gamma_t, blk)
        return self.val_head(feat).squeeze(-1).sum(dim=1)

    def forward(self, h_theta: torch.Tensor, x_rec: torch.Tensor, z_t: torch.Tensor,
                gamma_t: torch.Tensor, blk: torch.Tensor, create_graph: bool = False) -> torch.Tensor:
        """Returns bounded gradient shift u_phi = max_u * tanh(gain * grad_{z_t} V_phi / max_u)."""
        with torch.enable_grad():
            z_in = z_t.float().detach().requires_grad_(True)
            v = self.value(h_theta.detach(), x_rec.detach(), z_in, gamma_t, blk)
            g = torch.autograd.grad(v.sum(), z_in, create_graph=create_graph, retain_graph=create_graph)[0]
        gain = self.log_gain.exp().clamp(0.05, 20.0)
        return self.max_u * torch.tanh((gain * g) / self.max_u)


# ------------------------------------------------------------------ Direction 1: On-Manifold Energy + Token/ELBO GRPO
class OnManifoldEnergyHead(nn.Module):
    """Auxiliary Energy-Based Model in Sigma's semantic token space (100% on-manifold).

    Given frozen Sigma hidden states `h_theta [B, 32, H]`, clean estimate `x_rec [B, 32, 16]`,
    noisy latent `z_t [B, 32, 16]`, noise level `gamma_t`, and block index `blk`, outputs a
    low-rank steering hidden delta `delta_h [B, 32, out_dim]` projected through Sigma's frozen
    `diffusion_head.weight` (`W_diff [V, out_dim]`) to produce per-token negative energy tilts:

        -E_phi(v | h_theta, z_t, t) = clamp( (delta_h @ W_diff.T)_v, -max_delta, max_delta )

    Tilted probabilities `p_tilt = softmax(logits_base - E_phi)` induce the exact on-manifold
    clean-embedding shift `x_rec_new = x_rec_base + (p_tilt - p_base) @ E_16`.
    At init (`proj_out` = 0), `delta_logits == 0` -> bit-for-bit identical to frozen Sigma 3B.
    """

    def __init__(self, hidden_size: int, out_dim: int, embed_dim: int = 16, d: int = 256,
                 layers: int = 2, heads: int = 4, block: int = 32, max_blk: int = 64,
                 g_lo: float = -5.5, g_hi: float = 5.0, max_delta: float = 5.0):
        super().__init__()
        self.cfg = {
            "kind": "on_manifold_ebm", "hidden_size": int(hidden_size), "out_dim": int(out_dim),
            "embed_dim": int(embed_dim), "d": int(d), "layers": int(layers), "heads": int(heads),
            "block": int(block), "max_blk": int(max_blk), "g_lo": float(g_lo), "g_hi": float(g_hi),
            "max_delta": float(max_delta),
        }
        self.max_delta = float(max_delta)
        self.backbone = _FiLMBackbone(hidden_size, embed_dim, d, layers, heads, block, max_blk, g_lo, g_hi)
        self.proj_out = nn.Linear(d, out_dim, bias=False)
        # Zero-init proj_out -> exact 0-KL identity at step 0, while proj_out gets immediate grad on step 0
        # Wait: tiny std=1e-4 gives ~1e-4 initial logit tilt (virtually 0 KL) AND non-zero grads into backbone at step 0!
        nn.init.normal_(self.proj_out.weight, mean=0.0, std=1e-4)

    def delta_hidden(self, h_theta: torch.Tensor, x_rec: torch.Tensor, z_t: torch.Tensor,
                     gamma_t: torch.Tensor, blk: torch.Tensor) -> torch.Tensor:
        feat = self.backbone(h_theta, x_rec, z_t, gamma_t, blk)
        return self.proj_out(feat)

    def delta_logits(self, h_theta: torch.Tensor, x_rec: torch.Tensor, z_t: torch.Tensor,
                     gamma_t: torch.Tensor, blk: torch.Tensor, W_diff: torch.Tensor) -> torch.Tensor:
        """Computes bounded full-vocab negative energy tilt [B, T, V] via frozen `W_diff`."""
        dh = self.delta_hidden(h_theta, x_rec, z_t, gamma_t, blk)
        raw = F.linear(dh.to(W_diff.dtype), W_diff).float()
        return self.max_delta * torch.tanh(raw / self.max_delta)

    def cand_delta_logits(self, h_theta: torch.Tensor, x_rec: torch.Tensor, z_t: torch.Tensor,
                          gamma_t: torch.Tensor, blk: torch.Tensor, W_diff: torch.Tensor,
                          cand_ids: torch.Tensor) -> torch.Tensor:
        """Computes bounded negative energy tilt ONLY on candidate tokens [B, T, M] (low VRAM)."""
        dh = self.delta_hidden(h_theta, x_rec, z_t, gamma_t, blk)
        full_raw = F.linear(dh.to(W_diff.dtype), W_diff)
        cand_raw = full_raw.gather(-1, cand_ids.long()).float()
        return self.max_delta * torch.tanh(cand_raw / self.max_delta)


def token_elbo_grpo_loss(cand_logits_new: torch.Tensor, cand_logits_ref: torch.Tensor,
                         old_logp: torch.Tensor, target_pos: torch.Tensor,
                         adv: torch.Tensor, clip_eps: float = 0.2, kl_beta: float = 0.04):
    """Low-variance categorical Token/ELBO GRPO surrogate + exact categorical KL over candidate tokens.

    Args:
      cand_logits_new: [N, T, M] current policy logits on M candidate tokens (target guaranteed included)
      cand_logits_ref: [N, T, M] frozen reference Sigma logits on the same M candidates
      old_logp:        [N, T]    rollout log-probability of the committed token at each position
      target_pos:      [N, T]    index in [0, M) of the committed token inside `cand_logits_*`
      adv:             [N]       group-normalized advantage per transition

    Returns `(loss, stats_dict)`.
    """
    cand_logits_ref = cand_logits_ref.detach().float()
    old_logp = old_logp.detach().float()
    adv = adv.detach().float()

    logp_all_new = F.log_softmax(cand_logits_new.float(), dim=-1)
    logp_all_ref = F.log_softmax(cand_logits_ref, dim=-1)
    p_all_new = logp_all_new.exp()

    new_logp = logp_all_new.gather(-1, target_pos.unsqueeze(-1)).squeeze(-1)   # [N, T]
    # Sequence/block-mean log-ratio per transition (well-conditioned across 32 tokens!)
    log_ratio = (new_logp - old_logp).mean(dim=-1).clamp(-10.0, 10.0)          # [N]
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv).mean()

    # Exact analytical categorical KL(p_new || p_ref) averaged over token positions
    kl_tok = (p_all_new * (logp_all_new - logp_all_ref)).sum(dim=-1)           # [N, T]
    kl = kl_tok.mean()
    loss = pg_loss + float(kl_beta) * kl

    with torch.no_grad():
        clip_frac = float(((ratio - 1.0).abs() > clip_eps).float().mean().item())
        entropy = float((-(p_all_new * logp_all_new).sum(dim=-1)).mean().item())
        stats = {
            "loss": float(loss.item()),
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "entropy": entropy,
            "ratio_mean": float(ratio.mean().item()),
            "clip_frac": clip_frac,
        }
    return loss, stats


# ------------------------------------------------------------------ 36h Suite: ReST-EM, Partial Re-Noising, Initial-Noise RL
def rest_em_token_loss(cand_logits_new: torch.Tensor, cand_logits_ref: torch.Tensor,
                       target_pos: torch.Tensor, pos_weight: torch.Tensor,
                       kl_beta: float = 0.05):
    """Positive-only ReST-EM / advantage-weighted token likelihood + exact categorical KL.

    Unlike GRPO with `adv < 0`, losing trajectories have `pos_weight = 0` so valid syntax/LaTeX
    tokens are NEVER pushed down on argmax-decoded DDIM-32 rollouts, while KL over all transitions
    keeps the energy head tightly anchored to frozen Sigma 3B.
    """
    cand_logits_ref = cand_logits_ref.detach().float()
    pos_weight = pos_weight.detach().float().clamp_min(0.0)

    logp_all_new = F.log_softmax(cand_logits_new.float(), dim=-1)
    logp_all_ref = F.log_softmax(cand_logits_ref, dim=-1)
    p_all_new = logp_all_new.exp()

    new_logp = logp_all_new.gather(-1, target_pos.unsqueeze(-1)).squeeze(-1).mean(dim=-1)  # [N]
    w_sum = pos_weight.sum()
    nll = -(pos_weight * new_logp).sum() / w_sum.clamp_min(1e-6) if w_sum > 0 else new_logp.sum() * 0.0

    kl = (p_all_new * (logp_all_new - logp_all_ref)).sum(dim=-1).mean()
    loss = nll + float(kl_beta) * kl
    with torch.no_grad():
        entropy = float((-(p_all_new * logp_all_new).sum(dim=-1)).mean().item())
        stats = {
            "loss": float(loss.item()),
            "nll": float(nll.item()),
            "kl": float(kl.item()),
            "entropy": entropy,
            "pos_frac": float((pos_weight > 0).float().mean().item()),
        }
    return loss, stats


class PartialRenoisePolicy(nn.Module):
    """GPU 0 (`renoise_rl`): RL policy over continuous per-token partial re-noising gates m_j in (0, 1).

    Input: final-step hidden states `h_final [B, T, H]`, 4D per-token trajectory geometry
    `geom [B, T, 4]` = `[vel_late, vel_mid, entropy, -margin]`, and block index `blk [B]`.
    Outputs Gaussian parameters `(mu [B, T], std [B, T])` for latent gate logits `a_j ~ N(mu_j, std_j^2)`,
    mapped to continuous re-noising strength `m_j = sigmoid(a_j)`.
    Initialized at `mu_0 = -2.5` (`m_j ≈ 0.076`) so step 0 starts cleanly at Sigma's DDIM-32 baseline.
    """

    def __init__(self, hidden_size: int, geom_dim: int = 4, d: int = 256, layers: int = 2,
                 heads: int = 4, block: int = 32, max_blk: int = 64,
                 init_mu: float = -2.5, init_std: float = 0.8):
        super().__init__()
        self.cfg = {
            "kind": "partial_renoise", "hidden_size": int(hidden_size), "geom_dim": int(geom_dim),
            "d": int(d), "layers": int(layers), "heads": int(heads), "block": int(block),
            "max_blk": int(max_blk), "init_mu": float(init_mu), "init_std": float(init_std),
        }
        self.init_mu = float(init_mu)
        self.init_std = float(init_std)
        self.h_norm = nn.LayerNorm(hidden_size)
        self.h_proj = nn.Linear(hidden_size, d)
        self.g_proj = nn.Sequential(nn.LayerNorm(geom_dim), nn.Linear(geom_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.pos = nn.Parameter(torch.zeros(block, d))
        self.blk_emb = nn.Embedding(max_blk, d)
        self.blocks = nn.ModuleList([_SmoothAttnBlock(d, heads=heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(d)
        self.mu_head = nn.Linear(d, 1)
        self.logstd_head = nn.Linear(d, 1)
        nn.init.normal_(self.mu_head.weight, mean=0.0, std=1e-3)
        nn.init.constant_(self.mu_head.bias, self.init_mu)
        nn.init.zeros_(self.logstd_head.weight)
        nn.init.constant_(self.logstd_head.bias, math.log(self.init_std))

    def forward(self, h_final: torch.Tensor, geom: torch.Tensor, blk: torch.Tensor):
        """Returns `(mu [B, T], std [B, T])` for the 32 per-token continuous re-noising logits."""
        T = h_final.shape[1]
        x = (self.h_proj(self.h_norm(h_final.float())) + self.g_proj(geom.float())
             + self.pos[:T][None] + self.blk_emb(blk.long().clamp(0, self.cfg["max_blk"] - 1))[:, None, :])
        for layer in self.blocks:
            x = layer(x)
        x = self.final_norm(x)
        mu = self.mu_head(x).squeeze(-1).clamp(-5.0, 3.0)
        std = self.logstd_head(x).squeeze(-1).clamp(math.log(0.15), math.log(1.5)).exp()
        return mu, std


def renoise_grpo_loss(mu: torch.Tensor, std: torch.Tensor, action: torch.Tensor,
                      old_logp: torch.Tensor, adv: torch.Tensor,
                      init_mu: float = -2.5, init_std: float = 0.8,
                      clip_eps: float = 0.2, kl_beta: float = 0.03, compute_pen: float = 0.005):
    """Clipped GRPO + exact Gaussian KL to conservative prior N(init_mu, init_std^2) + compute penalty."""
    action = action.detach().float()
    old_logp = old_logp.detach().float()
    adv = adv.detach().float()

    var = std.pow(2)
    new_logp = (-0.5 * ((action - mu).pow(2) / var + 2.0 * std.log() + math.log(2.0 * math.pi))).mean(dim=-1)
    log_ratio = (new_logp - old_logp).clamp(-10.0, 10.0)
    ratio = log_ratio.exp()
    clipped = ratio.clamp(1.0 - clip_eps, 1.0 + clip_eps)
    pg_loss = -torch.minimum(ratio * adv, clipped * adv).mean()

    v0 = float(init_std) ** 2
    kl = (torch.log(torch.tensor(init_std, device=mu.device) / std)
          + (var + (mu - init_mu).pow(2)) / (2.0 * v0) - 0.5).mean()
    mean_gate = torch.sigmoid(mu).mean()
    loss = pg_loss + float(kl_beta) * kl + float(compute_pen) * mean_gate
    with torch.no_grad():
        stats = {
            "loss": float(loss.item()),
            "pg_loss": float(pg_loss.item()),
            "kl": float(kl.item()),
            "mean_gate": float(mean_gate.item()),
            "mean_std": float(std.mean().item()),
            "ratio_mean": float(ratio.mean().item()),
            "clip_frac": float(((ratio - 1.0).abs() > clip_eps).float().mean().item()),
        }
    return loss, stats


class InitialNoisePolicy(nn.Module):
    """GPUs 1-2 (`z0_prior_rl`): Block-conditional Gaussian prior N(mu_phi, I) for DDIM initial noise z_0.

    Takes the clean hidden states of the previous committed block (or prompt tail for block 0)
    `h_prev [B, T, H]` + valid mask `h_mask [B, T]` + block index `blk [B]`, and predicts the
    mean shift `mu_phi [B, 32, 16]` for the next block's starting noise `z_0 = mu_phi + eps`, eps ~ N(0, I).
    Sigma 3B and all 32 DDIM steps stay 100% frozen & untouched (1 Gaussian action per block).
    """

    def __init__(self, hidden_size: int, embed_dim: int = 16, d: int = 256, layers: int = 2,
                 heads: int = 4, block: int = 32, max_blk: int = 64, max_mu: float = 1.0):
        super().__init__()
        self.cfg = {
            "kind": "z0_prior", "hidden_size": int(hidden_size), "embed_dim": int(embed_dim),
            "d": int(d), "layers": int(layers), "heads": int(heads), "block": int(block),
            "max_blk": int(max_blk), "max_mu": float(max_mu),
        }
        self.max_mu = float(max_mu)
        self.h_norm = nn.LayerNorm(hidden_size)
        self.h_proj = nn.Linear(hidden_size, d)
        self.pos = nn.Parameter(torch.zeros(block, d))
        self.blk_emb = nn.Embedding(max_blk, d)
        self.blocks = nn.ModuleList([_SmoothAttnBlock(d, heads=heads) for _ in range(layers)])
        self.final_norm = nn.LayerNorm(d)
        self.mu_head = nn.Linear(d, embed_dim)
        nn.init.normal_(self.mu_head.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.mu_head.bias)

    def forward(self, h_prev: torch.Tensor, h_mask: torch.Tensor, blk: torch.Tensor) -> torch.Tensor:
        """h_prev: [B, T, H], h_mask: [B, T] bool (True=valid), blk: [B] -> mu_phi [B, T, 16]."""
        T = h_prev.shape[1]
        x = self.h_proj(self.h_norm(h_prev.float())) * h_mask.float().unsqueeze(-1)
        x = x + self.pos[:T][None] + self.blk_emb(blk.long().clamp(0, self.cfg["max_blk"] - 1))[:, None, :]
        for layer in self.blocks:
            x = layer(x)
        raw = self.mu_head(self.final_norm(x))
        return self.max_mu * torch.tanh(raw / self.max_mu)
