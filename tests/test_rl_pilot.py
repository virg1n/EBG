"""Comprehensive CPU tests for the 12-hour 4-GPU RL pilot (rl_models.py & rl_pilot.py)."""
from __future__ import annotations

import collections
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from ebcdlm.ebm import SigmaEBM, attach_lora
from ebcdlm.rl_models import LatentScoreHead, ScalarEBMHead, ddpm_step_stats, grpo_step_loss
from ebcdlm import rl_pilot as RLP


# ------------------------------------------------------------------ mock Sigma with KVCache & _denoise_block
class KVCache:
    def __init__(self, n_layers: int):
        self.keys = [None] * n_layers
        self.values = [None] * n_layers


class _MockLayer(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.q_proj = nn.Linear(h, h, bias=False)
        self.k_proj = nn.Linear(h, h, bias=False)
        self.v_proj = nn.Linear(h, h, bias=False)
        self.o_proj = nn.Linear(h, h, bias=False)
        self.ff1 = nn.Linear(h, 2 * h, bias=False)
        self.ff2 = nn.Linear(2 * h, h, bias=False)
        self.n1 = nn.LayerNorm(h)
        self.n2 = nn.LayerNorm(h)

    def forward(self, x, attn_mask=None, cache=None, cache_mode=None, layer_idx=0):
        h = self.n1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        if cache is not None and cache_mode == "write":
            if cache.keys[layer_idx] is None:
                cache.keys[layer_idx] = k.unsqueeze(1)
                cache.values[layer_idx] = v.unsqueeze(1)
            else:
                cache.keys[layer_idx] = torch.cat([cache.keys[layer_idx], k.unsqueeze(1)], dim=2)
                cache.values[layer_idx] = torch.cat([cache.values[layer_idx], v.unsqueeze(1)], dim=2)
            K_use, V_use = cache.keys[layer_idx].squeeze(1), cache.values[layer_idx].squeeze(1)
        elif cache is not None and cache_mode == "read":
            K_use = torch.cat([cache.keys[layer_idx].squeeze(1), k], dim=1)
            V_use = torch.cat([cache.values[layer_idx].squeeze(1), v], dim=1)
        else:
            K_use, V_use = k, v
        sc = (q @ K_use.transpose(-1, -2)) / (h.shape[-1] ** 0.5)
        if attn_mask is not None and sc.shape[-1] == attn_mask.shape[-1] and sc.shape[-2] == attn_mask.shape[-2]:
            sc = sc.masked_fill(~attn_mask.squeeze(1), -1e9)
        x = x + self.o_proj(torch.softmax(sc, dim=-1) @ V_use)
        x = x + self.ff2(torch.nn.functional.silu(self.ff1(self.n2(x))))
        return x


class _MockEncoder(nn.Module):
    def __init__(self, vocab: int, h: int, n_layers: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, h)
        self.layers = nn.ModuleList([_MockLayer(h) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(h)

    def forward(self, emb, position_ids=None, storage_positions=None, attn_mask=None, cache=None, cache_mode=None):
        h = emb
        for li, layer in enumerate(self.layers):
            h = layer(h, attn_mask=attn_mask, cache=cache, cache_mode=cache_mode, layer_idx=li)
        return self.norm(h)


class _MockFullSigma(nn.Module):
    """Implements the exact Sigma methods invoked by BlockSampler, SigmaEBM, and DDPMRolloutEngine."""

    def __init__(self, vocab: int = 48, h: int = 32, ed: int = 16, n_layers: int = 2):
        super().__init__()
        self.config = types.SimpleNamespace(
            hidden_size=h, embed_dim=ed, num_hidden_layers=n_layers, pad_token_id=0
        )
        self.encoder = _MockEncoder(vocab, h, n_layers)
        self.in_proj = nn.Linear(ed, h)
        self.sc_proj = nn.Linear(ed, h)
        self.diffusion_head = nn.Linear(h, vocab)
        self._E = nn.Parameter(torch.randn(vocab, ed) * 0.5, requires_grad=False)
        for p in self.parameters():
            p.requires_grad_(False)

    def gamma_bounds(self):
        return torch.tensor(-5.0), torch.tensor(4.5)

    def replaid_embedding_matrix(self):
        return self._E

    def _log_snr_gamma_grid(self, steps, g0, g1, device):
        return torch.linspace(float(g1), float(g0), steps + 1, device=device)

    def _denoise_block(self, z, gamma_t, cache, key_valid, block_pos, E, x_selfcond, guidance):
        inp = self.in_proj(z.float())
        if x_selfcond is not None:
            inp = inp + self.sc_proj(x_selfcond.float())
        h = self.encoder(inp, position_ids=block_pos, storage_positions=block_pos[0],
                         attn_mask=None, cache=cache, cache_mode="read")
        logits = self.diffusion_head(h)
        probs = torch.softmax(logits, dim=-1)
        x_rec = probs @ E.to(probs.dtype)
        return logits, x_rec, x_rec, None

    def _encode_clean(self, token_ids, ctx_len, block_pos, key_valid, cache):
        q = torch.arange(ctx_len, ctx_len + token_ids.shape[1], device=token_ids.device)
        self.encoder(self.encoder.embed_tokens(token_ids), position_ids=block_pos,
                     storage_positions=q, attn_mask=None, cache=cache, cache_mode="write")


class _MockTok:
    eos_token_id = 2
    unk_token_id = 0

    def convert_tokens_to_ids(self, t):
        return 0

    def decode(self, ids, skip_special_tokens=True):
        return r"Thus \boxed{42}"


# ------------------------------------------------------------------ math tests
def test_ddpm_step_stats_exact_parity_with_sigma_formula():
    torch.manual_seed(0)
    z = torch.randn(3, 8, 16, dtype=torch.float64)
    x_rec = torch.randn(3, 8, 16, dtype=torch.float32)
    gt = torch.tensor([2.5], dtype=torch.float64)
    gs = torch.tensor([2.1], dtype=torch.float64)
    for tau in (1.0, 0.3, 0.5):
        mu, std, x_t = ddpm_step_stats(z, x_rec, gt, gs, score_temp=tau)
        # Reference exact lines from ebcdlm/sigma.py:215-234
        alpha_sq_t = torch.sigmoid(-gt)
        sigma_t = torch.sigmoid(gt).sqrt()
        alpha_t = alpha_sq_t.sqrt()
        x64 = x_rec.double()
        eps = (z - alpha_t * x64) / sigma_t.clamp(min=1e-8)
        if tau != 1.0:
            eps = eps / float(tau)
            x64 = (z - sigma_t * eps) / alpha_t.clamp(min=1e-8)
        alpha_sq_s = torch.sigmoid(-gs)
        alpha_s = alpha_sq_s.sqrt()
        c = -torch.expm1(gs - gt)
        ref_mu = (1.0 - c) * (alpha_sq_s / alpha_sq_t).sqrt() * z + c * alpha_s * x64
        ref_std = (c * (1.0 - alpha_sq_s)).clamp(min=0).sqrt()
        assert torch.allclose(mu, ref_mu, atol=1e-12)
        assert torch.allclose(std, ref_std, atol=1e-12)
        assert torch.allclose(x_t, x64, atol=1e-12)


def test_grpo_step_loss_kl_and_clipping():
    torch.manual_seed(1)
    N, T, D = 4, 8, 16
    eps_tilde = torch.randn(N, T, D)
    u_old = torch.zeros(N, T, D)
    u_new = torch.zeros(N, T, D, requires_grad=True)
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])
    loss, st = grpo_step_loss(u_new, u_old, eps_tilde, adv, clip_eps=0.2, kl_beta=0.05)
    assert abs(st["kl"]) < 1e-9
    assert abs(st["ratio_mean"] - 1.0) < 1e-6
    loss.backward()
    # Exact gradient at u_new=u_old=0 with kl=0: d(-mean(adv * (-0.5*(eps - u)^2).mean()))/du = -adv * eps / (N*T*D)
    expected_grad = -(adv[:, None, None] * eps_tilde) / (N * T * D)
    assert torch.allclose(u_new.grad, expected_grad, atol=1e-6)


@pytest.mark.parametrize("kind", ["score", "ebm"])
def test_heads_forward_and_ebm_double_backward(kind):
    torch.manual_seed(2)
    B, T, H, D = 3, 8, 32, 16
    h = torch.randn(B, T, H)
    xr = torch.randn(B, T, D)
    zt = torch.randn(B, T, D)
    gt = torch.tensor([2.0, 0.0, -2.0])
    blk = torch.tensor([0, 3, 7])
    eps = torch.randn(B, T, D)
    adv = torch.tensor([1.0, -1.0, 0.5])

    if kind == "score":
        head = LatentScoreHead(H, D, d=32, layers=2, heads=4, block=T)
        u_old = head(h, xr, zt, gt, blk).detach()
        u_new = head(h, xr, zt, gt, blk)
    else:
        head = ScalarEBMHead(H, D, d=32, layers=2, heads=4, block=T)
        # Inference call under no_grad works cleanly
        with torch.no_grad():
            u_old = head(h, xr, zt, gt, blk, create_graph=False)
        # Training call with create_graph=True supports exact 2nd-order backprop
        u_new = head(h, xr, zt, gt, blk, create_graph=True)

    assert u_old.shape == (B, T, D) and u_new.shape == (B, T, D)
    assert u_old.abs().max().item() <= head.max_u + 1e-6
    loss, st = grpo_step_loss(u_new, u_old, eps, adv, clip_eps=0.2, kl_beta=0.02)
    loss.backward()
    grads = [(n, p.grad) for n, p in head.named_parameters() if p.requires_grad]
    assert all(g is not None and torch.isfinite(g).all() for _, g in grads)
    assert any(g.abs().sum().item() > 0 for _, g in grads)


# ------------------------------------------------------------------ all 4 arms end-to-end
@pytest.mark.parametrize("arm", list(RLP.ALL_ARMS))
def test_all_four_arms_rollout_and_update_end_to_end(arm):
    torch.manual_seed(10)
    block, steps = 8, 4
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    dev = torch.device("cpu")
    eng = RLP.DDPMRolloutEngine(model, tok, steps=steps, block=block, w=2.0, tau=0.3)
    eng.smp.eos_set = set()                                          # keep full 2 blocks deterministic

    prompts = [[1, 3, 4, 5], [1, 3, 4, 5], [1, 6, 7, 8], [1, 6, 7, 8]]
    seeds = [11, 12, 21, 22]
    rewards = [1, 0, 1, 0]                                           # both prompts mixed!
    advs, n_mixed = RLP.compute_group_advantages(rewards, K=2)
    assert n_mixed == 2

    head = ebm = None
    if arm == "score_grpo":
        head = LatentScoreHead(32, 16, d=32, layers=1, heads=4, block=block)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    elif arm == "ebm_grpo":
        head = ScalarEBMHead(32, 16, d=32, layers=1, heads=4, block=block)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    elif arm == "ebm_iter":
        ebm = SigmaEBM(model, r=2, alpha=4.0, start_layer=1, block=block, with_latent=True, grad_ckpt=False)
        opt = torch.optim.AdamW([p for p in ebm.parameters() if p.requires_grad], lr=1e-3)
    elif arm == "sigma_lora_grpo":
        attach_lora(model.encoder, r=2, alpha=4.0, start_layer=1)
        opt = torch.optim.AdamW([p for p in model.encoder.parameters() if p.requires_grad], lr=1e-3)

    # Snapshot frozen base encoder weight to assert it NEVER changes in any arm
    l0 = model.encoder.layers[0]
    l0_raw = l0.layer if hasattr(l0, "layer") else l0
    base_w0 = l0_raw.q_proj.weight.clone()

    rows, stats = eng.rollout(
        prompts, seeds, arm=arm, head=head, ebm=ebm, max_new_tokens=2 * block,
        guide_lo=1, guide_hi=3, ebm_steps=(1, 2), ebm_blo=0, ebm_bhi=2,
        record=True, max_trans_per_traj=4, rng_seed=0,
    )
    assert len(rows) == 4 and stats["row_blocks"] == 8
    assert all(len(r["transitions"]) > 0 for r in rows)

    if arm in ("score_grpo", "ebm_grpo"):
        ustats = RLP.update_head_grpo(arm, head, opt, rows, advs, eng.smp.grid, dev, ppo_epochs=2, minibatch=4)
    elif arm == "ebm_iter":
        ustats = RLP.update_ebm_iter(ebm, opt, prompts, rows, rewards, 2, collections.deque(maxlen=2),
                                     eng.smp.grid, 0, dev, max_seq_len=64, batch_pairs=2, max_updates=4)
    else:
        ustats = RLP.update_sigma_lora_grpo(eng, opt, prompts, rows, advs, minibatch=2, grad_accum=2, max_seq_len=64)

    assert ustats["updated"] is True
    assert torch.equal(base_w0, l0_raw.q_proj.weight)
    eng.close()


def test_prompt_pools_strictly_disjoint_and_report_writer(tmp_path):
    train = RLP.load_train_prompts(seed=0)
    dev = RLP.load_dev_prompts(n_per_level=40)
    m500 = RLP.load_math500_prompts(200)
    assert len(train) > 3000 and len(dev) == 120 and len(m500) == 200
    train_u = {r["uid"] for r in train}
    dev_u = {r["uid"] for r in dev}
    assert not (train_u & dev_u)
    assert all(r["level"] in (3, 4, 5) for r in train)

    RLP.jdump({"steps": 32, "w": 3.0, "tau": 0.3, "tau_accs": {"0.3": 0.65}, "n_dev": 120,
               "dev_acc": 0.65, "by_level": {"3": {"acc": 0.8, "n": 40}}}, tmp_path / "ddpm_base.json")
    for arm in RLP.ALL_ARMS:
        ad = tmp_path / f"arm_{arm}"
        RLP.append_jsonl(ad / "metrics.jsonl", {"arm": arm, "step": 1, "trajs": 32, "reward": 0.6, "kl": 0.001})
        RLP.append_jsonl(ad / "eval.jsonl", {
            "arm": arm, "panel": "dev", "step": 1, "trajs": 32, "acc": 0.68,
            "delta_vs_base": {"mean": 0.03, "lo": -0.01, "hi": 0.07}, "mean_len": 400, "finished_frac": 0.95,
        })
    RLP.write_report(tmp_path, list(RLP.ALL_ARMS), 0.0, 12.0)
    rep = (tmp_path / "report.md").read_text(encoding="utf-8")
    for arm in RLP.ALL_ARMS:
        assert f"`{arm}`" in rep


def test_eval_rl_summarize_and_report(tmp_path):
    from ebcdlm import eval_rl as ERL

    merged = {"ddpm_base": {}, "ebm_grpo": {}, "sigma_lora_grpo": {}}
    for i in range(40):
        k = f"p{i}|s0"
        lv = 1 + (i % 5)
        rb = int(i % 2 == 0)                                         # 50% base
        re = 1 if i < 28 else 0                                      # 70% ebm
        rl = 1 if i < 24 else 0                                      # 60% lora
        for name, r in (("ddpm_base", rb), ("ebm_grpo", re), ("sigma_lora_grpo", rl)):
            merged[name][k] = {"uid": f"p{i}", "sample": 0, "level": lv,
                               "reward": r, "boxed": True, "n_tok": 400, "finished": True}
    meta = {"ddpm_base": {"step": 0, "ckpt": "frozen"},
            "ebm_grpo": {"step": 125, "ckpt": "best.pt"},
            "sigma_lora_grpo": {"step": 75, "ckpt": "best.pt"}}
    summ = ERL.summarize(merged, meta, n_boot=200)
    assert abs(summ["models"]["ebm_grpo"]["vs_base"]["mean"] - 0.20) < 1e-9
    assert abs(summ["models"]["ebm_grpo"]["vs_lora"]["mean"] - 0.10) < 1e-9
    assert "L4-5" in summ["models"]["ebm_grpo"]["by_level"]

    cfg = {"pilot_dir": str(tmp_path), "steps": 32, "w": 3.0, "tau": 0.5,
           "max_new_tokens": 2048, "n_prompts": 40, "k": 1}
    ERL.write_report(tmp_path, summ, cfg, 120.0)
    rep = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "Paired Full MATH-500 Evaluation" in rep and "+20.00pp" in rep and "L4-5" in rep
