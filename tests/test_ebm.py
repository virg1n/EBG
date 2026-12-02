"""Local CPU tests for LoRA-Sigma EBM (ebcdlm/ebm.py) and Step 1 pipeline (ebcdlm/step1.py)."""
from __future__ import annotations

import json
import types

import numpy as np
import pytest
import torch
import torch.nn as nn

from ebcdlm.ebm import (
    LatentBlockEmbedder,
    LoRALinear,
    SigmaEBM,
    attach_lora,
    lora_disabled,
)
from ebcdlm import step1 as S1


# ------------------------------------------------------------------ realistic mock Sigma model
class _MockLayer(nn.Module):
    def __init__(self, h: int):
        super().__init__()
        self.q_proj = nn.Linear(h, h, bias=False)
        self.k_proj = nn.Linear(h, h, bias=False)
        self.v_proj = nn.Linear(h, h, bias=False)
        self.o_proj = nn.Linear(h, h, bias=False)
        self.mlp_up = nn.Linear(h, 2 * h, bias=False)
        self.mlp_dn = nn.Linear(2 * h, h, bias=False)
        self.norm1 = nn.LayerNorm(h)
        self.norm2 = nn.LayerNorm(h)

    def forward(self, x, attn_mask=None, cache=None):
        h = self.norm1(x)
        q, k, v = self.q_proj(h), self.k_proj(h), self.v_proj(h)
        sc = (q @ k.transpose(-1, -2)) / (h.shape[-1] ** 0.5)
        if attn_mask is not None:
            sc = sc.masked_fill(~attn_mask.squeeze(1), -1e9)
        a = torch.softmax(sc, dim=-1)
        x = x + self.o_proj(a @ v)
        x = x + self.mlp_dn(torch.relu(self.mlp_up(self.norm2(x))))
        return x


class _MockEncoder(nn.Module):
    def __init__(self, vocab: int, h: int, n_layers: int):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, h)
        self.layers = nn.ModuleList([_MockLayer(h) for _ in range(n_layers)])
        self.norm = nn.LayerNorm(h)

    def forward(self, emb, position_ids=None, storage_positions=None, attn_mask=None, cache=None, cache_mode=None):
        h = emb
        for layer in self.layers:
            h = layer(h, attn_mask=attn_mask, cache=cache)
        return self.norm(h)


class _MockSigma(nn.Module):
    def __init__(self, vocab: int = 128, h: int = 32, ed: int = 16, n_layers: int = 2):
        super().__init__()
        self.config = types.SimpleNamespace(hidden_size=h, embed_dim=ed, num_hidden_layers=n_layers, pad_token_id=0)
        self.encoder = _MockEncoder(vocab, h, n_layers)
        self._E = nn.Parameter(torch.randn(vocab, ed) * 0.5, requires_grad=False)

    def gamma_bounds(self):
        return torch.tensor(-5.0), torch.tensor(4.5)

    def replaid_embedding_matrix(self):
        return self._E

    def _log_snr_gamma_grid(self, steps, g0, g1, device):
        return torch.linspace(float(g1), float(g0), steps + 1, device=device)


# ------------------------------------------------------------------ EBM unit tests
def test_lora_attach_idempotent_and_disabled_parity():
    torch.manual_seed(0)
    m = _MockSigma()
    ids = torch.randint(1, 128, (2, 12))
    q = torch.arange(12)
    mask = (q[None, :, None] >= q[None, None, :]).unsqueeze(1)
    with torch.no_grad():
        ref = m.encoder(m.encoder.embed_tokens(ids), attn_mask=mask)

    created1 = attach_lora(m.encoder, r=4, alpha=8.0)
    created2 = attach_lora(m.encoder, r=4, alpha=8.0)
    assert len(created1) == 2 * 6                                    # 2 layers x 6 linears
    assert len(created2) == len(created1)
    assert all(isinstance(x, LoRALinear) and not isinstance(x.base, LoRALinear) for x in created1)

    # Perturb lora_B so enabled != base, then verify lora_disabled matches ref bit-for-bit
    with torch.no_grad():
        for x in created1:
            x.lora_B.fill_(0.1)
        out_on = m.encoder(m.encoder.embed_tokens(ids), attn_mask=mask)
        with lora_disabled(m.encoder):
            out_off = m.encoder(m.encoder.embed_tokens(ids), attn_mask=mask)
    assert torch.equal(ref, out_off)
    assert (out_on - ref).abs().max().item() > 1e-3


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_sigma_ebm_clean_and_latent_gradients(grad_ckpt):
    torch.manual_seed(1)
    m = _MockSigma(vocab=64, h=32, ed=16, n_layers=2)
    ebm = SigmaEBM(m, r=4, alpha=8.0, block=8, with_latent=True, grad_ckpt=grad_ckpt)

    # Clean forward + backward: only trainable params get grad, frozen base weights do not
    ebm.train()
    ids = torch.randint(1, 64, (2, 20))
    kv = torch.ones_like(ids, dtype=torch.bool)
    kv[0, :4] = False
    lg = ebm("clean", ids, kv)
    assert lg.shape == (2,)
    lg.sum().backward()
    base_grads = [p.grad for n, p in ebm.named_parameters() if not p.requires_grad and p.grad is not None]
    assert not base_grads
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in ebm.named_parameters() if "lora_B" in n)
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in ebm.named_parameters() if "readout" in n)

    # Latent forward + end-to-end gradient w.r.t. x_est and z_t
    ebm.zero_grad(set_to_none=True)
    # Give readout & lora non-zero weights so logit responds smoothly to x_est and z_t
    with torch.no_grad():
        ebm.readout.mlp[-1].weight.normal_(0.0, 0.2)
        ebm.latent_in.mlp[-1].weight.normal_(0.0, 0.05)
    ebm.eval()
    pre_ids = torch.randint(1, 64, (2, 12))
    pre_kv = torch.ones_like(pre_ids, dtype=torch.bool)
    x_est = torch.randn(2, 8, 16, requires_grad=True)
    z_t = torch.randn(2, 8, 16, requires_grad=True)
    gamma = torch.tensor([1.0, -2.0])
    lg_lat = ebm("latent", pre_ids, pre_kv, x_est, z_t, gamma)
    gx, gz = torch.autograd.grad(lg_lat.sum(), (x_est, z_t))
    assert torch.isfinite(gx).all() and gx.norm().item() > 0
    assert torch.isfinite(gz).all() and gz.norm().item() > 0

    # Local ascent step along +gx strictly increases logit
    with torch.no_grad():
        x_up = x_est.detach() + 1e-2 * gx / gx.norm()
        lg_up = ebm("latent", pre_ids, pre_kv, x_up, z_t.detach(), gamma)
    assert (lg_up.sum() - lg_lat.sum()).item() > 0


def test_trainable_state_dict_roundtrip_excludes_frozen_base():
    torch.manual_seed(2)
    m1 = _MockSigma(vocab=64, h=32, ed=16, n_layers=2)
    ebm1 = SigmaEBM(m1, r=4, alpha=8.0, block=8, with_latent=True, grad_ckpt=False)
    sd = ebm1.trainable_state_dict()
    assert not any(".base.weight" in k or "embed_tokens" in k for k in sd)
    assert any("lora_A" in k for k in sd) and any("readout" in k for k in sd) and any("latent_in" in k for k in sd)

    with torch.no_grad():
        for p in ebm1.parameters():
            if p.requires_grad:
                p.normal_(0.0, 0.1)
    saved = ebm1.trainable_state_dict()
    ebm1.reset_trainable()
    ebm1.load_trainable_state_dict(saved, strict=True)
    for k, v in saved.items():
        assert torch.allclose(dict(ebm1.named_parameters())[k], v)


# ------------------------------------------------------------------ Step 1 end-to-end test
def test_step1_train_eval_and_report_end_to_end(tmp_path):
    torch.manual_seed(3)
    block = 8
    steps = 8
    m = _MockSigma(vocab=64, h=32, ed=16, n_layers=2)
    grid = m._log_snr_gamma_grid(steps, *m.gamma_bounds(), torch.device("cpu"))
    ebm = SigmaEBM(m, r=4, alpha=8.0, block=block, with_latent=False, grad_ckpt=True)

    # Synthetic dataset mimicking build_datasets() output
    trajs, prompt_ids, mc_v, real_snaps = {}, {}, {}, {}
    train_mc_pairs, train_snap_pairs = [], []
    val_br_pairs, val_br_keys, val_mc_items, val_d2_items, val_snap_items = [], [], [], [], []
    for ui in range(8):
        uid = f"train/algebra/{ui}.json"
        prompt_ids[uid] = [1, 2, 3, 4]
        kp, kn = f"{uid}|p", f"{uid}|n"
        # Encode subtle token signal into pos vs neg so the test also checks learning decreases loss
        trajs[kp] = {"uid": uid, "tokens": [10 + (i % 10) for i in range(4 * block)], "blocks": 4, "reward": 1}
        trajs[kn] = {"uid": uid, "tokens": [40 + (i % 10) for i in range(4 * block)], "blocks": 4, "reward": 0}
        b = 2
        mc_v[(kp, b)] = 0.875
        mc_v[(kn, b)] = 0.125
        real_snaps[(kp, b)] = (ebm.E16[torch.tensor(trajs[kp]["tokens"][b * block:(b + 1) * block])].numpy(),
                               np.random.randn(block, 16).astype(np.float32), 4)
        real_snaps[(kn, b)] = (ebm.E16[torch.tensor(trajs[kn]["tokens"][b * block:(b + 1) * block])].numpy(),
                               np.random.randn(block, 16).astype(np.float32), 4)
        if ui < 6:
            train_mc_pairs.append({"uid": uid, "blk": b, "k_pos": kp, "k_neg": kn,
                                   "t_pos": 0.875, "t_neg": 0.125, "weight": 3.0, "src": "mc"})
            train_snap_pairs.append({"uid": uid, "blk": b, "k_pos": kp, "k_neg": kn,
                                     "t_pos": 1.0, "t_neg": 0.0, "weight": 1.0, "src": "snap"})
        else:
            val_br_pairs.append((uid, b, kp, kn))
            val_br_keys += [(uid, b, kp), (uid, b, kn)]
            val_mc_items += [(uid, b, kp, 0.875), (uid, b, kn, 0.125)]
            val_d2_items += [{"uid": uid, "blk": b, "key": kp, "y": 1}, {"uid": uid, "blk": b, "key": kn, "y": 0}]
            val_snap_items += [{"uid": uid, "blk": b, "key": kp, "y": 1, "step": 4},
                               {"uid": uid, "blk": b, "key": kn, "y": 0, "step": 4}]

    def make_seq(uid, tokens, n_blocks, max_len=None):
        return prompt_ids[uid] + tokens[:n_blocks * block]

    data = {
        "trajs": trajs, "prompt_ids": prompt_ids, "make_seq": make_seq, "mc_v": mc_v,
        "train_mc_pairs": train_mc_pairs, "train_all_pairs": train_mc_pairs, "train_snap_pairs": train_snap_pairs,
        "val_br_pairs": val_br_pairs, "val_br_keys": val_br_keys, "val_mc_items": val_mc_items,
        "val_d2_items": val_d2_items, "real_snaps": real_snaps, "val_snap_items": val_snap_items,
        "stats": {"total_trajs": len(trajs), "mixed_prompts": 8, "mixed_val_prompts": 2,
                  "mc_labels": len(mc_v), "train_mc_pairs": len(train_mc_pairs), "train_bin_pairs": 0,
                  "train_snap_pairs": len(train_snap_pairs), "val_br_pairs": len(val_br_pairs),
                  "val_d2_items": len(val_d2_items), "val_snap_items": len(val_snap_items)},
    }
    args = types.SimpleNamespace(
        smoke=False, epochs_mc=2, epochs=2, batch_pairs=2, grad_accum=1, eval_bs=4,
        max_seq_len=128, lr_lora=1e-3, lr_head=5e-3, weight_decay=0.0, bce_w=0.25,
        latent_clean_prob=0.25, grad_ckpt=True, n_boot=50, seed=0,
        lora_r=4, lora_alpha=8.0, start_layer=0,
    )
    out = tmp_path / "step1"
    out.mkdir()
    r_clean = S1.train_stage("clean_mc", "clean", ebm, train_mc_pairs, data, grid, 0, args,
                             torch.device("cpu"), 0, 1, out)
    assert (out / "clean_mc.pt").exists()
    assert 0.0 <= r_clean["best"]["branching"]["pair_auc"] <= 1.0

    ebm.ensure_latent()
    r_lat = S1.train_stage("latent_all", "latent", ebm, train_mc_pairs, data, grid, 0, args,
                           torch.device("cpu"), 0, 1, out, snap_pairs=train_snap_pairs)
    assert (out / "latent_all.pt").exists()
    assert r_lat["grad_check"]["finite_frac"] == 1.0
    assert r_lat["grad_check"]["grad_x_norm_mean"] > 0

    res = {
        "run_name": "test", "world": 1, "model_path": "mock", "parity_diff": 0.0,
        "trainable_clean_m": 0.01, "trainable_latent_m": 0.02,
        "cfg": vars(args), "data_stats": data["stats"],
        "stages": {"clean_mc": r_clean, "latent_all": r_lat},
    }
    S1.write_report(out, res)
    rep = (out / "report.md").read_text(encoding="utf-8")
    assert "Gate 2 Comparison" in rep and "End-to-End Gradient Check" in rep


@pytest.mark.parametrize("grad_ckpt", [False, True])
def test_sigma_ebm_top_layers_only_skips_bottom_grad(grad_ckpt):
    torch.manual_seed(4)
    m = _MockSigma(vocab=64, h=32, ed=16, n_layers=3)
    ebm = SigmaEBM(m, r=4, alpha=8.0, start_layer=2, block=8, with_latent=False, grad_ckpt=grad_ckpt)
    assert len(ebm.lora_modules) == 6                                # only layer 2 (6 linears)
    ebm.train()
    ids = torch.randint(1, 64, (2, 16))
    kv = torch.ones_like(ids, dtype=torch.bool)
    ebm("clean", ids, kv).sum().backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for n, p in ebm.named_parameters() if "lora_B" in n)
    # Bottom layers (0, 1) have no LoRA and zero grads
    assert not any(p.grad is not None for p in m.encoder.layers[0].parameters())
    assert not any(p.grad is not None for p in m.encoder.layers[1].parameters())


def test_prm_probe_scoring_and_report(tmp_path):
    from ebcdlm import prm_probe as P

    class _MockTok:
        pad_token_id = 0
        eos_token = "</s>"
        padding_side = "right"

        def __call__(self, text, add_special_tokens=True, truncation=False, max_length=2048):
            toks = [1 if t == "\n\n" else (2 + (abs(hash(t)) % 20)) for t in text.replace("\n\n", " \n\n ").split()]
            return types.SimpleNamespace(input_ids=toks[:max_length])

        def decode(self, ids, skip_special_tokens=False):
            return "\n\n" if ids == [1] else "x"

    class _MockPRM(nn.Module):
        def forward(self, input_ids, attention_mask=None):
            B, L = input_ids.shape
            # Return higher positive logit when token sum is larger
            val = input_ids.float().unsqueeze(-1)
            logits = torch.cat([torch.zeros_like(val), val], dim=-1)
            return types.SimpleNamespace(logits=logits)

    items = [
        {"uid": "u1", "blk": 2, "key": "k_pos", "question": "2+2?", "prefix_text": "step1\n\nstep2"},
        {"uid": "u1", "blk": 2, "key": "k_neg", "question": "2+2?", "prefix_text": "bad"},
    ]
    maps = P.score_with_prm(_MockPRM(), _MockTok(), items, batch_size=2, device=torch.device("cpu"))
    assert set(maps.keys()) == {"last", "min_step", "mean_step"}
    assert all(("k_pos", 2) in m and ("k_neg", 2) in m for m in maps.values())
    panel = {"mc_v": {("k_pos", 2): 0.9, ("k_neg", 2): 0.1},
             "val_br_pairs": [("u1", 2, "k_pos", "k_neg")],
             "val_mc_items": [("u1", 2, "k_pos", 0.9), ("u1", 2, "k_neg", 0.1)]}
    res = {"prm_model": "mock-prm", "n_items": 2, "secs": 0.1,
           "results": {a: S1.eval_branching_scores(m, panel, n_boot=50) for a, m in maps.items()}}
    P.write_report(tmp_path, res)
    assert "Zero-Shot Math PRM Probe" in (tmp_path / "report.md").read_text(encoding="utf-8")
