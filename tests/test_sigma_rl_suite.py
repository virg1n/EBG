"""CPU tests for the 36-hour 3-arm Sigma-specific RL suite (sigma_rl_suite.py & rl_models.py)."""
from __future__ import annotations

import pytest
import torch

from ebcdlm import sigma_rl_suite as SRS
from ebcdlm.elbo_rl import OnManifoldDDIMEngine
from ebcdlm.rl_models import (
    InitialNoisePolicy,
    OnManifoldEnergyHead,
    PartialRenoisePolicy,
    renoise_grpo_loss,
    rest_em_token_loss,
)
from ebcdlm.rl_pilot import compute_group_advantages
from tests.test_rl_pilot import _MockFullSigma, _MockTok


def test_rest_em_token_loss_zero_negative_push_and_kl():
    torch.manual_seed(0)
    N, T, M = 4, 8, 16
    c_ref = torch.randn(N, T, M)
    t_pos = torch.randint(0, M, (N, T))
    # Rows 0, 2 win (weight > 0); rows 1, 3 lose (weight == 0)
    w = torch.tensor([0.5, 0.0, 0.5, 0.0])

    # With kl_beta=0: losing rows get EXACTLY zero gradient; winning rows strictly increase target logit
    c_new = c_ref.clone().requires_grad_(True)
    loss0, st0 = rest_em_token_loss(c_new, c_ref, t_pos, w, kl_beta=0.0)
    assert abs(st0["kl"]) < 1e-7 and abs(st0["pos_frac"] - 0.5) < 1e-6
    loss0.backward()
    g_lose = c_new.grad[[1, 3]]
    assert torch.allclose(g_lose, torch.zeros_like(g_lose))
    g_win_target = c_new.grad[[0, 2]].gather(-1, t_pos[[0, 2]].unsqueeze(-1)).squeeze(-1)
    assert (g_win_target < 0).all()

    # With kl_beta > 0 when c_new deviates from c_ref: losing rows receive KL stabilization gradient
    c_new2 = (c_ref + 0.5).detach().requires_grad_(True)
    loss1, st1 = rest_em_token_loss(c_new2, c_ref, t_pos, w, kl_beta=0.05)
    assert st1["kl"] > 0.0
    loss1.backward()
    assert c_new2.grad[[1, 3]].abs().sum().item() > 0.0


def test_partial_renoise_policy_and_loss():
    torch.manual_seed(1)
    B, T, H = 3, 8, 32
    pol = PartialRenoisePolicy(H, geom_dim=4, d=32, layers=2, heads=4, block=T, init_mu=-2.5, init_std=0.8)
    h = torch.randn(B, T, H)
    g = torch.randn(B, T, 4)
    blk = torch.tensor([0, 2, 5])

    mu, std = pol(h, g, blk)
    assert mu.shape == (B, T) and std.shape == (B, T)
    assert abs(float(mu.mean().item()) - (-2.5)) < 0.05
    assert abs(float(std.mean().item()) - 0.8) < 0.05

    action = (mu + std * torch.randn_like(mu)).detach()
    olp = (-0.5 * ((action - mu.detach()).pow(2) / std.detach().pow(2)
                   + 2.0 * std.detach().log() + 1.8378770664093453)).mean(dim=-1)
    adv = torch.tensor([1.0, -1.0, 0.5])
    loss, st = renoise_grpo_loss(mu, std, action, olp, adv, init_mu=-2.5, init_std=0.8)
    assert st["kl"] < 0.01 and abs(st["ratio_mean"] - 1.0) < 1e-5
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pol.parameters())


def test_partial_renoise_zero_refine_parity():
    torch.manual_seed(2)
    block, steps = 8, 6
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    eng = SRS.PartialRenoiseEngine(model, tok, steps=steps, block=block, refine_steps=2, refine_thresh=2.0)
    eng.smp.eos_set = set()
    pol = PartialRenoisePolicy(32, d=32, layers=1, heads=4, block=block)
    prompts = [[1, 3, 4, 5], [1, 6, 7, 8]]
    seeds = [77, 88]
    base_rows, _ = eng.rollout(prompts, seeds, policy=None, max_new_tokens=2 * block, record=False)
    ref_rows, stats = eng.rollout(prompts, seeds, policy=pol, max_new_tokens=2 * block, record=False)
    assert [r["tokens"] for r in base_rows] == [r["tokens"] for r in ref_rows]
    assert stats["refine_frac"] == 0.0
    eng.close()


def test_initial_noise_policy_zero_parity_and_eos_drop():
    torch.manual_seed(3)
    block, steps = 8, 4
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    eng = SRS.InitialNoiseEngine(model, tok, steps=steps, block=block)
    eng.smp.eos_set = set()
    pol = InitialNoisePolicy(32, 16, d=32, layers=1, heads=4, block=block)
    with torch.no_grad():
        pol.mu_head.weight.zero_()
        pol.mu_head.bias.zero_()

    # Prompt shorter than `block` tests _tail_h left-padding too!
    prompts = [[1, 3, 4, 5], [1, 6, 7, 8, 9, 10, 11, 12, 13, 14]]
    seeds = [33, 44]
    base_rows, _ = eng.rollout(prompts, seeds, policy=None, max_new_tokens=3 * block, record=False)
    z0_rows, _ = eng.rollout(prompts, seeds, policy=pol, max_new_tokens=3 * block, record=True)
    assert [r["tokens"] for r in base_rows] == [r["tokens"] for r in z0_rows]
    assert all(len(r["transitions"]) == 3 for r in z0_rows)
    eng.close()


@pytest.mark.parametrize("arm", list(SRS.SUITE_ARMS))
def test_all_three_suite_arms_end_to_end(arm, tmp_path):
    torch.manual_seed(7)
    block, steps = 8, 4
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    dev = torch.device("cpu")
    prompts = [[1, 3, 4, 5], [1, 3, 4, 5], [1, 6, 7, 8], [1, 6, 7, 8]]
    seeds = [11, 12, 21, 22]
    rewards = [1, 0, 1, 0]

    l0 = model.encoder.layers[0]
    l0_raw = l0.layer if hasattr(l0, "layer") else l0
    base_w0 = l0_raw.q_proj.weight.clone()

    if arm == "renoise_rl":
        eng = SRS.PartialRenoiseEngine(model, tok, steps=steps, block=block, refine_steps=2, refine_thresh=0.0)
        eng.smp.eos_set = set()
        mod = PartialRenoisePolicy(32, d=32, layers=1, heads=4, block=block)
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
        rows, stats = eng.rollout(prompts, seeds, policy=mod, max_new_tokens=2 * block, record=True)
        assert stats["refine_frac"] == 1.0
        advs, n_mix = compute_group_advantages(rewards, K=2)
        assert n_mix == 2
        ustats = SRS.update_renoise_grpo(mod, opt, rows, advs, dev, ppo_epochs=2, minibatch=4)
    elif arm == "z0_prior_rl":
        eng = SRS.InitialNoiseEngine(model, tok, steps=steps, block=block)
        eng.smp.eos_set = set()
        mod = InitialNoisePolicy(32, 16, d=32, layers=1, heads=4, block=block)
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
        rows, _ = eng.rollout(prompts, seeds, policy=mod, max_new_tokens=2 * block, record=True)
        advs, _ = compute_group_advantages(rewards, K=2)
        ustats = SRS.update_z0_prior_grpo(mod, mod, opt, rows, advs, dev, world=1, ppo_epochs=2, minibatch=4)
    else:
        eng = OnManifoldDDIMEngine(model, tok, steps=steps, block=block, w=3.0, tau=0.3)
        eng.smp.eos_set = set()
        mod = OnManifoldEnergyHead(32, 32, 16, d=32, layers=1, heads=4, block=block)
        opt = torch.optim.AdamW(mod.parameters(), lr=1e-3)
        rows, _ = eng.rollout(prompts, seeds, arm="ebm_logit_grpo", head=mod, max_new_tokens=2 * block,
                              guide_lo=1, record_steps=(2, 4), top_m=16, record=True)
        weights, n_mix = SRS.compute_rest_em_weights(rewards, K=2)
        assert n_mix == 2 and weights == [0.5, 0.0, 0.5, 0.0]
        ustats = SRS.update_ebm_rest_em(mod, opt, model.diffusion_head.weight, rows, weights,
                                        eng.smp.grid, dev, epochs=2, minibatch=4)

    assert ustats["updated"] is True and ustats["grad_norm"] > 0.0
    assert torch.equal(base_w0, l0_raw.q_proj.weight)
    eng.close()

    # Verify report rendering across all 3 arms
    SRS.jdump({"steps": 32, "w": 3.0, "tau": 0.3, "eval_cap": 2048, "n_dev": 120, "n_math500": 200,
               "dev_acc": 0.72, "math500_acc": 0.78}, tmp_path / "ddim_base.json")
    arm_specs = {
        "renoise_rl": {"gpus": ["0"], "arm_hours": 36.0},
        "z0_prior_rl": {"gpus": ["1", "2"], "arm_hours": 36.0},
        "ebm_rest_em": {"gpus": ["3"], "arm_hours": 14.0},
    }
    for a in SRS.SUITE_ARMS:
        ad = tmp_path / f"arm_{a}"
        SRS.append_jsonl(ad / "metrics.jsonl", {
            "arm": a, "step": 5, "trajs": 160, "reward": 0.75, "mixed_prompts": 3, "total_prompts": 4,
            "finished": 0.95, "mean_len": 520, "t_roll": 40, "t_upd": 5,
            "kl": 0.01, "mean_gate": 0.1, "refine_frac": 0.3, "pos_frac": 0.5, "u_rms": 0.1,
        })
        SRS.append_jsonl(ad / "eval.jsonl", {
            "arm": a, "panel": "math500_final", "step": 5, "trajs": 160, "n": 200, "acc": 0.80,
            "delta_vs_base": {"mean": 0.02, "lo": 0.0, "hi": 0.04, "wins": 10, "losses": 6},
            "mean_len": 550, "finished": 0.96,
        })
    SRS.write_report(tmp_path, list(SRS.SUITE_ARMS), arm_specs, 0.0, 36.0,
                     proc_codes={"renoise_rl": None, "z0_prior_rl": None, "ebm_rest_em": 0})
    rep = (tmp_path / "report.md").read_text(encoding="utf-8")
    for a in SRS.SUITE_ARMS:
        assert f"`{a}`" in rep
    assert "Recent Training Progress" in rep and "done (exit 0)" in rep
