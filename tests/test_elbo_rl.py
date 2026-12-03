"""CPU tests for Direction 1: On-Manifold Energy + Token/ELBO GRPO (elbo_rl.py & rl_models.py)."""
from __future__ import annotations

import pytest
import torch

from ebcdlm.ebm import attach_lora
from ebcdlm.rl_models import OnManifoldEnergyHead, token_elbo_grpo_loss
from ebcdlm import elbo_rl as ER
from ebcdlm.rl_pilot import compute_group_advantages
from tests.test_rl_pilot import _MockFullSigma, _MockTok


def test_build_candidates_guarantees_target_inclusion_and_exact_logp():
    torch.manual_seed(0)
    B, T, V = 2, 6, 32
    lb = torch.randn(B, T, V)
    lo = lb + 0.1 * torch.randn(B, T, V)
    # Force one target to be the absolute lowest-logit token (guaranteed outside top-8)
    targets = lb.argmax(dim=-1)
    targets[0, 0] = lb[0, 0].argmin()
    c_ids, c_base, t_pos, old_lp = ER.build_candidates(lb, lo, targets, top_m=8)
    assert c_ids.shape == (B, T, 8)
    gathered_tok = c_ids.gather(-1, t_pos.unsqueeze(-1)).squeeze(-1)
    assert torch.equal(gathered_tok, targets)
    # Check old_logp matches manual log_softmax on gathered old logits
    old_vals = lo.gather(-1, c_ids)
    ref_lp = torch.log_softmax(old_vals, dim=-1).gather(-1, t_pos.unsqueeze(-1)).squeeze(-1)
    assert torch.allclose(old_lp, ref_lp, atol=1e-6)


def test_token_elbo_grpo_loss_exact_kl_and_gradient_direction():
    torch.manual_seed(1)
    N, T, M = 4, 8, 16
    c_ref = torch.randn(N, T, M)
    t_pos = torch.randint(0, M, (N, T))
    old_lp = torch.log_softmax(c_ref, dim=-1).gather(-1, t_pos.unsqueeze(-1)).squeeze(-1)
    adv = torch.tensor([1.0, -1.0, 1.0, -1.0])

    # At c_new == c_ref: KL == 0, ratio == 1, gradient increases winning target logits & decreases losing target logits
    c_new = c_ref.clone().requires_grad_(True)
    loss, st = token_elbo_grpo_loss(c_new, c_ref, old_lp, t_pos, adv, clip_eps=0.2, kl_beta=0.05)
    assert abs(st["kl"]) < 1e-7
    assert abs(st["ratio_mean"] - 1.0) < 1e-6
    loss.backward()
    # Gradient w.r.t. target logit of adv=+1 must be negative (so GD step increases target logit!)
    g_target = c_new.grad.gather(-1, t_pos.unsqueeze(-1)).squeeze(-1)
    assert (g_target[0] < 0).all() and (g_target[1] > 0).all()


def test_on_manifold_head_zero_delta_exact_parity_with_ddim():
    torch.manual_seed(2)
    block, steps = 8, 4
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    eng = ER.OnManifoldDDIMEngine(model, tok, steps=steps, block=block, w=3.0, tau=0.3)
    eng.smp.eos_set = set()

    head = OnManifoldEnergyHead(32, 32, 16, d=32, layers=1, heads=4, block=block)
    with torch.no_grad():
        head.proj_out.weight.zero_()

    prompts = [[1, 3, 4, 5], [1, 6, 7, 8]]
    seeds = [101, 202]
    base_rows, _ = eng.rollout(prompts, seeds, arm="base", max_new_tokens=2 * block, record=False)
    ebm_rows, _ = eng.rollout(prompts, seeds, arm="ebm_logit_grpo", head=head,
                              max_new_tokens=2 * block, guide_lo=1, record=False)
    assert [r["tokens"] for r in base_rows] == [r["tokens"] for r in ebm_rows]
    eng.close()


@pytest.mark.parametrize("arm", list(ER.ELBO_ARMS))
def test_both_direction1_arms_rollout_and_update_end_to_end(arm):
    torch.manual_seed(5)
    block, steps = 8, 4
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    dev = torch.device("cpu")
    eng = ER.OnManifoldDDIMEngine(model, tok, steps=steps, block=block, w=3.0, tau=0.3)
    eng.smp.eos_set = set()

    prompts = [[1, 3, 4, 5], [1, 3, 4, 5], [1, 6, 7, 8], [1, 6, 7, 8]]
    seeds = [11, 12, 21, 22]
    rewards = [1, 0, 1, 0]
    advs, n_mixed = compute_group_advantages(rewards, K=2)
    assert n_mixed == 2

    base_w0 = model.encoder.layers[0].q_proj.weight.clone()
    head = wrap = None
    if arm == "ebm_logit_grpo":
        head = OnManifoldEnergyHead(32, 32, 16, d=32, layers=1, heads=4, block=block)
        wrap = ER._HeadDeltaWrapper(head)
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
    else:
        attach_lora(model.encoder, r=2, alpha=4.0, start_layer=1)
        opt = torch.optim.AdamW([p for p in model.encoder.parameters() if p.requires_grad], lr=1e-3)

    rows, stats = eng.rollout(
        prompts, seeds, arm=arm, head=head, max_new_tokens=2 * block,
        guide_lo=1, record_steps=(2, 4), top_m=16, record=True, max_trans_per_traj=4, rng_seed=0,
    )
    assert len(rows) == 4 and stats["row_blocks"] == 8
    assert all(len(r["transitions"]) > 0 for r in rows)

    if arm == "ebm_logit_grpo":
        ustats = ER.update_ebm_logit_grpo(
            wrap, head, opt, model.diffusion_head.weight, rows, advs, eng.smp.grid, dev, world=1,
            ppo_epochs=2, minibatch=4, clip_eps=0.2, kl_beta=0.04,
        )
    else:
        ustats = ER.update_sigma_lora_elbo_grpo(
            eng, opt, prompts, rows, advs, world=1, minibatch=2, grad_accum=2, top_m=16,
            clip_eps=0.2, kl_beta=0.04, max_seq_len=64,
        )

    assert ustats["updated"] is True
    assert ustats["kl"] >= 0.0 and ustats["grad_norm"] > 0.0
    assert torch.equal(base_w0, model.encoder.layers[0].q_proj.weight)
    eng.close()


def test_elbo_train_pool_disjoint_and_report(tmp_path):
    from ebcdlm import data as D
    train = ER.load_train_prompts_l25(seed=0)
    dev_u = {r["uid"] for r in D.dev_rows(500)}
    assert len(train) > 4500
    assert not ({r["uid"] for r in train} & dev_u)

    ER.jdump({"steps": 32, "w": 3.0, "tau": 0.3, "eval_cap": 2048, "n_dev": 120, "n_math500": 200,
              "dev_acc": 0.70, "math500_acc": 0.77}, tmp_path / "ddim_base.json")
    for arm in ER.ELBO_ARMS:
        ad = tmp_path / f"arm_{arm}"
        ER.append_jsonl(ad / "metrics.jsonl", {"arm": arm, "step": 10, "trajs": 640, "reward": 0.72, "kl": 0.01})
        ER.append_jsonl(ad / "eval.jsonl", {
            "arm": arm, "panel": "math500_final", "step": 10, "trajs": 640, "n": 200, "acc": 0.80,
            "delta_vs_base": {"mean": 0.03, "lo": 0.005, "hi": 0.055, "wins": 12, "losses": 6},
            "mean_len": 520, "finished": 0.96,
        })
    ER.write_report(tmp_path, list(ER.ELBO_ARMS), 0.0, 4.0)
    rep = (tmp_path / "report.md").read_text(encoding="utf-8")
    assert "`ebm_logit_grpo`" in rep and "`sigma_lora_elbo_grpo`" in rep and "+3.00pp" in rep
