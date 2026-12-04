"""CPU unit tests for the 12-hour 2x2-GPU LoRA suite (fewstep_distill + diff_rft_dpo)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ebcdlm.ebm import attach_lora, lora_disabled, set_lora_enabled
from ebcdlm.lora_suite import (
    TeacherDDIM16Recorder,
    _extract_block_and_mask,
    build_dpo_pairs,
    ddim_transition,
    diffusion_dpo_rft_loss,
    distill_final_loss,
    distill_step_loss,
    generate_with_lora,
    load_lora_state_dict,
    lora_state_dict,
    update_diff_rft_dpo,
    update_fewstep_distill,
    write_suite_report,
)
from ebcdlm.sigma import BlockSampler
from tests.test_rl_pilot import _MockFullSigma, _MockTok


def test_ddim_transition_parity_and_grad():
    torch.manual_seed(0)
    z = torch.randn(2, 4, 16)
    x_rec = torch.randn(2, 4, 16, requires_grad=True)
    gt = torch.tensor([1.5])
    gs = torch.tensor([0.5])

    for tau in (1.0, 0.3):
        z_next = ddim_transition(z, x_rec, gt, gs, tau=tau)
        # Reference exact arithmetic from BlockSampler.generate
        alpha_t = torch.sigmoid(-gt).sqrt()
        sigma_t = torch.sigmoid(gt).sqrt()
        eps = (z.double() - alpha_t * x_rec.detach().double()) / sigma_t
        x64 = x_rec.detach().double()
        if tau != 1.0:
            eps = eps / tau
            x64 = (z.double() - sigma_t * eps) / alpha_t
        z_ref = torch.sigmoid(-gs).sqrt() * x64 + torch.sigmoid(gs).sqrt() * eps
        assert torch.allclose(z_next.double(), z_ref, atol=1e-5)

        if x_rec.grad is not None:
            x_rec.grad.zero_()
        z_next.pow(2).mean().backward()
        assert x_rec.grad is not None and torch.isfinite(x_rec.grad).all()
        assert x_rec.grad.abs().sum().item() > 0.0


def test_distill_and_dpo_losses():
    torch.manual_seed(1)
    B, T, D, V = 3, 4, 16, 32
    z_s = torch.randn(B, T, D, requires_grad=True)
    z_t = torch.randn(B, T, D)
    lg_s = torch.randn(B, T, V, requires_grad=True)
    y_t = torch.randint(0, V, (B, T))
    w = torch.tensor([1.0, 0.25, 1.0])

    loss_s, st_s = distill_step_loss(z_s, z_t, lg_s, y_t, e_rms=0.5, weights=w)
    loss_s.backward()
    assert st_s["z_loss"] > 0 and st_s["step_ce"] > 0
    assert z_s.grad.abs().sum().item() > 0 and lg_s.grad.abs().sum().item() > 0

    lg_f = torch.randn(B, T, V, requires_grad=True)
    top_vals, top_ids = torch.topk(torch.randn(B, T, V), k=8, dim=-1)
    loss_f, st_f = distill_final_loss(lg_f, y_t, top_ids, top_vals, weights=w)
    loss_f.backward()
    assert st_f["final_ce"] > 0 and st_f["final_kl"] >= 0
    assert lg_f.grad.abs().sum().item() > 0

    # Diffusion-DPO + RFT monotonicity: lowering l_pos_theta and raising l_neg_theta lowers loss
    lp_ref = torch.tensor([2.0, 2.0])
    ln_ref = torch.tensor([2.0, 2.0])
    lp_th = torch.tensor([1.5, 2.5], requires_grad=True)
    ln_th = torch.tensor([2.5, 1.5], requires_grad=True)
    loss_d, st_d = diffusion_dpo_rft_loss(lp_th, lp_ref, ln_th, ln_ref, beta=1.0, rft_weight=0.25)
    assert abs(st_d["pref_acc"] - 0.5) < 1e-6
    loss_d.backward()
    # Gradient w.r.t. l_pos_theta must be positive (so GD decreases l_pos_theta)
    assert (lp_th.grad > 0).all()
    # Gradient w.r.t. l_neg_theta must be negative (so GD increases l_neg_theta)
    assert (ln_th.grad < 0).all()


def test_fewstep_distill_end_to_end_and_lora_parity():
    torch.manual_seed(2)
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    attach_lora(model.encoder, r=4, alpha=8.0, dropout=0.0, start_layer=0)

    smp8 = BlockSampler(model, tok, steps=4, block=4, sampler="ddim", schedule="log_snr")
    teacher = TeacherDDIM16Recorder(model, tok, teacher_steps=8, block=4, w=3.0, tau=0.3, top_k=8)
    assert torch.allclose(smp8.grid, teacher.smp.grid[::2], atol=1e-5)

    prompts = [[1, 5, 6, 7], [1, 8, 9, 10, 11]]
    seeds = [11, 22]

    # Exact frozen parity before training
    base_before = generate_with_lora(smp8, prompts, seeds, w=3.0, tau=0.3, max_new_tokens=8, use_lora=False)
    lora_init = generate_with_lora(smp8, prompts, seeds, w=3.0, tau=0.3, max_new_tokens=8, use_lora=True)
    assert [r["tokens"] for r in base_before] == [r["tokens"] for r in lora_init]

    t_rows = teacher.record_rollout(prompts, seeds, max_new_tokens=8, max_blocks_per_traj=2, rng_seed=0)
    assert all(len(r["samples"]) > 0 for r in t_rows)
    assert t_rows[0]["samples"][0]["z_T"].shape == (5, 4, 16)

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    before_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]

    upd = update_fewstep_distill(
        smp8, opt, prompts, t_rows, [1.0, 0.25], world=1,
        w=3.0, tau=0.3, beta_tf=0.75, minibatch=2, grad_accum=1,
    )
    assert upd["updated"] is True and upd["n_blocks"] > 0 and upd["grad_norm"] > 0

    after_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]
    assert any((a - b).abs().sum().item() > 0 for a, b in zip(after_b, before_b))

    # Frozen base parity MUST STILL hold when use_lora=False
    base_after = generate_with_lora(smp8, prompts, seeds, w=3.0, tau=0.3, max_new_tokens=8, use_lora=False)
    assert [r["tokens"] for r in base_after] == [r["tokens"] for r in base_before]

    # Save / reload roundtrip parity
    sd = lora_state_dict(model.encoder)
    out_trained = generate_with_lora(smp8, prompts, seeds, w=3.0, tau=0.3, max_new_tokens=8, use_lora=True)
    with torch.no_grad():
        for p in trainable:
            p.zero_()
    load_lora_state_dict(model.encoder, sd)
    out_reloaded = generate_with_lora(smp8, prompts, seeds, w=3.0, tau=0.3, max_new_tokens=8, use_lora=True)
    assert [r["tokens"] for r in out_trained] == [r["tokens"] for r in out_reloaded]


def test_diff_rft_dpo_end_to_end_and_masking():
    torch.manual_seed(3)
    pre, tgt, vm = _extract_block_and_mask([10, 11, 2, 12, 13], blk_idx=0, block=4, eos_set={2}, pad_id=0)
    assert pre == [] and tgt == [10, 11, 2, 0] and vm == [True, True, True, False]

    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    attach_lora(model.encoder, r=4, alpha=8.0, dropout=0.0, start_layer=0)
    smp = BlockSampler(model, tok, steps=6, block=4, sampler="ddim", schedule="log_snr")

    p_ids = [[1, 5, 6], [1, 5, 6], [1, 5, 6], [1, 5, 6]]
    roll_rows = [
        {"tokens": [10, 11, 12, 2], "finished": True},
        {"tokens": [13, 14, 15, 16, 17, 2], "finished": True},
        {"tokens": [20, 21, 22, 23], "finished": False},
        {"tokens": [24, 25, 2], "finished": True},
    ]
    grades = [{"passed": True}, {"passed": False}, {"passed": False}, {"passed": True}]
    pairs, n_mix, n_pr = build_dpo_pairs(p_ids, group_size=4, rollout_rows=roll_rows, grades=grades, max_pairs_per_prompt=2)
    assert n_mix == 1 and n_pr == 1 and len(pairs) == 2

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    before_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]

    upd = update_diff_rft_dpo(
        smp, opt, pairs, world=1, n_blocks_per_pair=2, m_timesteps=1,
        beta=1.0, rft_weight=0.25, grad_accum=2, rng_seed=5,
    )
    assert upd["updated"] is True and upd["n_items"] == 3 and upd["grad_norm"] > 0
    after_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]
    assert any((a - b).abs().sum().item() > 0 for a, b in zip(after_b, before_b))

    # Empty pairs should cleanly skip without crashing
    upd_empty = update_diff_rft_dpo(smp, opt, [], world=1)
    assert upd_empty["updated"] is False


def test_write_suite_report_smoke(tmp_path: Path):
    out_dir = tmp_path / "lora_suite_test"
    for arm in ("fewstep_distill", "diff_rft_dpo"):
        (out_dir / arm).mkdir(parents=True)
    bl = {
        k: {
            "dev": {"combined": {"acc": v}, "by_ds": {"mbpp_val": {"acc": v}, "math_dev": {"acc": v}}},
            "test": {"combined": {"acc": v}, "by_ds": {"mbpp_test": {"acc": v}, "humaneval": {"acc": v}, "math500": {"acc": v}}},
        }
        for k, v in (("ddim_8", 0.0), ("ddim_16", 0.6), ("ddim_32", 0.65))
    }
    (out_dir / "baselines.json").write_text(json.dumps(bl), encoding="utf-8")
    (out_dir / "fewstep_distill" / "metrics.jsonl").write_text(
        json.dumps({"step": 10, "trajs": 80, "z_loss": 0.12, "final_ce": 0.45}) + "\n", encoding="utf-8"
    )
    (out_dir / "fewstep_distill" / "evals.jsonl").write_text(
        json.dumps({
            "panel": "dev", "step": 10, "trajs": 80,
            "combined": {"acc": 0.55}, "by_ds": {"mbpp_val": {"acc": 0.45}, "math_dev": {"acc": 0.65}},
            "delta_vs_8": {"mean": 0.55, "lo": 0.45, "hi": 0.65, "wins": 55, "losses": 0},
        }) + "\n", encoding="utf-8"
    )
    write_suite_report(out_dir, "lora_suite_test", ["fewstep_distill", "diff_rft_dpo"],
                       t0=time.time() - 600, hours_budget=12.0,
                       proc_states={"fewstep_distill": "train", "diff_rft_dpo": "train"})
    rep = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "55.00%" in rep and "fewstep_distill" in rep and (out_dir / "STATUS.md").exists()
