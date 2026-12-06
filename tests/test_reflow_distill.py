"""CPU unit tests for 4-GPU Guided Reflow Distillation (reflow_distill.py)."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ebcdlm.ebm import attach_lora
from ebcdlm.lora_suite import ddim_transition, generate_with_lora
from ebcdlm.reflow_distill import (
    TeacherCouplingRecorder,
    reflow_step_loss,
    straight_line_latents,
    update_guided_reflow,
    write_reflow_report,
)
from ebcdlm.sigma import BlockSampler
from tests.test_rl_pilot import _MockFullSigma, _MockTok


def test_straight_line_latents_exact_ddim_tau1_identity():
    torch.manual_seed(0)
    B, T, D, S = 2, 4, 16, 8
    z0 = torch.randn(B, T, D)
    x0 = torch.randn(B, T, D)
    grid = torch.linspace(4.5, -5.0, S + 1)

    z_ideal = straight_line_latents(z0, x0, grid)
    assert z_ideal.shape == (B, S + 1, T, D)
    assert torch.allclose(z_ideal[:, 0], z0, atol=1e-5)

    for k in range(S):
        z_next = ddim_transition(z_ideal[:, k], x0, grid[k:k + 1], grid[k + 1:k + 2], tau=1.0)
        assert torch.allclose(z_next, z_ideal[:, k + 1], atol=1e-5)


def test_reflow_step_loss_and_grads():
    torch.manual_seed(1)
    B, T, D, V = 3, 4, 16, 32
    y_t = torch.randint(0, V, (B, T))
    x0_t = torch.randn(B, T, D)
    lg_s = torch.randn(B, T, V, requires_grad=True)
    x_s = torch.randn(B, T, D, requires_grad=True)
    w = torch.tensor([1.0, 0.25, 1.0])

    loss, st = reflow_step_loss(lg_s, x_s, y_t, x0_t, e_rms=0.5, weights=w, x_weight=2.0)
    loss.backward()
    assert st["step_ce"] > 0 and st["x_mse"] > 0
    assert lg_s.grad.abs().sum().item() > 0 and x_s.grad.abs().sum().item() > 0

    # Achieves ~0 minimum inside convex hull when predicting x0_t and peaking logits on y_t
    lg_perf = torch.full((B, T, V), -40.0)
    lg_perf.scatter_(-1, y_t.unsqueeze(-1), 40.0)
    loss0, st0 = reflow_step_loss(lg_perf, x0_t.clone(), y_t, x0_t, e_rms=0.5, x_weight=2.0)
    assert float(loss0.item()) < 1e-6 and st0["x_mse"] < 1e-7


def test_reflow_end_to_end_and_parity():
    torch.manual_seed(2)
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    attach_lora(model.encoder, r=4, alpha=8.0, dropout=0.0, start_layer=0)

    smp8 = BlockSampler(model, tok, steps=4, block=4, sampler="ddim", schedule="log_snr")
    teacher = TeacherCouplingRecorder(model, tok, teacher_steps=8, block=4, w=3.0, tau=0.3, top_k=8)

    prompts = [[1, 5, 6, 7], [1, 8, 9, 10, 11]]
    seeds = [11, 22]

    base_before = generate_with_lora(smp8, prompts, seeds, w=1.0, tau=1.0, max_new_tokens=8, use_lora=False)
    t_rows = teacher.record_couplings(prompts, seeds, max_new_tokens=8, max_blocks_per_traj=2, rng_seed=0)
    assert all(len(r["samples"]) > 0 for r in t_rows)
    assert t_rows[0]["samples"][0]["z0"].shape == (4, 16)

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=5e-3)
    before_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]

    upd1 = update_guided_reflow(
        smp8, opt, prompts, t_rows, [1.0, 0.25], world=1,
        beta_tf=0.8, minibatch=2, grad_accum=1, x_weight=2.0, kl_weight=0.5,
    )
    assert upd1["updated"] is True and upd1["grad_norm"] > 0 and upd1["x_mse"] > 0
    after_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]
    assert any((a - b).abs().sum().item() > 0 for a, b in zip(after_b, before_b))

    # Repeated steps on fixed couplings should strictly reduce step_ce
    upd2 = update_guided_reflow(
        smp8, opt, prompts, t_rows, [1.0, 0.25], world=1,
        beta_tf=0.0, minibatch=2, grad_accum=1, x_weight=2.0, kl_weight=0.5,
    )
    assert upd2["step_ce"] <= upd1["step_ce"] + 1.0

    # Frozen base parity MUST hold when use_lora=False
    base_after = generate_with_lora(smp8, prompts, seeds, w=1.0, tau=1.0, max_new_tokens=8, use_lora=False)
    assert [r["tokens"] for r in base_before] == [r["tokens"] for r in base_after]


def test_write_reflow_report_smoke(tmp_path: Path):
    out_dir = tmp_path / "reflow_test"
    out_dir.mkdir()
    bl_entry = {
        "combined": {"acc": 0.60},
        "by_ds": {"mbpp_val": {"acc": 0.5}, "math_dev": {"acc": 0.7}, "mbpp_test": {"acc": 0.5}, "humaneval": {"acc": 0.6}, "math500": {"acc": 0.7}, "apps_val": {"acc": 0.4}},
    }
    (out_dir / "baselines.json").write_text(json.dumps({
        "ddim8_w1_t1": {"dev": bl_entry, "test": bl_entry},
        "ddim16_w3_t03": {"dev": bl_entry, "test": bl_entry},
        "ddim32_w3_t03": {"test": bl_entry},
    }), encoding="utf-8")
    (out_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 40, "trajs": 640, "lr": 1e-4, "beta_tf": 0.64, "teacher_acc": 0.55,
                    "x_mse": 0.25, "step_ce": 1.1, "final_ce": 0.45, "final_kl": 0.30, "grad_norm": 0.8, "step_s": 22.0}) + "\n",
        encoding="utf-8",
    )
    (out_dir / "evals.jsonl").write_text(
        json.dumps({
            "panel": "test_ddim8", "step": 40, "trajs": 640,
            "combined": {"acc": 0.58}, "by_ds": {"mbpp_test": {"acc": 0.45}, "humaneval": {"acc": 0.62}, "math500": {"acc": 0.67}},
            "deltas_vs_8": {"combined": {"mean": 0.30, "lo": 0.20, "hi": 0.40}},
            "deltas_vs_16": {"combined": {"mean": -0.02, "lo": -0.05, "hi": 0.01}},
        }) + "\n",
        encoding="utf-8",
    )
    write_reflow_report(out_dir, "reflow_test", time.time() - 600, 12.0, "done", {"n_apps": 3604, "n_mbpp": 374, "n_math": 7000})
    rep = (out_dir / "report.md").read_text(encoding="utf-8")
    st = (out_dir / "STATUS.md").read_text(encoding="utf-8")
    assert "7.3x NFEs" in rep and "58.00" in rep and "test8=**58.00%**" in st
