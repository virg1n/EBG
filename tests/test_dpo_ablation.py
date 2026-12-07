"""CPU unit tests for dpo_ablation suite and generalized eval-apps-test."""
from __future__ import annotations

import json
import time
from argparse import Namespace
from pathlib import Path

import torch

from ebcdlm import dpo_v2
from ebcdlm.dpo_ablation import (
    ABLATION_ARMS,
    build_rft_positives,
    update_pure_rft_v2,
    write_ablation_report,
)
from ebcdlm.ebm import attach_lora
from ebcdlm.lora_suite import build_dpo_pairs, diffusion_dpo_rft_loss, generate_with_lora, lora_state_dict
from ebcdlm.sigma import BlockSampler
from tests.test_rl_pilot import _MockFullSigma, _MockTok


def test_diffusion_dpo_rft_loss_weights():
    lpt = torch.tensor([1.2, 2.0])
    lpr = torch.tensor([1.5, 1.5])
    lnt = torch.tensor([1.8, 1.6])
    lnr = torch.tensor([1.4, 1.4])

    loss_def, st_def = diffusion_dpo_rft_loss(lpt, lpr, lnt, lnr, beta=1.0, rft_weight=0.25)
    loss_exp, st_exp = diffusion_dpo_rft_loss(lpt, lpr, lnt, lnr, beta=1.0, rft_weight=0.25, dpo_weight=1.0)
    assert torch.allclose(loss_def, loss_exp)
    assert abs(st_def["dpo_loss"] - st_exp["dpo_loss"]) < 1e-6

    loss_rft, st_rft = diffusion_dpo_rft_loss(lpt, lpr, lnt, lnr, beta=1.0, rft_weight=1.0, dpo_weight=0.0)
    assert torch.allclose(loss_rft, lpt.mean())
    assert abs(st_rft["rft_loss"] - float(lpt.mean().item())) < 1e-6

    loss_dpo, st_dpo = diffusion_dpo_rft_loss(lpt, lpr, lnt, lnr, beta=1.0, rft_weight=0.0, dpo_weight=1.0)
    assert abs(float(loss_dpo.item()) - st_dpo["dpo_loss"]) < 1e-6


def test_build_rft_positives_all_pass_sort_dedup_and_fail():
    p_ids = (
        [[1, 10]] * 4
        + [[1, 20]] * 4
        + [[1, 30]] * 4
    )
    rolls = [
        # Prompt 0: all passing (includes unfinished, longer finished, shorter finished, duplicate)
        {"tokens": [5, 6, 7, 8], "finished": False},
        {"tokens": [5, 6, 7, 2], "finished": True},
        {"tokens": [5, 6, 2], "finished": True},
        {"tokens": [5, 6, 2], "finished": True},
        # Prompt 1: all failing
        {"tokens": [9, 9, 2], "finished": True},
        {"tokens": [8, 8, 2], "finished": True},
        {"tokens": [7, 7, 2], "finished": True},
        {"tokens": [6, 6, 2], "finished": True},
        # Prompt 2: 2 distinct passing out of 4
        {"tokens": [], "finished": False},
        {"tokens": [3, 4, 2], "finished": True},
        {"tokens": [3, 4, 5, 6, 2], "finished": True},
        {"tokens": [1, 2], "finished": True},
    ]
    grades = (
        [{"passed": True}] * 4
        + [{"passed": False}] * 4
        + [{"passed": True}, {"passed": True}, {"passed": True}, {"passed": False}]
    )

    pos, n_with_pass, n_prompts = build_rft_positives(p_ids, group_size=4, rollout_rows=rolls,
                                                       grades=grades, max_pos_per_prompt=2)
    assert n_prompts == 3
    assert n_with_pass == 2
    assert len(pos) == 4
    # Prompt 0 picks finished items ordered by length: [5,6,2] then [5,6,7,2]
    assert pos[0]["y_pos"] == [5, 6, 2]
    assert pos[1]["y_pos"] == [5, 6, 7, 2]
    # Prompt 2 skips empty and orders by length
    assert pos[2]["y_pos"] == [3, 4, 2]
    assert pos[3]["y_pos"] == [3, 4, 5, 6, 2]


def test_update_pure_rft_v2_and_dpo_v2_ablation_modes():
    torch.manual_seed(17)
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    attach_lora(model.encoder, r=4, alpha=8.0, dropout=0.0, start_layer=0)
    smp = BlockSampler(model, tok, steps=8, block=4, sampler="fresh_x0", schedule="log_snr")

    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)

    # Empty input must be safe and leave model unchanged
    empty_upd = update_pure_rft_v2(smp, opt, [], world=1)
    assert empty_upd == {"updated": False, "n_items": 0}

    base_before = generate_with_lora(smp, [[1, 5, 6]], [42], w=1.0, tau=1.0,
                                     max_new_tokens=8, use_lora=False)
    base_before = [r["tokens"] for r in base_before]

    positives = [{"p_ids": [1, 5, 6], "y_pos": [10, 11, 12, 2]}]
    before_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]

    # Pure RFT with self-conditioning
    upd_sc = update_pure_rft_v2(
        smp, opt, positives, world=1, n_blocks_per_item=2, m_timesteps=1,
        rft_weight=1.0, p_selfcond=1.0, late_prob=1.0, grad_accum=2, rng_seed=5,
    )
    assert upd_sc["updated"] is True and upd_sc["grad_norm"] > 0 and upd_sc["sc_frac"] == 1.0
    after_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]
    assert any((a - b).abs().sum().item() > 0 for a, b in zip(after_b, before_b))

    # Pure RFT without self-conditioning
    upd_nosc = update_pure_rft_v2(
        smp, opt, positives, world=1, n_blocks_per_item=1, m_timesteps=1,
        rft_weight=1.0, p_selfcond=0.0, late_prob=0.75, grad_accum=1, rng_seed=9,
    )
    assert upd_nosc["updated"] is True and upd_nosc["sc_frac"] == 0.0

    # Pure DPO (rft_weight=0.0) and No-Selfcond DPO+RFT (p_selfcond=0.0)
    p_ids = [[1, 5, 6]] * 2
    rolls = [{"tokens": [10, 11, 12, 2], "finished": True}, {"tokens": [20, 21, 22, 2], "finished": True}]
    pairs, _, _ = build_dpo_pairs(p_ids, 2, rolls, [{"passed": True}, {"passed": False}], max_pairs_per_prompt=2)

    upd_pd = dpo_v2.update_diff_rft_dpo_v2(
        smp, opt, pairs, world=1, n_blocks_per_pair=1, m_timesteps=1,
        beta=1.0, rft_weight=0.0, dpo_weight=1.0, p_selfcond=1.0, late_prob=1.0, grad_accum=1, rng_seed=11,
    )
    assert upd_pd["updated"] is True and upd_pd["sc_frac"] == 1.0

    upd_nd = dpo_v2.update_diff_rft_dpo_v2(
        smp, opt, pairs, world=1, n_blocks_per_pair=1, m_timesteps=1,
        beta=1.0, rft_weight=0.25, dpo_weight=1.0, p_selfcond=0.0, late_prob=0.75, grad_accum=1, rng_seed=13,
    )
    assert upd_nd["updated"] is True and upd_nd["sc_frac"] == 0.0

    # Frozen base weights remain untouched
    base_after = generate_with_lora(smp, [[1, 5, 6]], [42], w=1.0, tau=1.0,
                                    max_new_tokens=8, use_lora=False)
    assert base_before == [r["tokens"] for r in base_after]


def test_eval_apps_test_generalized_fresh_x0(tmp_path: Path, monkeypatch):
    torch.manual_seed(3)
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    attach_lora(model.encoder, r=4, alpha=8.0, dropout=0.0, start_layer=0)

    arm_dir = tmp_path / "distill_nfe8_dpo"
    arm_dir.mkdir(parents=True)
    ckpt = arm_dir / "best.pt"
    torch.save({"lora": lora_state_dict(model.encoder), "step": 120}, ckpt)

    fake_rows = [
        {"uid": f"apps_test/intro_{i}", "difficulty": "introductory", "dataset": "apps_test", "question": "q"}
        for i in range(4)
    ] + [
        {"uid": f"apps_test/inter_{i}", "difficulty": "interview", "dataset": "apps_test", "question": "q"}
        for i in range(4)
    ]
    seen_allow_distilled: list[bool] = []

    def _fake_load_model(path, device, allow_distilled=False):
        seen_allow_distilled.append(bool(allow_distilled))
        return model, tok

    monkeypatch.setattr(dpo_v2, "ensure_apps_test", lambda force=False: None)
    monkeypatch.setattr(dpo_v2, "load_code_dataset", lambda name, auto_download=False: fake_rows)
    monkeypatch.setattr(dpo_v2, "_find_gpus", lambda: ["0"])
    monkeypatch.setattr(dpo_v2, "load_model", _fake_load_model)
    monkeypatch.setattr(dpo_v2, "encode", lambda tok_, txt_, add_bos_: [1, 5, 6])
    monkeypatch.setattr(dpo_v2, "prompt_text_of", lambda row: row["question"])
    monkeypatch.setattr(
        dpo_v2, "grade_rows_mixed",
        lambda rows, texts, timeout=2.0: [{"passed": True, "pass_frac": 1.0, "syntax_ok": True} for _ in rows],
    )

    class _FakeProc:
        def __init__(self, cmd, **kwargs):
            sp_idx = cmd.index("--spec") + 1
            rk_idx = cmd.index("--rank") + 1
            w_idx = cmd.index("--world") + 1
            dpo_v2.run_eval_apps_test_worker(
                Namespace(spec=cmd[sp_idx], rank=int(cmd[rk_idx]), world=int(cmd[w_idx]))
            )

        def wait(self) -> int:
            return 0

    monkeypatch.setattr(dpo_v2.subprocess, "Popen", _FakeProc)

    dpo_v2.run_eval_apps_test(Namespace(
        ckpt=str(ckpt), model_path="fake/nfe8", sampler="fresh_x0", steps_list="8",
        allow_distilled=True, n_intro=2, n_inter=2, w=1.0, tau=1.0, add_bos=True,
        lora_r=4, lora_alpha=8.0, lora_start_layer=0, eval_bs=4, cap_code=8,
        exec_timeout=1.0, seed=1234, smoke=True,
    ))

    assert seen_allow_distilled == [True]
    md = (arm_dir / "eval_apps_test.md").read_text(encoding="utf-8")
    assert "`fresh_x0-8`" in md
    js = json.loads((arm_dir / "eval_apps_test.json").read_text(encoding="utf-8"))
    assert js["sampler"] == "fresh_x0" and js["steps_list"] == [8] and len(js["rows"]) == 3


def test_write_ablation_report_four_arms(tmp_path: Path):
    out_dir = tmp_path / "dpo_ablation_test"
    out_dir.mkdir(parents=True)
    bl_entry = {
        "combined": {"acc": 0.33, "frac": 0.35, "finished": 0.28},
        "by_ds": {ds: {"acc": 0.33, "frac": 0.35, "finished": 0.28}
                  for ds in ("apps_val", "humaneval", "math500", "mbpp_test")},
    }
    (out_dir / "baselines.json").write_text(json.dumps({"main": {"dev": bl_entry, "test": bl_entry}}), encoding="utf-8")

    for idx, arm in enumerate(ABLATION_ARMS):
        ad = out_dir / arm
        ad.mkdir()
        acc = 0.45 + 0.03 * idx
        (ad / "metrics.jsonl").write_text(
            json.dumps({"step": 40, "trajs": 640, "train_acc": 0.40, "dpo_loss": 0.61, "rft_loss": 0.52}) + "\n",
            encoding="utf-8",
        )
        (ad / "evals.jsonl").write_text(
            json.dumps({
                "panel": "dev", "step": 40, "trajs": 640,
                "combined": {"acc": acc, "frac": acc, "finished": 0.75},
                "by_ds": {"mbpp_val": {"acc": acc}, "math_dev": {"acc": acc}, "apps_val": {"acc": acc}},
                "deltas": {"combined": {"mean": acc - 0.33, "lo": 0.05, "hi": 0.20, "wins": 25, "losses": 5}},
            }) + "\n" + json.dumps({
                "panel": "test_main", "step": 40, "trajs": 640,
                "combined": {"acc": acc + 0.02, "frac": acc + 0.02, "finished": 0.80},
                "by_ds": {ds: {"acc": acc + 0.02, "frac": acc + 0.02, "finished": 0.80}
                          for ds in ("apps_val", "humaneval", "math500", "mbpp_test")},
                "deltas": {"combined": {"mean": acc - 0.31, "lo": 0.08, "hi": 0.24, "wins": 100, "losses": 15}},
            }) + "\n",
            encoding="utf-8",
        )

    write_ablation_report(
        out_dir, "dpo_ablation_test", list(ABLATION_ARMS),
        t0=time.time() - 600, hours_budget=8.0,
        proc_states={a: "done (exit 0)" for a in ABLATION_ARMS},
    )
    rep = (out_dir / "report.md").read_text(encoding="utf-8")
    for arm in ABLATION_ARMS:
        assert f"`{arm}`" in rep
    assert "Side-by-Side Overview" in rep and "Final Held-Out Test Breakdown" in rep
    assert (out_dir / "STATUS.md").exists()
