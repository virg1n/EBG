"""CPU unit tests for APPS support and 24-hour 4-GPU Diffusion-DPO + RFT v2 (dpo_v2.py)."""
from __future__ import annotations

import json
import random
import time
from pathlib import Path

import torch

from ebcdlm.code_data import code_user_text, parse_apps_rows
from ebcdlm.code_eval import grade_code
from ebcdlm.dpo_v2 import (
    cosine_lr,
    paired_delta_per_ds,
    sample_dpo_timestep,
    update_diff_rft_dpo_v2,
    write_v2_report,
)
from ebcdlm.ebm import attach_lora
from ebcdlm.lora_suite import build_dpo_pairs, generate_with_lora
from ebcdlm.sigma import BlockSampler
from tests.test_rl_pilot import _MockFullSigma, _MockTok


def test_parse_apps_and_grading_stdio_and_call():
    raw = [
        {
            "problem_id": 1, "difficulty": "competition", "question": "skip hard",
            "input_output": json.dumps({"inputs": ["1"], "outputs": ["1"]}),
        },
        {
            "problem_id": 2, "difficulty": "introductory", "question": "Read n, print n+1.",
            "input_output": json.dumps({"inputs": ["5\n", "10\n"], "outputs": ["6\n", "11\n"]}),
        },
        {
            "problem_id": 3, "difficulty": "interview", "question": "Implement two_sum.",
            "input_output": json.dumps({"fn_name": "add_pair", "inputs": [[1, 2], [3, 4]], "outputs": [3, 7]}),
        },
        {
            "problem_id": 4, "difficulty": "introductory", "question": "Echo.",
            "input_output": json.dumps({"inputs": ["hi\n"], "outputs": ["hi\n"]}),
        },
        {
            "problem_id": 5, "difficulty": "introductory", "question": "Double.",
            "input_output": json.dumps({"inputs": ["3\n"], "outputs": ["6\n"]}),
        },
    ]
    splits = parse_apps_rows(raw, n_val=1, seed=42)
    assert len(splits["apps_val"]) == 1
    assert len(splits["apps_train"]) == 3
    all_rows = {r["problem_id"]: r for r in splits["apps_train"] + splits["apps_val"]}
    assert 1 not in all_rows

    # Stdio prompt & grading (pass, partial, timeout)
    r_stdio = all_rows[2]
    assert "standard input" in code_user_text(r_stdio)
    ok_s = grade_code(r_stdio, "```python\nn = int(input())\nprint(n + 1)\n```")
    assert ok_s["passed"] and ok_s["n_passed"] == 2 and ok_s["n_total"] == 2

    part_s = grade_code(r_stdio, "```python\nn = int(input())\nprint(6 if n == 5 else 0)\n```")
    assert not part_s["passed"] and part_s["n_passed"] == 1 and abs(part_s["pass_frac"] - 0.5) < 1e-6

    to_s = grade_code(r_stdio, "```python\nwhile True: pass\n```", timeout=0.3)
    assert not to_s["passed"] and to_s["error"] == "TimeoutError"

    # Call-based prompt & grading (plain def + LeetCode class Solution)
    r_call = all_rows[3]
    assert "add_pair" in code_user_text(r_call)
    ok_c = grade_code(r_call, "```python\ndef add_pair(a, b):\n    return a + b\n```")
    assert ok_c["passed"] and ok_c["n_passed"] == 2
    ok_cls = grade_code(r_call, "```python\nclass Solution:\n    def add_pair(self, a, b):\n        return a + b\n```")
    assert ok_cls["passed"] and ok_cls["n_passed"] == 2


def test_cosine_lr_and_timestep_focus():
    assert abs(cosine_lr(10, lr_max=2e-5, lr_min=2e-6, warmup_steps=20, total_steps=100) - 1e-5) < 1e-12
    assert abs(cosine_lr(20, lr_max=2e-5, lr_min=2e-6, warmup_steps=20, total_steps=100) - 2e-5) < 1e-12
    mid = cosine_lr(60, lr_max=2e-5, lr_min=2e-6, warmup_steps=20, total_steps=100)
    assert abs(mid - 1.1e-5) < 1e-10
    assert abs(cosine_lr(200, lr_max=2e-5, lr_min=2e-6, warmup_steps=20, total_steps=100) - 2e-6) < 1e-12

    rng = random.Random(0)
    samples = [sample_dpo_timestep(rng, 16, late_prob=0.75) for _ in range(2000)]
    late_frac = sum(1 for t in samples if t >= 4) / len(samples)
    assert 0.70 <= late_frac <= 0.80


def test_dpo_v2_selfcond_update_and_parity():
    torch.manual_seed(9)
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    attach_lora(model.encoder, r=4, alpha=8.0, dropout=0.0, start_layer=0)
    smp = BlockSampler(model, tok, steps=8, block=4, sampler="ddim", schedule="log_snr")

    p_ids = [[1, 5, 6]] * 4
    rolls = [
        {"tokens": [10, 11, 12, 2], "finished": True},
        {"tokens": [13, 14, 15, 16, 17, 2], "finished": True},
        {"tokens": [20, 21, 22, 23], "finished": False},
        {"tokens": [24, 25, 2], "finished": True},
    ]
    grades = [{"passed": True}, {"passed": False}, {"passed": False}, {"passed": True}]
    pairs, _, _ = build_dpo_pairs(p_ids, group_size=4, rollout_rows=rolls, grades=grades, max_pairs_per_prompt=2)

    base_before = generate_with_lora(smp, [[1, 5, 6]], [77], max_new_tokens=8, use_lora=False)
    trainable = [p for p in model.encoder.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-2)
    before_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]

    upd = update_diff_rft_dpo_v2(
        smp, opt, pairs, world=1, n_blocks_per_pair=2, m_timesteps=1,
        beta=1.0, rft_weight=0.25, p_selfcond=1.0, late_prob=1.0, grad_accum=2, rng_seed=12,
    )
    assert upd["updated"] is True and upd["grad_norm"] > 0 and upd["sc_frac"] == 1.0
    after_b = [p.detach().clone() for n, p in model.encoder.named_parameters() if n.endswith("lora_B")]
    assert any((a - b).abs().sum().item() > 0 for a, b in zip(after_b, before_b))

    base_after = generate_with_lora(smp, [[1, 5, 6]], [77], max_new_tokens=8, use_lora=False)
    assert [r["tokens"] for r in base_before] == [r["tokens"] for r in base_after]


def test_paired_delta_and_v2_report(tmp_path: Path):
    base = {
        "combined": {"acc": 0.5},
        "by_ds": {"mbpp_test": {"acc": 0.5}, "humaneval": {"acc": 0.5}},
        "per_key": {
            "mbpp_test": {"mbpp/1": {"uid": "mbpp/1", "passed": 0}, "mbpp/2": {"uid": "mbpp/2", "passed": 1}},
            "humaneval": {"HE/0": {"uid": "HE/0", "passed": 0}, "HE/1": {"uid": "HE/1", "passed": 1}},
        },
    }
    cand = {
        "combined": {"acc": 0.75},
        "by_ds": {"mbpp_test": {"acc": 0.5}, "humaneval": {"acc": 1.0}},
        "per_key": {
            "mbpp_test": {"mbpp/1": {"uid": "mbpp/1", "passed": 0}, "mbpp/2": {"uid": "mbpp/2", "passed": 1}},
            "humaneval": {"HE/0": {"uid": "HE/0", "passed": 1}, "HE/1": {"uid": "HE/1", "passed": 1}},
        },
    }
    deltas = paired_delta_per_ds(cand, base, n_boot=200)
    assert deltas["humaneval"]["wins"] == 1 and deltas["combined"]["wins"] == 1

    out_dir = tmp_path / "dpo_v2_test"
    out_dir.mkdir()
    (out_dir / "baselines.json").write_text(json.dumps({
        "ddim_16": {"dev": base, "test": base},
        "ddim_32": {"test": base},
    }), encoding="utf-8")
    (out_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 5, "trajs": 320, "lr": 1e-5, "train_acc": 0.6, "mixed": "5/8",
                    "dpo_loss": 0.62, "rft_loss": 0.41, "pref_acc": 0.72, "sc_frac": 0.5, "step_s": 35.0}) + "\n",
        encoding="utf-8",
    )
    (out_dir / "evals.jsonl").write_text(
        json.dumps({"panel": "test_ddim16", "step": 5, "trajs": 320, "combined": cand["combined"],
                    "by_ds": cand["by_ds"], "deltas": deltas}) + "\n",
        encoding="utf-8",
    )
    write_v2_report(out_dir, "dpo_v2_test", time.time() - 300, 24.0, "done", {"n_apps": 2000, "n_mbpp": 374, "n_math": 6000})
    rep = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "DDIM-16" in rep and "75.00" in rep and (out_dir / "STATUS.md").exists()
