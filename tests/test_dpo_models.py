"""CPU unit tests for fresh_x0 BlockSampler support and 2x2-GPU dpo_models_suite."""
from __future__ import annotations

import json
import time
from pathlib import Path

import torch

from ebcdlm.dpo_models_suite import write_models_report
from ebcdlm.sigma import BlockSampler
from tests.test_rl_pilot import _MockFullSigma, _MockTok


def test_block_sampler_fresh_x0_determinism_and_row_independence():
    torch.manual_seed(0)
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    smp = BlockSampler(model, tok, steps=4, block=4, sampler="fresh_x0", schedule="log_snr")

    p1 = [1, 5, 6, 7]
    p2 = [1, 8, 9, 10]
    out_batched, st = smp.generate([p1, p2], seeds=[101, 202], guidance=1.0, score_temp=1.0,
                                   max_new_tokens=8, stop_at_eos=False)
    out_single1, _ = smp.generate([p1], seeds=[101], guidance=1.0, score_temp=1.0,
                                  max_new_tokens=8, stop_at_eos=False)
    out_single2, _ = smp.generate([p2], seeds=[202], guidance=1.0, score_temp=1.0,
                                  max_new_tokens=8, stop_at_eos=False)
    assert out_batched[0]["tokens"] == out_single1[0]["tokens"]
    assert out_batched[1]["tokens"] == out_single2[0]["tokens"]
    assert st["nfe"] == 2 * 2 * (4 + 1)

    # Same prompt with different seeds should stay deterministic when re-run
    out_rep, _ = smp.generate([p1], seeds=[101], guidance=1.0, score_temp=1.0,
                              max_new_tokens=8, stop_at_eos=False)
    assert out_rep[0]["tokens"] == out_single1[0]["tokens"]


def test_write_models_report_smoke(tmp_path: Path):
    out_dir = tmp_path / "dpo_models_test"
    for arm, base_acc, new_acc in (("distill_nfe8_dpo", 0.40, 0.52), ("sigma_base_dpo", 0.25, 0.42)):
        ad = out_dir / arm
        ad.mkdir(parents=True)
        bl_entry = {"combined": {"acc": base_acc}, "by_ds": {"mbpp_test": {"acc": base_acc}, "humaneval": {"acc": base_acc}}}
        (ad / "baselines.json").write_text(json.dumps({"main": {"dev": bl_entry, "test": bl_entry}}), encoding="utf-8")
        (ad / "metrics.jsonl").write_text(
            json.dumps({"step": 20, "trajs": 640, "train_acc": 0.45, "dpo_loss": 0.65}) + "\n", encoding="utf-8"
        )
        (ad / "evals.jsonl").write_text(
            json.dumps({
                "panel": "test_main", "step": 20, "trajs": 640,
                "combined": {"acc": new_acc}, "by_ds": {"mbpp_test": {"acc": new_acc}, "humaneval": {"acc": new_acc}},
                "deltas": {"combined": {"mean": new_acc - base_acc, "lo": 0.05, "hi": 0.20, "wins": 20, "losses": 5}},
            }) + "\n",
            encoding="utf-8",
        )
    write_models_report(out_dir, "dpo_models_test", ["distill_nfe8_dpo", "sigma_base_dpo"],
                        t0=time.time() - 600, hours_budget=16.0,
                        proc_states={"distill_nfe8_dpo": "done (exit 0)", "sigma_base_dpo": "done (exit 0)"})
    rep = (out_dir / "report.md").read_text(encoding="utf-8")
    assert "distill_nfe8_dpo" in rep and "sigma_base_dpo" in rep and "52.00%" in rep and "42.00%" in rep
    assert (out_dir / "STATUS.md").exists()
