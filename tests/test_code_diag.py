"""CPU unit tests for the Coding Diagnostic Gate (code_data, code_eval, code_diag)."""
from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch

from ebcdlm.code_data import code_user_text, parse_humaneval_rows, parse_mbpp_rows
from ebcdlm.code_diag import (
    HeuristicRenoiseEngine,
    build_eval_configs,
    build_report,
    entropy_partial_mask,
)
from ebcdlm.code_eval import (
    _split_humaneval_asserts,
    extract_python_code,
    grade_batch,
    grade_code,
    pass_at_k,
)
from tests.test_rl_pilot import _MockFullSigma, _MockTok


def test_parse_code_datasets_and_prompts():
    raw_mbpp = [
        {"task_id": 5, "text": "skip me", "test_list": ["assert f(1)==1"]},
        {"task_id": 11, "text": "Add two numbers.", "test_setup_code": "", "test_list": ["assert add(1,2)==3"]},
        {"task_id": 550, "text": "Val task", "test_list": ["assert v(1)==1"]},
        {"task_id": 700, "text": "Train task", "test_list": ["assert tr(1)==1"]},
    ]
    splits = parse_mbpp_rows(raw_mbpp)
    assert [r["uid"] for r in splits["mbpp_test"]] == ["mbpp/11"]
    assert [r["uid"] for r in splits["mbpp_val"]] == ["mbpp/550"]
    assert [r["uid"] for r in splits["mbpp_train"]] == ["mbpp/700"]

    mbpp_prompt = code_user_text(splits["mbpp_test"][0])
    assert "Add two numbers." in mbpp_prompt and "assert add(1,2)==3" in mbpp_prompt

    he = parse_humaneval_rows([{
        "task_id": "HumanEval/2",
        "prompt": "def add_one(x: int) -> int:\n    \"\"\"Add 1.\"\"\"\n",
        "entry_point": "add_one",
        "test": "def check(candidate):\n    assert candidate(1) == 2\n",
    }])
    assert he[0]["uid"] == "HumanEval/2"
    assert "def add_one" in code_user_text(he[0])


def test_extract_python_code_variants():
    # Fenced python block
    txt1 = "Sure, here is the function:\n```python\ndef add(a, b):\n    return a + b\n```\nHope it helps!"
    assert extract_python_code(txt1) == "def add(a, b):\n    return a + b"

    # Unclosed truncated block
    txt2 = "Here:\n```python\ndef mul(a, b):\n    return a * b"
    assert extract_python_code(txt2) == "def mul(a, b):\n    return a * b"

    # Multiple blocks picking matching entry_point
    txt3 = "```python\ndef helper(): pass\n```\nNow:\n```python\ndef target(x):\n    return x + 1\n```\n```python\nprint(1)\n```"
    assert "def target(x):" in extract_python_code(txt3, entry_point="target")

    # Raw prose before def
    txt4 = "To solve this we define:\ndef sq(x):\n    return x * x"
    assert extract_python_code(txt4).startswith("def sq(x):")

    # HumanEval body-only completion (both indented and unindented)
    prefix = "def inc(x: int) -> int:\n    \"\"\"Inc.\"\"\"\n"
    body_only = "```python\n    return x + 1\n```"
    full = extract_python_code(body_only, entry_point="inc", prompt_prefix=prefix)
    assert "def inc(x: int)" in full and "return x + 1" in full
    compile(full, "<t>", "exec")

    body_unindented = "```python\nreturn x + 1\n```"
    full2 = extract_python_code(body_unindented, entry_point="inc", prompt_prefix=prefix)
    compile(full2, "<t>", "exec")


def test_grade_code_mbpp_and_humaneval():
    mbpp_row = {
        "uid": "mbpp/11",
        "dataset": "mbpp",
        "test_setup_code": "",
        "test_list": ["assert f(1) == 2", "assert f(2) == 3", "assert f(0) == 1"],
    }
    res_ok = grade_code(mbpp_row, "```python\ndef f(x):\n    return x + 1\n```")
    assert res_ok["passed"] and res_ok["syntax_ok"] and abs(res_ok["pass_frac"] - 1.0) < 1e-6

    # Partial fractional pass (only x==1 -> 2 is true via hardcoded branch)
    res_part = grade_code(mbpp_row, "```python\ndef f(x):\n    return 2 if x == 1 else (3 if x == 2 else 99)\n```")
    assert not res_part["passed"] and res_part["syntax_ok"]
    assert res_part["n_passed"] == 2 and res_part["n_total"] == 3
    assert abs(res_part["pass_frac"] - (2.0 / 3.0)) < 1e-6

    # Syntax error caught quickly
    res_syn = grade_code(mbpp_row, "```python\ndef f(x)\n    return x\n```")
    assert not res_syn["syntax_ok"] and not res_syn["passed"]

    # Runtime exception
    res_rt = grade_code(mbpp_row, "```python\ndef f(x):\n    return 1 // 0\n```")
    assert res_rt["syntax_ok"] and not res_rt["passed"] and "ZeroDivisionError" in res_rt["error"]

    # Infinite loop timeout
    res_to = grade_code(mbpp_row, "```python\ndef f(x):\n    while True: pass\n```", timeout=0.3)
    assert not res_to["passed"] and res_to["error"] == "TimeoutError"

    # HumanEval typing header + pure assert splitting
    he_row = {
        "uid": "HumanEval/0",
        "dataset": "humaneval",
        "prompt": "from typing import List\n\ndef sum_pos(xs: List[int]) -> int:\n    \"\"\"Sum positives.\"\"\"\n",
        "entry_point": "sum_pos",
        "test": "def check(candidate):\n    assert candidate([1, 2, 3]) == 6\n    assert candidate([-1]) == 0\n",
    }
    split = _split_humaneval_asserts(he_row["test"])
    assert split is not None and len(split) == 2

    # Body without explicit List import still passes because setup pulls header imports
    he_part = grade_code(he_row, "```python\ndef sum_pos(xs: List[int]) -> int:\n    return sum(xs)\n```")
    assert not he_part["passed"] and he_part["n_passed"] == 1 and he_part["n_total"] == 2

    # HumanEval fallback when check() contains a loop
    he_loop = {
        "uid": "HumanEval/1",
        "dataset": "humaneval",
        "prompt": "def id_fn(x: int) -> int:\n    return x\n",
        "entry_point": "id_fn",
        "test": "def check(candidate):\n    for i in range(3):\n        assert candidate(i) == i\n",
    }
    assert _split_humaneval_asserts(he_loop["test"]) is None
    res_loop = grade_code(he_loop, "```python\ndef id_fn(x: int) -> int:\n    return x\n```")
    assert res_loop["passed"] and res_loop["n_passed"] == 1 and res_loop["n_total"] == 1

    batch = grade_batch([mbpp_row, he_row], [
        "```python\ndef f(x):\n    return x + 1\n```",
        "```python\n    return sum(x for x in xs if x > 0)\n```",
    ])
    assert batch[0]["passed"] and batch[1]["passed"]


def test_pass_at_k_exact():
    assert pass_at_k(8, 0, 1) == 0.0
    assert pass_at_k(8, 8, 4) == 1.0
    assert abs(pass_at_k(8, 1, 1) - 0.125) < 1e-9
    assert abs(pass_at_k(8, 1, 4) - 0.5) < 1e-9
    assert abs(pass_at_k(8, 2, 4) - (1.0 - math.comb(6, 4) / math.comb(8, 4))) < 1e-9
    with pytest.raises(ValueError):
        pass_at_k(2, 1, 4)


def test_entropy_partial_mask_continuous_and_binary():
    # Row 0 peaked on token 0 (low entropy); Row 1 uniform (high entropy)
    logits = torch.full((2, 6, 16), -20.0)
    logits[0, :, 0] = 20.0
    logits[1, :, :] = 0.0

    m_cont, trig_c = entropy_partial_mask(logits, ent_thresh=0.5, ent_scale=1.5, binary=False)
    assert trig_c.tolist() == [False, True]
    assert torch.allclose(m_cont[0], torch.zeros(6), atol=1e-5)
    assert (m_cont[1] > 0.9).all() and (m_cont <= 1.0).all()

    m_bin, trig_b = entropy_partial_mask(logits, ent_thresh=0.5, ent_scale=1.5, binary=True)
    assert trig_b.tolist() == [False, True]
    assert torch.allclose(m_bin[0], torch.zeros(6))
    assert torch.allclose(m_bin[1], torch.ones(6))


def test_heuristic_renoise_engine_parity_and_refinement():
    torch.manual_seed(7)
    model = _MockFullSigma(vocab=48, h=32, ed=16, n_layers=2)
    tok = _MockTok()
    eng = HeuristicRenoiseEngine(model, tok, steps=6, block=4, w=3.0, tau=0.3)

    prompts = [[1, 5, 6, 7], [1, 8, 9, 10, 11]]
    seeds = [101, 202]

    rows_base, st_base = eng.generate(prompts, seeds, max_new_tokens=8, i_start=None, stop_at_eos=False)
    rows_untrig, st_untrig = eng.generate(
        prompts, seeds, max_new_tokens=8, i_start=3, ent_thresh=1e9, stop_at_eos=False
    )
    assert [r["tokens"] for r in rows_base] == [r["tokens"] for r in rows_untrig]
    assert st_base["refine_frac"] == 0.0 and st_untrig["refine_frac"] == 0.0

    # Force trigger every block from i_start=2
    rows_ref1, st_ref1 = eng.generate(
        prompts, seeds, max_new_tokens=8, i_start=2, ent_thresh=0.0, binary=False, stop_at_eos=False
    )
    rows_ref2, st_ref2 = eng.generate(
        prompts, seeds, max_new_tokens=8, i_start=2, ent_thresh=0.0, binary=False, stop_at_eos=False
    )
    assert rows_ref1 == rows_ref2
    assert st_ref1["refine_frac"] == 1.0
    assert 0.0 <= st_ref1["token_flip_rate"] <= 1.0
    assert st_ref1["nfe_ratio"] > 0.0 and st_ref1["total_nfe"] > st_base["total_nfe"]


def test_build_report_on_synthetic_shards(tmp_path: Path):
    out_dir = tmp_path / "code_diag_test"
    shards_dir = out_dir / "shards"
    shards_dir.mkdir(parents=True)
    cfgs = build_eval_configs(smoke=True)
    spec = {
        "run_name": "code_diag_test",
        "w": 3.0,
        "tau": 0.3,
        "max_new_tokens": 128,
        "datasets": {"mbpp_test": ["mbpp/11", "mbpp/12"], "humaneval": ["HumanEval/0"]},
        "configs": cfgs,
    }
    empty_ds = {
        ds: {
            "row_blocks": 4, "refined_blocks": 0, "flipped_tokens": 0, "refined_tokens": 0,
            "m_sum": 0.0, "m_count": 0, "total_nfe": 264,
        }
        for ds in spec["datasets"]
    }
    for cfg in cfgs:
        cname = cfg["name"]
        recs = []
        for s in range(cfg["k"]):
            # Baseline fails mbpp/11; renoise_cont_i20 flips mbpp/11 to pass
            p11 = (cname == "renoise_cont_i20") or (cname == "ddim_32" and s == 1)
            recs.append({
                "dataset": "mbpp_test", "uid": "mbpp/11", "sample": s, "seed": s,
                "passed": p11, "pass_frac": 1.0 if p11 else 0.5, "n_passed": 2 if p11 else 1, "n_total": 2,
                "syntax_ok": True, "finished": True, "blocks": 2, "n_tokens": 40, "error": "",
            })
            recs.append({
                "dataset": "mbpp_test", "uid": "mbpp/12", "sample": s, "seed": s,
                "passed": True, "pass_frac": 1.0, "n_passed": 2, "n_total": 2,
                "syntax_ok": True, "finished": True, "blocks": 2, "n_tokens": 40, "error": "",
            })
            recs.append({
                "dataset": "humaneval", "uid": "HumanEval/0", "sample": s, "seed": s,
                "passed": False, "pass_frac": 0.5, "n_passed": 1, "n_total": 2,
                "syntax_ok": True, "finished": True, "blocks": 2, "n_tokens": 40, "error": "AssertionError",
            })
        ds_st = json.loads(json.dumps(empty_ds))
        if cname.startswith("renoise_"):
            for ds in ds_st:
                ds_st[ds].update({
                    "refined_blocks": 2, "flipped_tokens": 4, "refined_tokens": 64,
                    "m_sum": 25.0, "m_count": 64, "total_nfe": 300,
                })
        agg = {k: sum(ds_st[ds][k] for ds in ds_st) for k in next(iter(ds_st.values()))}
        (shards_dir / f"{cname}_r0.json").write_text(
            json.dumps({"config": cname, "rank": 0, "stats": agg, "stats_by_ds": ds_st, "records": recs}),
            encoding="utf-8",
        )

    summary = build_report(out_dir, spec, world=1, elapsed_s=60.0)
    assert summary["verdict"] == "GO"
    assert summary["paired"]["combined"]["renoise_cont_i20"]["wins"] == 1
    assert (out_dir / "report.md").exists() and (out_dir / "results.json").exists()
