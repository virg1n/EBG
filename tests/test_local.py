"""CPU tests: grader + sampler parity on a tiny random-weight Sigma (real model code, real tokenizer).

    TINY_MODEL=/path/to/tiny_sigma python -m pytest -q tests/test_local.py

The tiny model is dlm24/tests/_tiny_model (any Sigma-architecture checkpoint works). The sampler
tests are skipped when TINY_MODEL is not set.
"""
import os

import pytest

from ebcdlm import grading as G


# ------------------------------------------------------------------ grading
@pytest.mark.parametrize("text,gold,ok", [
    (r"so the answer is \boxed{18}.", "18", True),
    (r"\boxed{1,000} dollars", "1000", True),
    (r"\boxed{\frac12}", r"\frac{1}{2}", True),
    (r"\boxed{\dfrac{1}{2}}", r"\frac{1}{2}", True),
    (r"\boxed{0.5}", r"\frac{1}{2}", True),
    (r"\boxed{x = 5}", "5", True),
    (r"\boxed{\left( 3, \frac{\pi}{2} \right)}", r"\left( 3, \frac{\pi}{2} \right)", True),
    (r"\boxed{10^\circ}", "10", True),
    (r"\boxed{\text{(C)}}", r"\text{(C)}", True),
    (r"first \boxed{3} then \boxed{4}", "4", True),
    (r"first \boxed{3} then \boxed{4}", "3", False),
    (r"\boxed{\frac{\sqrt{3}}{2}}", r"\frac{\sqrt3}{2}", True),
    ("no box, answer 5", "5", False),
    (r"\boxed{7}", "8", False),
])
def test_grade_math(text, gold, ok):
    assert G.grade("math", text, gold)["correct"] is ok


def test_grade_gsm8k_last_number_and_box():
    assert G.grade("gsm8k", "She makes 9 * 2 = $18 every day.", "18")["correct"]
    assert G.grade("gsm8k", r"... \boxed{18}", "18")["correct"]
    assert G.grade("gsm8k", "The total is 1,200.", "1200")["correct"]
    assert not G.grade("gsm8k", "The total is 1,300.", "1200")["correct"]
    assert G.gsm8k_gold("blah\n#### 1,200") == "1,200"


@pytest.mark.parametrize("pred,gold", [
    ("x=2", "y=2"),            # an equation gold must match as a whole
    ("x+y=2", "2"),            # only a single-variable left side is dropped
    ("1,2", "12"),             # a list is not a thousands separator
    ("12", "1,2"),
    ("1 2", "12"),             # spaces between digits do not merge numbers
])
def test_builtin_grader_no_false_positives(pred, gold):
    assert not G.builtin_equiv(pred, gold)
    assert not G.grade("math", rf"\boxed{{{pred}}}", gold)["builtin"]


def test_builtin_grader_kept_positives():
    for pred, gold in (("x_1=5", "5"), ("1,234,567", "1234567"), ("y=2", "y=2"), ("1,000.5", "1000.5")):
        assert G.builtin_equiv(pred, gold), (pred, gold)
    assert not G.grade("gsm8k", "the answers are 1,2", "12")["correct"]
    assert G.last_number("so 5, then") == "5"


def test_gold_self_equivalence_on_shipped_data():
    from ebcdlm import data as D
    for name in ("gsm8k_test", "math500", "math_train12k"):
        assert all(G.builtin_equiv(r["gold"], r["gold"]) for r in D.load(name)), name


# ------------------------------------------------------------------ data / run identity
def test_dev_ids_fixed_train_only_and_stratified():
    from collections import Counter

    from ebcdlm import data as D
    rows = D.dev_rows(200)
    assert len({r["uid"] for r in rows}) == 200
    assert all(r["uid"].startswith("train/") for r in rows)
    assert Counter(r["level"] for r in rows) == {lv: 40 for lv in (1, 2, 3, 4, 5)}
    assert [r["uid"] for r in D.dev_rows(500)][:200] == [r["uid"] for r in rows]   # prefix-stable
    assert not ({r["question"] for r in D.dev_rows(500)} & {r["question"] for r in D.load("math500")})


def test_check_phase_uses_gsm8k_train_only():
    from ebcdlm import config as C
    from ebcdlm.day1 import check_rows
    rows = check_rows()
    assert len(rows) >= max(6, C.SANITY_N)
    assert all(r["uid"].startswith("gsm8k/train/") for r in rows)


def test_resume_refuses_changed_settings(tmp_path, monkeypatch):
    from ebcdlm import config as C
    from ebcdlm import day1
    mdir = tmp_path / "model"
    mdir.mkdir()
    (mdir / "config.json").write_text("{}")
    monkeypatch.setattr(C, "RUN_DIR", tmp_path / "run")
    monkeypatch.setattr(C, "MODEL_PATH", str(mdir))
    C.RUN_DIR.mkdir()
    day1.check_identity()                    # first run: writes fingerprint.json
    day1.check_identity()                    # same settings: resumes
    monkeypatch.setattr(C, "STEPS", C.STEPS * 2)
    with pytest.raises(SystemExit, match="STEPS"):
        day1.check_identity()
    monkeypatch.setattr(C, "STEPS", C.STEPS // 2)
    (mdir / "config.json").write_text('{"changed": 1}')
    with pytest.raises(SystemExit, match="model_config"):
        day1.check_identity()


def test_last_boxed_nested():
    assert G.last_boxed(r"\boxed{\frac{a}{b^{2}}}") == r"\frac{a}{b^{2}}"
    assert G.last_boxed(r"\boxed 5") == "5"
    assert G.last_boxed("nothing") is None


# ------------------------------------------------------------------ sampler
TINY = os.environ.get("TINY_MODEL")
needs_tiny = pytest.mark.skipif(not TINY, reason="set TINY_MODEL to a tiny Sigma checkpoint")


@pytest.fixture(scope="module")
def mt():
    import torch
    from ebcdlm.sigma import load_model
    torch.manual_seed(0)
    return load_model(TINY, "cpu", dtype=torch.float32)


def _prompts(tok):
    from ebcdlm.sigma import build_prompt
    qs = ["What is 2+2?", "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts?",
          "Compute 17*3.", "Name a prime number larger than 100 and explain why it is prime."]
    return [tok(build_prompt(tok, q), add_special_tokens=False).input_ids for q in qs]


@needs_tiny
@pytest.mark.parametrize("w,tau", [(3.0, 0.3), (1.0, 1.0), (2.0, 0.5)])
def test_matches_released_generate(mt, w, tau):
    import torch
    from ebcdlm.sigma import BlockSampler
    model, tok = mt
    s = BlockSampler(model, tok, steps=4, block=32, check_finite=True)
    p = _prompts(tok)[1]
    ids = torch.tensor([p])
    ref, _ = model.generate(ids, max_new_tokens=96, steps=4, block_length=32, sampler="ddim",
                            time_schedule="log_snr", guidance_scale=w, score_temp=tau,
                            generator=torch.Generator().manual_seed(5))
    rows, _ = s.generate([p], guidance=w, score_temp=tau, max_new_tokens=96, stop_at_eos=False,
                         noise="shared", generator=torch.Generator().manual_seed(5))
    assert rows[0]["blocks"] == 3
    assert ref[0, len(p):].tolist()[:len(rows[0]["tokens"])] == rows[0]["tokens"]


@needs_tiny
def test_padded_batch_equals_single_rows(mt):
    from ebcdlm.sigma import BlockSampler
    model, tok = mt
    s = BlockSampler(model, tok, steps=4, block=32, check_finite=True)
    ps = _prompts(tok)
    seeds = [11, 22, 33, 44]
    batch, _ = s.generate(ps, seeds=seeds, max_new_tokens=64, stop_at_eos=False)
    for p, sd, row in zip(ps, seeds, batch):
        single, _ = s.generate([p], seeds=[sd], max_new_tokens=64, stop_at_eos=False)
        assert single[0]["tokens"] == row["tokens"]


@needs_tiny
def test_ddpm_noise_is_per_row(mt):
    """DDPM transition noise depends only on (row seed, block, step): a row gives the same tokens in
    any batch, in any position, and when its neighbours stop early."""
    from ebcdlm.sigma import BlockSampler
    model, tok = mt
    s = BlockSampler(model, tok, steps=4, block=32, sampler="ddpm", check_finite=True)
    ps = _prompts(tok)
    seeds = [7, 8, 9, 10]
    batch, _ = s.generate(ps, seeds=seeds, max_new_tokens=64, stop_at_eos=False)
    rev, _ = s.generate(ps[::-1], seeds=seeds[::-1], max_new_tokens=64, stop_at_eos=False)
    assert [r["tokens"] for r in rev[::-1]] == [r["tokens"] for r in batch]
    for p, sd, row in zip(ps, seeds, batch):
        single, _ = s.generate([p], seeds=[sd], max_new_tokens=64, stop_at_eos=False)
        assert single[0]["tokens"] == row["tokens"]
    other, _ = s.generate(ps, seeds=[7, 8, 9, 11], max_new_tokens=64, stop_at_eos=False)
    assert other[0]["tokens"] == batch[0]["tokens"] and other[3]["tokens"] != batch[3]["tokens"]


@needs_tiny
@pytest.mark.parametrize("sampler", ["ddim", "ddpm"])
def test_early_stop_drops_rows_without_changing_others(mt, sampler):
    """Force EOS on a frequent token: rows that stop early are a prefix of the no-stop run, and rows
    that stay alive after others were dropped from the cache produce exactly the same tokens."""
    from collections import Counter

    import torch
    from ebcdlm.sigma import BlockSampler
    model, tok = mt
    s = BlockSampler(model, tok, steps=4, block=32, sampler=sampler, check_finite=True)
    ps = _prompts(tok) * 2
    seeds = list(range(100, 108))
    full, _ = s.generate(ps, seeds=seeds, max_new_tokens=128, stop_at_eos=False)
    # an EOS token that appears in the 2nd block of some rows but not others
    cnt = Counter(t for r in full for t in r["tokens"][32:64])
    fake = None
    for t, _ in cnt.most_common():
        hit = [t in r["tokens"][:64] for r in full]
        if 0 < sum(hit) < len(full):
            fake = t
            break
    assert fake is not None
    s.eos = torch.tensor([fake])
    s.eos_set = {fake}
    stopped, st = s.generate(ps, seeds=seeds, max_new_tokens=128, stop_at_eos=True)
    assert st["row_blocks"] < len(ps) * 4
    for a, b in zip(full, stopped):
        n = len(b["tokens"])
        assert a["tokens"][:n] == b["tokens"]
        if b["finished"]:
            assert b["tokens"][-1] == fake and fake not in b["tokens"][:-1]
        else:
            assert n == 128


# ------------------------------------------------------------------ report statistics
def _fake_rows(acc_by_cfg, n_prompts=60, k=4, maxtok=2048):
    import random
    rng = random.Random(0)
    rows = []
    for (w, tau), p in acc_by_cfg.items():
        for u in range(n_prompts):
            for s in range(k):
                rows.append({"set": "dev", "uid": f"u{u}", "w": w, "tau": tau, "maxtok": maxtok, "sample": s,
                             "level": 1 + u % 5, "correct": rng.random() < p, "boxed": True, "finished": True,
                             "n_tok": 100})
    return rows


def test_select_best_and_passk(monkeypatch):
    from ebcdlm import config as C
    from ebcdlm import report as R
    monkeypatch.setattr(C, "GRID_W", [1.0, 3.0])
    monkeypatch.setattr(C, "GRID_TAU", [0.3, 1.0])
    monkeypatch.setattr(C, "GRID_K", 4)
    monkeypatch.setattr(C, "PASSK_K", 16)
    monkeypatch.setattr(C, "MAXTOK_DEV", 2048)
    rows = _fake_rows({(3.0, 0.3): 0.5, (1.0, 0.3): 0.2, (1.0, 1.0): 0.5, (3.0, 1.0): 0.95}, k=16)
    rows = [r for r in rows if r["sample"] < 4 or (r["w"], r["tau"]) == (3.0, 0.3)]
    assert R.select_best(rows) == (3.0, 1.0)            # clearly better -> selected
    tab = {(t["w"], t["tau"]): t for t in R.grid_table(rows)}
    assert tab[(1.0, 0.3)]["hi"] < 0 and tab[(1.0, 1.0)]["lo"] < 0 < tab[(1.0, 1.0)]["hi"]
    pk = R.passk_table(rows, 3.0, 0.3)
    g = pk["groups"]["all"]
    assert pk["ks"] == [1, 2, 4, 8, 16] and 0.4 < g["vals"][1] < 0.6 and g["vals"][16] > 0.99
    assert R.pass_at_k(16, 0, 1) == 0 and R.pass_at_k(16, 16, 16) == 1 and abs(R.pass_at_k(4, 1, 1) - 0.25) < 1e-9
    rows2 = _fake_rows({(3.0, 0.3): 0.5, (3.0, 1.0): 0.52})
    assert R.select_best(rows2) == (3.0, 0.3)           # within noise -> keep default
