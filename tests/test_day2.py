"""Local tests for Day 2 (CPU). Sampler tests need TINY_MODEL (dlm24/tests/_tiny_model):

    TINY_MODEL=../dlm24/tests/_tiny_model python -m pytest -q tests/
"""
import json
import os

import numpy as np
import pytest

TINY = os.environ.get("TINY_MODEL")
needs_tiny = pytest.mark.skipif(not TINY, reason="set TINY_MODEL to a tiny Sigma checkpoint")


@pytest.fixture(scope="module")
def mt():
    import torch
    from ebcdlm.sigma import load_model
    torch.manual_seed(0)
    return load_model(TINY, "cpu", dtype=torch.float32)


def _ids(tok):
    from ebcdlm.sigma import build_prompt
    qs = ["What is 2+2?", "A robe takes 2 bolts of blue fiber and half that much white fiber. How many bolts?",
          "Compute 17*3.", "Name a prime number larger than 100 and explain why it is prime.", "Hi",
          "Solve x^2=4 please now"]
    return [tok(build_prompt(tok, q), add_special_tokens=False).input_ids for q in qs]


CAPS = [96, 160, 64, 128, 96, 192]


def _jobs(ids, caps=CAPS):
    return [{"ids": p, "seed": 100 + i, "maxtok": c, "uid": f"u{i % 3}", "i": i} for i, (p, c) in enumerate(zip(ids, caps))]


def _singles(model, tok, ids, sampler, eos=None, caps=CAPS):
    from ebcdlm.sigma import BlockSampler
    ref = BlockSampler(model, tok, steps=4, block=32, sampler=sampler)
    if eos is not None:
        ref.eos_set = eos
    return [ref.generate([p], seeds=[100 + i], max_new_tokens=c, stop_at_eos=True)[0][0]
            for i, (p, c) in enumerate(zip(ids, caps))]


def _stream(model, tok, ids, eos=None, **kw):
    from ebcdlm.stream import StreamSampler
    s = StreamSampler(model, tok, steps=4, block=32, **kw)
    if eos is not None:
        s.eos_set = eos
    got = {}
    s.run(_jobs(ids), emit=lambda o: got.__setitem__(o["job"]["i"], o))
    s.close()
    return [got[i] for i in range(len(ids))], s


@needs_tiny
@pytest.mark.parametrize("sampler", ["ddim", "ddpm"])
@pytest.mark.parametrize("slots,refill", [(2, True), (4, True), (6, False), (3, False)])
def test_stream_equals_single_rows(mt, sampler, slots, refill):
    model, tok = mt
    ids = _ids(tok)
    ref = _singles(model, tok, ids, sampler, eos=set())
    got, s = _stream(model, tok, ids, eos=set(), sampler=sampler, slots=slots, refill=refill)
    assert [g["tokens"] for g in got] == [r["tokens"] for r in ref]
    assert s.stats["emitted"] == len(ids)


@needs_tiny
def test_stream_eos_and_refill(mt):
    """With an EOS that some rows hit early: same tokens and 'finished' flags as single rows."""
    from collections import Counter
    model, tok = mt
    ids = _ids(tok)
    full = _singles(model, tok, ids, "ddim", eos=set())
    cnt = Counter(t for r in full for t in r["tokens"][32:96])
    fake = next(t for t, _ in cnt.most_common() if 0 < sum(t in r["tokens"][:96] for r in full) < len(full))
    ref = _singles(model, tok, ids, "ddim", eos={fake})
    got, s = _stream(model, tok, ids, eos={fake}, slots=3, refill=True)
    assert [g["tokens"] for g in got] == [r["tokens"] for r in ref]
    assert [g["finished"] for g in got] == [r["finished"] for r in ref]
    assert s.stats["refills"] >= 2


@needs_tiny
def test_forced_oom_restarts_rows_without_changing_results(mt):
    model, tok = mt
    ids = _ids(tok)
    a, _ = _stream(model, tok, ids, eos=set(), slots=3)
    b, s = _stream(model, tok, ids, eos=set(), slots=3, force_oom_once=True)
    assert s.stats["oom"] == 1 and s.slots == 2
    assert [g["tokens"] for g in a] == [g["tokens"] for g in b]


@needs_tiny
@pytest.mark.parametrize("fail_call", [1, 2])           # 1: the first fill of an empty batch, 2: a later refill
def test_oom_while_filling_shrinks_slots(mt, fail_call):
    import torch
    from ebcdlm.stream import StreamSampler
    model, tok = mt
    ids = _ids(tok)
    a, _ = _stream(model, tok, ids, eos=set(), slots=4)
    s = StreamSampler(model, tok, steps=4, block=32, slots=4)
    s.eos_set = set()
    orig, calls = s._add, {"n": 0}

    def flaky(jobs):
        calls["n"] += 1
        if calls["n"] == fail_call:
            raise torch.cuda.OutOfMemoryError("forced in _add")
        return orig(jobs)

    s._add = flaky
    got = {}
    s.run(_jobs(ids), emit=lambda o: got.__setitem__(o["job"]["i"], o))
    s.close()
    assert s.stats["oom"] == 1 and s.slots == 3          # 3/4 of the 4 rows the failed fill tried to hold
    assert [got[i]["tokens"] for i in range(len(ids))] == [g["tokens"] for g in a]


@needs_tiny
def test_oom_with_a_single_row_is_fatal(mt):
    import torch
    from ebcdlm.stream import StreamSampler
    model, tok = mt
    s = StreamSampler(model, tok, steps=4, block=32, slots=1)

    def boom(jobs):
        raise torch.cuda.OutOfMemoryError("forced")

    s._add = boom
    with pytest.raises(RuntimeError, match="out of memory"):
        s.run(_jobs(_ids(tok)), emit=lambda o: None)
    s.close()


@needs_tiny
def test_snapshots_schedule_content_and_batch_invariance(mt):
    import torch
    model, tok = mt
    ids = _ids(tok)
    H = model.config.hidden_size
    proj = {"mean": torch.zeros(H), "comp": torch.eye(H)[:, :8]}
    step = lambda uid, b: (len(uid) * 7 + b) % 4          # noqa: E731
    kw = dict(eos=set(), snap_blocks=[0, 1, 3, 4], snap_step=step, proj=proj)
    many, _ = _stream(model, tok, ids, slots=3, **kw)
    for g in many:
        want = [b for b in (0, 1, 3, 4) if b < g["blocks"]]
        assert [s["blk"] for s in g["snaps"]] == want
        for s in g["snaps"]:
            assert s["step"] == step(g["job"]["uid"], s["blk"])
            assert s["h"].shape == (32, 8) and s["z"].shape == (32, model.config.embed_dim)
            if s["step"] == 0:
                assert float(s["xsc"].abs().max()) == 0.0
    one, _ = _stream(model, tok, ids, slots=1, **kw)        # every row alone
    for a, b in zip(many, one):
        for sa, sb in zip(a["snaps"], b["snaps"]):
            for k in ("h", "z", "xsc", "xg", "eh"):
                assert torch.allclose(sa[k].float(), sb[k].float(), atol=1e-2), k


@needs_tiny
def test_hard_stop_and_bounded_columns(mt):
    from ebcdlm.stream import StreamSampler
    model, tok = mt
    ids = _ids(tok)
    s = StreamSampler(model, tok, steps=4, block=32, slots=2)
    s.eos_set = set()
    cols = []
    calls = {"n": 0}

    def stop():
        calls["n"] += 1
        return calls["n"] > 6

    left = s.run(_jobs(ids), emit=lambda o: None, stop=stop, on_block=lambda r, t, c: cols.append(c), hard_stop=True)
    assert left and len(left) + s.stats["emitted"] == len(ids)
    assert max(cols) <= max(len(p) for p in ids) + max(CAPS)
    s.close()


# ------------------------------------------------------------------ pool and baseline
def test_pool_is_train_only_levels_45_without_dev():
    from ebcdlm import data as D
    from ebcdlm.day2 import pool_rows
    rows = pool_rows()
    dev = set(json.load(open(D.DATA / "dev_ids.json"))["ids"])
    assert all(r["uid"].startswith("train/") and r["level"] in (4, 5) and r["uid"] not in dev for r in rows)
    assert 3700 < len(rows) < 3900
    assert not ({r["question"] for r in rows} & {r["question"] for r in D.load("math500")})
    assert [r["uid"] for r in pool_rows()] == [r["uid"] for r in rows]          # deterministic order


def test_d1_baseline_refuses_unfinished_day1(tmp_path, monkeypatch):
    from ebcdlm import cfg2 as C2
    from ebcdlm import day2
    d1 = tmp_path / "day1"
    d1.mkdir()
    (d1 / "checks.json").write_text(json.dumps({"add_bos": True}))
    (d1 / "config.json").write_text(json.dumps({k: getattr(C2, k) for k in
                                                ("STEPS", "BLOCK", "SAMPLER", "SCHEDULE", "SEED", "ENABLE_THINKING")}))
    (d1 / "report.md").write_text("# Day 1\n\ngenerated 2026 (in progress)\n")
    monkeypatch.setattr(C2, "D1_DIR", d1)
    monkeypatch.setattr(C2, "D1_FORCE", False)
    with pytest.raises(SystemExit, match="not final"):
        day2.d1_baseline()


def test_day1_selection_uses_day1_config(tmp_path, monkeypatch):
    """A Day-1 run with a non-default grid: the re-selection must see that grid, not the defaults."""
    from ebcdlm import cfg2 as C2
    from ebcdlm import config as C1
    from ebcdlm import day2
    d1 = tmp_path / "day1"
    (d1 / "gen").mkdir(parents=True)
    cfg = C1.as_dict()
    cfg.update(GRID_TAU=[0.3, 0.7], GRID_K=3, MAXTOK_DEV=1536, N_DEV=100)
    monkeypatch.setattr(C2, "D1_DIR", d1)
    monkeypatch.setattr(C2, "D1_NAME", "day1")
    assert day2.d1_reselect(cfg) is None              # no generations -> no grid result (and no mismatch)
    (d1 / "checks.json").write_text(json.dumps({"add_bos": True}))
    (d1 / "config.json").write_text(json.dumps(cfg))
    (d1 / "report.md").write_text("# Day 1\n\ngenerated 2026\n")
    monkeypatch.setattr(C2, "D1_FORCE", False)
    with pytest.raises(SystemExit, match="no grid result"):
        day2.d1_baseline()
    (d1 / "selected.json").write_text(json.dumps({"w": 2.0, "tau": 0.5}))
    b = day2.d1_baseline()
    assert (b["w"], b["tau"], b["add_bos"], b["source"]) == (2.0, 0.5, True, "selected.json")


def test_identity_covers_cap_schedule_and_pool(tmp_path, monkeypatch):
    from ebcdlm import cfg2 as C2
    from ebcdlm import day2
    monkeypatch.setattr(C2, "RUN_DIR", tmp_path)
    base = {"w": 3.0, "tau": 0.3, "add_bos": True}
    day2.check_identity(base)
    day2.check_identity(base)
    for k, v in (("MAXTOK", 1024), ("SNAP_BLOCKS", [0, 1]), ("POOL_LEVELS", [5]), ("POOL_TEST", True)):
        old = getattr(C2, k)
        monkeypatch.setattr(C2, k, v)
        with pytest.raises(SystemExit, match=k):
            day2.check_identity(base)
        monkeypatch.setattr(C2, k, old)


def test_gate_needs_data_and_uses_the_lower_bound():
    from ebcdlm import day2
    small = {"n": 50, "prompts": 40, "lo": 0.0, "prefix200": 1.0}
    assert day2.gate_verdict(small) is None
    wide = {"n": 300, "prompts": 80, "lo": -0.15, "hi": 0.07, "diff": -0.04, "prefix200": 0.5}
    assert day2.gate_verdict(wide) is False                         # -4 [-15, +7] must not pass
    tight = dict(wide, lo=-0.06)
    assert day2.gate_verdict(tight) is True
    # clustered CI: 10 prompts x 30 samples with prompt-level effects is wider than the iid one
    import random
    rng = random.Random(0)
    diffs, groups = [], []
    for p in range(10):
        eff = rng.choice([-1, 1]) * 0.5
        for _ in range(30):
            diffs.append(1 if rng.random() < 0.5 + eff / 2 else 0)
            groups.append(p)
    lo_c, hi_c = day2.cluster_ci(diffs, groups)
    lo_i, hi_i = day2.cluster_ci(diffs, list(range(len(diffs))))
    assert hi_c - lo_c > 1.5 * (hi_i - lo_i)


def test_failed_head_training_fails_the_run(tmp_path, monkeypatch):
    import subprocess
    from ebcdlm import cfg2 as C2
    from ebcdlm import day2
    monkeypatch.setattr(C2, "RUN_DIR", tmp_path)
    monkeypatch.setattr(day2, "LOGS", tmp_path)
    monkeypatch.setattr(day2, "gpus", lambda: ["0"])
    monkeypatch.setattr(day2, "status", lambda t: None)
    monkeypatch.setattr("ebcdlm.report2.write_report", lambda final=False: None)
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 1))
    with pytest.raises(SystemExit, match="phase T failed"):
        day2.run_train()
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess(a, 0))
    with pytest.raises(SystemExit, match="heads not written"):     # exit 0 but no heads -> still a failure
        day2.run_train()


# ------------------------------------------------------------------ shards
def _fake_run(tmp_path, n_traj=6, K=3, ed=4, dh=5, seed=0):
    rng = np.random.default_rng(seed)
    gen, snap = tmp_path / "gen", tmp_path / "snap"
    gen.mkdir()
    snap.mkdir()
    lines, rew = [], []
    keys, blks, steps = [], [], []
    for t in range(n_traj):
        uid = f"p{t // K}"
        key = f"{uid}|s{t % K}"
        y = int(rng.random() < 0.5)
        lines.append({"key": key, "uid": uid, "shard": "G.r0.00000"})
        rew.append({"key": key, "reward": y})
        for b in (0, 1):
            keys.append(key)
            blks.append(b)
            steps.append(b)
    n = len(keys)
    d = snap / "G.r0.00000"
    d.mkdir()
    np.save(d / "key.npy", np.array(keys))
    np.save(d / "blk.npy", np.array(blks, dtype=np.int16))
    np.save(d / "step.npy", np.array(steps, dtype=np.int16))
    np.save(d / "h.npy", rng.standard_normal((n, 32, dh)).astype(np.float16))
    for k in ("eh", "z", "xsc", "xg"):
        np.save(d / f"{k}.npy", rng.standard_normal((n, 32, ed)).astype(np.float16))
    # an orphan shard: a trajectory whose record names another shard
    o = snap / "G.r0.00001"
    o.mkdir()
    np.save(o / "key.npy", np.array([keys[0]]))
    np.save(o / "blk.npy", np.array([0], dtype=np.int16))
    np.save(o / "step.npy", np.array([0], dtype=np.int16))
    np.save(o / "h.npy", np.zeros((1, 32, dh), np.float16))
    for k in ("eh", "z", "xsc", "xg"):
        np.save(o / f"{k}.npy", np.zeros((1, 32, ed), np.float16))
    (snap / "G.r0.00002.tmp").mkdir()                         # a half-written shard of a killed worker
    with open(gen / "G.r0.jsonl", "w") as f:
        for r in lines:
            f.write(json.dumps(r) + "\n")
    with open(tmp_path / "rewards.jsonl", "w") as f:
        for r in rew:
            f.write(json.dumps(r) + "\n")
    return n


def test_scan_and_load_ignore_orphans_and_tmp(tmp_path):
    from ebcdlm.head import load, scan
    n = _fake_run(tmp_path)
    sc = scan(tmp_path)
    assert sc["owned"] == n and sc["orphans"] == 1 and sc["dup"] == 0 and sc["missing_shards"] == 0
    d = load(tmp_path)
    assert len(d["y"]) == n and d["x"].shape == (n, 32, 5 + 4 + 4)
    d = load(tmp_path, keys={"p0|s0", "p0|s1"})                 # only the current config's trajectories
    assert sorted(set(d["key"].tolist())) == ["p0|s0", "p0|s1"] and len(d["y"]) == 4


# ------------------------------------------------------------------ head metrics and training
def test_auc_and_within_auc():
    from ebcdlm.head import auc, within_auc
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    s = rng.standard_normal(200) + y
    brute = np.mean([(a > b) + 0.5 * (a == b) for a in s[y == 1] for b in s[y == 0]])
    assert abs(auc(y, s) - brute) < 1e-9
    g = np.array(["g1", "g1", "g1", "g2", "g2"])
    w, pairs, ng = within_auc(np.array([1, 0, 0, 1, 1]), np.array([0.9, 0.1, 0.95, 0.3, 0.2]), g)
    assert pairs == 2 and ng == 1 and w == 0.5


def test_head_learns_a_within_prompt_signal():
    """Planted signal: inside every prompt the reward is decided by the sign of a latent feature, while
    prompt difficulty varies. Variant (c) must rank within prompts well above chance."""
    from ebcdlm.head import _split, train_variant
    rng = np.random.default_rng(0)
    P, K, ed = 120, 8, 16
    xs, ys, uids, blks, steps = [], [], [], [], []
    for p in range(P):
        bias = rng.normal()
        for k in range(K):
            f = rng.normal()
            y = float(f + 0.3 * bias > 0)
            for b in (0, 4):
                x = rng.standard_normal((32, 2 * ed)).astype(np.float32)
                x[:, 0] += 2 * f
                xs.append(x)
                ys.append(y)
                uids.append(f"p{p}")
                blks.append(b)
                steps.append(rng.integers(0, 32))
    data = {"x": np.stack(xs).astype(np.float16), "y": np.array(ys, np.float32), "uid": np.array(uids),
            "blk": np.array(blks), "step": np.array(steps), "key": np.array([f"k{i // 2}" for i in range(len(ys))]),
            "ed": ed}
    data["val"] = _split(data["uid"], 0.25)
    cfg = {"d": 32, "layers": 1, "epochs": 6, "lr": 2e-3, "groups": 16, "rank_w": 1.0, "seed": 0, "steps": 32}
    _, hist = train_variant(data, "c", cfg, "cpu", log=lambda *a: None)
    assert hist[-1]["within"] > 0.8, hist[-1]
