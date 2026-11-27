"""Local tests for Day 3 (CPU). The recompute test needs TINY_MODEL."""
import json
import os

import numpy as np
import pytest

TINY = os.environ.get("TINY_MODEL")
needs_tiny = pytest.mark.skipif(not TINY, reason="set TINY_MODEL to a tiny Sigma checkpoint")


def test_within_counts_and_bootstrap():
    from ebcdlm.day3 import boot_ratio, within_counts
    y = np.array([1, 0, 0, 1, 1, 0])
    s = np.array([0.9, 0.1, 0.95, 0.3, 0.2, 0.25])
    g = np.array(["a", "a", "a", "b", "b", "b"])
    u = np.array(["p1", "p1", "p1", "p2", "p2", "p2"])
    per = within_counts(y, s, g, u)
    assert per == {"p1": [1.0, 2.0], "p2": [1.0, 2.0]}
    a, lo, hi, pairs, prompts = boot_ratio(per, 100)
    assert a == 0.5 and pairs == 4 and prompts == 2 and lo <= a <= hi


def test_ridge_probe_finds_within_signal_despite_difficulty():
    """Feature 0 = prompt difficulty (constant inside a prompt), feature 1 = what decides the outcome
    inside the prompt. The centred probe must rank by feature 1; a difficulty-only feature gives 0.5."""
    from ebcdlm.day3 import boot_ratio, ridge_probe, within_counts
    from ebcdlm.head import _split
    rng = np.random.default_rng(0)
    X, y, g, u = [], [], [], []
    for p in range(300):
        diff = rng.normal()
        for k in range(8):
            f = rng.normal()
            X.append([diff, f, rng.normal(), rng.normal()])
            y.append(float(f + 0.5 * rng.normal() + diff > 0))
            g.append(f"p{p}|0")
            u.append(f"p{p}")
    X, y, g, u = np.array(X), np.array(y), np.array(g), np.array(u)
    val = _split(u, 0.25)
    s, info = ridge_probe(X, y, g, u, val, [1e-3, 1e-1, 1.0], 3)
    a = boot_ratio(within_counts(y[val], s[val], g[val], u[val]), 50)[0]
    assert a > 0.8, (a, info)
    s0, _ = ridge_probe(X[:, :1], y, g, u, val, [1e-3, 1.0], 3)
    a0 = boot_ratio(within_counts(y[val], s0[val], g[val], u[val]), 50)[0]
    assert abs(a0 - 0.5) < 0.05


@needs_tiny
def test_recompute_matches_stored_snapshot():
    """A snapshot recorded by the streaming sampler is reproduced from tokens + stored z / self-cond."""
    import torch
    from ebcdlm.day3 import _Feat
    from ebcdlm.sigma import build_prompt, load_model
    from ebcdlm.stream import StreamSampler
    from ebcdlm import cfg3 as C3
    torch.manual_seed(0)
    model, tok = load_model(TINY, "cpu", dtype=torch.float32)
    qs = ["What is 2+2?", "Compute 17*3 and explain.", "Hi"]
    ids = [tok(build_prompt(tok, q), add_special_tokens=False).input_ids for q in qs]
    H = model.config.hidden_size
    proj = {"mean": torch.zeros(H), "comp": torch.eye(H)}
    s = StreamSampler(model, tok, steps=C3.STEPS, block=32, slots=2, snap_blocks=[0, 1, 2],
                      snap_step=lambda uid, b: (b * 5 + len(uid)) % C3.STEPS, proj=proj)
    s.eos_set = set()
    got = []
    s.run([{"ids": p, "seed": 7 + i, "maxtok": 96, "uid": f"u{i}"} for i, p in enumerate(ids)], got.append)
    s.close()
    f = _Feat(model, tok, 3.0)
    n = 0
    for o in got:
        p = next(ids[i] for i in range(len(ids)) if f"u{i}" == o["job"]["uid"])
        for sn in o["snaps"]:
            b, t = sn["blk"], sn["step"]
            last, blkmean, h, xg = f.batch([p + o["tokens"][:32 * b]], sn["z"][None].numpy(),
                                           sn["xsc"][None].numpy(), t)
            assert torch.allclose(xg[0].float(), sn["xg"].float(), atol=2e-2), (b, t)
            assert torch.allclose(h[0].float(), sn["h"].float(), atol=2e-2), (b, t)
            n += 1
    assert n >= 6


def test_branch_analysis(tmp_path, monkeypatch):
    from ebcdlm import cfg3 as C3
    from ebcdlm import day3
    monkeypatch.setattr(C3, "RUN_DIR", tmp_path)
    monkeypatch.setattr(C3, "BR_BLOCKS", [4])
    monkeypatch.setattr(C3, "BR_M", 4)
    monkeypatch.setattr(day3, "BR_GEN", tmp_path / "br")
    monkeypatch.setattr(day3, "BR_REW", tmp_path / "br_rewards.jsonl")
    (tmp_path / "br").mkdir()
    items, recs, rews = [], [], []
    vpos, vneg = [1, 1, 1, 0], [0, 0, 1, 0]                     # V pos 0.75, V neg 0.25
    for p in range(10):
        for lab, vs in ((1, vpos), (0, vneg)):
            it = {"item": len(items), "uid": f"p{p}", "blk": 4, "key": f"p{p}|{lab}", "label": lab, "val": True, "pass_k": 0.5}
            items.append(it)
            for m, r in enumerate(vs):
                k = f"{it['key']}|br4|m{m}"
                recs.append({"key": k, "item": it["item"], "uid": it["uid"], "blk": 4, "m": m, "gold": "1",
                             "n_tok": 1, "finished": True, "text": ""})
                rews.append({"key": k, "reward": r})
    with open(tmp_path / "br" / "br0.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in recs)
    with open(tmp_path / "br_rewards.jsonl", "w") as f:
        f.writelines(json.dumps(r) + "\n" for r in rews)
    out = day3.br_analysis({"items": items})
    r = out[4]
    assert r["pairs"] == 10 and abs(r["dV"] - 0.5) < 1e-9 and r["oracle_pair_auc"] == 1.0
    assert abs(r["sd_within"] - np.sqrt(0.5 * 0.25)) < 1e-9
