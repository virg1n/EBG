"""Local tests of the vacation queue (CPU; tiny-model tests need TINY_MODEL)."""
import json
import os

import pytest

TINY = os.environ.get("TINY_MODEL")
needs_tiny = pytest.mark.skipif(not TINY, reason="set TINY_MODEL to a tiny Sigma checkpoint")


@pytest.fixture(scope="module")
def mt():
    import torch
    from ebcdlm.sigma import load_model
    torch.manual_seed(0)
    return load_model(TINY, "cpu", dtype=torch.float32)


def _ids(tok, q="Compute 17*3 and explain why."):
    from ebcdlm.sigma import build_prompt
    return tok(build_prompt(tok, q), add_special_tokens=False).input_ids


def _scorer(tmp_path, monkeypatch, model, kind="snap"):
    """A random head with the real interfaces (PCA of h from a fake proj.pt)."""
    import torch
    from ebcdlm import cfgv as V
    from ebcdlm.head import build_head
    from ebcdlm.vhead import PrefixHead, Scorer
    H = model.config.hidden_size
    d2 = tmp_path / "d2"
    d2.mkdir(exist_ok=True)
    torch.save({"mean": torch.zeros(H), "comp": torch.eye(H)[:, :8]}, d2 / "proj.pt")
    monkeypatch.setattr(V, "D2_DIR", d2)
    torch.manual_seed(1)
    if kind == "snap":
        m = build_head(8 + 32, d=16, layers=1, steps=4)
        ck = {"kind": "snap", "state": m.state_dict(), "cfg": m.cfg, "uses_h": True}
    else:
        m = PrefixHead(8 + 32, 6, d=16, layers=1, steps=4)
        ck = {"kind": "prefix", "state": m.state_dict(), "cfg": m.cfg, "uses_h": True, "layer": "final",
              "summ_pca": {"mean": torch.zeros(H), "comp": torch.eye(H)[:, :6]}}
    torch.save(ck, tmp_path / f"{kind}.pt")
    return Scorer({"path": str(tmp_path / f"{kind}.pt")}, "cpu")


# ------------------------------------------------------------------ seeds and reproduction
@needs_tiny
def test_shift_seed_noise(mt):
    import torch
    from ebcdlm.guide import shift_seed
    from ebcdlm.sigma import BlockSampler
    model, tok = mt
    s = BlockSampler(model, tok, steps=4, block=32)
    for seed, off in ((123, 3), (2 ** 31 - 5, 1), (7, 17)):
        for j in (0, 2):
            a = s._row_noise([seed], j + off)
            b = s._row_noise([shift_seed(seed, off)], j)
            assert torch.equal(a, b)
            assert torch.equal(s._row_noise([seed], j + off, step=1), s._row_noise([shift_seed(seed, off)], j, step=1))


@needs_tiny
def test_continuation_with_shifted_seed_reproduces_the_trajectory(mt):
    from ebcdlm.guide import shift_seed
    from ebcdlm.stream import StreamSampler
    model, tok = mt
    ids = _ids(tok)
    s = StreamSampler(model, tok, steps=4, block=32, slots=2)
    s.eos_set = set()
    out = []
    s.run([{"ids": ids, "seed": 99, "maxtok": 160, "uid": "u"}], out.append)
    full = out[0]["tokens"]
    for b in (1, 3):
        o2 = []
        s.run([{"ids": ids + full[:32 * b], "seed": shift_seed(99, b), "maxtok": 160 - 32 * b, "uid": "u"}], o2.append)
        assert o2[0]["tokens"] == full[32 * b:], b
    s.close()


@needs_tiny
def test_restore_block_reproduces_and_intervenes(mt, tmp_path, monkeypatch):
    from ebcdlm.guide import restore_block
    from ebcdlm.sigma import BlockSampler
    from ebcdlm.stream import StreamSampler
    model, tok = mt
    sc = _scorer(tmp_path, monkeypatch, model)
    ids = _ids(tok)
    s = StreamSampler(model, tok, steps=4, block=32, slots=1)
    s.eos_set = set()
    out = []
    s.run([{"ids": ids, "seed": 5, "maxtok": 128, "uid": "u"}], out.append)
    full = out[0]["tokens"]
    bs = BlockSampler(model, tok, steps=4, block=32)
    arms = [("0", 0.0), ("+g", 0.0), ("+g", 2.0), ("-g", 2.0), ("rnd", 2.0)]
    res = restore_block(bs, sc, [{"ids": ids + full[:64], "n_prompt": len(ids), "seed": 5, "blk": 2, "rseed": 1}],
                        2, arms, w=3.0, tau=0.3, state_features=True)[0]
    assert len(res["features"]) == 8 + 3 * bs.ed + 2
    assert res["tokens"][0] == full[64:96]                  # arm 0 restores the original block exactly (fp32)
    assert res["tokens"][1] == full[64:96]                  # alpha 0 = no intervention
    assert res["tokens"][2] != res["tokens"][0] or res["tokens"][4] != res["tokens"][0]
    assert res["logit"] is not None and res["gnorm"] > 0


# ------------------------------------------------------------------ guided sampler
@needs_tiny
@pytest.mark.parametrize("kind", ["snap", "prefix"])
def test_guided_sampler(mt, tmp_path, monkeypatch, kind):
    from ebcdlm.guide import GuidedStreamSampler, LayerTap
    from ebcdlm.stream import StreamSampler
    model, tok = mt
    sc = _scorer(tmp_path, monkeypatch, model, kind)
    ids = _ids(tok)
    jobs = lambda g: [{"ids": ids, "seed": 11 + i, "maxtok": 128, "uid": f"u{i}", "i": i, "guide": g and i % 2 == 0}  # noqa: E731
                      for i in range(3)]

    def run(smp, js):
        smp.eos_set = set()
        got = {}
        smp.run(js, lambda o: got.__setitem__(o["job"]["i"], o["tokens"]))
        return [got[i] for i in range(3)]

    plain = run(StreamSampler(model, tok, steps=4, block=32, slots=3), jobs(False))
    tap = LayerTap(model, ["final"]) if kind == "prefix" else None
    zero = run(GuidedStreamSampler(model, tok, scorer=sc, alpha=0.0, t_star=1, blocks=[0, 3], tap=tap,
                                   steps=4, block=32, slots=3), jobs(True))
    assert zero == plain
    g = GuidedStreamSampler(model, tok, scorer=sc, alpha=3.0, t_star=1, blocks=[0, 3], tap=tap, steps=4, block=32, slots=3)
    js = jobs(True)
    moved = run(g, js)
    assert moved[1] == plain[1]                             # unguided rows are untouched
    assert moved[0] != plain[0] or moved[2] != plain[2]
    assert g.stats["guided_rows"] > 0
    if kind == "prefix":
        # prefix summaries collected incrementally == one causal pass over prompt + committed blocks
        import torch
        from ebcdlm.guide import summaries_from
        j = js[0]
        n = len(j["_psum"])
        toks = moved[0][:32 * (n - 1)]
        full = torch.tensor([ids + toks])
        L = full.shape[1]
        q = torch.arange(L)
        tap.start()
        model.encoder(model.encoder.embed_tokens(full), position_ids=q[None], storage_positions=q,
                      attn_mask=(q[:, None] >= q[None, :])[None, None], cache=None, cache_mode=None)
        ref = summaries_from(tap.stop()["final"][0], L, len(ids), 32)
        assert torch.allclose(torch.stack(j["_psum"]), ref, atol=1e-4)


# ------------------------------------------------------------------ rules and helpers
def test_interp_alpha():
    from ebcdlm.vac import _interp_alpha
    c = {0.1: 0.02, 0.2: 0.08, 0.4: 0.3}
    a = _interp_alpha(c, 0.05)
    assert 0.1 < a < 0.2
    assert _interp_alpha(c, 0.9) == 0.4 and _interp_alpha(c, 0.001) == 0.1


def _result(lo, mean_rnd, hi=0.05, change=0.1, repro=0.97, prompts=40, path="p.pt"):
    c = {"+g-0": {"n": 50, "mean": (lo + hi) / 2, "lo": lo, "hi": hi},
         "+g-rnd": {"n": 50, "mean": mean_rnd, "lo": -1, "hi": 1}}
    return {"repro_token_agree": repro, "contrasts": {"0.05": c, "0.2": c}, "prompts": prompts,
            "head": {"path": path, "name": "c2"},
            "arms": {"+g@0.2": {"change": change}, "+g@0.05": {"change": change / 2}}}


@pytest.mark.parametrize("res,action", [
    (_result(0.01, 0.02), "guided"),
    (_result(0.01, -0.02), "more"),                           # beats nothing but not the random direction
    (_result(-0.05, 0.0, hi=0.02, change=0.2), "rerank"),
    (_result(-0.05, 0.0, hi=0.06), "more"),
    (_result(0.05, 0.1, repro=0.5), "broken"),
    (_result(0.05, 0.1, prompts=5), "more"),                  # too few independent prompts
    (_result(0.05, 0.1, path="other.pt"), "more"),            # a result of another checkpoint
])
def test_decide_rules(tmp_path, monkeypatch, res, action):
    from ebcdlm import cfgv as V
    from ebcdlm import vac
    monkeypatch.setattr(V, "RUN_DIR", tmp_path)
    monkeypatch.setattr(vac, "STATE", tmp_path / "state.json")
    (tmp_path / "pilot_x").mkdir()
    json.dump(res, open(tmp_path / "pilot_x" / "result.json", "w"))
    json.dump({"name": "c2", "type": "c2", "path": "p.pt", "round": 1}, open(tmp_path / "best.json", "w"))
    json.dump({"t0": 0, "stages": [], "last_pilot": {"p.pt": "pilot_x"}}, open(tmp_path / "state.json", "w"))
    a, alpha, best, why = vac.decide()
    assert a == action, why
    if a == "guided":
        assert alpha in (0.05, 0.2)


def test_pilot_analysis_contrasts():
    from ebcdlm.guide import analyse_pilot
    items = [{"item": i, "uid": f"p{i}", "blk": 4, "orig_reward": 1, "orig_text": "x"} for i in range(30)]
    alphas = [0.1]
    blocks = [{"item": i, "arm": a, "agree0": 1.0 if a == "0" else 0.9, "agree_orig": 1.0}
              for i in range(30) for a in ("0", "+g@0.1", "-g@0.1", "rnd@0.1")]
    gen, rew = {}, {}
    for i in range(30):
        for a, v in (("0", [0, 1]), ("+g@0.1", [1, 1]), ("-g@0.1", [0, 0]), ("rnd@0.1", [0, 1])):
            for m, r in enumerate(v):
                k = f"{i}|{a}|{m}"
                gen[k] = {"key": k, "item": i, "arm": a, "m": m, "text": "x" if (a == "0" and m == 0) else "y"}
                rew[k] = {"reward": r}
    out = analyse_pilot(items, blocks, gen, rew, alphas, 2, 100)
    c = out["contrasts"]["0.1"]
    assert abs(c["+g-0"]["mean"] - 0.5) < 1e-9 and c["+g-0"]["lo"] > 0
    assert abs(c["+g--g"]["mean"] - 1.0) < 1e-9
    assert out["repro_traj_identical"] == 1.0 and abs(out["arms"]["+g@0.1"]["change"] - 0.1) < 1e-9


def test_pilot_contrasts_need_the_same_m():
    """+g has only m=1, the controls only m=0: no common pair, so no contrast."""
    from ebcdlm.guide import analyse_pilot
    items = [{"item": i, "uid": f"p{i}", "blk": 4, "orig_reward": 1, "orig_text": "x"} for i in range(10)]
    gen, rew = {}, {}
    for i in range(10):
        for a, ms in (("0", [0]), ("+g@0.1", [1]), ("-g@0.1", [0]), ("rnd@0.1", [0])):
            for m in ms:
                k = f"{i}|{a}|{m}"
                gen[k] = {"key": k, "item": i, "arm": a, "m": m, "text": "y"}
                rew[k] = {"reward": m}                          # the reward depends only on the seed
    out = analyse_pilot(items, [], gen, rew, [0.1], 2, 50)
    assert out["items"] == 0 and out["contrasts"]["0.1"]["+g-0"]["n"] == 0


def test_pilot_heads_new_round(tmp_path, monkeypatch):
    from ebcdlm import cfgv as V
    from ebcdlm import vac
    monkeypatch.setattr(V, "RUN_DIR", tmp_path)
    monkeypatch.setattr(vac, "STATE", tmp_path / "state.json")
    (tmp_path / "heads_r2").mkdir()
    for c in ("c1", "c2"):
        (tmp_path / "heads_r2" / f"{c}.pt").write_text("x")
    json.dump({"last_train_round": 2}, open(tmp_path / "state.json", "w"))
    assert [h["name"] for h in vac.pilot_heads("new")] == ["c1_r2", "c2_r2"]
