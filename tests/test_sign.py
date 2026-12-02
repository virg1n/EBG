import numpy as np

from ebcdlm import sign


def test_policy_learns_opposite_signs_and_abstention():
    x = np.tile(np.eye(3), (12, 1))
    y = np.repeat(x[:, None, :], 2, axis=1)
    model = sign.fit(x, y)
    panel = [{"uid": str(i)} for i in range(len(x))]
    result = sign.evaluate(model, x, y, y, panel)
    assert result["policy_accuracy"] == 1
    assert result["action_counts"] == {"0": 12, "+g": 12, "-g": 12}
    assert result["comparisons"]["fixed_sign"]["delta"]["lo"] > 0
    assert np.isclose(result["comparisons"]["random_sign"]["accuracy"], 1/3)


def test_resume_requires_every_arm_and_future_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(sign.V, "RUN_DIR", tmp_path)
    monkeypatch.setattr(sign.vac, "gpus", lambda: ["0"])
    monkeypatch.setattr(sign.vac, "STOP", tmp_path / "STOP")
    blocks = {"0|0": {"tokens": [11], "features": [1.]}, "0|+g@1": {"tokens": [12]}}
    gens = {"test|0|0|m0": {}, "test|0|0|m1": {}, "test|0|+g@1|m0": {}}
    monkeypatch.setattr(sign.vac, "recs", lambda out, pattern="": blocks if pattern else gens)
    calls = []

    def spawn(kind, spec, devices, jobs):
        calls.append(jobs)
        assert jobs[0]["stored"] == {"0": [11], "+g@1": [12]}
        assert set(jobs[0]["done"]) == set(gens)
        gens["test|0|+g@1|m1"] = {}
        return []

    monkeypatch.setattr(sign.vac, "spawn", spawn)
    sign.collect("test", [{"item": 0}], [("0", 0), ("+g", 1)],
                 dict(w=3, tau=0.3, add_bos=True), {}, 2)
    assert len(calls) == 1
