"""CPU unit tests for the 10-15 min Few-Step Curve + Partial Re-Noising diagnostic."""
from __future__ import annotations

import json
from pathlib import Path

from ebcdlm.fewstep_diag import _grade_chunk, build_fewstep_configs, build_report


def test_grade_chunk_math500():
    rows = [{"uid": "m/0", "gold": "42"}, {"uid": "m/1", "gold": "7"}]
    texts = ["Therefore the answer is \\boxed{42}.", "No boxed answer here"]
    res = _grade_chunk("math500", rows, texts, timeout=2.0)
    assert res[0]["passed"] is True and res[0]["pass_frac"] == 1.0 and res[0]["syntax_ok"] is True
    assert res[1]["passed"] is False and res[1]["pass_frac"] == 0.0 and res[1]["syntax_ok"] is False


def test_fewstep_configs_full_and_smoke():
    full = build_fewstep_configs(smoke=False)
    names = [c["name"] for c in full]
    assert names == [
        "ddim_6", "ddim_8", "ddim_12", "ddim_16", "ddim_32",
        "s8_renoise_cont", "s8_renoise_bin", "s12_renoise_cont", "s12_renoise_bin",
    ]
    smoke = build_fewstep_configs(smoke=True)
    assert [c["name"] for c in smoke] == ["ddim_8", "ddim_12", "ddim_32", "s8_renoise_cont", "s8_renoise_bin"]


def test_fewstep_build_report_go_verdict(tmp_path: Path):
    out_dir = tmp_path / "fewstep_test"
    shards = out_dir / "shards"
    shards.mkdir(parents=True)
    cfgs = build_fewstep_configs(smoke=True)
    spec = {
        "run_name": "fewstep_test",
        "w": 3.0,
        "tau": 0.3,
        "datasets": {"math500": ["m/0", "m/1"], "mbpp_test": ["mbpp/11", "mbpp/12"], "humaneval": ["HumanEval/0"]},
        "configs": cfgs,
    }

    # Construct synthetic results: DDIM-32 = 100%, DDIM-8 = 40%, s8_renoise_cont = 80% (+40pp recovery!)
    pass_by_cfg = {
        "ddim_32": {"m/0": True, "m/1": True, "mbpp/11": True, "mbpp/12": True, "HumanEval/0": True},
        "ddim_12": {"m/0": True, "m/1": False, "mbpp/11": True, "mbpp/12": True, "HumanEval/0": True},
        "ddim_8": {"m/0": True, "m/1": False, "mbpp/11": True, "mbpp/12": False, "HumanEval/0": False},
        "s8_renoise_cont": {"m/0": True, "m/1": True, "mbpp/11": True, "mbpp/12": True, "HumanEval/0": False},
        "s8_renoise_bin": {"m/0": True, "m/1": False, "mbpp/11": True, "mbpp/12": True, "HumanEval/0": False},
    }

    for cfg in cfgs:
        cname = cfg["name"]
        recs = []
        ds_st = {}
        for ds, uids in spec["datasets"].items():
            for u in uids:
                ok = pass_by_cfg[cname][u]
                recs.append({
                    "dataset": ds, "uid": u, "seed": 0,
                    "passed": ok, "pass_frac": 1.0 if ok else 0.0,
                    "syntax_ok": True, "finished": True, "blocks": 4, "n_tokens": 100,
                })
            rb = 4 * len(uids)
            is_ren = "renoise" in cname
            nfe_per = (cfg["steps"] + 1) + (2.0 if is_ren else 0.0)
            ds_st[ds] = {
                "row_blocks": rb,
                "refined_blocks": rb // 2 if is_ren else 0,
                "flipped_tokens": 8 if is_ren else 0,
                "refined_tokens": 64 if is_ren else 0,
                "m_sum": 20.0 if is_ren else 0.0,
                "m_count": 64 if is_ren else 0,
                "total_nfe": int(round(rb * 2 * nfe_per)),
            }
        agg = {k: sum(ds_st[ds][k] for ds in ds_st) for k in next(iter(ds_st.values()))}
        (shards / f"{cname}_r0.json").write_text(
            json.dumps({"config": cname, "rank": 0, "stats": agg, "stats_by_ds": ds_st, "records": recs}),
            encoding="utf-8",
        )

    summary = build_report(out_dir, spec, world=1, elapsed_s=120.0)
    assert summary["verdict"] == "GO"
    assert summary["by_scope"]["combined"]["s8_renoise_cont"]["wins_ref"] == 2
    assert summary["by_scope"]["combined"]["s8_renoise_cont"]["losses_ref"] == 0
    assert (out_dir / "report.md").exists() and (out_dir / "results.json").exists()
