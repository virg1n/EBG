"""runs/<D2_RUN>/report.md for Day 2 (the file to send back)."""
from __future__ import annotations

import json
import time

from . import cfg2 as C2


def _f(x, nd=1, pct=True):
    if x is None or x != x:
        return "—"
    return f"{100 * x:.{nd}f}" if pct else f"{x:.{nd}f}"


def _load(path, default=None):
    p = C2.RUN_DIR / path
    return json.load(open(p, encoding="utf-8")) if p.exists() else default


def _d1_mean_blocks():
    from .day2 import d1_phase_c
    recs = [r for r in d1_phase_c().values() if r.get("level") in (4, 5)]
    return (sum(r["blocks"] for r in recs) / len(recs)) if recs else None


def write_report(final=False):
    from .day2 import TIMING, gen_records, pool_rows, rate_of, read_rewards
    from .head import scan
    L = [f"# Day 2 report — {C2.RUN_NAME}{' (SMOKE)' if C2.SMOKE else ''}",
         f"\ngenerated {time.strftime('%Y-%m-%d %H:%M:%S')}{'' if final else ' (in progress)'}\n"]
    base = _load("baseline.json", {})
    proj = None
    if (C2.RUN_DIR / "proj.pt").exists():
        import torch
        proj = torch.load(C2.RUN_DIR / "proj.pt")
    pool = pool_rows()
    L += ["## 0. Setup", "",
          f"- baseline from Day 1 (`{base.get('d1_dir')}`, final: {base.get('d1_final')}): **w={base.get('w')}, "
          f"tau={base.get('tau')}, BOS={base.get('add_bos')}**; sampler {C2.SAMPLER}-{C2.STEPS}, block {C2.BLOCK}, cap {C2.MAXTOK}",
          f"- training pool: {len(pool)} prompts, MATH levels {C2.POOL_LEVELS}, "
          f"{'original train + test-outside-MATH-500' if C2.POOL_TEST else 'original MATH train only'}, minus the 500 "
          f"dev ids; K={C2.K} samples per prompt",
          f"- snapshots: blocks {C2.SNAP_BLOCKS}, one step per (prompt, block) shared by the K samples; per snapshot "
          f"z, self-cond input, guided estimate, post-temperature estimate (16-dim each) and PCA-{C2.PCA_DIM} hidden states"]
    if proj:
        L.append(f"- PCA of the last hidden states ({proj['n']} vectors, {proj['hidden']} dims): retained variance "
                 + ", ".join(f"{k} dims {v:.3f}" for k, v in proj["var_ratio"].items()))

    # ---- probe
    ch = _load("choice.json") or _load("probe_result.json")
    mb = _d1_mean_blocks()
    L += ["", "## 1. Probe: memory and throughput (one config per GPU, Day-1 phase-C jobs of dev levels 4–5)", ""]
    if ch:
        L += [f"Stress test: one block at {ch['stress_ctx']} cache columns for every row (a cap-length straggler). "
              f"Throughput after {C2.PROBE_WARM_MIN:g} of {C2.PROBE_MIN:g} min."
              + (f" Day-1 mean blocks per level-4–5 trajectory: {mb:.1f}." if mb else ""), "",
              "| config | stress | peak / total GB | row-blocks/s | ≈ traj/GPU-h | vs static | OOM restarts | "
              "Day-1 comparison: n, identical, same first 200 chars, acc vs Day 1 (Δ, 95% CI) | gate |",
              "|---|---|---|---|---|---|---|---|---|"]
        st = ch.get("static_rate")
        gate_name = {True: "pass", False: "FAIL", None: "n/a (smoke)" if C2.SMOKE else "insufficient data"}
        for o in ch["configs"]:
            g = o["gate"]
            cmp_ = "—" if not g.get("n") else (f"{g['n']}, {_f(g['identical'], 0)}%, {_f(g['prefix200'], 0)}%, "
                                               f"{_f(g['acc'])} vs {_f(g['acc_d1'])} ({_f(g['diff'])} [{_f(g['lo'])}, {_f(g['hi'])}])")
            tph = f"{o['rate'] * 3600 / mb:.0f}" if (mb and o["rate"]) else "—"
            stress = "ok" if o["stress_ok"] else ("OOM" if o["stress_ok"] is False else "—")
            vs = f"{o['rate'] / st:.2f}×" if st else "—"
            L.append(f"| {o['mode']}:{o['slots']} | {stress} | {_f(o.get('peak_gb'), 1, False)} / "
                     f"{_f(o.get('total_gb'), 0, False)} | {o['rate']:.2f} | {tph} | {vs} | {o['oom']} | {cmp_} | "
                     f"{gate_name[o.get('gate_ok')]} |" + (f" error: {o['error'][-200:]!r}" if o.get("error") else ""))
        pg, gr = ch.get("stream_pooled_gate"), ch.get("gate_rule", {})
        if pg:
            L += ["", f"Day-1 comparison pooled over the streaming configs (they share one code path): n={pg.get('n')} "
                  f"over {pg.get('prompts')} prompts" + (f", identical {_f(pg['identical'], 0)}%, acc {_f(pg['acc'])} vs "
                  f"{_f(pg['acc_d1'])}, Δ {_f(pg['diff'])} [{_f(pg['lo'])}, {_f(pg['hi'])}]" if pg.get("n") else "")
                  + f" → **{gate_name[pg.get('ok')]}**. Rule: lower bound of the prompt-clustered 95% CI ≥ "
                  f"−{_f(gr.get('margin'), 0)} points, at least {gr.get('min_n')} paired generations over "
                  f"{gr.get('min_prompts')} prompts."]
        pl = ch.get("prompt_len", {})
        L += ["", f"Prompt length (tokens) over pool + dev L4–5: max {pl.get('max')}, p99 {pl.get('p99')}, p50 {pl.get('p50')} "
              f"(the stress context uses the max).", "", f"**Chosen**: {ch['mode']}:{ch['slots']} — {ch['reason']}"]

    # ---- collection
    gens, rew = gen_records(), read_rewards()
    L += ["", "## 2. Collection", ""]
    for h in _load("collect_log.json", []):
        L.append(f"- {h['label']}: {h['hours']:.2f} h, stop reason **{h['reason']}**, {h['done']}/{h['total']} "
                 f"trajectories, snapshots {h['snap_gb']:.2f} GB, {h['mode']}:{h['slots']} on {h['gpus']} GPUs")
    if gens:
        g = list(gens.values())
        graded = [r for r in g if r["key"] in rew]
        by = {}
        for r in graded:
            by.setdefault(r["uid"], []).append(rew[r["key"]]["reward"])
        full = {u: v for u, v in by.items() if len(v) >= C2.K}
        acc = sum(rew[r["key"]]["reward"] for r in graded) / max(1, len(graded))
        mixed = sum(0 < sum(v) < len(v) for v in full.values())
        never = sum(sum(v) == 0 for v in full.values())
        always = sum(sum(v) == len(v) for v in full.values())
        mvn = sum(1 for r in graded if rew[r["key"]]["mv"] is None and rew[r["key"]]["boxed"])
        trunc = sum(not r["finished"] for r in g) / len(g)
        lens = sorted(r["n_tok"] for r in g)
        L += ["", f"- trajectories: {len(g)} ({len(graded)} graded) over {len(by)} prompts; prompts with all K={C2.K}: {len(full)}",
              f"- reward (mean): {_f(acc)}%; per prompt with all K: mixed {mixed} ({_f(mixed / max(1, len(full)))}%), "
              f"never {never}, always {always}; math_verify gave no verdict on {mvn} boxed answers",
              f"- truncated at the cap: {_f(trunc)}%; length mean {sum(lens) / len(lens):.0f}, p50 {lens[len(lens) // 2]}, "
              f"p90 {lens[int(0.9 * (len(lens) - 1))]}"]
        lv = {}
        for r in graded:
            lv.setdefault(r["level"], []).append(rew[r["key"]]["reward"])
        L.append("- reward by level: " + ", ".join(f"L{k} {_f(sum(v) / len(v))}% (n={len(v)})" for k, v in sorted(lv.items())))
        rates = [rate_of(f, 0, 1e12)[0] for f in sorted(TIMING.glob("G.*.jsonl"))]
        if rates:
            L.append(f"- throughput: {sum(rates) / len(rates):.2f} row-blocks/s per GPU (mean over GPUs)")
        sc = scan(C2.RUN_DIR)
        L.append(f"- snapshots: {sc['owned']} owned by trajectories ({sc['gb']:.2f} GB in {sc['shards']} shards); "
                 f"orphans {sc['orphans']}, duplicates {sc['dup']}, missing shards {sc['missing_shards']}")
        L.append("- snapshots per block: " + ", ".join(f"b{b}: {n}" for b, n in sc["per_block"].items()))

    # ---- heads
    m = _load("heads/metrics.json")
    L += ["", "## 3. Value heads (first training; split by prompt)", ""]
    names = {"a": "(a) BCE", "b": "(b) BCE + rank", "c": "(c) BCE + rank, no h"}
    if m and m.get("variants"):
        L += [f"{m['n']} snapshots of {m['prompts']} prompts; validation: {m['n_val']} snapshots of {m['val_prompts']} prompts. "
              f"Reference: overall AUC of the leave-one-out prompt difficulty = {_f(m['loo_difficulty_auc_val'], 3, False)} "
              f"(what a head can get from difficulty alone).", "",
              "| variant | epochs | overall AUC | **within-prompt AUC** | within, blocks 3–27 | pairs (mid) | mixed groups | ECE |",
              "|---|---|---|---|---|---|---|---|"]
        for v, hist in m["variants"].items():
            e = hist[-1]
            L.append(f"| {names[v]} | {e['epoch']} | {_f(e['auc'], 3, False)} | {_f(e['within'], 3, False)} | "
                     f"{_f(e['within_mid'], 3, False)} | {e['within_mid_pairs']} | {e['mixed_groups']} | {_f(e['ece'], 3, False)} |")
        for key, title in (("by_block", "block"), ("by_step", "denoising step")):
            bins = list(next(iter(m["variants"].values()))[-1][key].keys())
            L += ["", f"Within-prompt AUC (pairs) by {title}:", "", "| variant | " + " | ".join(bins) + " |",
                  "|---|" + "---|" * len(bins)]
            for v, hist in m["variants"].items():
                e = hist[-1][key]
                L.append(f"| {names[v]} | " + " | ".join(
                    f"{_f(e[b]['within'], 3, False)} ({e[b]['pairs']})" if b in e else "—" for b in bins) + " |")
        vals = [h[-1]["within_mid"] for h in m["variants"].values() if h[-1]["within_mid"] == h[-1]["within_mid"]]
        best = max(vals) if vals else float("nan")
        verdict = ("PASS" if best >= C2.GATE2 else "FAIL") if best == best else "n/a"
        L += ["", f"**Gate 2** (within-prompt AUC in blocks 3–27 ≥ {C2.GATE2:g}): {verdict} (best {_f(best, 3, False)})"]
    else:
        L.append("not trained yet")
    L += ["", "## 4. Config", "", "```json", json.dumps(C2.as_dict(), indent=1, default=str), "```"]
    (C2.RUN_DIR / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
