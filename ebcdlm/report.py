"""Grading pass + runs/<RUN>/report.md (the file to send back) + STATUS.md (progress)."""
from __future__ import annotations

import json
import math
import random
import time
from math import comb

from . import config as C
from .day1 import expected_keys, read_gens

GRADES = C.RUN_DIR / "grades.jsonl"


# ------------------------------------------------------------------ grading
def read_grades():
    out = {}
    if GRADES.exists():
        for line in open(GRADES, encoding="utf-8"):
            try:
                r = json.loads(line)
                out[r["key"]] = r
            except json.JSONDecodeError:
                pass
    return out


def grade_all():
    from . import grading as G
    gens, grades = read_gens(), read_grades()
    new = [g for k, g in gens.items() if k not in grades]
    if not new:
        return
    t = time.time()
    with open(GRADES, "a", encoding="utf-8") as f:
        for g in new:
            r = G.grade(g["dataset"], g["text"], g["gold"])
            r["key"] = g["key"]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"graded {len(new)} generations in {time.time() - t:.0f}s", flush=True)


def _merged():
    """Graded generations the current config asks for (stale keys of a changed config are ignored)."""
    gens, grades, want = read_gens(), read_grades(), expected_keys()
    rows = []
    for k, g in gens.items():
        if k in grades and k in want:
            rows.append({**g, **{x: grades[k][x] for x in ("correct", "boxed", "pred", "builtin", "mv")}})
    return rows


# ------------------------------------------------------------------ statistics
def _pct(xs, q):
    if not xs:
        return float("nan")
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(q * (len(xs) - 1))))]


def pass_at_k(n, c, k):
    if n - c < k:
        return 1.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def _boot_ci(vals, n_boot=2000, seed=0):
    """95% bootstrap CI of the mean of `vals` (resampling prompts)."""
    if not vals:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(vals)
    ms = sorted(sum(vals[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot) - 1]


def _cell(rows, w, tau, maxtok, k):
    """Per-prompt mean accuracy over samples 0..k-1 for one config on the dev set."""
    by = {}
    for r in rows:
        if r["set"] == "dev" and r["w"] == w and r["tau"] == tau and r["maxtok"] == maxtok and r["sample"] < k:
            by.setdefault(r["uid"], []).append(r)
    return {u: v for u, v in by.items() if len(v) == k}


def _mean_se(xs):
    n = len(xs)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(xs) / n
    if n < 2:
        return m, float("nan")
    var = sum((x - m) ** 2 for x in xs) / (n - 1)
    return m, math.sqrt(var / n)


def grid_table(rows):
    base = _cell(rows, C.W0, C.TAU0, C.MAXTOK_DEV, C.GRID_K)
    base_m = {u: sum(r["correct"] for r in v) / len(v) for u, v in base.items()}
    out = []
    for w in C.GRID_W:
        for tau in C.GRID_TAU:
            cell = _cell(rows, w, tau, C.MAXTOK_DEV, C.GRID_K)
            if not cell:
                continue
            pm = {u: sum(r["correct"] for r in v) / len(v) for u, v in cell.items()}
            m, se = _mean_se(list(pm.values()))
            flat = [r for v in cell.values() for r in v]
            common = [u for u in pm if u in base_m]
            diffs = [pm[u] - base_m[u] for u in common]
            d = sum(diffs) / len(diffs) if diffs else float("nan")
            lo, hi = _boot_ci(diffs) if diffs and (w, tau) != (C.W0, C.TAU0) else (float("nan"), float("nan"))
            out.append({"w": w, "tau": tau, "n": len(pm), "acc": m, "se": se, "diff": d, "lo": lo, "hi": hi,
                        "nobox": sum(not r["boxed"] for r in flat) / len(flat),
                        "trunc": sum(not r["finished"] for r in flat) / len(flat),
                        "len": sum(r["n_tok"] for r in flat) / len(flat)})
    return out


def select_best(rows=None):
    """Keep the default unless another cell beats it with a paired 95% CI above 0."""
    rows = rows if rows is not None else _merged()
    tab = grid_table(rows)
    if not tab:
        return None
    winners = [t for t in tab if (t["w"], t["tau"]) != (C.W0, C.TAU0) and t["lo"] == t["lo"] and t["lo"] > 0]
    if not winners:
        return (C.W0, C.TAU0)
    b = max(winners, key=lambda t: t["acc"])
    return (b["w"], b["tau"])


def passk_table(rows, w, tau):
    cell = _cell(rows, w, tau, C.MAXTOK_DEV, C.PASSK_K)
    if not cell:
        return None
    ks = [k for k in (1, 2, 4, 8, 16, 32) if k <= C.PASSK_K]
    groups = {"all": list(cell)}
    for lv in (1, 2, 3, 4, 5):
        groups[f"L{lv}"] = [u for u, v in cell.items() if v[0]["level"] == lv]
    groups["L4-5"] = [u for u, v in cell.items() if v[0]["level"] in (4, 5)]
    res = {"ks": ks, "groups": {}}
    kmax = ks[-1]
    for name, uids in groups.items():
        if not uids:
            continue
        per = {u: (len(cell[u]), sum(r["correct"] for r in cell[u])) for u in uids}
        vals = {k: sum(pass_at_k(n, c, k) for n, c in per.values()) / len(per) for k in ks}
        gaps = [pass_at_k(n, c, kmax) - pass_at_k(n, c, 1) for n, c in per.values()]
        lo, hi = _boot_ci(gaps)
        mixed = sum(0 < c < n for n, c in per.values())
        res["groups"][name] = {"n": len(uids), "vals": vals, "gap": vals[kmax] - vals[1], "gap_lo": lo,
                               "gap_hi": hi, "mixed": mixed,
                               "never": sum(c == 0 for _, c in per.values()),
                               "always": sum(c == n for n, c in per.values())}
    return res


def _timing():
    out = {}
    tdir = C.RUN_DIR / "timing"
    if not tdir.exists():
        return out
    for f in tdir.glob("*.jsonl"):
        for line in open(f, encoding="utf-8"):
            try:
                t = json.loads(line)
            except json.JSONDecodeError:
                continue
            k = (t["set"], t["w"], t["tau"], t["maxtok"])
            a = out.setdefault(k, {"rows": 0, "secs": 0.0, "tok": 0, "row_blocks": 0, "batches": 0})
            a["rows"] += t["rows"]
            a["secs"] += t["secs"]
            a["tok"] += t["gen_tokens"]
            a["row_blocks"] += t["row_blocks"]
            a["batches"] += 1
    return out


# ------------------------------------------------------------------ report
def _f(x, nd=1, pct=True):
    if x is None or x != x:
        return "—"
    return f"{100 * x:.{nd}f}" if pct else f"{x:.{nd}f}"


def write_status(phase, n, total, t0):
    el = time.time() - t0
    eta = el / n * (total - n) if n else float("nan")
    txt = (f"# STATUS {C.RUN_NAME}\n\nupdated {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n"
           f"phase **{phase}**: {n}/{total} generations, elapsed {el / 60:.1f} min, "
           f"ETA {eta / 60:.1f} min\n")
    (C.RUN_DIR / "STATUS.md").write_text(txt, encoding="utf-8")
    print(time.strftime("%H:%M:%S"), f"phase {phase}: {n}/{total}, ETA {eta / 60:.1f} min", flush=True)


def _set_block(rows, set_name, ref_key):
    rs = [r for r in rows if r["set"] == set_name and r["sample"] == 0]
    if not rs:
        return None
    n = len(rs)
    acc = sum(r["correct"] for r in rs) / n
    se = math.sqrt(acc * (1 - acc) / n) if n > 1 else float("nan")
    lens = [r["n_tok"] for r in rs]
    ref = C.PAPER.get(ref_key)
    verdict = "—"
    if ref is not None and n >= 50:
        delta = 100 * acc - ref[0]
        tol = 2 * 100 * se + 2.0
        verdict = "OK (within 2SE+2pt)" if abs(delta) <= tol else ("LOW: check prompt/sampler" if delta < 0 else "HIGH")
    mv_dis = sum(1 for r in rs if r["mv"] is not None and r["builtin"] != r["mv"])
    mv_none = sum(1 for r in rs if r["boxed"] and r["mv"] is None)
    return {"n": n, "acc": acc, "se": se, "nobox": sum(not r["boxed"] for r in rs) / n,
            "trunc": sum(not r["finished"] for r in rs) / n, "len_mean": sum(lens) / n,
            "p50": _pct(lens, .5), "p90": _pct(lens, .9), "p99": _pct(lens, .99), "max": max(lens),
            "ref": ref, "verdict": verdict, "mv_dis": mv_dis, "mv_none": mv_none,
            "levels": {lv: (sum(r["correct"] for r in rs if r["level"] == lv),
                            sum(1 for r in rs if r["level"] == lv)) for lv in (1, 2, 3, 4, 5)}}


def write_report(final=False):
    from .data import MATH_SUFFIX
    rows = _merged()
    L = [f"# Day 1 report — {C.RUN_NAME}{' (SMOKE)' if C.SMOKE else ''}",
         f"\ngenerated {time.strftime('%Y-%m-%d %H:%M:%S')}{'' if final else ' (in progress)'}\n"]
    ck = {}
    if (C.RUN_DIR / "checks.json").exists():
        ck = json.load(open(C.RUN_DIR / "checks.json", encoding="utf-8"))
    L += ["## 0. Setup and checks", "",
          f"- model: `{C.MODEL_PATH}`",
          f"- python {ck.get('python', '?')}, torch {ck.get('torch', '?')}, transformers {ck.get('transformers', '?')}, "
          f"GPU {ck.get('gpu', '?')}, model load {ck.get('load_secs', '?')} s",
          f"- schedule parameterization `{ck.get('schedule_parameterization', '?')}`, gamma bounds {ck.get('gamma_bounds', '?')}",
          f"- sampler: {C.SAMPLER}-{C.STEPS}, schedule `{C.SCHEDULE}`, block {C.BLOCK}, self-cond on, "
          f"default w={C.W0:g}, tau={C.TAU0:g}, enable_thinking={C.ENABLE_THINKING}",
          f"- prompt suffix: `{MATH_SUFFIX}`; graders: built-in + math_verify "
          f"({'available' if ck.get('math_verify') else 'NOT available'}; self-test {ck.get('mv_selftest')})",
          f"- tokenization: {ck.get('tokenization')}; **BOS before the prompt: {ck.get('add_bos')}** "
          f"(ADD_BOS={C.ADD_BOS}; sanity scores {ck.get('sanity_score')})",
          f"- **parity with released generate()**: exact={ck.get('parity_exact')}, token agreement "
          f"{ck.get('parity_agree', '—')}",
          f"- **padded batch vs single rows** (6 prompts, lens {ck.get('prompt_lens', '?')}): first-block agreement "
          f"{ck.get('pad_first_block_agree', '—')}, fully identical rows {ck.get('pad_exact_rows', '—')}; "
          f"NaN-free: {ck.get('nan_free', '—')}",
          f"- checks ok: **{ck.get('ok')}**" + (f"; warnings: {ck['warnings']}" if ck.get("warnings") else "")]
    if ck.get("error"):
        L += ["", "```", ck["error"], "```"]
    if ck.get("sanity"):
        L += ["", "<details><summary>sanity answers (GSM8K train, default recipe)</summary>", ""]
        for s in ck["sanity"]:
            L += [f"bos {s.get('bos')} | gold {s['gold']} | correct {s['correct']} | {s['n_tok']} tok | "
                  f"finished {s['finished']}",
                  "```", s["text"][:800], "```"]
        L += ["</details>"]

    # ---- A
    L += ["", "## 1. Reproduction (phase A, default recipe, 1 sample per problem)", "",
          "Fixed paper recipe, measured once; nothing (BOS, w, tau, prompt) is selected on these sets.", "",
          "| set | n | acc % | ±2SE | paper (10 lanes) | verdict | no \\boxed % | truncated % | "
          "len mean / p50 / p90 / p99 / max | cap |", "|---|---|---|---|---|---|---|---|---|---|"]
    for name, key, cap in (("gsm8k", "gsm8k", C.MAXTOK_GSM8K), ("math500", "math500", C.MAXTOK_MATH500)):
        b = _set_block(rows, name, key)
        if not b:
            L.append(f"| {name} | — | | | | | | | | {cap} |")
            continue
        ref = f"{b['ref'][0]:.2f} ± {b['ref'][1]:.2f}" if b["ref"] else "—"
        L.append(f"| {name} | {b['n']} | {_f(b['acc'])} | {_f(2 * b['se'])} | {ref} | {b['verdict']} | "
                 f"{_f(b['nobox'])} | {_f(b['trunc'])} | {b['len_mean']:.0f} / {b['p50']} / {b['p90']} / "
                 f"{b['p99']} / {b['max']} | {cap} |")
    b = _set_block(rows, "math500", "math500")
    if b:
        L.append("\nMATH-500 subset by level (correct/n): " + ", ".join(
            f"L{lv} {c}/{n}" for lv, (c, n) in b["levels"].items() if n))
    bl = [(_set_block(rows, s, s) or {}) for s in ("gsm8k", "math500")]
    L.append(f"\nGrader disagreements (built-in vs math_verify on the boxed answer): gsm8k {bl[0].get('mv_dis', 0)}, "
             f"math500 {bl[1].get('mv_dis', 0)}; math_verify gave no verdict on boxed answers: "
             f"gsm8k {bl[0].get('mv_none', 0)}, math500 {bl[1].get('mv_none', 0)}")

    # ---- throughput
    tm = _timing()
    L += ["", "## 2. Throughput (per GPU, measured inside batches)", "",
          "| set | w | tau | cap | gens | GPU-hours | gens / GPU-hour | gen tok/s per GPU | rows×blocks / s |",
          "|---|---|---|---|---|---|---|---|---|"]
    for (s, w, tau, cap), a in sorted(tm.items(), key=lambda x: (x[0][0], x[0][1], x[0][2])):
        gh = a["secs"] / 3600
        L.append(f"| {s} | {w:g} | {tau:g} | {cap} | {a['rows']} | {gh:.2f} | "
                 f"{a['rows'] / gh if gh else 0:.0f} | {a['tok'] / a['secs'] if a['secs'] else 0:.0f} | "
                 f"{a['row_blocks'] / a['secs'] if a['secs'] else 0:.2f} |")
    pt = json.load(open(C.RUN_DIR / "phase_times.json")) if (C.RUN_DIR / "phase_times.json").exists() else {}
    if pt:
        L.append("\nWall-clock per phase (min): " + ", ".join(f"{k} {v / 60:.0f}" for k, v in pt.items()))
    dk = ("dev", C.W0, C.TAU0, C.MAXTOK_DEV)
    if dk in tm and tm[dk]["secs"] > 0:
        rate = tm[dk]["rows"] / (tm[dk]["secs"] / 3600)
        gf = C.RUN_DIR / "gpus.json"
        ngpu = len(json.load(open(gf))) if gf.exists() else 4
        need = C.D2_PROMPTS * C.D2_K
        L.append(f"\n**Day-2 projection**: {need} trajectories ({C.D2_PROMPTS} prompts × K={C.D2_K}) at the default "
                 f"recipe, cap {C.MAXTOK_DEV}: {rate:.0f} gens/GPU-hour → **{need / rate / ngpu:.1f} h on {ngpu} GPUs** "
                 f"(without state logging).")

    # ---- C: pass@k (Gate 1)
    L += ["", f"## 3. pass@k on dev (phase C, n={C.N_DEV} original-MATH-train prompts, fixed ids, {C.N_DEV // 5} per level, "
          f"{C.PASSK_K} samples, default recipe, cap {C.MAXTOK_DEV})", ""]
    pk = passk_table(rows, C.W0, C.TAU0)
    gate = None
    if pk:
        ks = pk["ks"]
        L += ["| group | n | " + " | ".join(f"pass@{k}" for k in ks) + f" | gap pass@{ks[-1]}−pass@1 [95% CI] | "
              "mixed / never / always |", "|---|---|" + "---|" * len(ks) + "---|---|"]
        for name, g in pk["groups"].items():
            L.append(f"| {name} | {g['n']} | " + " | ".join(_f(g["vals"][k]) for k in ks)
                     + f" | {_f(g['gap'])} [{_f(g['gap_lo'])}, {_f(g['gap_hi'])}] | {g['mixed']} / {g['never']} / {g['always']} |")
        ga = pk["groups"]["all"]["gap"] * 100
        g45 = pk["groups"].get("L4-5", {}).get("gap", float("nan")) * 100
        if ga >= C.GATE_GAP:
            gate = f"PASS: overall gap {ga:.1f} ≥ {C.GATE_GAP:g} points → keep the full MATH pool for Day 2."
        elif g45 == g45 and g45 >= C.GATE_GAP:
            gate = (f"PARTIAL: overall gap {ga:.1f} < {C.GATE_GAP:g}, but levels 4–5 gap {g45:.1f} ≥ {C.GATE_GAP:g} "
                    f"→ use MATH levels 4–5 for Day 2.")
        else:
            gate = (f"FAIL: overall gap {ga:.1f}, levels 4–5 gap {g45:.1f} < {C.GATE_GAP:g} → little headroom; "
                    f"need harder prompts (AIME-like) or another benchmark.")
        L += ["", f"**Gate 1**: {gate}"]
        if ks[-1] < 16:
            L.append(f"(only pass@{ks[-1]} available: PASSK_K={C.PASSK_K})")

    # ---- B: grid
    tab = grid_table(rows)
    L += ["", f"## 4. CFG × tau grid on dev (phase B, {C.GRID_K} samples per prompt, same noise for every cell)", ""]
    if tab:
        L += ["| w | tau | n | acc % | ±2SE | Δ vs default (paired) | 95% CI of Δ | no \\boxed % | truncated % | mean len |",
              "|---|---|---|---|---|---|---|---|---|---|"]
        for t in tab:
            star = " **(default)**" if (t["w"], t["tau"]) == (C.W0, C.TAU0) else ""
            L.append(f"| {t['w']:g} | {t['tau']:g}{star} | {t['n']} | {_f(t['acc'])} | {_f(2 * t['se'])} | "
                     f"{_f(t['diff'])} | [{_f(t['lo'])}, {_f(t['hi'])}] | {_f(t['nobox'])} | {_f(t['trunc'])} | "
                     f"{t['len']:.0f} |")
        best = select_best(rows)
        if best:
            L += ["", f"**Selected baseline**: w={best[0]:g}, tau={best[1]:g} "
                  "(rule: keep the default unless a cell beats it with the paired 95% CI above 0)."]
            if best != (C.W0, C.TAU0):
                pb = passk_table(rows, *best)
                if pb:
                    ks = pb["ks"]
                    L += ["", "pass@k at the selected config (phase D):", "",
                          "| group | n | " + " | ".join(f"pass@{k}" for k in ks) + " | gap |",
                          "|---|---|" + "---|" * len(ks) + "---|"]
                    for name, g in pb["groups"].items():
                        L.append(f"| {name} | {g['n']} | " + " | ".join(_f(g["vals"][k]) for k in ks)
                                 + f" | {_f(g['gap'])} |")

    # ---- examples
    L += ["", "## 5. Example outputs", ""]
    picks = []
    for s, want in (("gsm8k", False), ("math500", False), ("math500", True), ("dev", False)):
        c = [r for r in rows if r["set"] == s and r["correct"] == want and r["sample"] == 0
             and r["w"] == C.W0 and r["tau"] == C.TAU0]
        if c:
            picks.append(c[0])
    tr = [r for r in rows if not r["finished"]]
    if tr:
        picks.append(tr[0])
    for r in picks:
        t = r["text"]
        t = t if len(t) <= 1500 else t[:700] + "\n[...]\n" + t[-700:]
        L += [f"<details><summary>{r['set']} {r['uid']} | w={r['w']:g} tau={r['tau']:g} | gold <code>{r['gold']}</code> | "
              f"pred <code>{r['pred']}</code> | correct {r['correct']} | {r['n_tok']} tok | finished {r['finished']}"
              f"</summary>\n\n```\n{t}\n```\n</details>"]
    L += ["", "## 6. Config", "", "```json", json.dumps(C.as_dict(), indent=1, default=str), "```"]
    (C.RUN_DIR / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")
