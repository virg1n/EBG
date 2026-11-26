"""Day 1: sanity checks, reproduction, CFG/tau grid, pass@k, Gate 1.

    python -m ebcdlm.day1 run          the whole pipeline (run_day1.sh calls this)
    python -m ebcdlm.day1 report       rebuild runs/<RUN_NAME>/report.md from what exists

Phases (each resumable; finished generations are never recomputed):
  check  load the model, parity with the released generate(), padded batch == single rows, no NaN,
         real answers + BOS choice on GSM8K *train* (no choice is ever made on test sets)
  A      default recipe on GSM8K test + MATH-500 subset (compare with the paper)
  C      pass@k, k = 1..16, at the default recipe on the dev set  -> Gate 1
  B      CFG x tau grid on the dev set (the default cell reuses samples 0..3 of phase C)
  D      pass@k at the selected config, if it differs from the default
The report is rewritten after every phase.

Workers: one process per GPU (CUDA_VISIBLE_DEVICES), each takes every n-th job and appends raw
generations to runs/<RUN>/gen/<phase>.rank<r>.jsonl. Grading is a separate CPU pass (grades.jsonl).
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
import zlib

from . import config as C
from . import data as D

GEN = C.RUN_DIR / "gen"
LOGS = C.RUN_DIR / "logs"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def noise_seed(uid, sample):
    return (zlib.crc32(f"{uid}#{sample}".encode()) + 1000003 * C.SEED) % (2 ** 31)


def job_key(uid, sample, w, tau, maxtok):
    return f"{uid}|s{sample}|w{w:g}|t{tau:g}|m{maxtok}"


# ------------------------------------------------------------------ sets & jobs
def sets():
    gsm = D.sample_rows(D.load("gsm8k_test"), C.N_GSM8K, C.SEED)
    m500 = D.sample_rows(D.load("math500"), C.N_MATH500, C.SEED)
    dev = D.dev_rows(C.N_DEV)                 # fixed ids from the original MATH train split
    return {"gsm8k": gsm, "math500": m500, "dev": dev}


def check_rows():
    """GSM8K *train* problems for the check phase (BOS choice, sanity): nothing is tuned on test."""
    return D.sample_rows(D.load("gsm8k_train"), max(6, C.SANITY_N), C.SEED + 2)


def expected_keys(S=None):
    """Every generation key the current config can use (A, C, B, and D for any grid cell)."""
    S = S or sets()
    keys = {j["key"] for ph in ("A", "C", "B") for j in phase_jobs(ph, S)}
    for w in C.GRID_W:
        for tau in C.GRID_TAU:
            keys |= {j["key"] for j in phase_jobs("D", S, (w, tau))}
    return keys


# ------------------------------------------------------------------ run identity
# Settings that change what a generation with a given key means. A resumed run must match them;
# everything else (sizes, grids, caps, samples) is part of each generation's key or of the set
# selection, and the report only reads keys the current config asks for.
IDENTITY = ("STEPS", "BLOCK", "SAMPLER", "SCHEDULE", "SEED", "ENABLE_THINKING", "ADD_BOS", "SANITY_N",
            "SANITY_MAXTOK")


def _sha(paths):
    h = hashlib.sha256()
    for p in paths:
        h.update(p.name.encode())
        h.update(p.read_bytes() if p.exists() else b"<missing>")
    return h.hexdigest()[:16]


def fingerprint():
    from pathlib import Path
    mp = Path(C.MODEL_PATH)
    wfiles = sorted(mp.glob("*.safetensors"))
    fp = {k: getattr(C, k) for k in IDENTITY}
    fp.update(model_config=_sha([mp / "config.json", mp / "model.safetensors.index.json",
                                 mp / "modeling_nemotron_labs_sigma.py", mp / "chat_template.jinja",
                                 mp / "tokenizer_config.json"]),
              model_weights=[[f.name, f.stat().st_size] for f in wfiles],
              code=_sha([C.ROOT / "ebcdlm" / "sigma.py", C.ROOT / "ebcdlm" / "data.py"]),
              data=_sha(sorted((C.ROOT / "data").glob("*"))))
    return fp


def check_identity():
    f = C.RUN_DIR / "fingerprint.json"
    now = json.loads(json.dumps(fingerprint()))
    if f.exists():
        old = json.load(open(f, encoding="utf-8"))
        diff = {k: (old.get(k), now.get(k)) for k in set(old) | set(now) if old.get(k) != now.get(k)}
        if diff:
            raise SystemExit(
                f"{C.RUN_DIR} was made with different settings/model/code: {diff}\n"
                f"Its generations would be mixed with new ones. Use another RUN_NAME "
                f"(e.g. RUN_NAME={C.RUN_NAME}_v2 bash run_day1.sh) or delete {C.RUN_DIR}.")
    else:
        json.dump(now, open(f, "w", encoding="utf-8"), indent=1)


def _jobs(rows, set_name, samples, w, tau, maxtok):
    return [{"key": job_key(r["uid"], s, w, tau, maxtok), "set": set_name, "uid": r["uid"],
             "dataset": r["dataset"], "level": r.get("level"), "gold": r["gold"], "sample": s,
             "seed": noise_seed(r["uid"], s), "w": w, "tau": tau, "maxtok": maxtok,
             "user": D.user_text(r)} for r in rows for s in samples]


def phase_jobs(phase, S, best=None):
    if phase == "A":
        return (_jobs(S["gsm8k"], "gsm8k", range(C.A_SAMPLES), C.W0, C.TAU0, C.MAXTOK_GSM8K)
                + _jobs(S["math500"], "math500", range(C.A_SAMPLES), C.W0, C.TAU0, C.MAXTOK_MATH500))
    if phase == "C":
        return _jobs(S["dev"], "dev", range(C.PASSK_K), C.W0, C.TAU0, C.MAXTOK_DEV)
    if phase == "B":
        out = []
        for w in C.GRID_W:
            for tau in C.GRID_TAU:
                out += _jobs(S["dev"], "dev", range(C.GRID_K), w, tau, C.MAXTOK_DEV)
        return out
    if phase == "D":
        w, tau = best
        return _jobs(S["dev"], "dev", range(C.PASSK_K), w, tau, C.MAXTOK_DEV)
    raise ValueError(phase)


def read_gens():
    out = {}
    for f in sorted(GEN.glob("*.jsonl")) if GEN.exists() else []:
        with open(f, encoding="utf-8") as h:
            for line in h:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue                      # a line cut by a kill
                out[r["key"]] = r
    return out


def encode(tok, user, add_bos):
    from .sigma import build_prompt
    ids = tok(build_prompt(tok, user, C.ENABLE_THINKING), add_special_tokens=False).input_ids
    if add_bos and tok.bos_token_id is not None and (not ids or ids[0] != tok.bos_token_id):
        ids = [tok.bos_token_id] + ids
    return ids


def chosen_bos():
    ck = C.RUN_DIR / "checks.json"
    if ck.exists():
        v = json.load(open(ck, encoding="utf-8")).get("add_bos")
        if v is not None:
            return bool(v)
    return C.ADD_BOS == "1"


# ------------------------------------------------------------------ GPUs
_GPUS = None


def gpus():
    """Resolved once per run (later phases must not see memory the previous workers still hold)."""
    global _GPUS
    if _GPUS is None:
        _GPUS = _find_gpus()
    return _GPUS


def _find_gpus():
    if C.GPUS:
        return [g.strip() for g in C.GPUS.split(",") if g.strip()]
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=60).stdout
        free = [l.split(",")[0].strip() for l in q.strip().splitlines() if int(l.split(",")[1]) < 1000]
    except Exception:                     # noqa: BLE001
        free = []
    if not free:
        raise SystemExit("no free GPU found (set GPUS=0,1,...)")
    return free


# ------------------------------------------------------------------ worker
def _sync():
    import torch
    if C.DEVICE == "cuda":
        torch.cuda.synchronize()


def worker(jobs_file, rank, world, out_file, timing_file):
    import torch
    from .sigma import BlockSampler, load_model
    jobs = json.load(open(jobs_file, encoding="utf-8"))[rank::world]
    if not jobs:
        return
    t0 = time.time()
    model, tok = load_model(C.MODEL_PATH, C.DEVICE)
    log(f"[rank {rank}] model loaded in {time.time() - t0:.0f}s, {len(jobs)} jobs")
    smp = BlockSampler(model, tok, steps=C.STEPS, block=C.BLOCK, sampler=C.SAMPLER, schedule=C.SCHEDULE)
    add_bos = chosen_bos()
    for j in jobs:
        j["ids"] = encode(tok, j["user"], add_bos)
    groups = {}
    for j in jobs:
        groups.setdefault((j["w"], j["tau"], j["maxtok"]), []).append(j)
    bs = C.BATCH
    done = 0
    with open(out_file, "a", encoding="utf-8") as fo, open(timing_file, "a", encoding="utf-8") as ft:
        for (w, tau, maxtok), js in groups.items():
            js.sort(key=lambda j: len(j["ids"]))
            i = 0
            while i < len(js):
                batch = js[i:i + bs]
                try:
                    _sync()
                    t = time.time()
                    rows, st = smp.generate([j["ids"] for j in batch], seeds=[j["seed"] for j in batch],
                                            guidance=w, score_temp=tau, max_new_tokens=maxtok)
                    _sync()
                    dt = time.time() - t
                except torch.cuda.OutOfMemoryError:
                    torch.cuda.empty_cache()
                    if bs == 1:
                        raise
                    bs = max(1, bs // 2)
                    log(f"[rank {rank}] OOM -> batch {bs}")
                    continue
                ntok = 0
                for j, r in zip(batch, rows):
                    ntok += len(r["tokens"])
                    rec = {k: j[k] for k in ("key", "set", "uid", "dataset", "level", "gold", "sample",
                                             "w", "tau", "maxtok")}
                    rec.update(text=smp.decode(r["tokens"]), n_tok=len(r["tokens"]), finished=r["finished"],
                               blocks=r["blocks"], prompt_len=len(j["ids"]))
                    fo.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fo.flush()
                ft.write(json.dumps({"w": w, "tau": tau, "maxtok": maxtok, "rows": len(batch), "secs": dt,
                                     "gen_tokens": ntok, "row_blocks": st["row_blocks"], "nfe": st["nfe"],
                                     "set": batch[0]["set"], "rank": rank}) + "\n")
                ft.flush()
                i += len(batch)
                done += len(batch)
                log(f"[rank {rank}] w={w:g} tau={tau:g} batch {len(batch)} in {dt:.0f}s "
                    f"({ntok / dt:.0f} tok/s) | {done}/{len(jobs)}")


# ------------------------------------------------------------------ checks
def check(out_file):
    import torch
    import transformers
    from . import grading as G
    from .sigma import BlockSampler, build_prompt, load_model
    res = {"ok": False}
    try:
        t0 = time.time()
        model, tok = load_model(C.MODEL_PATH, C.DEVICE)
        res.update(load_secs=round(time.time() - t0, 1), torch=torch.__version__,
                   transformers=transformers.__version__,
                   gpu=torch.cuda.get_device_name(0) if C.DEVICE == "cuda" else "cpu",
                   gamma_bounds=[round(float(x), 4) for x in model.gamma_bounds()],
                   schedule_parameterization=getattr(model.config, "schedule_parameterization", "?"),
                   math_verify=G.HAVE_MATH_VERIFY, python=sys.version.split()[0])
        smp = BlockSampler(model, tok, steps=C.STEPS, block=C.BLOCK, sampler=C.SAMPLER, schedule=C.SCHEDULE,
                           check_finite=True)
        res["mv_selftest"] = G.MV_SELFTEST
        gsm = check_rows()                                       # GSM8K train, never test
        res["prompt_example"] = build_prompt(tok, D.user_text(gsm[0]), C.ENABLE_THINKING)
        card = tok(res["prompt_example"]).input_ids              # the model card's tokenization
        mine0 = encode(tok, D.user_text(gsm[0]), False)
        res["tokenization"] = {"model_card_first_ids": card[:6], "ours_first_ids": mine0[:6],
                               "same_as_model_card": card == mine0, "bos_id": tok.bos_token_id}
        ids = [encode(tok, D.user_text(r), False) for r in gsm[:6]]
        # 1) parity with the released generate() (shared noise, 2 blocks, default recipe)
        p = ids[0]
        ref, _ = model.generate(torch.tensor([p], device=C.DEVICE), max_new_tokens=2 * C.BLOCK, steps=C.STEPS,
                                block_length=C.BLOCK, sampler=C.SAMPLER, time_schedule=C.SCHEDULE,
                                guidance_scale=C.W0, score_temp=C.TAU0,
                                generator=torch.Generator(C.DEVICE).manual_seed(0))
        ref = ref[0, len(p):].tolist()
        mine, _ = smp.generate([p], guidance=C.W0, score_temp=C.TAU0, max_new_tokens=2 * C.BLOCK,
                               stop_at_eos=False, noise="shared", generator=torch.Generator(C.DEVICE).manual_seed(0))
        mine = mine[0]["tokens"]
        n = min(len(ref), len(mine))
        res["parity_exact"] = ref[:n] == mine[:n]
        res["parity_agree"] = sum(a == b for a, b in zip(ref, mine)) / max(n, 1)
        res["parity_text"] = smp.decode(mine)
        # 2) padded batch vs single rows (per-row noise), NaN checks on
        seeds = [noise_seed(r["uid"], 0) for r in gsm[:6]]     # same 6 problems as `ids`
        batch, _ = smp.generate(ids, seeds=seeds, guidance=C.W0, score_temp=C.TAU0,
                                max_new_tokens=2 * C.BLOCK, stop_at_eos=False)
        agree, exact = [], 0
        for i, sd in enumerate(seeds):
            single, _ = smp.generate([ids[i]], seeds=[sd], guidance=C.W0, score_temp=C.TAU0,
                                     max_new_tokens=2 * C.BLOCK, stop_at_eos=False)
            a, b = batch[i]["tokens"][:C.BLOCK], single[0]["tokens"][:C.BLOCK]
            agree.append(sum(x == y for x, y in zip(a, b)) / C.BLOCK)
            exact += batch[i]["tokens"] == single[0]["tokens"]
        res["pad_first_block_agree"] = round(sum(agree) / len(agree), 4)
        res["pad_exact_rows"] = f"{exact}/{len(seeds)}"
        res["prompt_lens"] = [len(x) for x in ids]
        # 3) real answers at the default recipe (batched, padded), with and without BOS
        san = gsm[:C.SANITY_N]
        sseeds = [noise_seed(r["uid"], 0) for r in san]
        variants = [False, True] if C.ADD_BOS == "auto" else [C.ADD_BOS == "1"]
        res["sanity"], res["sanity_score"] = [], {}
        for bos in variants:
            vids = [encode(tok, D.user_text(r), bos) for r in san]
            rows, _ = smp.generate(vids, seeds=sseeds, guidance=C.W0, score_temp=C.TAU0,
                                   max_new_tokens=C.SANITY_MAXTOK)
            nc = nf = 0
            for r, row in zip(san, rows):
                text = smp.decode(row["tokens"])
                g = G.grade("gsm8k", text, r["gold"])
                nc += g["correct"]
                nf += row["finished"]
                res["sanity"].append({"bos": bos, "gold": r["gold"], "correct": g["correct"],
                                      "n_tok": len(row["tokens"]), "finished": row["finished"], "text": text[:1500]})
            res["sanity_score"][f"bos={bos}"] = {"correct": nc, "finished": nf, "n": len(san)}
        best = max(variants, key=lambda v: (res["sanity_score"][f"bos={v}"]["correct"], not v))
        res["add_bos"] = best
        sc = res["sanity_score"][f"bos={best}"]
        res["nan_free"] = True
        res["warnings"] = []
        if res["pad_first_block_agree"] < 0.9:
            res["warnings"].append("padded batch differs from single rows in the first block (bf16 numerics?)")
        if G.HAVE_MATH_VERIFY and not G.MV_SELFTEST.get("ok"):
            res["warnings"].append("math_verify is importable but fails its self-test: built-in grader only")
        sane = sc["correct"] >= max(1, round(0.6 * sc["n"])) and sc["finished"] >= round(0.75 * sc["n"])
        res["ok"] = (res["parity_agree"] >= 0.9 and res["pad_first_block_agree"] >= 0.5
                     and (sane or not C.CHECK_STRICT))
    except Exception as e:                # noqa: BLE001
        res["error"] = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-4000:]
        res["nan_free"] = not isinstance(e, FloatingPointError)
    json.dump(res, open(out_file, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps({k: v for k, v in res.items() if k not in ("sanity", "prompt_example")}, indent=1))


# ------------------------------------------------------------------ orchestration
def run_phase(phase, S, best=None):
    from .report import write_report, write_status
    jobs = phase_jobs(phase, S, best)
    have = read_gens()
    todo = [j for j in jobs if j["key"] not in have]
    if not todo:
        log(f"phase {phase}: all {len(jobs)} generations exist")
        return
    gl = gpus()
    world = len(gl)
    json.dump(gl, open(C.RUN_DIR / "gpus.json", "w"))
    # balance: interleave configs and prompt lengths so every rank gets the same mix
    todo.sort(key=lambda j: (j["w"], j["tau"], j["maxtok"], len(j["user"])))
    jf = C.RUN_DIR / f"jobs_{phase}.json"
    json.dump(todo, open(jf, "w", encoding="utf-8"))
    log(f"phase {phase}: {len(todo)} of {len(jobs)} generations to do on GPUs {gl}")
    t0 = time.time()
    for attempt in range(2):
        procs = []
        for r, g in enumerate(gl):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
            lf = open(LOGS / f"{phase}.rank{r}.log", "a")
            cmd = [sys.executable, "-m", "ebcdlm.day1", "worker", str(jf), str(r), str(world),
                   str(GEN / f"{phase}.rank{r}.jsonl"), str(C.RUN_DIR / "timing" / f"{phase}.rank{r}.jsonl")]
            procs.append((subprocess.Popen(cmd, cwd=str(C.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
        last = 0
        while any(p.poll() is None for p, _ in procs):
            time.sleep(20)
            if time.time() - last > 120:
                last = time.time()
                have = read_gens()
                n = sum(1 for j in todo if j["key"] in have)
                write_status(phase, n, len(todo), t0)
        for p, lf in procs:
            lf.close()
        bad = [r for r, (p, _) in enumerate(procs) if p.returncode != 0]
        have = read_gens()
        left = [j for j in todo if j["key"] not in have]
        if not left:
            break
        log(f"phase {phase}: workers {bad} failed, {len(left)} generations missing"
            + (" -> retrying once" if attempt == 0 else ""))
        if attempt == 0:
            json.dump(left, open(jf, "w", encoding="utf-8"))
            todo = left
    have = read_gens()
    write_status(phase, sum(1 for j in todo if j["key"] in have), len(todo), t0)
    left = [j for j in phase_jobs(phase, S, best) if j["key"] not in have]
    times = json.load(open(C.RUN_DIR / "phase_times.json")) if (C.RUN_DIR / "phase_times.json").exists() else {}
    times[phase] = times.get(phase, 0) + (time.time() - t0)
    json.dump(times, open(C.RUN_DIR / "phase_times.json", "w"))
    if left:
        write_report()
        raise SystemExit(f"phase {phase}: {len(left)} generations still missing; see {LOGS}")
    log(f"phase {phase}: done in {(time.time() - t0) / 60:.1f} min")


def run():
    from .report import grade_all, select_best, write_report
    for d in (C.RUN_DIR, GEN, LOGS, C.RUN_DIR / "timing"):
        d.mkdir(parents=True, exist_ok=True)
    check_identity()
    json.dump(C.as_dict(), open(C.RUN_DIR / "config.json", "w"), indent=1)
    log(f"run {C.RUN_NAME}: {C.RUN_DIR}")
    ck = C.RUN_DIR / "checks.json"
    if not (ck.exists() and json.load(open(ck, encoding="utf-8")).get("ok")):
        log("check: parity / padding / NaN on the first GPU")
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpus()[0])
        subprocess.run([sys.executable, "-m", "ebcdlm.day1", "check", str(ck)], cwd=str(C.ROOT), env=env)
        res = json.load(open(ck, encoding="utf-8")) if ck.exists() else {"ok": False}
        write_report()
        if not res.get("ok"):
            raise SystemExit(f"check FAILED, see {ck} and {C.RUN_DIR / 'report.md'}")
        log("check OK")
    S = sets()
    for phase in ("A", "C", "B"):
        run_phase(phase, S)
        grade_all()
        write_report()
    best = select_best()
    if best is not None:
        json.dump({"w": best[0], "tau": best[1], "rule": "default unless a cell beats it with paired 95% CI > 0",
                   "grid_w": C.GRID_W, "grid_tau": C.GRID_TAU, "grid_k": C.GRID_K, "maxtok_dev": C.MAXTOK_DEV},
                  open(C.RUN_DIR / "selected.json", "w"), indent=1)
    if best is not None and best != (C.W0, C.TAU0):
        run_phase("D", S, best)
        grade_all()
    write_report(final=True)
    log(f"DONE. report: {C.RUN_DIR / 'report.md'}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    elif cmd == "worker":
        worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]), sys.argv[5], sys.argv[6])
    elif cmd == "check":
        check(sys.argv[2])
    elif cmd == "report":
        from .report import grade_all, write_report
        grade_all()
        write_report(final=True)
        print(C.RUN_DIR / "report.md")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
