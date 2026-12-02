"""Unattended 4-day queue (run_vacation.sh). Stages run in the order of cfgv.PLAN, each until its end hour
on the clock that starts at the first launch; a failed stage is recorded and the queue moves on.

    python -m ebcdlm.vac run        the queue (resumable: completed stages are skipped, data stages resume)
    python -m ebcdlm.vac report     rebuild runs/vac/report.md
    touch runs/vac/STOP             graceful stop of the whole queue

Stages
  pilot    restore the state of Day-2 trajectories at (block b, step t*), move the clean estimate along +g,
           -g or a random direction (two scales calibrated to ~5% / ~20% changed tokens), continue with
           common random numbers; arm 0 must reproduce the original block (gate)
  br       MC value labels: (correct, wrong) Day-2 trajectories of mixed prompts, cut after blocks
           2/4/6/9/13, M continuations each
  train    prefix summaries (once), heads C1 (old architecture, MC target) and C2 (prefix head) on one GPU
           while labelling continues on the others; best head -> best.json
  search   early search on dev L4-5 with an oracle MC value (verifier + reference answer) and with the
           best head as selector; fresh final rollout; compute in measured row-blocks vs best-of-N
  confirm  one follow-up chosen by pre-registered rules from the latest pilot (see decide())
  collect  filler: resume the Day-2 collection
"""
from __future__ import annotations

import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

from . import cfgv as V
from . import data as D
from .day1 import _find_gpus, encode, job_key, log, noise_seed

STATE = V.RUN_DIR / "state.json"
STOP = V.RUN_DIR / "STOP"
LOGS = V.RUN_DIR / "logs"


# ------------------------------------------------------------------ small helpers
def jdump(obj, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    json.dump(obj, open(tmp, "w", encoding="utf-8"), indent=1, default=float)
    os.replace(tmp, path)


def jload(path, default=None):
    path = Path(path)
    return json.load(open(path, encoding="utf-8")) if path.exists() else default


def read_jsonl(paths):
    out = {}
    for p in paths:
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                out.setdefault(r["key"], r)
    return out


def recs(d, pattern="gen*.jsonl"):
    d = Path(d)
    return read_jsonl(sorted(d.glob(pattern))) if d.exists() else {}


def grade(d, rew_file, pattern="gen*.jsonl"):
    """Rewards of every record in d (math_verify primary; main thread for its signal timeouts)."""
    from .day2 import reward_of
    have = read_jsonl([rew_file]) if Path(rew_file).exists() else {}
    new = [r for k, r in recs(d, pattern).items() if k not in have]
    if new:
        with open(rew_file, "a", encoding="utf-8") as f:
            for r in new:
                x = reward_of(r["text"], r["gold"])
                x["key"] = r["key"]
                f.write(json.dumps(x, ensure_ascii=False) + "\n")
                have[r["key"]] = x
    return have


def runs_gb():
    tot = 0
    for root, _, files in os.walk(V.RUNS):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot / 1e9


def status(txt):
    V.RUN_DIR.mkdir(parents=True, exist_ok=True)
    st = jload(STATE, {})
    lines = [f"# STATUS {V.RUN_NAME}", "", f"updated {time.strftime('%Y-%m-%d %H:%M:%S')}", "",
             f"clock: {(time.time() - st.get('t0', time.time())) / 3600:.1f} h of {V.HOURS:g} h; disk runs/ {runs_gb():.2f} GB "
             f"(cap {V.MAX_GB:g})", "", txt, "", "| stage | status | hours | note |", "|---|---|---|---|"]
    for s in st.get("stages", []):
        lines.append(f"| {s['name']} | {s['status']} | {s.get('hours', 0):.2f} | {str(s.get('note', ''))[:150]} |")
    (V.RUN_DIR / "STATUS.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    log(txt)


def baseline():
    return jload(V.D2_DIR / "baseline.json")


_GPUS = None


def gpus():
    global _GPUS
    if _GPUS is None:
        _GPUS = _find_gpus()
    return _GPUS


def spawn(kind, spec, gpu_list, per_rank_jobs=None):
    """One worker per GPU. per_rank_jobs: list split round-robin into per-rank job files."""
    LOGS.mkdir(parents=True, exist_ok=True)
    tag = spec.get("tag", kind)
    n = len(gpu_list)
    if per_rank_jobs is not None:
        for r in range(n):
            jdump(per_rank_jobs[r::n], V.RUN_DIR / "jobs" / f"{tag}.r{r}.json")
        spec["jobs"] = str(V.RUN_DIR / "jobs" / (tag + ".r{rank}.json"))
    spec_file = V.RUN_DIR / "jobs" / f"{tag}.spec.json"
    jdump(spec, spec_file)
    procs = []
    for r, g in enumerate(gpu_list):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(LOGS / f"{tag}.rank{r}.log", "a")
        procs.append((subprocess.Popen([sys.executable, "-m", "ebcdlm.vac", "worker", kind, str(spec_file), str(r), str(n)],
                                       cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
    return procs


def wait(procs, poll=None, every=60):
    last = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(5)
        if poll is not None and time.time() - last > every:
            last = time.time()
            try:
                poll()
            except Exception as e:          # noqa: BLE001 - a poll problem must not kill the stage
                log(f"poll failed: {e!r}")
    for _, lf in procs:
        lf.close()
    return [p.returncode for p, _ in procs]


def _math_rows():
    return {r["uid"]: r for r in D.load("math_train12k")}


# ------------------------------------------------------------------ workers
def _job_ids(tok, jobs, add_bos):
    cache = {}
    for j in jobs:
        if j["uid"] not in cache:
            cache[j["uid"]] = encode(tok, j["user"], add_bos)
        j["n_prompt"] = len(cache[j["uid"]])
        j["ids"] = cache[j["uid"]] + list(j.get("prefix", []))


class _Writer:
    def __init__(self, path, decode):
        self.path, self.decode, self.buf, self.n = Path(path), decode, [], 0
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def rec(self, job, tokens, finished, blocks):
        r = dict(job.get("meta", {}))
        r.update(key=job["key"], uid=job["uid"], gold=job["gold"], n_tok=len(tokens), blocks=blocks, finished=finished,
                 text=self.decode(list(job.get("prefix", [])) + list(tokens)))
        if job.get("keep"):
            r["tokens"] = list(tokens)
        self.buf.append(r)
        if len(self.buf) >= 16:
            self.flush()

    def emit(self, o):
        self.rec(o["job"], o["tokens"], o["finished"], o["blocks"])

    def flush(self):
        if self.buf:
            with open(self.path, "a", encoding="utf-8") as f:
                for r in self.buf:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
            self.n += len(self.buf)
            self.buf = []


def _stopper(spec):
    deadline = spec.get("deadline", 1e18)
    files = [Path(p) for p in spec.get("stop_files", [])] + [STOP]
    return lambda: time.time() > deadline or any(p.exists() for p in files)


def _tap_for(model, scorer):
    from .guide import LayerTap
    if scorer is None or not scorer.needs_prefix:
        return None
    li = "final" if scorer.layer == "final" else int(scorer.layer[1:]) - 1
    return LayerTap(model, [li])


def worker(kind, spec_file, rank, world):
    from .sigma import BlockSampler, load_model
    from .stream import StreamSampler
    spec = jload(spec_file)
    model, tok = load_model(V.MODEL_PATH, V.DEVICE)
    dev = model.diffusion_head.weight.device
    jobs = jload(spec["jobs"].format(rank=rank)) if "jobs" in spec else []
    _job_ids(tok, jobs, spec["add_bos"])
    out = Path(spec["out"])
    scorer = None
    if spec.get("head"):
        from .vhead import Scorer
        scorer = Scorer(spec["head"], dev)
    stop = _stopper(spec)
    kw = dict(steps=V.STEPS, block=V.BLOCK, sampler=V.SAMPLER, schedule=V.SCHEDULE, guidance=spec["w"],
              score_temp=spec["tau"], slots=spec.get("slots", V.SLOTS), refill=True, check_finite=True, seed=rank)
    log(f"[{kind} rank {rank}] {len(jobs)} jobs")
    if kind == "gen":
        w = _Writer(out / f"gen{rank}.jsonl", None)
        if spec.get("guided"):
            from .guide import GuidedStreamSampler
            smp = GuidedStreamSampler(model, tok, scorer=scorer, alpha=spec["alpha"], t_star=spec["t_star"],
                                      blocks=spec["blocks"], tap=_tap_for(model, scorer), **kw)
        else:
            smp = StreamSampler(model, tok, **kw)
        w.decode = smp.decode
        smp.run(jobs, w.emit, stop=stop)
        w.flush()
        log(f"[gen rank {rank}] {w.n} written, {dict(smp.stats)}")
        return
    bs = BlockSampler(model, tok, steps=V.STEPS, block=V.BLOCK, sampler=V.SAMPLER, schedule=V.SCHEDULE)
    tap = _tap_for(model, scorer)
    if kind == "score":
        from .guide import score_prefixes
        res = {}
        for i in range(0, len(jobs), 8):
            b = jobs[i:i + 8]
            rows = [{"ids": j["ids"], "n_prompt": j["n_prompt"], "seed": j["seed"], "blk": j["blk"], "rseed": 0} for j in b]
            for j, s in zip(b, score_prefixes(bs, scorer, rows, spec["t_star"], tap=tap, w=spec["w"], tau=spec["tau"])):
                res[j["key"]] = s
        jdump(res, out / f"score{rank}.json")
        return
    if kind in ("calib", "pilot"):
        from .guide import arm_label, restore_block, shift_seed
        arms = [tuple(a) for a in spec["arms"]]
        eos = set(bs.eos_set)
        bw = _Writer(out / f"blocks{rank}.jsonl", bs.decode)
        cont = []
        gw = _Writer(out / f"gen{rank}.jsonl", bs.decode)
        labels = [arm_label(k_, a_) for k_, a_ in arms]
        for i in range(0, len(jobs), 4):
            if stop():
                break
            b = jobs[i:i + 4]
            fresh = [j for j in b if not all(l in j.get("stored", {}) for l in labels)]
            res = {}
            if fresh:
                rows = [{"ids": j["ids"], "n_prompt": j["n_prompt"], "seed": j["seed"], "blk": j["blk"], "rseed": j["item"]}
                        for j in fresh]
                for j, r in zip(fresh, restore_block(bs, scorer, rows, spec["t_star"], arms, tap=tap, w=spec["w"], tau=spec["tau"],
                                                     state_features=spec.get("state_features", False))):
                    res[j["item"]] = r
            for j in b:
                r = res.get(j["item"])
                stored = j.get("stored", {})
                toks = [stored[l] if l in stored else r["tokens"][q] for q, l in enumerate(labels)]
                t0 = toks[0]
                for (kind_, a), lab, t in zip(arms, labels, toks):
                    cut = next((q for q, x in enumerate(t) if x in eos), None)
                    if lab not in stored:          # a resumed item keeps the blocks of its first run
                        bw.buf.append({"key": f"{j['item']}|{lab}", "item": j["item"], "arm": lab, "alpha": a, "tokens": t,
                                       "agree0": float(np.mean([x == y for x, y in zip(t, t0)])),
                                       "agree_orig": (float(np.mean([x == y for x, y in zip(t, j["orig_block"])]))
                                                      if j.get("orig_block") else None),
                                       **({"features": r["features"]} if lab == "0" and "features" in r else {}),
                                       "eos": cut is not None, "logit": r["logit"], "xnorm": r["xnorm"], "gnorm": r["gnorm"]})
                    if kind != "pilot":
                        continue
                    for m in range(spec["M"]):
                        meta = {"item": j["item"], "arm": lab, "m": m, "blk": j["blk"], "uid": j["uid"]}
                        key = f"{spec['tag']}|{j['item']}|{lab}|m{m}"
                        if key in set(j.get("done", [])):
                            continue
                        if cut is not None:
                            gw.rec({"key": key, "uid": j["uid"], "gold": j["gold"], "prefix": j["prefix"], "meta": meta},
                                   t[:cut + 1], True, 1)
                            continue
                        seed = shift_seed(j["seed"], j["blk"] + 1) if m == 0 else noise_seed(f"{j['traj']}|pil", m)
                        cont.append({"key": key, "uid": j["uid"], "gold": j["gold"], "user": j["user"],
                                     "prefix": list(j["prefix"]) + list(t), "seed": seed,
                                     "maxtok": max(V.BLOCK, V.CAP - V.BLOCK * (j["blk"] + 1)), "meta": meta})
            bw.flush()
        bw.flush()
        gw.flush()
        if kind == "pilot" and cont:
            _job_ids(tok, cont, spec["add_bos"])
            smp = StreamSampler(model, tok, **kw)
            gw.decode = smp.decode
            smp.run(cont, gw.emit, stop=stop)
            gw.flush()
        log(f"[{kind} rank {rank}] done")
        return
    raise SystemExit(f"unknown worker {kind}")


def gen_stage(tag, jobs, base, deadline, gpu_list, out, poll_extra=None, stop_files=(), **extra):
    """Generate every job not yet in out/gen*.jsonl, until the deadline. Returns the stop reason."""
    out = Path(out)
    have = set(recs(out))
    todo = [j for j in jobs if j["key"] not in have]
    if not todo:
        return "complete"
    spec = dict(tag=tag, out=str(out), w=base["w"], tau=base["tau"], add_bos=base["add_bos"], deadline=deadline,
                stop_files=[str(p) for p in stop_files], **extra)
    t0 = time.time()

    def poll():
        done = len(recs(out))
        status(f"{tag}: {done}/{len(jobs)} generations, {(time.time() - t0) / 3600:.2f} h, "
               f"{(deadline - time.time()) / 3600:.1f} h left")
        if poll_extra:
            poll_extra()
        if runs_gb() > V.MAX_GB:
            (V.RUN_DIR / "DISKFULL").touch()

    for attempt in range(2):
        codes = wait(spawn("gen", spec, gpu_list, todo), poll, every=60)
        have = set(recs(out))
        todo = [j for j in jobs if j["key"] not in have]
        if not todo:
            return "complete"
        if time.time() > deadline or STOP.exists() or any(Path(p).exists() for p in stop_files):
            return "deadline/stop"
        log(f"{tag}: workers exited {codes}, {len(todo)} left" + (" -> retry" if attempt == 0 else ""))
    raise RuntimeError(f"{tag}: workers failed twice; see {LOGS}")


# ------------------------------------------------------------------ Day-2 trajectories
_D2 = None


def d2_traj():
    """Graded Day-2 trajectories of the Day-2 config: key -> record (+ reward)."""
    global _D2
    if _D2 is None:
        from .day2 import expected_keys
        from .head import _gens, _rewards
        want = expected_keys(baseline())
        rew = _rewards(V.D2_DIR)
        _D2 = {k: dict(g, reward=rew[k]["reward"]) for k, g in _gens(V.D2_DIR).items() if k in want and k in rew}
    return _D2


def is_val(uid):
    from . import cfg2 as C2
    return (zlib.crc32(f"{C2.SEED}|{uid}".encode()) % 10000) < C2.VAL_FRAC * 10000


def mixed_prompts():
    by = {}
    for k, g in d2_traj().items():
        by.setdefault(g["uid"], []).append(k)
    from . import cfg2 as C2
    out = {u: ks for u, ks in by.items() if len(ks) >= C2.K and 0 < sum(d2_traj()[k]["reward"] for k in ks) < len(ks)}
    order = sorted(out)
    random.Random(V.SEED).shuffle(order)
    order.sort(key=lambda u: not is_val(u))            # held-out prompts first
    return out, order


# ------------------------------------------------------------------ stage: pilot
def _item(n, u, k, g, b, rows):
    return {"item": n, "uid": u, "traj": k, "blk": b, "seed": g["seed"] if "seed" in g else noise_seed(u, g["sample"]),
            "prefix": g["tokens"][:V.BLOCK * b], "orig_block": g["tokens"][V.BLOCK * b:V.BLOCK * (b + 1)],
            "orig_reward": g["reward"], "orig_text": g["text"], "gold": g["gold"], "user": D.user_text(rows[u]),
            "val": is_val(u), "key": f"item{n}"}


def pilot_items():
    """The fixed pilot panel (same prefixes for every head): mixed Day-2 prompts, held-out ones first."""
    p = V.RUN_DIR / "pilot_items.json"
    if p.exists():
        return jload(p)
    gens = d2_traj()
    mixed, order = mixed_prompts()
    rows = _math_rows()
    items = []
    for b in V.PILOT_BLOCKS:
        n = 0
        for u in order:
            ks = sorted(k for k in mixed[u] if gens[k]["blocks"] > b + 1)
            if not ks:
                continue
            k = random.Random(f"{u}|{b}").choice(ks)
            items.append(_item(len(items), u, k, gens[k], b, rows))
            n += 1
            if n >= V.PILOT_N:
                break
    jdump(items, p)
    return items


def head_spec(arg):
    if arg == "day2b":
        p = V.D2_DIR / "heads" / "b.pt"
        return {"type": "day2b", "name": "day2b", "path": str(p), "round": 0} if p.exists() else None
    return jload(V.RUN_DIR / "best.json")


def pilot_heads(arg):
    """'day2b' -> the Day-2 head; 'new' -> every head trained in the latest round (C1 and C2)."""
    if arg == "day2b":
        h = head_spec("day2b")
        return [h] if h else []
    rnd = jload(STATE, {}).get("last_train_round")
    if not rnd:
        return []
    d = V.RUN_DIR / f"heads_r{rnd}"
    return [{"type": c, "name": f"{c}_r{rnd}", "path": str(d / f"{c}.pt"), "round": rnd}
            for c in ("c1", "c2") if (d / f"{c}.pt").exists()]


def _interp_alpha(calib, target):
    pts = sorted((float(a), float(c)) for a, c in calib.items())
    for (a0, c0), (a1, c1) in zip(pts, pts[1:]):
        if c0 <= target <= c1 and c1 > c0:
            f = (target - c0) / (c1 - c0)
            return float(np.exp(np.log(a0) + f * (np.log(a1) - np.log(a0))))
    return pts[-1][0] if pts[-1][1] < target else pts[0][0]


def calibration(items, deadline):
    """The two scales, calibrated once with a random direction on the pilot panel; shared by every head so
    that heads are compared at the same intervention size."""
    cal = jload(V.RUN_DIR / "calib.json")
    if cal is not None:
        return cal
    base = baseline()
    cdir = V.RUN_DIR / "calib"
    shutil.rmtree(cdir, ignore_errors=True)
    cdir.mkdir(parents=True)
    arms = [["0", 0.0]] + [["rnd", a] for a in V.CALIB_ALPHAS]
    cuse = items[::max(1, len(items) // V.CALIB_N)][:V.CALIB_N]
    codes = wait(spawn("calib", dict(tag="calib", out=str(cdir), w=base["w"], tau=base["tau"], add_bos=base["add_bos"],
                                     arms=arms, t_star=V.PILOT_STEP, head=None, deadline=deadline), gpus()[:1], cuse))
    brs = list(recs(cdir, "blocks*.jsonl").values())
    if any(codes) or not brs:
        raise RuntimeError(f"calibration failed (exit {codes})")
    ch = {}
    for b in brs:
        ch.setdefault(b["alpha"], []).append(1 - b["agree0"])
    curve = {a: float(np.mean(v)) for a, v in ch.items() if a > 0}
    cal = {"curve": curve, "alphas": [_interp_alpha(curve, t) for t in V.CHANGE_TARGETS],
           "repro": float(np.mean([b["agree_orig"] for b in brs if b["arm"] == "0"]))}
    jdump(cal, V.RUN_DIR / "calib.json")
    return cal


def pilot_one(spec, deadline, items, tag):
    """The pilot of one head on `items`. Complete = a continuation for every (item, arm, m); a resumed run
    redoes only the missing ones, on the blocks stored by the first run."""
    from .guide import arm_label, pilot_arms
    base = baseline()
    out = V.RUN_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    cal = calibration(items, deadline)
    arms = [list(a) for a in pilot_arms(cal["alphas"])]
    labels = [arm_label(k, a) for k, a in arms]

    def expected(it):
        return [f"{tag}|{it['item']}|{l}|m{m}" for l in labels for m in range(V.PILOT_M)]

    codes = []
    for attempt in range(3):
        have = set(recs(out))
        blocks = {}
        for b in recs(out, "blocks*.jsonl").values():
            if "tokens" in b:
                blocks.setdefault(b["item"], {})[b["arm"]] = b["tokens"]
        todo = [dict(it, done=[k for k in expected(it) if k in have], stored=blocks.get(it["item"], {}))
                for it in items if not all(k in have for k in expected(it))]
        if not todo or time.time() > deadline or STOP.exists():
            break
        status(f"{tag}: {len(todo)} of {len(items)} prefixes to do, scales {[round(a, 3) for a in cal['alphas']]}")
        codes = wait(spawn("pilot", dict(tag=tag, out=str(out), w=base["w"], tau=base["tau"], add_bos=base["add_bos"],
                                         arms=arms, t_star=V.PILOT_STEP, head=spec, M=V.PILOT_M, deadline=deadline),
                           gpus(), todo), lambda: status(f"{tag}: {len(recs(out))} continuations"), every=120)
        if any(codes):
            log(f"{tag}: workers exited {codes}")
    have = set(recs(out))
    complete = all(k in have for it in items for k in expected(it))
    if not complete and any(codes) and time.time() < deadline and not STOP.exists():
        raise RuntimeError(f"{tag}: pilot workers failed (exit {codes}); see {LOGS}")
    res = analyse(tag, spec, cal, items)
    st = jload(STATE, {})
    st.setdefault("pilots", {})[spec["path"]] = {"tag": tag, "complete": complete}
    st.setdefault("last_pilot", {})[spec["path"]] = tag
    st.setdefault("pilot_order", []).append(spec["path"])
    jdump(st, STATE)
    c = res["contrasts"]
    return (f"{spec['name']}: {res['items']} complete prefixes ({res['prompts']} prompts){'' if complete else ', INCOMPLETE'}; "
            f"repro {res['repro_token_agree']:.3f}; " +
            "; ".join(f"a={s}: +g-0 {v['+g-0']['mean']:+.3f} [{v['+g-0']['lo']:+.3f},{v['+g-0']['hi']:+.3f}]" for s, v in c.items()))


def stage_pilot(arg, deadline, short):
    heads = pilot_heads(arg)
    done = jload(STATE, {}).get("pilots", {})
    todo = [h for h in heads if h["path"] not in done]
    if not todo:
        return f"skipped: no new head to pilot ({[h['name'] for h in heads]})"
    items = pilot_items()
    n = V.PILOT_N_SHORT if short else V.PILOT_N
    by_b = {}
    for it in items:
        by_b.setdefault(it["blk"], []).append(it)
    use = [it for b in sorted(by_b) for it in by_b[b][:n]]
    notes = []
    for k, h in enumerate(todo):
        dl = time.time() + (deadline - time.time()) / (len(todo) - k)       # equal shares of the slot
        try:
            notes.append(pilot_one(h, dl, use, f"pilot_{h['name']}"))
        except Exception as e:              # noqa: BLE001 - the next head still gets its pilot
            notes.append(f"{h['name']}: FAILED {e!r}")
            log(traceback.format_exc())
    if all("FAILED" in x for x in notes):
        raise RuntimeError(" || ".join(notes))
    return " || ".join(notes)


def analyse(tag, spec, cal, items):
    from .guide import analyse_pilot
    out = V.RUN_DIR / tag
    rew = grade(out, out / "rewards.jsonl")
    res = analyse_pilot(items, list(recs(out, "blocks*.jsonl").values()), recs(out), rew, cal["alphas"], V.PILOT_M, V.N_BOOT)
    res.update(head=spec, calib=cal, tag=tag)
    jdump(res, out / "result.json")
    return res


# ------------------------------------------------------------------ stage: br (MC value labels)
def br_jobs():
    p = V.RUN_DIR / "br_items.json"
    items = jload(p)
    if items is None:
        gens = d2_traj()
        mixed, order = mixed_prompts()
        if V.BR_PROMPTS:
            order = order[:V.BR_PROMPTS]
        items = []
        for rd in range(V.BR_ROUNDS):
            for u in order:
                rng = random.Random(f"{u}|{rd}")
                pos = sorted(k for k in mixed[u] if gens[k]["reward"] == 1)
                neg = sorted(k for k in mixed[u] if gens[k]["reward"] == 0)
                if len(pos) <= rd or len(neg) <= rd:
                    continue
                rng.shuffle(pos)
                rng.shuffle(neg)
                for lab, k in ((1, pos[rd]), (0, neg[rd])):
                    for b in V.BR_BLOCKS:
                        if gens[k]["blocks"] > b:
                            items.append({"traj": k, "blk": b, "uid": u, "round": rd, "label": lab, "val": is_val(u)})
        jdump(items, p)
    gens = d2_traj()
    rows = _math_rows()
    jobs = []
    for it in items:
        g = gens[it["traj"]]
        for m in range(V.BR_M):
            jobs.append({"key": f"vb|{it['traj']}|b{it['blk']}|m{m}", "uid": it["uid"], "gold": g["gold"],
                         "user": D.user_text(rows[it["uid"]]), "prefix": g["tokens"][:V.BLOCK * it["blk"]],
                         "seed": noise_seed(f"{it['traj']}|vb{it['blk']}", m),
                         "maxtok": max(V.BLOCK, V.CAP - V.BLOCK * it["blk"]), "meta": dict(it, m=m)})
    return jobs


def stage_br(deadline, gpu_list=None, stop_files=(), main_thread=True):
    """main_thread=False (labelling next to a training run): no grading here, math_verify's timeouts are
    signal based and only work in the main thread; the caller grades afterwards."""
    if (V.RUN_DIR / "DISKFULL").exists():
        return "skipped: disk cap"
    out = V.RUN_DIR / "br"
    last = {"t": time.time()}

    def extra():
        if main_thread and time.time() - last["t"] > 60 * V.REPORT_EVERY_MIN:
            last["t"] = time.time()
            grade(out, V.RUN_DIR / "br_rewards.jsonl")
            write_report()

    jobs = br_jobs()
    r = gen_stage("br", jobs, baseline(), deadline, gpu_list or gpus(), out, poll_extra=extra,
                  stop_files=tuple(stop_files) + (V.RUN_DIR / "DISKFULL",))
    if main_thread:
        grade(out, V.RUN_DIR / "br_rewards.jsonl")
    return f"{r}: {len(recs(out))}/{len(jobs)} continuations"


# ------------------------------------------------------------------ stage: train
def stage_train(rnd, deadline):
    gl = gpus()
    stop_file = V.RUN_DIR / f"train{rnd}.done"
    if stop_file.exists():
        stop_file.unlink()
    br_procs = None
    if len(gl) > 1 and not (V.RUN_DIR / "DISKFULL").exists():
        import threading
        br_procs = threading.Thread(target=lambda: _safe(stage_br, deadline, gl[1:], (stop_file,), False), daemon=True)
        br_procs.start()
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gl[0]))
    lf = open(LOGS / f"train{rnd}.log", "a")
    note = []
    try:
        if not (V.RUN_DIR / "summ.npz").exists():
            base = baseline()
            rows = _math_rows()
            trajs = [{"key": k, "uid": g["uid"], "user": D.user_text(rows[g["uid"]]), "tokens": g["tokens"]}
                     for k, g in sorted(d2_traj().items())]
            if V.SUMM_MAX_TRAJ:
                trajs = trajs[:V.SUMM_MAX_TRAJ]
            jdump(trajs, V.RUN_DIR / "jobs" / "summ_trajs.json")
            jdump({"trajs": str(V.RUN_DIR / "jobs" / "summ_trajs.json"), "add_bos": base["add_bos"],
                   "pca": str(V.RUN_DIR / "summ_pca.pt"), "out": str(V.RUN_DIR / "summ.npz")}, V.RUN_DIR / "jobs" / "summ.spec.json")
            status(f"train {rnd}: prefix summaries of {len(trajs)} trajectories on GPU {gl[0]}")
            p = subprocess.run([sys.executable, "-m", "ebcdlm.vhead", "summ", str(V.RUN_DIR / "jobs" / "summ.spec.json")],
                               cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
                               timeout=max(600, deadline - time.time() + 3600))
            note.append(f"summaries exit {p.returncode}")
        # MC labels collected so far
        grade(V.RUN_DIR / "br", V.RUN_DIR / "br_rewards.jsonl")
        status(f"train {rnd}: heads C1 / C2 on GPU {gl[0]}")
        p = subprocess.run([sys.executable, "-m", "ebcdlm.vhead", "train", str(rnd)], cwd=str(V.ROOT), env=env,
                           stdout=lf, stderr=subprocess.STDOUT, timeout=max(1800, deadline - time.time() + 3 * 3600))
        note.append(f"train exit {p.returncode}")
        if p.returncode != 0:
            raise RuntimeError(f"head training failed: {note}; see {LOGS / f'train{rnd}.log'}")
    finally:
        lf.close()
        stop_file.touch()                     # labelling on the other GPUs ends with the training
        if br_procs is not None:
            br_procs.join()
        grade(V.RUN_DIR / "br", V.RUN_DIR / "br_rewards.jsonl")
    st = jload(STATE, {})
    st["last_train_round"] = rnd
    jdump(st, STATE)
    best = jload(V.RUN_DIR / "best.json", {})
    return f"{'; '.join(note)}; best {best.get('name')} (round {best.get('round')}), metric {best.get('metric', float('nan')):.3f}, gate {best.get('gate')}"


def _safe(fn, *a):
    try:
        return fn(*a)
    except Exception as e:                  # noqa: BLE001
        log(f"{fn.__name__} failed: {e!r}")


# ------------------------------------------------------------------ stage: search
def _answer(pred):
    from .grading import strip_string
    return strip_string(pred) if pred else None


def _base_samples(prompts, base, deadline, tag):
    """BASE_K baseline samples per prompt (Day-1 generations where they exist, generated otherwise)."""
    from . import cfg2 as C2
    d1 = {}
    for f in sorted((C2.D1_DIR / "gen").glob("*.jsonl")):
        for line in open(f, encoding="utf-8"):
            try:
                r = json.loads(line)
                d1.setdefault(r["key"], r)
            except json.JSONDecodeError:
                pass
    out = V.RUN_DIR / tag / "base"
    out.mkdir(parents=True, exist_ok=True)
    jobs, have = [], {}
    for r in prompts:
        for s in range(V.BASE_K):
            k = job_key(r["uid"], s, base["w"], base["tau"], V.CAP)
            if k in d1:
                have[k] = {"key": k, "uid": r["uid"], "gold": r["gold"], "text": d1[k]["text"],
                           "blocks": d1[k].get("blocks", 1), "n_tok": d1[k].get("n_tok"), "s": s, "from": "day1"}
            else:
                jobs.append({"key": k, "uid": r["uid"], "gold": r["gold"], "user": D.user_text(r), "prefix": [],
                             "seed": noise_seed(r["uid"], s), "maxtok": V.CAP, "meta": {"s": s}})
    if have and not (out / "gen_day1.jsonl").exists():
        with open(out / "gen_day1.jsonl", "w", encoding="utf-8") as f:
            for r in have.values():
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    gen_stage(f"{tag}_base", jobs, base, deadline, gpus(), out)
    return recs(out), grade(out, out / "rewards.jsonl")


def _rewards_of(texts):
    from .day2 import reward_of
    return reward_of(*texts)


def search(tag, prompts, arms, deadline, scorer_spec=None):
    """Early search. arms: subset of {'mc', 'head'}. Writes runs/vac/<tag>/result.json."""
    base = baseline()
    root = V.RUN_DIR / tag
    root.mkdir(parents=True, exist_ok=True)
    state = jload(root / "state.json", {"prompts": {}})
    for bi in range(0, len(prompts), V.SEARCH_BATCH):
        if time.time() > deadline or STOP.exists():
            break
        batch = [r for r in prompts[bi:bi + V.SEARCH_BATCH] if r["uid"] not in state["prompts"]]
        if not batch:
            continue
        cur = {(r["uid"], a): {"prefix": [], "done": False, "cost": 0} for r in batch for a in arms}
        byu = {r["uid"]: r for r in batch}
        for pi, p in enumerate(V.SEARCH_POINTS):
            wd = root / f"b{bi}_p{pi}"
            # candidates
            jobs = []
            for (u, a), c in cur.items():
                if c["done"]:
                    continue
                for ci in range(V.SEARCH_N):
                    jobs.append({"key": f"{u}|{a}|p{pi}|c{ci}", "uid": u, "gold": byu[u]["gold"], "user": D.user_text(byu[u]),
                                 "prefix": c["prefix"], "seed": noise_seed(f"{u}|{a}|p{pi}", ci), "keep": True,
                                 "maxtok": V.BLOCK * V.SEARCH_CHUNK, "meta": {"arm": a, "c": ci}})
            gen_stage(f"{tag}_cand", jobs, base, deadline, gpus(), wd / "cand")
            cands = recs(wd / "cand")
            crew = grade(wd / "cand", wd / "cand_rewards.jsonl")
            # MC rollouts for the mc arm
            rj = []
            for j in jobs:
                c = cands.get(j["key"])
                if c is None or j["meta"]["arm"] != "mc" or c["finished"]:
                    continue
                pre = j["prefix"] + c["tokens"]
                for m in range(V.SEARCH_M):
                    rj.append({"key": f"{j['key']}|r{m}", "uid": j["uid"], "gold": j["gold"], "user": j["user"], "prefix": pre,
                               "seed": noise_seed(j["key"], 1 + m), "maxtok": max(V.BLOCK, V.CAP - len(pre)),
                               "meta": {"cand": j["key"]}})
            if rj:
                gen_stage(f"{tag}_roll", rj, base, deadline, gpus(), wd / "roll")
            rolls = recs(wd / "roll")
            rrew = grade(wd / "roll", wd / "roll_rewards.jsonl") if rj else {}
            # head scores
            hs = {}
            if "head" in arms and scorer_spec is not None:
                sj = []
                for j in jobs:
                    c = cands.get(j["key"])
                    if c is None or j["meta"]["arm"] != "head":
                        continue                                  # finished candidates are scored too
                    pre = j["prefix"] + c["tokens"]
                    sj.append({"key": j["key"], "uid": j["uid"], "gold": j["gold"], "user": j["user"], "prefix": pre,
                               "seed": noise_seed(j["key"], 99), "blk": len(pre) // V.BLOCK})
                if sj:
                    sd = wd / "score"
                    sd.mkdir(parents=True, exist_ok=True)
                    wait(spawn("score", dict(tag=f"{tag}_score", out=str(sd), w=base["w"], tau=base["tau"],
                                             add_bos=base["add_bos"], head=scorer_spec, t_star=V.PILOT_STEP), gpus(), sj))
                    for f in sd.glob("score*.json"):
                        hs.update(jload(f))
            # choose
            for (u, a), c in cur.items():
                if c["done"]:
                    continue
                opts = []
                for ci in range(V.SEARCH_N):
                    k = f"{u}|{a}|p{pi}|c{ci}"
                    cr = cands.get(k)
                    if cr is None:
                        continue
                    c["cost"] += cr["blocks"]
                    if a == "head":                              # deployable: only the head, never a reward
                        val = hs.get(k, -1e9)
                        c["cost"] += 1                           # one block to restore the scoring state
                    elif cr["finished"]:
                        val = crew.get(k, {}).get("reward", 0)   # oracle arm: a finished candidate is its own outcome
                    else:
                        rs = [rrew[x]["reward"] for x in (f"{k}|r{m}" for m in range(V.SEARCH_M)) if x in rrew]
                        c["cost"] += sum(rolls[x]["blocks"] for x in (f"{k}|r{m}" for m in range(V.SEARCH_M)) if x in rolls)
                        val = float(np.mean(rs)) if rs else -1
                    opts.append((val, -ci, cr))
                if not opts:
                    c["done"] = True
                    continue
                _, _, best = max(opts, key=lambda o: (o[0], o[1]))
                c["prefix"] = c["prefix"] + best["tokens"]
                if best["finished"]:
                    c["done"], c["final"] = True, best
        # fresh final rollout from the chosen prefix
        fj = []
        for (u, a), c in cur.items():
            if c.get("final") is None and c["prefix"]:
                fj.append({"key": f"{u}|{a}|final", "uid": u, "gold": byu[u]["gold"], "user": D.user_text(byu[u]),
                           "prefix": c["prefix"], "seed": noise_seed(f"{u}|{a}|final", 0),
                           "maxtok": max(V.BLOCK, V.CAP - len(c["prefix"])), "meta": {"arm": a}})
        fd = root / f"b{bi}_final"
        if fj:
            gen_stage(f"{tag}_final", fj, base, deadline, gpus(), fd)
        fin = recs(fd)
        frew = grade(fd, fd / "rewards.jsonl") if fj else {}
        for (u, a), c in cur.items():
            if c.get("final") is not None:
                r = _rewards_of((c["final"]["text"], byu[u]["gold"]))
                text = c["final"]["text"]
            else:
                k = f"{u}|{a}|final"
                if k not in fin:
                    continue
                r, text = frew[k], fin[k]["text"]
                c["cost"] += fin[k]["blocks"]
            state["prompts"].setdefault(u, {})[a] = {"reward": r["reward"], "cost": c["cost"], "text": text[-300:]}
        jdump(state, root / "state.json")
        status(f"{tag}: {len(state['prompts'])}/{len(prompts)} prompts searched")
    return state


def compare_search(tag, prompts, base_recs, base_rew, state, arms):
    """Accuracy of each arm vs pass@1, majority@N and any-correct@N at the arm's measured compute."""
    res = {"arms": {}, "n_prompts": 0}
    by = {}
    for k, r in base_recs.items():
        if k in base_rew:
            by.setdefault(r["uid"], []).append((base_rew[k]["reward"], _answer(base_rew[k].get("pred")), r.get("blocks", 1)))
    done = [r["uid"] for r in prompts if r["uid"] in state["prompts"] and r["uid"] in by and len(by[r["uid"]]) >= 2]
    res["n_prompts"] = len(done)
    if not done:
        return res
    blocks = float(np.mean([b for u in done for _, _, b in by[u]]))
    rng = np.random.default_rng(0)

    def at_n(u, n, how):
        s = by[u]
        n = max(1, min(n, len(s)))
        vals = []
        for _ in range(64):
            pick = [s[i] for i in rng.choice(len(s), n, replace=False)]
            if how == "any":
                vals.append(max(p[0] for p in pick))
            else:
                ans = [p[1] for p in pick if p[1]]
                if not ans:
                    vals.append(0)
                    continue
                top = max(set(ans), key=ans.count)
                vals.append(np.mean([p[0] for p in pick if p[1] == top]))
        return float(np.mean(vals))

    res["pass1"] = float(np.mean([np.mean([p[0] for p in by[u]]) for u in done]))
    res["base_blocks_per_sample"] = blocks
    for a in arms:
        acc = [state["prompts"][u][a]["reward"] for u in done if a in state["prompts"][u]]
        cost = float(np.mean([state["prompts"][u][a]["cost"] for u in done if a in state["prompts"][u]]))
        neq = cost / blocks
        n = int(max(1, min(V.BASE_K, round(neq))))
        res["arms"][a] = {"acc": float(np.mean(acc)), "n": len(acc), "cost_blocks": cost, "n_equiv": neq,
                          "maj_at_n": float(np.mean([at_n(u, n, "maj") for u in done])),
                          "any_at_n": float(np.mean([at_n(u, n, "any") for u in done])), "n_used": n,
                          "diff_vs_pass1": float(np.mean([state["prompts"][u][a]["reward"] - np.mean([p[0] for p in by[u]])
                                                          for u in done if a in state["prompts"][u]]))}
    res["curve"] = {n: {"maj": float(np.mean([at_n(u, n, "maj") for u in done])),
                        "any": float(np.mean([at_n(u, n, "any") for u in done]))}
                    for n in (1, 2, 4, 8, 16) if n <= V.BASE_K}
    jdump(res, V.RUN_DIR / tag / "result.json")
    return res


def stage_search(deadline):
    base = baseline()
    dev = [r for r in D.dev_rows(500) if r["level"] in (4, 5)][:V.SEARCH_PROMPTS]
    best = jload(V.RUN_DIR / "best.json")
    arms = ["mc"] + (["head"] if best else [])
    b_recs, b_rew = _base_samples(dev, base, time.time() + 0.25 * (deadline - time.time()), "search")
    st = search("search", dev, arms, deadline, best)
    res = compare_search("search", dev, b_recs, b_rew, st, arms)
    return "; ".join(f"{a}: acc {v['acc']:.3f} at {v['n_equiv']:.1f} samples, maj@{v['n_used']} {v['maj_at_n']:.3f}"
                     for a, v in res.get("arms", {}).items()) + f" (pass@1 {res.get('pass1', float('nan')):.3f}, {res['n_prompts']} prompts)"


# ------------------------------------------------------------------ stage: confirm (pre-registered rules)
def decide():
    """The follow-up, from the pilot of ONE checkpoint: the selected head if it was piloted, otherwise the
    most recently piloted head (the follow-up then uses that head, never another one's result):
      'broken'  arm 0 does not reproduce the original block (token agreement < REPRO_MIN): no guidance;
                more MC labels instead
      'more'    fewer than RULE_MIN_PROMPTS independent prompts with complete pairs, or undecided
      'guided'  a scale with  CI_lo(+g - 0) > 0  and  mean(+g - rnd) > 0: guidance with that scale on
                MATH-500, paired against unguided samples with the same seeds
      'rerank'  the intervention changes >= RULE_CHANGE_MIN of the tokens at the larger scale but
                CI_hi(+g - 0) < RULE_GAIN_HI at every scale: the head as selector of early candidates on MATH-500
    Returns (action, alpha, head spec, why)."""
    st = jload(STATE, {})
    last = st.get("last_pilot", {})
    best = jload(V.RUN_DIR / "best.json")
    if best and best["path"] in last:
        head, tag, why0 = best, last[best["path"]], f"selected head {best['name']}"
    else:
        order = [p for p in st.get("pilot_order", []) if p in last]
        if not order:
            return "more", None, best or head_spec("day2b"), "no pilot result"
        tag = last[order[-1]]
        r = jload(V.RUN_DIR / tag / "result.json") or {}
        head = r.get("head") or {"path": order[-1], "name": tag}
        why0 = (f"selected head {best['name'] if best else None} has no pilot; using the latest piloted head "
                f"{head.get('name')}")
    res = jload(V.RUN_DIR / tag / "result.json")
    if res is None:
        return "more", None, head, f"{why0}: no result for {tag}"
    if res.get("head", {}).get("path") not in (None, head["path"]):
        return "more", None, head, f"{why0}: result {tag} belongs to another checkpoint"
    if not (res.get("repro_token_agree", 0) >= V.REPRO_MIN):
        return "broken", None, head, f"{why0}: reproduction {res.get('repro_token_agree')}"
    if res.get("prompts", 0) < V.RULE_MIN_PROMPTS:
        return "more", None, head, f"{why0}: only {res.get('prompts', 0)} prompts with complete pairs"
    good = [(float(s), c["+g-0"]["mean"]) for s, c in res["contrasts"].items()
            if c["+g-0"]["lo"] == c["+g-0"]["lo"] and c["+g-0"]["lo"] > 0 and c["+g-rnd"]["mean"] > 0]
    if good:
        a = max(good, key=lambda x: x[1])[0]
        return "guided", a, head, f"{why0}, pilot {tag}: scale {a:.3g} has CI_lo(+g-0) > 0"
    big = max(float(s) for s in res["contrasts"])
    change = res["arms"].get(f"+g@{big:.3g}", {}).get("change", 0)
    if change >= V.RULE_CHANGE_MIN and all(c["+g-0"]["hi"] < V.RULE_GAIN_HI for c in res["contrasts"].values()):
        return "rerank", None, head, f"{why0}, pilot {tag}: tokens change {change:.3f} but no gain"
    return "more", None, head, f"{why0}, pilot {tag}: undecided"


def stage_confirm(deadline):
    action, alpha, best, why = decide()
    jdump({"action": action, "alpha": alpha, "head": best, "why": why, "forced": V.FORCE_ACTIONS},
          V.RUN_DIR / "confirm" / "decision.json")
    if not V.FORCE_ACTIONS:
        return run_action(action, alpha, best, why, deadline)
    notes = []
    for k, a in enumerate(V.FORCE_ACTIONS):
        if alpha is None:
            cal = jload(V.RUN_DIR / "calib.json")
            alpha = cal["alphas"][0] if cal else 0.1
        dl = time.time() + (deadline - time.time()) / (len(V.FORCE_ACTIONS) - k)
        notes.append(run_action(a, alpha, best, f"forced ({why})", dl))
    return " || ".join(notes)


def run_action(action, alpha, best, why, deadline):
    status(f"confirm: {action} ({why})")
    base = baseline()
    if action == "broken":
        return f"broken: {why}; " + stage_br(deadline)
    if action == "more":
        return f"more: {why}; " + stage_more_pilot(best, deadline)
    m500 = D.load("math500")[:V.CONF_PROMPTS]
    if action == "rerank":
        b_recs, b_rew = _base_samples(m500, base, time.time() + 0.4 * (deadline - time.time()), "confirm_rerank")
        st = search("confirm_rerank", m500, ["head"], deadline, best)
        res = compare_search("confirm_rerank", m500, b_recs, b_rew, st, ["head"])
        return f"rerank: {res.get('arms')}"
    out = V.RUN_DIR / "confirm_guided" / "gen"
    jobs = []
    for r in m500:
        for s in range(V.CONF_SAMPLES):
            for arm in ("base", "guided"):
                jobs.append({"key": f"cf|{r['uid']}|s{s}|{arm}", "uid": r["uid"], "gold": r["gold"], "user": D.user_text(r),
                             "prefix": [], "seed": noise_seed(r["uid"], 1000 + s), "maxtok": V.CAP, "guide": arm == "guided",
                             "meta": {"arm": arm, "s": s}})
    gen_stage("confirm", jobs, base, deadline, gpus(), out, guided=True, head=best, alpha=alpha, t_star=V.PILOT_STEP,
              blocks=V.CONF_BLOCKS)
    rew = grade(out, out / "rewards.jsonl")
    rr = recs(out)
    d, g = [], []
    for r in m500:
        for s in range(V.CONF_SAMPLES):
            a, b = f"cf|{r['uid']}|s{s}|guided", f"cf|{r['uid']}|s{s}|base"
            if a in rew and b in rew:
                d.append(rew[a]["reward"] - rew[b]["reward"])
                g.append(r["uid"])
    from .guide import paired_ci
    ci = paired_ci(d, g, V.N_BOOT)
    acc_b = float(np.mean([rew[k]["reward"] for k in rew if k.endswith("|base")])) if rew else float("nan")
    res = {"alpha": alpha, "head": best, "pairs": len(d), "delta": ci, "acc_base": acc_b,
           "changed_frac": float(np.mean([rr[a]["text"] != rr[b]["text"] for a, b in
                                          ((f"cf|{u}|s{s}|guided", f"cf|{u}|s{s}|base") for u in {x['uid'] for x in m500}
                                           for s in range(V.CONF_SAMPLES)) if a in rr and b in rr] or [0]))}
    jdump(res, V.RUN_DIR / "confirm_guided" / "result.json")
    return f"guided alpha {alpha:.3g}: delta {ci['mean']:+.3f} [{ci['lo']:+.3f}, {ci['hi']:+.3f}] over {len(d)} pairs, base acc {acc_b:.3f}"


def fresh_items(deadline):
    """Pilot items on prompts that no head has seen: training-pool prompts the Day-2 collection has not
    reached yet; one new trajectory each (seed noise_seed(uid, 0)), cut at the pilot blocks."""
    p = V.RUN_DIR / "fresh_items.json"
    if p.exists():
        return jload(p)
    from .day2 import pool_rows
    seen = {g["uid"] for g in d2_traj().values()} | {it["uid"] for it in pilot_items()}
    cand = [r for r in pool_rows() if r["uid"] not in seen][:3 * V.PILOT_N]
    base = baseline()
    out = V.RUN_DIR / "fresh"
    jobs = [{"key": f"fresh|{r['uid']}", "uid": r["uid"], "gold": r["gold"], "user": D.user_text(r), "prefix": [],
             "seed": noise_seed(r["uid"], 0), "maxtok": V.CAP, "keep": True, "meta": {}} for r in cand]
    gen_stage("fresh", jobs, base, time.time() + 0.3 * (deadline - time.time()), gpus(), out)
    rew = grade(out, out / "rewards.jsonl")
    rows = {r["uid"]: r for r in cand}
    items, start = [], 100000
    for b in V.PILOT_BLOCKS:
        n = 0
        for k, g in sorted(recs(out).items()):
            if k not in rew or g["blocks"] <= b + 1:
                continue
            g = dict(g, reward=rew[k]["reward"], seed=noise_seed(g["uid"], 0))
            it = _item(start + len(items), g["uid"], k, g, b, {g["uid"]: rows[g["uid"]]})
            it["val"] = True                       # never seen by any head
            items.append(it)
            n += 1
            if n >= V.PILOT_N:
                break
    jdump(items, p)
    return items


def stage_more_pilot(best, deadline):
    """The pilot of `best` on fresh, never-seen prompts (same calibration and arms)."""
    items = fresh_items(deadline)
    if not items:
        return "no fresh prompts"
    res = pilot_one(best, deadline, items, f"pilot_{best.get('name', 'head')}_more")
    return res


# ------------------------------------------------------------------ stage: collect (filler)
def stage_collect(deadline):
    if (V.RUN_DIR / "DISKFULL").exists() or runs_gb() > V.MAX_GB:
        return "skipped: disk cap"
    hours = (deadline - time.time()) / 3600 - 0.75
    if hours < 0.25:
        return "skipped: no time left"
    snap = sum(f.stat().st_size for f in (V.D2_DIR / "snap").rglob("*") if f.is_file()) / 1e9 if (V.D2_DIR / "snap").exists() else 0.0
    cap = min(5.0, snap + max(0.0, V.MAX_GB - runs_gb() - 0.3))
    env = dict(os.environ, D2_COLLECT_HOURS=f"{hours:.2f}", D2_MAX_SNAP_GB=f"{cap:.2f}")
    lf = open(LOGS / "collect.log", "a")
    p = subprocess.run([sys.executable, "-m", "ebcdlm.day2", "run"], cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
                       timeout=max(900, deadline - time.time() + 1800))
    lf.close()
    if p.returncode != 0:
        raise RuntimeError(f"day2 run exited {p.returncode}; see {LOGS / 'collect.log'}")
    return f"day-2 collection resumed for {hours:.1f} h (see {V.D2_DIR / 'report.md'})"


# ------------------------------------------------------------------ the queue
def _until(h):
    st = jload(STATE)
    return st["t0"] + 3600 * h * V.HOURS / 96.0


def run():
    V.RUN_DIR.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    from .day2 import require_math_verify
    require_math_verify()
    st = jload(STATE)
    if st is None:
        st = {"t0": time.time(), "stages": [], "pilots": {}, "last_pilot": {}}
        jdump(st, STATE)
    jdump(V.as_dict(), V.RUN_DIR / "config.json")
    done_names = {s["name"] for s in st["stages"] if s["status"] in ("ok", "failed", "skipped")}
    seen = {}
    for name, arg, until in V.PLAN:
        seen[name] = seen.get(name, 0) + 1
        sid = f"{name}{'' if seen[name] == 1 else seen[name]}:{arg}"
        if sid in done_names:
            continue
        if STOP.exists():
            status("STOP file: queue stopped")
            break
        deadline = _until(until)
        t0 = time.time()
        rec = {"name": sid, "status": "running", "start": t0}
        st = jload(STATE)
        st["stages"] = [s for s in st["stages"] if s["name"] != sid] + [rec]
        jdump(st, STATE)
        if time.time() >= deadline and name not in ("train",):
            rec.update(status="skipped", note="no time left on its slot")
        else:
            status(f"stage {sid} until {time.strftime('%m-%d %H:%M', time.localtime(deadline))}")
            try:
                if name == "pilot":
                    note = stage_pilot(arg, deadline, short=(arg != "day2b"))
                elif name == "br":
                    note = stage_br(deadline)
                elif name == "train":
                    note = stage_train(int(arg), max(deadline, time.time() + 600))
                elif name == "search":
                    note = stage_search(deadline)
                elif name == "confirm":
                    note = stage_confirm(deadline)
                elif name == "collect":
                    note = "skipped: smoke (would touch the real Day-2 run)" if V.SMOKE else stage_collect(deadline)
                else:
                    note = "unknown stage"
                rec.update(status="skipped" if str(note).startswith("skipped") else "ok", note=note)
            except Exception as e:          # noqa: BLE001 - a failed stage must not stop the queue
                rec.update(status="failed", note=f"{e!r}")
                (LOGS / f"{sid.replace(':', '_')}.traceback.txt").write_text(traceback.format_exc(), encoding="utf-8")
                log(f"stage {sid} FAILED: {e!r}")
        rec["hours"] = (time.time() - t0) / 3600
        st = jload(STATE)
        st["stages"] = [s for s in st["stages"] if s["name"] != sid] + [rec]
        jdump(st, STATE)
        try:
            write_report()
        except Exception as e:              # noqa: BLE001
            log(f"report failed: {e!r}")
            if V.SMOKE:                     # a report bug must fail the smoke run, not the 4-day run
                raise
        status(f"stage {sid}: {rec['status']}")
    try:
        write_report(final=True)
    except Exception as e:                  # noqa: BLE001 - the queue's results are on disk either way
        log(f"final report failed: {e!r}\n{traceback.format_exc()}")
        if V.SMOKE:
            raise
    status("queue finished")
    if V.SMOKE:
        bad = [s["name"] for s in jload(STATE)["stages"] if s["status"] == "failed"]
        if bad:
            raise SystemExit(f"smoke: stages failed: {bad} (see {LOGS})")


# ------------------------------------------------------------------ report
def _f(x, nd=3):
    return "—" if x is None or x != x else f"{x:.{nd}f}"


def _ci(c):
    return "—" if not c or not c.get("n") else f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}] (n={c['n']})"


def write_report(final=False):
    st = jload(STATE, {})
    L = [f"# Vacation queue — {V.RUN_NAME}{' (SMOKE)' if V.SMOKE else ''}",
         f"\ngenerated {time.strftime('%Y-%m-%d %H:%M:%S')}{'' if final else ' (in progress)'}; clock "
         f"{(time.time() - st.get('t0', time.time())) / 3600:.1f} h of {V.HOURS:g}; disk runs/ {runs_gb():.2f} GB\n",
         "## Stages", "", "| stage | status | hours | note |", "|---|---|---|---|"]
    for s in st.get("stages", []):
        L.append(f"| {s['name']} | {s['status']} | {s.get('hours', 0):.2f} | {str(s.get('note', '')).replace('|', '/')[:400]} |")
    # pilots
    L += ["", "## Pilots (intervention at block b, step t*; V = mean reward of the continuations; paired by prefix, "
          "CI resamples prompts)", ""]
    tags = {(v["tag"] if isinstance(v, dict) else v) for v in st.get("pilots", {}).values()}
    for tag in sorted(tags | {p.name for p in V.RUN_DIR.glob("pilot_*_more")}):
        r = jload(V.RUN_DIR / tag / "result.json")
        if not r:
            continue
        L += [f"### {tag} — head {r['head'].get('name')} ({r['head'].get('type')}), {r['items']} prefixes", "",
              f"scales {[round(a, 4) for a in r['calib']['alphas']]} (calibrated to {V.CHANGE_TARGETS} changed tokens with "
              f"a random direction; curve {r['calib']['curve']}); arm 0 reproduces the original block: token agreement "
              f"{_f(r['repro_token_agree'])}, identical {_f(r['repro_identical'])}; arm 0 continuation = original trajectory: "
              f"{_f(r.get('repro_traj_identical'))} (meaningful when VAC_CAP equals the Day-2 cap); original trajectories' reward {_f(r['orig_reward'])}", "",
              "| arm | V | changed tokens |", "|---|---|---|"]
        for a, v in r["arms"].items():
            L.append(f"| {a} | {_f(v['V'])} | {_f(v['change'])} |")
        L += ["", "| scale | +g − 0 | +g − rnd | +g − (−g) | −g − 0 | rnd − 0 |", "|---|---|---|---|---|---|"]
        for s, c in r["contrasts"].items():
            L.append(f"| {s} | {_ci(c['+g-0'])} | {_ci(c['+g-rnd'])} | {_ci(c['+g--g'])} | {_ci(c['-g-0'])} | {_ci(c['rnd-0'])} |")
        L.append("")
    # br
    lab_recs = recs(V.RUN_DIR / "br")
    if lab_recs:
        rew = read_jsonl([V.RUN_DIR / "br_rewards.jsonl"]) if (V.RUN_DIR / "br_rewards.jsonl").exists() else {}
        vals = {}
        for k, r in lab_recs.items():
            if k in rew:
                vals.setdefault((r["traj"], r["blk"], r["label"]), []).append(rew[k]["reward"])
        L += ["## MC value labels", "", f"{len(lab_recs)} continuations, {len(vals)} prefixes graded.", "",
              "| block | prefixes of correct traj. | V correct | prefixes of wrong traj. | V wrong | ΔV |", "|---|---|---|---|---|---|"]
        for b in sorted({k[1] for k in vals}):
            p = [np.mean(v) for (t, bb, lab), v in vals.items() if bb == b and lab == 1]
            n = [np.mean(v) for (t, bb, lab), v in vals.items() if bb == b and lab == 0]
            L.append(f"| {b} | {len(p)} | {_f(np.mean(p) if p else float('nan'))} | {len(n)} | "
                     f"{_f(np.mean(n) if n else float('nan'))} | {_f((np.mean(p) - np.mean(n)) if p and n else float('nan'))} |")
        L.append("")
    # heads
    for rd in (1, 2):
        m = jload(V.RUN_DIR / f"heads_r{rd}" / "metrics.json")
        if not m:
            continue
        L += [f"## Heads, round {rd}", "", f"{m['n']} snapshots, {m['n_mc_labels']} with MC labels, {m['pairs_total']} branching pairs; "
              f"C2 layer {m.get('c2_layer')}.", ""]
        if m.get("layer_sweep"):
            L += ["Layer sweep (prompt-centred ridge on the last committed block's summary): " + ", ".join(
                f"{n}: CV {_f(v['cv'])}, held-out mid {_f(v['val']['mid'][0])}" for n, v in m["layer_sweep"].items()), ""]
        L += ["| head | pair AUC (held-out pairs) | oracle, same pairs | pairs | within, blocks 3–27 [CI] | corr with V |",
              "|---|---|---|---|---|---|"]
        for n, h in m["heads"].items():
            w = h["within"]["mid"]
            L.append(f"| {n} | {_f(h['pair_auc'])} | {_f(h['oracle'])} | {h['pairs']} | {_f(w[0])} [{_f(w[1])}, {_f(w[2])}] | "
                     f"{_f(h.get('corr_V'))} |")
        b = m.get("best", {})
        L += ["", f"**Selected**: {b.get('name')} (round {b.get('round')}), metric {_f(b.get('metric'))}, gate (≥ {V.GATE_PAIR:g}): "
              f"**{b.get('gate')}**", ""]
    # search / confirm
    for tag, title in (("search", "Early search on dev L4–5 (MC = oracle value: verifier + reference answer)"),
                       ("confirm_rerank", "Confirmation: the head as selector of early candidates (MATH-500)"),
                       ("confirm_guided", "Confirmation: guidance vs unguided, same seeds (MATH-500)")):
        r = jload(V.RUN_DIR / tag / "result.json")
        if not r:
            continue
        L += [f"## {title}", ""]
        if "arms" in r and isinstance(r["arms"], dict) and r.get("n_prompts") is not None:
            L += [f"{r['n_prompts']} prompts; baseline pass@1 {_f(r.get('pass1'))}, {_f(r.get('base_blocks_per_sample'), 1)} blocks per sample; "
                  f"best-of-N curve {r.get('curve')}", "",
                  "| arm | accuracy | Δ vs pass@1 | compute (samples) | majority@N, same compute | any-correct@N |", "|---|---|---|---|---|---|"]
            for a, v in r["arms"].items():
                L.append(f"| {a} | {_f(v['acc'])} | {v['diff_vs_pass1']:+.3f} | {_f(v['n_equiv'], 1)} | {_f(v['maj_at_n'])} (N={v['n_used']}) | {_f(v['any_at_n'])} |")
        else:
            L.append(f"```\n{json.dumps(r, indent=1, default=float)[:3000]}\n```")
        L.append("")
    dec = jload(V.RUN_DIR / "confirm" / "decision.json")
    if dec:
        L += [f"Confirmation decision: **{dec['action']}** — {dec['why']}", ""]
    L += ["## Config", "", "```json", json.dumps(V.as_dict(), indent=1, default=str), "```"]
    (V.RUN_DIR / "report.md").write_text("\n".join(L) + "\n", encoding="utf-8")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    elif cmd == "worker":
        worker(sys.argv[2], sys.argv[3], int(sys.argv[4]), int(sys.argv[5]))
    elif cmd == "report":
        write_report(final=True)
        print(V.RUN_DIR / "report.md")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
