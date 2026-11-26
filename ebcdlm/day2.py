"""Day 2: trajectory collection with state snapshots, rewards, first value-head training.

    python -m ebcdlm.day2 run       the whole pipeline (run_day2.sh calls this)
    python -m ebcdlm.day2 report    rebuild runs/day2/report.md from what exists
    python -m ebcdlm.day2 train     (re)train the value heads on what has been collected so far

Phases (resumable):
  base   read the Day-1 baseline: (w, tau) selected by the grid, BOS choice; refuse a non-final Day 1
  P      probe, one config per GPU: memory stress test at the worst-case context (a cap-length
         straggler), then PROBE_MIN minutes of the Day-1 phase-C jobs on dev levels 4-5 (same keys and
         seeds: outputs are compared with Day 1), throughput, and hidden states for the PCA
  G      collection: training pool (MATH train, levels 4-5, minus the 500 dev ids) x K samples, with
         snapshots, until the pool is done, COLLECT_HOURS pass, or the snapshots reach MAX_SNAP_GB
  R      rewards (math_verify is mandatory; it is the primary grader, the built-in one only fills in
         when math_verify gives no verdict)
  T      value heads: (a) BCE, (b) BCE + within-prompt ranking, (c) as (b) without hidden states
"""
from __future__ import annotations

import json
import os
import random
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

from . import cfg2 as C2
from . import config as C1
from . import data as D
from .day1 import _find_gpus, _sha, encode, job_key, log, noise_seed

GEN = C2.RUN_DIR / "gen"
SNAP = C2.RUN_DIR / "snap"
PROBE = C2.RUN_DIR / "probe"
LOGS = C2.RUN_DIR / "logs"
TIMING = C2.RUN_DIR / "timing"
STOP = C2.RUN_DIR / "STOP"
PROJ = C2.RUN_DIR / "proj.pt"
REWARDS = C2.RUN_DIR / "rewards.jsonl"


def snap_step(uid, blk):
    """The denoising step snapshotted at block `blk` of every sample of prompt `uid` (shared by the
    K samples, so they can be compared at the same (block, step))."""
    return zlib.crc32(f"{uid}|b{blk}".encode()) % C2.STEPS


def reward_of(text, gold):
    from . import grading as G
    g = G.grade("math", text, gold)
    r = g["mv"] if g["mv"] is not None else g["builtin"]
    return {"reward": int(bool(r)), "mv": g["mv"], "builtin": g["builtin"], "boxed": g["boxed"], "pred": g["pred"]}


def require_math_verify():
    from . import grading as G
    if not (G.HAVE_MATH_VERIFY and G.MV_SELFTEST.get("ok")):
        raise SystemExit(f"math_verify is required for Day-2 rewards (import ok={G.HAVE_MATH_VERIFY}, "
                         f"self-test {G.MV_SELFTEST}). run_day2.sh installs it into .pylib/.")


def read_jsonl(files):
    out = []
    for f in files:
        with open(f, encoding="utf-8") as h:
            for line in h:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    pass                                   # a line cut by a kill
    return out


def gen_records(prefix="G"):
    """Collected trajectories of the current config (first record per key wins)."""
    want = expected_keys() if (C2.RUN_DIR / "baseline.json").exists() else None
    out = {}
    for r in read_jsonl(sorted(GEN.glob(f"{prefix}.*.jsonl")) if GEN.exists() else []):
        if want is None or r["key"] in want:
            out.setdefault(r["key"], r)
    return out


def count_lines(files):
    n = 0
    for f in files:
        with open(f, "rb") as h:
            for chunk in iter(lambda: h.read(1 << 22), b""):
                n += chunk.count(b"\n")
    return n


def dir_gb(path):
    tot = 0
    for root, _, files in os.walk(path):
        for f in files:
            try:
                tot += os.path.getsize(os.path.join(root, f))
            except OSError:
                pass
    return tot / 1e9


# ------------------------------------------------------------------ Day-1 baseline
def d1_baseline():
    ck, rep, cfg = C2.D1_DIR / "checks.json", C2.D1_DIR / "report.md", C2.D1_DIR / "config.json"
    if not ck.exists() or not cfg.exists():
        raise SystemExit(f"Day-1 run not found in {C2.D1_DIR} (set D2_D1_RUN)")
    head = rep.read_text(encoding="utf-8").splitlines()[:4] if rep.exists() else ["(in progress)"]
    final = not any("(in progress)" in x for x in head)
    if not final and not C2.D1_FORCE:
        raise SystemExit(f"the Day-1 report {rep} is not final yet (the grid may still change the baseline). "
                         f"Wait for Day 1 to finish, or set D2_D1_FORCE=1.")
    d1cfg = json.load(open(cfg, encoding="utf-8"))
    for k in ("STEPS", "BLOCK", "SAMPLER", "SCHEDULE", "SEED", "ENABLE_THINKING"):
        if d1cfg.get(k) != getattr(C2, k):
            raise SystemExit(f"{k}: Day 1 used {d1cfg.get(k)!r}, Day 2 has {getattr(C2, k)!r}")
    sel = C2.D1_DIR / "selected.json"
    if sel.exists():
        s = json.load(open(sel, encoding="utf-8"))
        best, source = [s["w"], s["tau"]], "selected.json"
    else:
        best, source = d1_reselect(d1cfg), "recomputed with the saved Day-1 config"
    if best is None:
        if not C2.D1_FORCE:
            raise SystemExit(f"Day 1 ({C2.D1_DIR}) has no grid result to select the baseline from. "
                             f"Finish Day 1, or set D2_D1_FORCE=1 to use its default w/tau.")
        best, source = [d1cfg["W0"], d1cfg["TAU0"]], "Day-1 default (D2_D1_FORCE, no grid result)"
    add_bos = json.load(open(ck, encoding="utf-8")).get("add_bos")
    if add_bos is None:
        raise SystemExit(f"{ck} has no BOS choice")
    return {"w": float(best[0]), "tau": float(best[1]), "add_bos": bool(add_bos), "d1_final": final,
            "d1_dir": str(C2.D1_DIR), "source": source}


D1_CHECK = ("GRID_W", "GRID_TAU", "GRID_K", "MAXTOK_DEV", "N_DEV", "W0", "TAU0", "PASSK_K", "SEED")


def d1_env(d1cfg):
    """Environment that reproduces the Day-1 config saved in its config.json."""
    env = {k: v for k, v in os.environ.items() if k not in C1.as_dict()}
    for k, v in d1cfg.items():
        if k in ("ROOT", "RUN_DIR", "RUN_NAME", "PAPER") or v is None or isinstance(v, dict):
            continue
        if isinstance(v, bool):
            v = "1" if v else "0"
        elif isinstance(v, list):
            v = ",".join(repr(x) if isinstance(x, float) else str(x) for x in v)
        else:
            v = str(v)
        if v != "":
            env[k] = v
    env.update(RUN_NAME=C2.D1_NAME, RUNS_DIR=str(C2.D1_DIR.parent))
    return env


def d1_reselect(d1cfg):
    code = ("import json; from ebcdlm import config as C; from ebcdlm.report import select_best; "
            f"print(json.dumps({{'best': select_best(), 'cfg': {{k: getattr(C, k) for k in {list(D1_CHECK)!r}}}}}))")
    p = subprocess.run([sys.executable, "-c", code], cwd=str(C2.ROOT), env=d1_env(d1cfg), capture_output=True, text=True)
    try:
        out = json.loads(p.stdout.strip().splitlines()[-1])
    except Exception:                       # noqa: BLE001
        raise SystemExit(f"could not recompute the Day-1 selection:\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    bad = {k: (d1cfg.get(k), out["cfg"][k]) for k in D1_CHECK if d1cfg.get(k) != out["cfg"][k]}
    if bad:
        raise SystemExit(f"could not reproduce the Day-1 config for the baseline selection: {bad}")
    return out["best"]


# ------------------------------------------------------------------ prompts and jobs
def pool_rows():
    dev = set(json.load(open(D.DATA / "dev_ids.json", encoding="utf-8"))["ids"])
    rows = [r for r in D.load("math_train12k") if r["level"] in C2.POOL_LEVELS and r["uid"] not in dev
            and (r["uid"].startswith("train/") or C2.POOL_TEST)]
    rows.sort(key=lambda r: r["uid"])
    random.Random(C2.SEED + 7).shuffle(rows)
    return rows[:C2.N_PROMPTS] if C2.N_PROMPTS else rows


def make_jobs(rows, samples, base):
    return [{"key": job_key(r["uid"], s, base["w"], base["tau"], C2.MAXTOK), "uid": r["uid"], "sample": s,
             "level": r["level"], "gold": r["gold"], "dataset": r["dataset"], "seed": noise_seed(r["uid"], s),
             "maxtok": C2.MAXTOK, "user": D.user_text(r)} for r in rows for s in samples]


def probe_jobs(base):
    dev = [r for r in D.dev_rows(C1.N_DEV) if r["level"] in (4, 5)]
    jobs = make_jobs(dev, range(C1.PASSK_K), base)
    random.Random(C2.SEED + 11).shuffle(jobs)
    return jobs


# ------------------------------------------------------------------ run identity
# Changing any of these would mix experiments in one run directory (MAXTOK changes the keys, the
# snapshot schedule and the pool change which states and prompts exist). K and D2_PROMPTS_MAX only
# extend the job list, and the loader reads only the keys the current config asks for.
IDENTITY = ("STEPS", "BLOCK", "SAMPLER", "SCHEDULE", "SEED", "ENABLE_THINKING", "PCA_DIM", "MAXTOK",
            "SNAP_BLOCKS", "POOL_LEVELS", "POOL_TEST")


def expected_keys(base=None):
    """Keys of every trajectory the current config asks for (pool x K at the baseline)."""
    base = base or json.load(open(C2.RUN_DIR / "baseline.json", encoding="utf-8"))
    return {j["key"] for j in make_jobs(pool_rows(), range(C2.K), base)}


def fingerprint(base):
    from .day1 import fingerprint as fp1
    f1 = fp1()
    fp = {k: getattr(C2, k) for k in IDENTITY}
    fp.update(w=base["w"], tau=base["tau"], add_bos=base["add_bos"], model_config=f1["model_config"],
              model_weights=f1["model_weights"],
              code=_sha([C2.ROOT / "ebcdlm" / "sigma.py", C2.ROOT / "ebcdlm" / "stream.py"]))
    return json.loads(json.dumps(fp))


def check_identity(base):
    f = C2.RUN_DIR / "fingerprint.json"
    now = fingerprint(base)
    if f.exists():
        old = json.load(open(f, encoding="utf-8"))
        diff = {k: (old.get(k), now.get(k)) for k in set(old) | set(now) if old.get(k) != now.get(k)}
        if diff:
            raise SystemExit(f"{C2.RUN_DIR} was made with different settings/model/code/baseline: {diff}\n"
                             f"Use another D2_RUN or delete {C2.RUN_DIR}.")
    else:
        json.dump(now, open(f, "w", encoding="utf-8"), indent=1)


# ------------------------------------------------------------------ worker
class _Writer:
    """Trajectories -> gen jsonl; their snapshots -> one shard directory per flush (written as
    <name>.tmp and renamed, so a kill never leaves a half shard). The shard is written before the
    jsonl lines: after a kill a shard may have no trajectories (an orphan, ignored by the loader),
    never the other way round."""

    def __init__(self, gen_file, snap_dir, prefix, flush_n, decode):
        self.gen_file, self.snap_dir, self.prefix, self.flush_n, self.decode = gen_file, snap_dir, prefix, flush_n, decode
        self.buf = []
        self.n = 0
        self.counter = 0
        if snap_dir is not None:
            snap_dir.mkdir(parents=True, exist_ok=True)
            for p in snap_dir.glob(f"{prefix}.*"):
                if p.name.endswith(".tmp"):
                    import shutil
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    self.counter = max(self.counter, int(p.name.rsplit(".", 1)[1]) + 1)

    def add(self, o):
        self.buf.append(o)
        if len(self.buf) >= self.flush_n:
            self.flush()

    def flush(self):
        import numpy as np
        if not self.buf:
            return
        shard = None
        snaps = [(o["job"]["key"], s) for o in self.buf for s in o["snaps"]]
        if self.snap_dir is not None and snaps:
            import torch
            shard = f"{self.prefix}.{self.counter:05d}"
            tmp = self.snap_dir / (shard + ".tmp")
            tmp.mkdir(parents=True, exist_ok=True)
            np.save(tmp / "key.npy", np.array([k for k, _ in snaps]))
            np.save(tmp / "blk.npy", np.array([s["blk"] for _, s in snaps], dtype=np.int16))
            np.save(tmp / "step.npy", np.array([s["step"] for _, s in snaps], dtype=np.int16))
            for name in ("h", "z", "xsc", "xg", "eh"):
                if snaps[0][1][name] is not None:
                    np.save(tmp / f"{name}.npy", torch.stack([s[name] for _, s in snaps]).numpy())
            os.replace(tmp, self.snap_dir / shard)
            self.counter += 1
        with open(self.gen_file, "a", encoding="utf-8") as f:
            for o in self.buf:
                j = o["job"]
                rec = {k: j[k] for k in ("key", "uid", "sample", "level", "gold", "dataset", "maxtok")}
                rec.update(tokens=o["tokens"], text=self.decode(o["tokens"]), n_tok=len(o["tokens"]),
                           finished=o["finished"], blocks=o["blocks"], n_snaps=len(o["snaps"]), shard=shard)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            os.fsync(f.fileno())
        self.n += len(self.buf)
        self.buf = []


class _Timer:
    """Per-minute throughput records: elapsed seconds since start, row-blocks, mean live rows, mean context."""

    def __init__(self, path):
        self.path, self.t0 = path, time.time()
        self.acc = {"secs": 0.0, "row_blocks": 0, "blocks": 0, "ctx": 0}
        self.last = time.time()

    def add(self, rows, secs, ctx):
        a = self.acc
        a["secs"] += secs
        a["row_blocks"] += rows
        a["blocks"] += 1
        a["ctx"] += ctx
        if time.time() - self.last > 60:
            self.flush()

    def flush(self):
        a = self.acc
        if a["blocks"]:
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps({"t": time.time() - self.t0, "secs": a["secs"], "row_blocks": a["row_blocks"],
                                    "blocks": a["blocks"], "rows": a["row_blocks"] / a["blocks"],
                                    "ctx": a["ctx"] / a["blocks"]}) + "\n")
        self.acc = {"secs": 0.0, "row_blocks": 0, "blocks": 0, "ctx": 0}
        self.last = time.time()


def worker(spec_file, rank):
    import numpy as np
    import torch
    from .sigma import load_model
    from .stream import StreamSampler
    spec = json.load(open(spec_file, encoding="utf-8"))
    me = spec["ranks"][rank]
    res = {"rank": rank, "mode": me["mode"], "slots": me["slots"]}
    try:
        t0 = time.time()
        model, tok = load_model(C2.MODEL_PATH, C2.DEVICE)
        log(f"[rank {rank}] model loaded in {time.time() - t0:.0f}s")
        proj = torch.load(spec["proj"]) if spec.get("proj") else None
        smp = StreamSampler(model, tok, steps=C2.STEPS, block=C2.BLOCK, sampler=C2.SAMPLER, schedule=C2.SCHEDULE,
                            guidance=spec["w"], score_temp=spec["tau"], slots=me["slots"],
                            refill=me["mode"] == "stream", snap_blocks=spec.get("snap_blocks", []),
                            snap_step=snap_step, proj=proj, hidden_sample=spec.get("hidden_sample", 0),
                            force_oom_once=spec.get("force_oom_once", False), seed=rank, check_finite=True)
        if C2.DEVICE == "cuda":
            res["total_gb"] = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
        if spec.get("stress_ctx"):
            try:
                res["peak_gb"] = smp.stress(me["slots"], spec["stress_ctx"])
                res["stress_ok"] = True
                log(f"[rank {rank}] stress test {me['slots']} rows x {spec['stress_ctx']} ctx: peak {res['peak_gb']:.1f} GB")
            except torch.cuda.OutOfMemoryError:
                res["stress_ok"] = False
                log(f"[rank {rank}] stress test {me['slots']} rows x {spec['stress_ctx']} ctx: OUT OF MEMORY")
                return
        jobs = json.load(open(spec["jobs"], encoding="utf-8"))[rank::len(spec["ranks"])]
        for j in jobs:
            j["ids"] = encode(tok, j["user"], spec["add_bos"])
        res["max_prompt"] = max((len(j["ids"]) for j in jobs), default=0)
        snap_dir = Path(me["snapdir"]) if me.get("snapdir") else None
        writer = _Writer(Path(me["gen"]), snap_dir, me.get("prefix", f"r{rank}"), spec["flush_n"], smp.decode)
        timer = _Timer(Path(me["timing"]))
        deadline = spec["deadline"] if spec.get("deadline") else time.time() + 60 * spec["minutes"]
        stop_file = Path(spec["stop"])

        stop_after = spec.get("stop_after") or 0

        def stop():
            if stop_after and writer.n + len(writer.buf) >= stop_after:
                return True
            return time.time() > deadline or stop_file.exists()

        def emit(o):
            writer.add(o)
            if writer.n and writer.n % 200 == 0 and not writer.buf:
                log(f"[rank {rank}] {writer.n} trajectories, stats {dict(smp.stats)}")

        log(f"[rank {rank}] {len(jobs)} jobs, mode {me['mode']}, slots {me['slots']}")
        t1 = time.time()
        left = smp.run(jobs, emit, stop=stop, on_block=timer.add, hard_stop=spec.get("hard_stop", False))
        writer.flush()
        timer.flush()
        res.update(stats=dict(smp.stats), left=len(left), secs=time.time() - t1, written=writer.n, slots_end=smp.slots)
        if smp.hbuf:
            np.save(me["hidden"], torch.cat(smp.hbuf).numpy())
        smp.close()
        log(f"[rank {rank}] done: {res}")
    except Exception as e:                  # noqa: BLE001
        res["error"] = "".join(traceback.format_exception(type(e), e, e.__traceback__))[-4000:]
        log(f"[rank {rank}] FAILED\n{res['error']}")
        raise
    finally:
        json.dump(res, open(me["result"], "w", encoding="utf-8"), indent=1)


# ------------------------------------------------------------------ orchestration helpers
_GPUS = None


def gpus():
    global _GPUS
    if _GPUS is None:
        _GPUS = _find_gpus()
    return _GPUS


def spawn(phase, spec, n):
    spec_file = C2.RUN_DIR / f"spec_{phase}.json"
    json.dump(spec, open(spec_file, "w", encoding="utf-8"))
    procs = []
    for r, g in enumerate(gpus()[:n]):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(LOGS / f"{phase}.rank{r}.log", "a")
        procs.append((subprocess.Popen([sys.executable, "-m", "ebcdlm.day2", "worker", str(spec_file), str(r)],
                                       cwd=str(C2.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT), lf))
    return procs


def wait(procs, poll=None, every=60):
    last = time.time()
    while any(p.poll() is None for p, _ in procs):
        time.sleep(5)
        if poll is not None and time.time() - last > every:
            last = time.time()
            poll()
    for _, lf in procs:
        lf.close()
    return [p.returncode for p, _ in procs]


def status(txt):
    (C2.RUN_DIR / "STATUS.md").write_text(f"# STATUS {C2.RUN_NAME}\n\nupdated {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n{txt}\n",
                                          encoding="utf-8")
    log(txt.replace("\n", " | "))


def prompt_lengths(rows, add_bos):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(C2.MODEL_PATH, trust_remote_code=True)
    return [len(encode(tok, D.user_text(r), add_bos)) for r in rows]


# ------------------------------------------------------------------ phase P: probe
def rate_of(timing_file, t_from, t_to):
    recs = read_jsonl([timing_file]) if Path(timing_file).exists() else []
    sel = [r for r in recs if t_from <= r["t"] <= t_to + 90] or recs
    secs = sum(r["secs"] for r in sel)
    return (sum(r["row_blocks"] for r in sel) / secs if secs else 0.0), sel


def d1_phase_c():
    """Every Day-1 generation (phase C holds samples 0..15 of the default; phase D those of another
    selected baseline)."""
    out = {}
    for r in read_jsonl(sorted((C2.D1_DIR / "gen").glob("*.jsonl"))):
        out.setdefault(r["key"], r)
    return out


def cluster_ci(diffs, groups, n_boot=2000, seed=0):
    """95% bootstrap CI of the mean of `diffs`, resampling whole prompts (`groups`)."""
    by = {}
    for d, g in zip(diffs, groups):
        by.setdefault(g, []).append(d)
    sums = [(sum(v), len(v)) for v in by.values()]
    rng = random.Random(seed)
    G = len(sums)
    ms = []
    for _ in range(n_boot):
        s = n = 0
        for _ in range(G):
            a, b = sums[rng.randrange(G)]
            s += a
            n += b
        ms.append(s / n)
    ms.sort()
    return ms[int(0.025 * n_boot)], ms[int(0.975 * n_boot) - 1]


def gate_verdict(g, ref=None):
    """True / False, or None when there is not enough paired data to decide."""
    if g.get("n", 0) < C2.GATE_MIN_N or g.get("prompts", 0) < C2.GATE_MIN_PROMPTS:
        return None
    pref_ok = ref is None or ref.get("n", 0) < C2.GATE_MIN_N or g["prefix200"] >= ref["prefix200"] - 0.1
    return bool(pref_ok and g["lo"] >= -C2.GATE_MARGIN)


def gate_vs_day1(probe_recs, d1):
    common = [r for r in probe_recs if r["key"] in d1]
    if not common:
        return {"n": 0, "prompts": 0}
    same = sum(r["text"] == d1[r["key"]]["text"] for r in common)
    pref = sum(r["text"][:200] == d1[r["key"]]["text"][:200] for r in common)
    a = [reward_of(r["text"], r["gold"])["reward"] for r in common]
    b = [reward_of(d1[r["key"]]["text"], r["gold"])["reward"] for r in common]
    diffs = [x - y for x, y in zip(a, b)]
    lo, hi = cluster_ci(diffs, [r["uid"] for r in common])
    return {"n": len(common), "prompts": len({r["uid"] for r in common}),
            "identical": same / len(common), "prefix200": pref / len(common),
            "acc": sum(a) / len(a), "acc_d1": sum(b) / len(b), "diff": sum(diffs) / len(diffs), "lo": lo, "hi": hi}


def run_probe(base):
    if (C2.RUN_DIR / "choice.json").exists() and PROJ.exists():
        log("probe: already done")
        return json.load(open(C2.RUN_DIR / "choice.json", encoding="utf-8"))
    PROBE.mkdir(parents=True, exist_ok=True)
    cfgs = [(m.strip(), int(s)) for m, s in (x.split(":") for x in C2.PROBE_CONFIGS.split(",") if x.strip())]
    n = min(len(gpus()), len(cfgs))
    cfgs = cfgs[:n]
    rows = pool_rows()
    plens = sorted(prompt_lengths(rows + [r for r in D.dev_rows(C1.N_DEV) if r["level"] in (4, 5)], base["add_bos"]))
    maxp = plens[-1]
    stress_ctx = maxp + C2.MAXTOK + C2.BLOCK
    jobs = probe_jobs(base)
    jf = C2.RUN_DIR / "jobs_P.json"
    json.dump(jobs, open(jf, "w", encoding="utf-8"))
    for f in PROBE.glob("*"):
        f.unlink()
    spec = {"jobs": str(jf), "w": base["w"], "tau": base["tau"], "add_bos": base["add_bos"], "snap_blocks": [],
            "hidden_sample": C2.PCA_SAMPLES, "minutes": C2.PROBE_MIN, "hard_stop": True, "stress_ctx": stress_ctx,
            "stop": str(STOP), "flush_n": 16, "force_oom_once": False,
            "ranks": [{"mode": m, "slots": s, "result": str(PROBE / f"res{r}.json"), "gen": str(PROBE / f"gen{r}.jsonl"),
                       "timing": str(PROBE / f"timing{r}.jsonl"), "hidden": str(PROBE / f"hidden{r}.npy")}
                      for r, (m, s) in enumerate(cfgs)]}
    status(f"phase P (probe): {cfgs} on GPUs {gpus()[:n]}, {C2.PROBE_MIN:g} min each, stress context {stress_ctx}")
    t0 = time.time()
    wait(spawn("P", spec, n))
    fit_pca()
    d1 = d1_phase_c()
    out, recs_of = [], {}
    for r, (m, s) in enumerate(cfgs):
        res_f = PROBE / f"res{r}.json"
        res = json.load(open(res_f, encoding="utf-8")) if res_f.exists() else {"error": "no result"}
        rate, _ = rate_of(PROBE / f"timing{r}.jsonl", 60 * C2.PROBE_WARM_MIN, 60 * C2.PROBE_MIN)
        recs = read_jsonl([PROBE / f"gen{r}.jsonl"]) if (PROBE / f"gen{r}.jsonl").exists() else []
        recs_of[r] = recs
        out.append({"rank": r, "mode": m, "slots": s, "rate": rate, "done": len(recs), "stress_ok": res.get("stress_ok"),
                    "peak_gb": res.get("peak_gb"), "total_gb": res.get("total_gb"), "oom": res.get("stats", {}).get("oom", 0),
                    "error": res.get("error"), "gate": gate_vs_day1(recs, d1), "max_prompt": res.get("max_prompt")})
    static = [o for o in out if o["mode"] == "static" and o["stress_ok"] and o["rate"] > 0]
    ref = static[0] if static else None
    # The streaming configs share one code path (they differ only in slots), so their Day-1 comparison
    # is pooled: about 3x the paired data of a single config. Static is judged on its own outputs.
    stream_recs = [x for o in out if o["mode"] == "stream" and not o["error"] for x in recs_of[o["rank"]]]
    pooled = gate_vs_day1(stream_recs, d1)
    pooled_ok = gate_verdict(pooled, ref["gate"] if ref else None)
    for o in out:
        o["gate_ok"] = pooled_ok if o["mode"] == "stream" else gate_verdict(o["gate"])
    # usable = ran without errors/OOM and (outside smoke, where the cap is too short to compare) its
    # outputs reproduce Day 1. A config whose comparison could not be made is NOT usable.
    usable = [o for o in out if o["stress_ok"] and not o["oom"] and not o["error"] and o["rate"] > 0
              and (o["gate_ok"] is True or C2.SMOKE)]
    streams = [o for o in usable if o["mode"] == "stream"]
    statics = [o for o in usable if o["mode"] == "static"]
    best = max(streams, key=lambda o: o["rate"]) if streams else None
    pick, reason = None, "no config passed"
    if best is not None and (C2.SMOKE or not statics or best["rate"] > statics[0]["rate"]):
        pick, reason = best, ("smoke: the streaming config is exercised regardless of speed" if C2.SMOKE else
                              "fastest streaming config that passed the stress test and the Day-1 comparison")
    elif statics:
        pick, reason = statics[0], "static batching: no streaming config passed or was faster"
    choice = {"mode": pick["mode"] if pick else None, "slots": pick["slots"] if pick else None,
              "rate": pick["rate"] if pick else 0, "reason": reason,
              "static_rate": ref["rate"] if ref else None, "stress_ctx": stress_ctx, "configs": out,
              "stream_pooled_gate": dict(pooled, ok=pooled_ok),
              "gate_rule": {"margin": C2.GATE_MARGIN, "min_n": C2.GATE_MIN_N, "min_prompts": C2.GATE_MIN_PROMPTS},
              "prompt_len": {"max": maxp, "p99": plens[int(0.99 * (len(plens) - 1))], "p50": plens[len(plens) // 2]},
              "probe_minutes": (time.time() - t0) / 60}
    if C2.MODE and C2.SLOTS:
        choice.update(mode=C2.MODE, slots=C2.SLOTS, reason="set by D2_MODE / D2_SLOTS (probe overridden)")
    json.dump(choice, open(C2.RUN_DIR / "probe_result.json", "w", encoding="utf-8"), indent=1)
    if choice["mode"] is None:
        from .report2 import write_report
        write_report()
        raise SystemExit("probe: no configuration ran cleanly AND reproduced Day 1 (see report.md section 1 and "
                         f"{PROBE}/). Not starting a long collection with an unvalidated sampler. Override with "
                         "D2_MODE=static D2_SLOTS=64 (or stream) after checking the probe outputs.")
    json.dump(choice, open(C2.RUN_DIR / "choice.json", "w", encoding="utf-8"), indent=1)
    status(f"probe done: {choice['mode']}:{choice['slots']} ({reason})")
    return choice


def fit_pca():
    import numpy as np
    import torch
    xs = [np.load(f).astype(np.float32) for f in sorted(PROBE.glob("hidden*.npy"))]
    if not xs:
        raise SystemExit("probe produced no hidden states for the PCA")
    X = torch.from_numpy(np.concatenate(xs)).double()
    mean = X.mean(0)
    Xc = X - mean
    cov = Xc.T @ Xc / max(1, X.shape[0] - 1)
    ev, vec = torch.linalg.eigh(cov)
    ev, vec = ev.flip(0), vec.flip(1)
    d = min(C2.PCA_DIM, X.shape[1])
    tot = float(ev.clamp(min=0).sum())
    ratios = {k: float(ev[:k].clamp(min=0).sum()) / tot for k in (8, 16, 32, 64, 128, 256, 512) if k <= X.shape[1]}
    torch.save({"mean": mean.float(), "comp": vec[:, :d].float().contiguous(), "var_ratio": ratios, "n": X.shape[0],
                "dim": d, "hidden": X.shape[1]}, PROJ)
    log(f"PCA: {X.shape[0]} hidden vectors, {d} dims keep {ratios.get(d, float('nan')):.3f} of the variance")
    for f in PROBE.glob("hidden*.npy"):
        f.unlink()


# ------------------------------------------------------------------ phase G: collection
def run_collect(base, choice, max_gb, hours, label="G", stop_after=0):
    rows = pool_rows()
    jobs = make_jobs(rows, range(C2.K), base)
    have = set(gen_records().keys())
    todo = [j for j in jobs if j["key"] not in have]
    if not todo:
        log("collection: complete")
        return "complete"
    if STOP.exists():
        STOP.unlink()
    n = len(gpus())
    jf = C2.RUN_DIR / "jobs_G.json"
    json.dump(todo, open(jf, "w", encoding="utf-8"))
    deadline = time.time() + 3600 * hours
    spec = {"jobs": str(jf), "w": base["w"], "tau": base["tau"], "add_bos": base["add_bos"], "proj": str(PROJ),
            "snap_blocks": C2.SNAP_BLOCKS, "deadline": deadline, "stop": str(STOP), "flush_n": C2.FLUSH_N,
            "force_oom_once": C2.FORCE_OOM_ONCE, "stop_after": stop_after,
            "ranks": [{"mode": choice["mode"], "slots": choice["slots"], "result": str(C2.RUN_DIR / f"res_G{r}.json"),
                       "gen": str(GEN / f"G.r{r}.jsonl"), "snapdir": str(SNAP), "prefix": f"G.r{r}",
                       "timing": str(TIMING / f"G.r{r}.jsonl")} for r in range(n)]}
    t0 = time.time()
    reason = None
    gen_files = lambda: sorted(GEN.glob("G.*.jsonl"))          # noqa: E731
    base_done = len(have)
    last_report = time.time()

    def poll():
        nonlocal reason, last_report
        if time.time() - last_report > 60 * C2.REPORT_EVERY_MIN:
            last_report = time.time()
            try:
                from .report2 import write_report
                grade_rewards()
                write_report()
            except Exception as e:      # noqa: BLE001 - a report problem must not stop the collection
                log(f"interim report failed: {e!r}")
        done = count_lines(gen_files())
        gb = dir_gb(SNAP)
        el = time.time() - t0
        new = done - base_done
        eta = el / new * (len(jobs) - done) / 3600 if new > 0 else float("nan")
        status(f"phase {label} (collection): {done}/{len(jobs)} trajectories ({len(rows)} prompts x K={C2.K}), "
               f"+{new} in {el / 3600:.2f} h, ETA {eta:.1f} h, snapshots {gb:.2f} GB / cap {max_gb:g} GB, "
               f"deadline in {(deadline - time.time()) / 3600:.1f} h, {choice['mode']}:{choice['slots']} on {n} GPUs")
        if gb > max_gb and not STOP.exists():
            reason = "disk cap"
            STOP.touch()

    status(f"phase {label}: {len(todo)} of {len(jobs)} trajectories to do, {choice['mode']}:{choice['slots']} on GPUs {gpus()}")
    for attempt in range(2):
        codes = wait(spawn(label, spec, n), poll, every=20 if C2.SMOKE else 60)
        poll()
        keys = set(gen_records())
        left = [j for j in todo if j["key"] not in keys]
        if not left:
            reason = reason or "complete"
            break
        if stop_after:
            reason = "stop_after (smoke test of stop + resume)"
            break
        if reason or STOP.exists() or time.time() > deadline:
            reason = reason or ("deadline" if time.time() > deadline else "STOP file")
            break
        log(f"phase {label}: workers exited {codes} with {len(left)} trajectories left"
            + (" -> retrying once" if attempt == 0 else ""))
        if attempt == 0:
            json.dump(left, open(jf, "w", encoding="utf-8"))
        else:
            reason = "worker failure"
    hist = json.load(open(C2.RUN_DIR / "collect_log.json")) if (C2.RUN_DIR / "collect_log.json").exists() else []
    hist.append({"label": label, "start": t0, "hours": (time.time() - t0) / 3600, "reason": reason,
                 "done": count_lines(gen_files()), "total": len(jobs), "snap_gb": dir_gb(SNAP), "mode": choice["mode"],
                 "slots": choice["slots"], "gpus": n})
    json.dump(hist, open(C2.RUN_DIR / "collect_log.json", "w"), indent=1)
    if reason == "worker failure":
        raise SystemExit(f"collection workers failed; see {LOGS}")
    return reason


# ------------------------------------------------------------------ phase R: rewards
def read_rewards():
    out = {}
    for r in read_jsonl([REWARDS]) if REWARDS.exists() else []:
        out[r["key"]] = r
    return out


def grade_rewards():
    require_math_verify()
    gens, have = gen_records(), read_rewards()
    new = [g for k, g in gens.items() if k not in have]
    t = time.time()
    with open(REWARDS, "a", encoding="utf-8") as f:
        for g in new:
            r = reward_of(g["text"], g["gold"])
            r["key"] = g["key"]
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    if new:
        log(f"rewards: graded {len(new)} trajectories in {time.time() - t:.0f}s")


# ------------------------------------------------------------------ phase T: heads
def run_train():
    try:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpus()[0]))
    except SystemExit:                   # every GPU busy (collection still running): train on the CPU
        log("no free GPU: training the heads on the CPU")
        env = dict(os.environ, DEVICE="cpu")
    lf = open(LOGS / "T.log", "a")
    status("phase T: training value heads (a) BCE, (b) BCE+rank, (c) BCE+rank without hidden states")
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "ebcdlm.head", "train"], cwd=str(C2.ROOT), env=env, stdout=lf,
                       stderr=subprocess.STDOUT)
    lf.close()
    heads = C2.RUN_DIR / "heads"
    mf = heads / "metrics.json"
    missing = [v for v in ("a", "b", "c") if not (heads / f"{v}.pt").exists() or (heads / f"{v}.pt").stat().st_mtime < t0]
    variants = json.load(open(mf, encoding="utf-8")).get("variants", {}) if mf.exists() else {}
    if p.returncode != 0 or missing or set(variants) != {"a", "b", "c"} or mf.stat().st_mtime < t0:
        from .report2 import write_report
        write_report()
        raise SystemExit(f"phase T failed (exit {p.returncode}, heads not written: {missing}, metrics for "
                         f"{sorted(variants)}); see {LOGS / 'T.log'}")
    log(f"phase T: heads a/b/c trained in {(time.time() - t0) / 60:.1f} min")


# ------------------------------------------------------------------ main
def run():
    for d in (C2.RUN_DIR, GEN, SNAP, LOGS, TIMING):
        d.mkdir(parents=True, exist_ok=True)
    require_math_verify()
    base = d1_baseline()
    json.dump(base, open(C2.RUN_DIR / "baseline.json", "w"), indent=1)
    check_identity(base)
    json.dump(C2.as_dict(), open(C2.RUN_DIR / "config.json", "w"), indent=1)
    log(f"run {C2.RUN_NAME}: baseline w={base['w']:g} tau={base['tau']:g} bos={base['add_bos']} "
        f"(Day 1 final: {base['d1_final']})")
    from .report2 import write_report
    choice = run_probe(base)
    write_report()
    if C2.SMOKE:                         # exercise a graceful stop (live rows finish) and the resume after it
        run_collect(base, choice, max_gb=C2.MAX_SNAP_GB, hours=C2.COLLECT_HOURS, label="G-stoptest", stop_after=2)
    reason = run_collect(base, choice, max_gb=C2.MAX_SNAP_GB, hours=C2.COLLECT_HOURS)
    grade_rewards()
    write_report()
    if C2.SMOKE:
        from .head import scan
        sc = scan(C2.RUN_DIR)
        if sc["dup"] or sc["missing_shards"]:
            raise SystemExit(f"smoke: shard inconsistency {sc}")
    if C2.TRAIN:
        run_train()
    write_report(final=True)
    log(f"DONE ({reason}). report: {C2.RUN_DIR / 'report.md'}")


def main():
    cmd = sys.argv[1] if len(sys.argv) > 1 else "run"
    if cmd == "run":
        run()
    elif cmd == "worker":
        worker(sys.argv[2], int(sys.argv[3]))
    elif cmd == "report":
        from .report2 import write_report
        grade_rewards()
        write_report(final=True)
        print(C2.RUN_DIR / "report.md")
    elif cmd == "train":
        grade_rewards()
        run_train()
        from .report2 import write_report
        write_report(final=True)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()
