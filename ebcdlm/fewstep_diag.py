"""10-15 Minute Few-Step Curve + Partial Re-Noising Diagnostic on MATH-500, MBPP & HumanEval.

Tests the core hypothesis for Few-Step Adaptive Partial Re-Noising on 100% frozen Sigma-3B:
  1. Speed-quality curve: DDIM-6, DDIM-8, DDIM-12, DDIM-16, DDIM-32 (paired seed-0).
  2. Partial re-noising on top of DDIM-8 (i_start=4) and DDIM-12 (i_start=6),
     comparing continuous m in [0, 1] vs binary m in {0, 1} against compute-matched DDIM-12/16.

Writes concise report to runs/fewstep_diag/{report.md,results.json} (< 5 MB total).

Usage:
    bash run_fewstep_diag.sh --smoke
    bash run_fewstep_diag.sh
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import cfgv as V
from . import data as D
from .code_data import code_user_text, ensure_datasets, load_code_dataset, sample_code_rows
from .code_diag import HeuristicRenoiseEngine
from .code_eval import grade_batch
from .day1 import _find_gpus, encode, log, noise_seed
from .day2 import require_math_verify, reward_of
from .guide import paired_ci
from .sigma import build_prompt, load_model
from .step1 import dir_mb, jdump


def build_fewstep_configs(smoke: bool = False) -> list[dict]:
    """Ordered configs: DDIM speed-quality curve + partial re-noising over steps=8 and 12."""
    cfgs = [
        {"name": "ddim_6", "steps": 6, "i_start": None, "binary": False, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_6"},
        {"name": "ddim_8", "steps": 8, "i_start": None, "binary": False, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_8"},
        {"name": "ddim_12", "steps": 12, "i_start": None, "binary": False, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_12"},
        {"name": "ddim_16", "steps": 16, "i_start": None, "binary": False, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_16"},
        {"name": "ddim_32", "steps": 32, "i_start": None, "binary": False, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_32"},
        {"name": "s8_renoise_cont", "steps": 8, "i_start": 4, "binary": False, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_8"},
        {"name": "s8_renoise_bin", "steps": 8, "i_start": 4, "binary": True, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_8"},
        {"name": "s12_renoise_cont", "steps": 12, "i_start": 6, "binary": False, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_12"},
        {"name": "s12_renoise_bin", "steps": 12, "i_start": 6, "binary": True, "ent_thresh": 0.20, "ent_scale": 1.0, "base_ref": "ddim_12"},
    ]
    if smoke:
        return [c for c in cfgs if c["name"] in ("ddim_8", "ddim_12", "ddim_32", "s8_renoise_cont", "s8_renoise_bin")]
    return cfgs


def _load_dataset_rows(ds_name: str) -> list[dict]:
    if ds_name == "math500":
        return D.load("math500")
    return load_code_dataset(ds_name, auto_download=False)


def _prompt_text(ds_name: str, row: dict) -> str:
    if ds_name == "math500":
        return D.user_text(row)
    return code_user_text(row)


def _grade_chunk(ds_name: str, rows: list[dict], texts: list[str], timeout: float) -> list[dict]:
    if ds_name == "math500":
        out = []
        for r, txt in zip(rows, texts):
            res = reward_of(txt, r["gold"])
            ok = bool(res["reward"])
            out.append({
                "passed": ok,
                "pass_frac": 1.0 if ok else 0.0,
                "syntax_ok": bool(res.get("boxed")),
                "error": "" if ok else "wrong",
            })
        return out
    return grade_batch(rows, texts, timeout=timeout)


# ------------------------------------------------------------------ worker
def run_worker(args) -> None:
    spec = json.loads(Path(args.spec).read_text(encoding="utf-8"))
    rank = int(args.rank)
    world = int(args.world)
    shards_dir = Path(spec["out_dir"]) / "shards"
    shards_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model, tok = load_model(spec["model_path"], device)

    row_lookup: dict[tuple[str, str], dict] = {}
    pid_lookup: dict[tuple[str, str], list[int]] = {}
    for ds_name, uids in spec["datasets"].items():
        all_rows = {r["uid"]: r for r in _load_dataset_rows(ds_name)}
        for u in uids:
            r = all_rows[u]
            key = (ds_name, u)
            row_lookup[key] = r
            prompt_str = build_prompt(tok, _prompt_text(ds_name, r), enable_thinking=False)
            pid_lookup[key] = encode(tok, prompt_str, spec["add_bos"])

    engines: dict[int, HeuristicRenoiseEngine] = {}
    bs = int(spec["batch_size"])
    timeout = float(spec["exec_timeout"])
    caps = spec["caps"]

    empty_st = lambda: {
        "row_blocks": 0, "refined_blocks": 0,
        "flipped_tokens": 0, "refined_tokens": 0,
        "m_sum": 0.0, "m_count": 0, "total_nfe": 0,
    }

    for cfg in spec["configs"]:
        cname = cfg["name"]
        shard_path = shards_dir / f"{cname}_r{rank}.json"
        if shard_path.exists():
            continue

        steps = int(cfg["steps"])
        if steps not in engines:
            engines[steps] = HeuristicRenoiseEngine(
                model, tok, steps=steps, block=int(spec["block"]),
                schedule=spec["schedule"], w=float(spec["w"]), tau=float(spec["tau"]),
            )
        eng = engines[steps]

        t0 = time.time()
        records = []
        agg_stats = empty_st()
        stats_by_ds: dict[str, dict] = {}

        for ds_name, uids in spec["datasets"].items():
            my_uids = uids[rank::world]
            my_uids.sort(key=lambda u: len(pid_lookup[(ds_name, u)]))
            ds_st = empty_st()
            max_tok = int(caps[ds_name])

            for s in range(0, len(my_uids), bs):
                chunk_uids = my_uids[s:s + bs]
                pids = [pid_lookup[(ds_name, u)] for u in chunk_uids]
                seeds = [noise_seed(u, 0) for u in chunk_uids]
                gen_rows, st = eng.generate(
                    pids, seeds, max_new_tokens=max_tok,
                    i_start=cfg["i_start"], ent_thresh=cfg["ent_thresh"],
                    ent_scale=cfg["ent_scale"], binary=cfg["binary"],
                )
                for k_st in agg_stats:
                    agg_stats[k_st] += st[k_st]
                    ds_st[k_st] += st[k_st]

                meta_rows = [row_lookup[(ds_name, u)] for u in chunk_uids]
                texts = [gr["text"] for gr in gen_rows]
                grades = _grade_chunk(ds_name, meta_rows, texts, timeout=timeout)

                for u, seed, gr, gd in zip(chunk_uids, seeds, gen_rows, grades):
                    records.append({
                        "dataset": ds_name,
                        "uid": u,
                        "seed": seed,
                        "passed": bool(gd["passed"]),
                        "pass_frac": float(gd["pass_frac"]),
                        "syntax_ok": bool(gd["syntax_ok"]),
                        "finished": bool(gr["finished"]),
                        "blocks": int(gr["blocks"]),
                        "n_tokens": len(gr["tokens"]),
                    })
            stats_by_ds[ds_name] = ds_st

        jdump({
            "config": cname,
            "rank": rank,
            "elapsed_s": round(time.time() - t0, 2),
            "stats": agg_stats,
            "stats_by_ds": stats_by_ds,
            "records": records,
        }, shard_path)
        log(f"[worker r{rank}] finished {cname}: {len(records)} gens in {time.time() - t0:.1f}s")

    del engines, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


# ------------------------------------------------------------------ reporting
def _summarize_config(records: list[dict], ref_records: list[dict], base32_records: list[dict],
                      stats: dict, w: float = 3.0) -> dict:
    c_map = {r["uid"]: r for r in records}
    r_map = {r["uid"]: r for r in ref_records}
    b32_map = {r["uid"]: r for r in base32_records}

    common_ref = sorted(set(c_map) & set(r_map))
    c_arr = [1.0 if c_map[u]["passed"] else 0.0 for u in common_ref]
    r_arr = [1.0 if r_map[u]["passed"] else 0.0 for u in common_ref]
    delta_ref = paired_ci([c - r for c, r in zip(c_arr, r_arr)], common_ref, 2000) if common_ref else None
    wins_ref = sum(1 for c, r in zip(c_arr, r_arr) if c > r)
    losses_ref = sum(1 for c, r in zip(c_arr, r_arr) if c < r)

    common_32 = sorted(set(c_map) & set(b32_map))
    c32 = [1.0 if c_map[u]["passed"] else 0.0 for u in common_32]
    b32 = [1.0 if b32_map[u]["passed"] else 0.0 for u in common_32]
    delta_32 = paired_ci([c - b for c, b in zip(c32, b32)], common_32, 2000) if common_32 else None

    rb = int(stats.get("row_blocks", 0))
    ref_b = int(stats.get("refined_blocks", 0))
    fl_t = int(stats.get("flipped_tokens", 0))
    ref_t = int(stats.get("refined_tokens", 0))
    nfe = int(stats.get("total_nfe", 0))
    cfg_mult = 1 if float(w) == 1.0 else 2
    nfe_per_blk = float(nfe / max(1, rb * cfg_mult))
    nfe_ratio = float(nfe_per_blk / 33.0)

    c_list = list(c_map.values())
    return {
        "n": len(c_list),
        "acc": float(np.mean([1.0 if r["passed"] else 0.0 for r in c_list])) if c_list else float("nan"),
        "mean_frac": float(np.mean([r["pass_frac"] for r in c_list])) if c_list else float("nan"),
        "syntax_ok": float(np.mean([r["syntax_ok"] for r in c_list])) if c_list else float("nan"),
        "finished": float(np.mean([r["finished"] for r in c_list])) if c_list else float("nan"),
        "mean_blocks": float(np.mean([r["blocks"] for r in c_list])) if c_list else float("nan"),
        "delta_ref": delta_ref,
        "wins_ref": wins_ref,
        "losses_ref": losses_ref,
        "delta_32": delta_32,
        "refine_frac": float(ref_b / max(1, rb)),
        "token_flip_rate": float(fl_t / max(1, ref_t)) if ref_t > 0 else 0.0,
        "nfe_per_blk": nfe_per_blk,
        "nfe_ratio": nfe_ratio,
    }


def _fewstep_verdict(by_scope: dict[str, dict[str, dict]]) -> tuple[str, list[str]]:
    comb = by_scope.get("combined", {})
    reasons = []
    acc32 = comb.get("ddim_32", {}).get("acc", float("nan"))
    acc8 = comb.get("ddim_8", {}).get("acc", float("nan"))
    acc12 = comb.get("ddim_12", {}).get("acc", float("nan"))

    gap8 = (acc32 - acc8) if (not math.isnan(acc32) and not math.isnan(acc8)) else 0.0
    gap12 = (acc32 - acc12) if (not math.isnan(acc32) and not math.isnan(acc12)) else 0.0
    reasons.append(
        f"Few-step drop vs DDIM-32 ({100*acc32:.1f}%): "
        f"DDIM-8={100*acc8:.1f}% ({-100*gap8:+.1f}pp), DDIM-12={100*acc12:.1f}% ({-100*gap12:+.1f}pp)."
    )

    renoise_names = [k for k in comb if "renoise" in k]
    positive = []
    for rn in renoise_names:
        st = comb[rn]
        d = st["delta_ref"]["mean"] if st["delta_ref"] else 0.0
        if d > 0.005 and st["token_flip_rate"] >= 0.005:
            positive.append((rn, d, st))

    if gap8 < 0.03 and gap12 < 0.03:
        reasons.append("DDIM-8/12 is already within 3pp of DDIM-32 — little few-step gap to recover.")
        return "CAUTION", reasons

    if positive:
        best_rn, best_d, best_st = max(positive, key=lambda x: x[1])
        reasons.append(
            f"Partial re-noising RECOVERS quality (`{best_rn}`): "
            f"{100*best_d:+.2f}pp vs base (+{best_st['wins_ref']}/-{best_st['losses_ref']}), "
            f"refine={100*best_st['refine_frac']:.1f}%, flip={100*best_st['token_flip_rate']:.1f}%, "
            f"NFE/blk={best_st['nfe_per_blk']:.1f} ({best_st['nfe_ratio']:.2f}x of DDIM-32)."
        )
        return "GO", reasons

    reasons.append("No partial re-noising config improved over its DDIM-8/12 base by > +0.5pp.")
    return "NO-GO", reasons


def build_report(out_dir: Path, spec: dict, world: int, elapsed_s: float) -> dict:
    shards_dir = out_dir / "shards"
    ds_names = list(spec["datasets"].keys())
    empty_st = lambda: {
        "row_blocks": 0, "refined_blocks": 0,
        "flipped_tokens": 0, "refined_tokens": 0,
        "m_sum": 0.0, "m_count": 0, "total_nfe": 0,
    }

    all_records: dict[str, list[dict]] = {}
    all_stats: dict[str, dict] = {}
    all_stats_by_ds: dict[str, dict[str, dict]] = {}

    for cfg in spec["configs"]:
        cname = cfg["name"]
        recs = []
        st_sum = empty_st()
        st_ds = {ds: empty_st() for ds in ds_names}
        for r in range(world):
            sp = shards_dir / f"{cname}_r{r}.json"
            if sp.exists():
                obj = json.loads(sp.read_text(encoding="utf-8"))
                recs.extend(obj["records"])
                for k_st in st_sum:
                    st_sum[k_st] += obj["stats"][k_st]
                for ds, ds_obj in (obj.get("stats_by_ds") or {}).items():
                    dst = st_ds.setdefault(ds, empty_st())
                    for k_st in dst:
                        dst[k_st] += ds_obj[k_st]
        all_records[cname] = recs
        all_stats[cname] = st_sum
        all_stats_by_ds[cname] = st_ds

    w_cfg = float(spec.get("w", 3.0))
    by_scope: dict[str, dict[str, dict]] = {}

    for ds in ds_names:
        by_scope[ds] = {}
        b32_ds = [r for r in all_records["ddim_32"] if r["dataset"] == ds]
        for cfg in spec["configs"]:
            cname = cfg["name"]
            ref_name = cfg["base_ref"]
            ds_recs = [r for r in all_records[cname] if r["dataset"] == ds]
            ref_recs = [r for r in all_records[ref_name] if r["dataset"] == ds]
            by_scope[ds][cname] = _summarize_config(ds_recs, ref_recs, b32_ds, all_stats_by_ds[cname][ds], w=w_cfg)

    by_scope["combined"] = {}
    for cfg in spec["configs"]:
        cname = cfg["name"]
        ref_name = cfg["base_ref"]
        by_scope["combined"][cname] = _summarize_config(
            all_records[cname], all_records[ref_name], all_records["ddim_32"], all_stats[cname], w=w_cfg
        )

    verdict, reasons = _fewstep_verdict(by_scope)

    lines = [
        f"# Few-Step Curve + Partial Re-Noising Diagnostic — {spec['run_name']}",
        "",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_s / 60:.1f} min | "
        f"recipe: `ddim`, `w={spec['w']}`, `tau={spec['tau']}` | GPUs={world} | dir size: **{dir_mb(out_dir):.1f} MB**",
        "",
        f"## Gate Verdict: **{verdict}**",
        "",
    ]
    for rsn in reasons:
        lines.append(f"- {rsn}")

    for scope in ds_names + ["combined"]:
        lines += [
            "",
            f"## Results — `{scope}` (paired seed-0)",
            "",
            "| config | NFE/blk | ratio vs 32 | acc % | Δ vs base [95% CI] | wins/losses | Δ vs DDIM-32 | frac % | fin % | refine % | flip % |",
            "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|",
        ]
        for cfg in spec["configs"]:
            cname = cfg["name"]
            st = by_scope[scope][cname]
            is_renoise = "renoise" in cname
            d_ref = st["delta_ref"]
            d_ref_s = f"{100*d_ref['mean']:+.2f}pp [{100*d_ref['lo']:+.2f}, {100*d_ref['hi']:+.2f}]" if is_renoise and d_ref else "—"
            wl_s = f"+{st['wins_ref']} / -{st['losses_ref']}" if is_renoise else "—"
            d32 = st["delta_32"]
            d32_s = f"{100*d32['mean']:+.2f}pp" if d32 and cname != "ddim_32" else "—"
            lines.append(
                f"| `{cname}` | {st['nfe_per_blk']:.1f} | {st['nfe_ratio']:.2f}x | **{100*st['acc']:.2f}** | "
                f"{d_ref_s} | {wl_s} | {d32_s} | {100*st['mean_frac']:.1f} | {100*st['finished']:.1f} | "
                f"{100*st['refine_frac']:.1f} | {100*st['token_flip_rate']:.1f} |"
            )

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    summary = {"verdict": verdict, "reasons": reasons, "elapsed_s": elapsed_s, "by_scope": by_scope}
    jdump(summary, out_dir / "results.json")
    return summary


# ------------------------------------------------------------------ orchestrator
def run_orchestrator(args) -> None:
    require_math_verify()
    ensure_datasets(force=False)

    run_name = f"{args.run_name}_smoke" if args.smoke and not args.run_name.endswith("smoke") else args.run_name
    out_dir = V.RUNS / run_name
    if args.clean and out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    n_math = 8 if args.smoke else args.n_math
    n_mbpp = 8 if args.smoke else args.n_mbpp
    n_he = 8 if args.smoke else args.n_humaneval
    bs = 4 if args.smoke else args.batch_size

    math_rows = D.sample_rows(D.load("math500"), n_math, args.seed, stratify_level=True)
    mbpp_rows = sample_code_rows(load_code_dataset("mbpp_test"), n_mbpp, args.seed)
    he_rows = sample_code_rows(load_code_dataset("humaneval"), n_he, args.seed)
    configs = build_fewstep_configs(smoke=args.smoke)

    spec = {
        "run_name": run_name,
        "model_path": args.model_path,
        "out_dir": str(out_dir),
        "datasets": {
            "math500": [r["uid"] for r in math_rows],
            "mbpp_test": [r["uid"] for r in mbpp_rows],
            "humaneval": [r["uid"] for r in he_rows],
        },
        "caps": {
            "math500": 128 if args.smoke else args.cap_math,
            "mbpp_test": 128 if args.smoke else args.cap_code,
            "humaneval": 128 if args.smoke else args.cap_code,
        },
        "configs": configs,
        "w": args.w,
        "tau": args.tau,
        "add_bos": args.add_bos,
        "block": 32,
        "schedule": "log_snr",
        "batch_size": bs,
        "exec_timeout": args.exec_timeout,
    }
    spec_path = out_dir / "spec.json"
    jdump(spec, spec_path)

    gpus = _find_gpus()
    world = len(gpus)
    log(f"[fewstep_diag] launching {world} GPU worker(s) on GPUs={gpus} | "
        f"math={len(math_rows)}, mbpp={len(mbpp_rows)}, humaneval={len(he_rows)}, configs={len(configs)}")

    t0 = time.time()
    procs = []
    for r, g in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(logs_dir / f"worker.r{r}.log", "w", encoding="utf-8")
        p = subprocess.Popen(
            [sys.executable, "-m", "ebcdlm.fewstep_diag", "worker",
             "--spec", str(spec_path), "--rank", str(r), "--world", str(world)],
            cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT,
        )
        procs.append((p, lf, r))

    for p, lf, r in procs:
        code = p.wait()
        lf.close()
        if code != 0:
            raise RuntimeError(f"Worker rank {r} failed with exit code {code}; see {logs_dir / f'worker.r{r}.log'}")

    elapsed = time.time() - t0
    summary = build_report(out_dir, spec, world, elapsed)
    if not args.keep_shards and (out_dir / "shards").exists():
        shutil.rmtree(out_dir / "shards")

    log(f"[fewstep_diag] DONE in {elapsed / 60:.1f}m | verdict={summary['verdict']} | report={out_dir / 'report.md'}")
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"))


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="10-15 min Few-Step Curve + Partial Re-Noising Diagnostic")
    sub = p.add_subparsers(dest="cmd")

    pr = sub.add_parser("run", help="Run multi-GPU few-step diagnostic")
    pr.add_argument("--run-name", default="fewstep_diag")
    pr.add_argument("--model-path", default=os.environ.get("MODEL_PATH", ""))
    pr.add_argument("--n-math", type=int, default=100)
    pr.add_argument("--n-mbpp", type=int, default=100)
    pr.add_argument("--n-humaneval", type=int, default=100)
    pr.add_argument("--cap-math", type=int, default=1024)
    pr.add_argument("--cap-code", type=int, default=512)
    pr.add_argument("--batch-size", type=int, default=16)
    pr.add_argument("--w", type=float, default=3.0)
    pr.add_argument("--tau", type=float, default=0.3)
    pr.add_argument("--add-bos", action=argparse.BooleanOptionalAction, default=True)
    pr.add_argument("--exec-timeout", type=float, default=2.0)
    pr.add_argument("--seed", type=int, default=1234)
    pr.add_argument("--smoke", action="store_true")
    pr.add_argument("--clean", action="store_true")
    pr.add_argument("--keep-shards", action="store_true")

    pw = sub.add_parser("worker", help="Single-GPU worker subprocess")
    pw.add_argument("--spec", required=True)
    pw.add_argument("--rank", type=int, required=True)
    pw.add_argument("--world", type=int, required=True)

    args = p.parse_args(argv)
    if args.cmd == "worker":
        run_worker(args)
    elif args.cmd == "run":
        if not args.model_path:
            raise SystemExit("MODEL_PATH is required (pass --model-path or set MODEL_PATH)")
        run_orchestrator(args)
    else:
        p.print_help()


if __name__ == "__main__":
    main()
