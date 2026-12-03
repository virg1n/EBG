"""Clean 4-GPU parallel paired evaluation of trained RL checkpoints on full MATH-500 (n=500).

Evaluates `ddpm_base` + all trained arms (`score_grpo`, `ebm_grpo`, `ebm_iter`, `sigma_lora_grpo`)
on the EXACT SAME prompts and EXACT SAME per-prompt DDPM noise seeds (common random numbers),
computing paired deltas with 95% prompt-bootstrap CIs, wins/losses, and per-level (L1-L5) breakdown.

Disk footprint: < 5 MB (only per-prompt verdicts JSON + report.md).

Usage:
    bash run_eval_rl.sh --smoke
    bash run_eval_rl.sh
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from . import cfg2 as C2
from . import cfgv as V
from . import data as D
from .day1 import _find_gpus, encode, log, noise_seed
from .day2 import require_math_verify, reward_of
from .ebm import SigmaEBM, attach_lora
from .guide import paired_ci
from .rl_models import LatentScoreHead, ScalarEBMHead
from .rl_pilot import ALL_ARMS, DDPMRolloutEngine, jload
from .sigma import load_model
from .step1 import dir_mb, jdump


def _eval_one_model(model, tok, prompts: list[dict], *, arm: str, head=None, ebm=None,
                    steps: int, w: float, tau: float, add_bos: bool,
                    max_new_tokens: int, eval_bs: int, k: int,
                    guide_lo: int, guide_hi: int, ebm_steps: tuple[int, ...],
                    ebm_blo: int, ebm_bhi: int, ebm_eta: float, max_u: float,
                    max_seq_len: int, seed_offset: int) -> dict[str, dict]:
    """Evaluates one model on `prompts` x `k` samples with deterministic per-(uid, sample) seeds."""
    eng = DDPMRolloutEngine(model, tok, steps=steps, block=C2.BLOCK, w=w, tau=tau)
    out = {}
    t0 = time.time()
    try:
        jobs = []
        for r in prompts:
            pids = encode(tok, D.user_text(r), add_bos)
            for s in range(k):
                jobs.append((r, s, pids, noise_seed(r["uid"], seed_offset + s)))
        for i in range(0, len(jobs), eval_bs):
            bt = jobs[i:i + eval_bs]
            rows, _ = eng.rollout(
                [x[2] for x in bt], [x[3] for x in bt], arm=arm, head=head, ebm=ebm,
                max_new_tokens=max_new_tokens, guide_lo=guide_lo, guide_hi=guide_hi,
                ebm_steps=ebm_steps, ebm_blo=ebm_blo, ebm_bhi=ebm_bhi, ebm_eta=ebm_eta,
                max_u=max_u, max_seq_len=max_seq_len, record=False,
            )
            for (r, s, _, _), o in zip(bt, rows):
                g = reward_of(o["text"], r["gold"])
                out[f"{r['uid']}|s{s}"] = {
                    "uid": r["uid"], "sample": s, "level": int(r.get("level", 0)),
                    "reward": int(g["reward"]), "boxed": bool(g["boxed"]),
                    "n_tok": int(len(o["tokens"])), "finished": bool(o["finished"]),
                }
    finally:
        eng.close()
    log(f"  [{arm}] scored {len(out)} gens in {time.time() - t0:.1f}s "
        f"(acc={np.mean([v['reward'] for v in out.values()]):.3f})")
    return out


def _resolve_ckpt(pilot_dir: Path, arm: str, ckpt_name: str) -> Path | None:
    ad = pilot_dir / f"arm_{arm}"
    p = ad / f"{ckpt_name}.pt"
    if p.exists():
        return p
    alt = ad / ("last.pt" if ckpt_name == "best" else "best.pt")
    return alt if alt.exists() else None


def worker(spec_file: str, rank: int, world: int) -> None:
    require_math_verify()
    spec = jload(Path(spec_file))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    prompts_all = D.load("math500")[:spec["n_prompts"]]
    mine = prompts_all[rank::world]
    pilot_dir = Path(spec["pilot_dir"])
    out_dir = Path(spec["out_dir"])
    arms = spec["arms"]

    common = dict(
        steps=spec["steps"], w=spec["w"], tau=spec["tau"], add_bos=spec["add_bos"],
        max_new_tokens=spec["max_new_tokens"], eval_bs=spec["eval_bs"], k=spec["k"],
        guide_lo=spec["guide_lo"], guide_hi=spec["guide_hi"],
        ebm_steps=tuple(spec["ebm_steps"]), ebm_blo=spec["ebm_blo"], ebm_bhi=spec["ebm_bhi"],
        ebm_eta=spec["ebm_eta"], max_u=spec["max_u"], max_seq_len=spec["max_seq_len"],
        seed_offset=spec["seed_offset"],
    )
    results = {}
    meta = {}

    # 1. Clean untouched frozen Sigma 3B for ddpm_base, score_grpo, ebm_grpo
    model, tok = load_model(spec["model_path"], device)
    log(f"[rank {rank}] evaluating ddpm_base on {len(mine)} prompts x K={spec['k']}...")
    results["ddpm_base"] = _eval_one_model(model, tok, mine, arm="base", **common)
    meta["ddpm_base"] = {"step": 0, "ckpt": "frozen"}

    for arm in ("score_grpo", "ebm_grpo"):
        if arm not in arms:
            continue
        ck_path = _resolve_ckpt(pilot_dir, arm, spec["ckpt_name"])
        if ck_path is None:
            log(f"[rank {rank}] skip {arm}: checkpoint not found")
            continue
        ck = torch.load(ck_path, map_location="cpu")
        c = ck["cfg"]
        cls = LatentScoreHead if arm == "score_grpo" else ScalarEBMHead
        head = cls(c["hidden_size"], c["embed_dim"], d=c["d"], layers=c["layers"],
                   heads=c["heads"], block=c["block"], max_blk=c["max_blk"],
                   g_lo=c["g_lo"], g_hi=c["g_hi"], max_u=c["max_u"]).to(device)
        head.load_state_dict({k_: v.float() for k_, v in ck["state"].items()})
        head.eval()
        log(f"[rank {rank}] evaluating {arm} ({ck_path.name}, step={ck.get('step')})...")
        results[arm] = _eval_one_model(model, tok, mine, arm=arm, head=head, **common)
        meta[arm] = {"step": int(ck.get("step", 0)), "ckpt": ck_path.name}
        del head

    # 2. Reload fresh Sigma for ebm_iter (attaches r=4 LoRA + SigmaEBM cleanly)
    if "ebm_iter" in arms:
        ck_path = _resolve_ckpt(pilot_dir, "ebm_iter", spec["ckpt_name"])
        if ck_path is not None:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model, tok = load_model(spec["model_path"], device)
            ck = torch.load(ck_path, map_location="cpu")
            lc = ck["lora_cfg"]
            ebm = SigmaEBM(model, r=lc["r"], alpha=lc["alpha"], dropout=lc.get("dropout", 0.1),
                           start_layer=lc["start_layer"], block=lc["block"],
                           with_latent=True, grad_ckpt=False)
            ebm.load_trainable_state_dict(ck["state"], strict=True)
            ebm.eval()
            log(f"[rank {rank}] evaluating ebm_iter ({ck_path.name}, step={ck.get('step')})...")
            results["ebm_iter"] = _eval_one_model(model, tok, mine, arm="ebm_iter", ebm=ebm, **common)
            meta["ebm_iter"] = {"step": int(ck.get("step", 0)), "ckpt": ck_path.name}
            del ebm

    # 3. Reload fresh Sigma for sigma_lora_grpo (attaches r=8 LoRA cleanly, zero bleed from ebm_iter)
    if "sigma_lora_grpo" in arms:
        ck_path = _resolve_ckpt(pilot_dir, "sigma_lora_grpo", spec["ckpt_name"])
        if ck_path is not None:
            del model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            model, tok = load_model(spec["model_path"], device)
            ck = torch.load(ck_path, map_location="cpu")
            start_l = min(int(ck.get("start_layer", 14)), max(0, len(model.encoder.layers) - 1))
            attach_lora(model.encoder, r=int(ck.get("r", 8)), alpha=float(ck.get("alpha", 16.0)),
                        dropout=0.0, start_layer=start_l)
            cur = dict(model.encoder.named_parameters())
            with torch.no_grad():
                for k_, v in ck["state"].items():
                    if k_ in cur:
                        cur[k_].copy_(v.to(cur[k_].device, cur[k_].dtype))
            log(f"[rank {rank}] evaluating sigma_lora_grpo ({ck_path.name}, step={ck.get('step')})...")
            results["sigma_lora_grpo"] = _eval_one_model(model, tok, mine, arm="sigma_lora_grpo", **common)
            meta["sigma_lora_grpo"] = {"step": int(ck.get("step", 0)), "ckpt": ck_path.name}

    jdump({"results": results, "meta": meta}, out_dir / f"shard_r{rank}.json")


# ------------------------------------------------------------------ aggregation & report
def summarize(merged: dict[str, dict[str, dict]], meta: dict[str, dict], n_boot: int = 2000) -> dict:
    """Computes paired deltas vs ddpm_base & sigma_lora_grpo, wins/losses, and per-level stats."""
    base = merged.get("ddpm_base", {})
    lora = merged.get("sigma_lora_grpo", {})
    out = {"models": {}}

    def paired_stats(cur: dict, ref: dict):
        keys = sorted(set(cur) & set(ref))
        if not keys:
            return None
        diffs = [cur[k]["reward"] - ref[k]["reward"] for k in keys]
        grps = [cur[k]["uid"] for k in keys]
        ci = paired_ci(diffs, grps, n_boot=n_boot)
        ci["wins"] = int(sum(1 for d in diffs if d > 0))
        ci["losses"] = int(sum(1 for d in diffs if d < 0))
        ci["ties"] = int(sum(1 for d in diffs if d == 0))
        return ci

    for name, recs in merged.items():
        vals = [r["reward"] for r in recs.values()]
        n = len(vals)
        acc = float(np.mean(vals)) if n else float("nan")
        # Prompt-clustered SE
        by_u = {}
        for r in recs.values():
            by_u.setdefault(r["uid"], []).append(r["reward"])
        u_means = [float(np.mean(v)) for v in by_u.values()]
        se2 = 2.0 * float(np.std(u_means, ddof=1) / np.sqrt(len(u_means))) if len(u_means) > 1 else 0.0
        by_lv = {}
        for lv in (1, 2, 3, 4, 5):
            lv_v = [r["reward"] for r in recs.values() if r["level"] == lv]
            if lv_v:
                by_lv[f"L{lv}"] = {"acc": float(np.mean(lv_v)), "n": len(lv_v)}
        l45 = [r["reward"] for r in recs.values() if r["level"] in (4, 5)]
        if l45:
            by_lv["L4-5"] = {"acc": float(np.mean(l45)), "n": len(l45)}
        out["models"][name] = {
            "meta": meta.get(name, {}),
            "n_prompts": len(by_u),
            "n_gens": n,
            "acc": acc,
            "se2": se2,
            "mean_len": float(np.mean([r["n_tok"] for r in recs.values()])) if n else 0.0,
            "finished": float(np.mean([r["finished"] for r in recs.values()])) if n else 0.0,
            "no_boxed": float(np.mean([not r["boxed"] for r in recs.values()])) if n else 0.0,
            "by_level": by_lv,
            "vs_base": paired_stats(recs, base) if name != "ddpm_base" else None,
            "vs_lora": paired_stats(recs, lora) if (lora and name not in ("ddpm_base", "sigma_lora_grpo")) else None,
        }
    return out


def write_report(out_dir: Path, summary: dict, cfg: dict, elapsed_s: float) -> None:
    order = [m for m in ("ddpm_base", *ALL_ARMS) if m in summary["models"]]
    lines = [
        f"# Paired Full MATH-500 Evaluation — {Path(cfg['pilot_dir']).name}",
        "",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')} | elapsed {elapsed_s / 60:.1f} min | "
        f"recipe: `ddpm-{cfg['steps']}`, `w={cfg['w']}`, `tau={cfg['tau']}`, "
        f"`cap={cfg['max_new_tokens']}`, `n={cfg['n_prompts']}` × `K={cfg['k']}` (shared seeds) | "
        f"dir size: {dir_mb(out_dir):.1f} MB",
        "",
        "## 1. Overall Accuracy & Paired Δ vs `ddpm_base`",
        "",
        "| model | ckpt (step) | acc % (±2SE) | Δ vs `ddpm_base` [95% CI] | wins / losses | Δ vs `sigma_lora_grpo` [95% CI] | mean len | finished | no \\boxed |",
        "|---|---|---:|---|---:|---|---:|---:|---:|",
    ]
    for name in order:
        m = summary["models"][name]
        mt = m["meta"]
        ck_s = f"{mt.get('ckpt', '?')} ({mt.get('step', 0)})"
        vb = m["vs_base"]
        vb_s = f"**{100 * vb['mean']:+.2f}pp** [{100 * vb['lo']:+.2f}, {100 * vb['hi']:+.2f}]" if vb else "—"
        wl_s = f"+{vb['wins']} / -{vb['losses']}" if vb else "—"
        vl = m["vs_lora"]
        vl_s = f"{100 * vl['mean']:+.2f}pp [{100 * vl['lo']:+.2f}, {100 * vl['hi']:+.2f}]" if vl else "—"
        lines.append(
            f"| `{name}` | {ck_s} | **{100 * m['acc']:.2f}** (±{100 * m['se2']:.2f}) | {vb_s} | {wl_s} | "
            f"{vl_s} | {m['mean_len']:.0f} | {100 * m['finished']:.1f}% | {100 * m['no_boxed']:.1f}% |"
        )

    lines += ["", "## 2. Accuracy by MATH-500 Difficulty Level", ""]
    lvs = ["L1", "L2", "L3", "L4", "L5", "L4-5"]
    lines.append("| model | " + " | ".join(lvs) + " |")
    lines.append("|---|" + "|".join("---:" for _ in lvs) + "|")
    for name in order:
        bl = summary["models"][name]["by_level"]
        cells = [f"{100 * bl[lv]['acc']:.1f}% ({bl[lv]['n']})" if lv in bl else "—" for lv in lvs]
        lines.append(f"| `{name}` | " + " | ".join(cells) + " |")

    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ orchestrator
def run(args) -> None:
    require_math_verify()
    pilot_dir = Path(args.pilot_dir)
    ddpm_base = jload(pilot_dir / "ddpm_base.json")
    if ddpm_base is None:
        raise SystemExit(f"ddpm_base.json not found in {pilot_dir}")

    tag = f"eval_math500_{args.ckpt_name}" + ("_smoke" if args.smoke else "")
    out_dir = pilot_dir / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"
    logs_dir.mkdir(exist_ok=True)

    gpu_list = _find_gpus()
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]
    spec = {
        "pilot_dir": str(pilot_dir), "out_dir": str(out_dir), "model_path": args.model_path,
        "arms": arms, "ckpt_name": args.ckpt_name,
        "steps": int(ddpm_base["steps"]), "w": float(ddpm_base["w"]),
        "tau": float(ddpm_base["tau"]), "add_bos": bool(ddpm_base["add_bos"]),
        "n_prompts": 8 if args.smoke else args.n_prompts,
        "k": 1 if args.smoke else args.k,
        "max_new_tokens": 128 if args.smoke else args.max_new_tokens,
        "eval_bs": 4 if args.smoke else args.eval_bs,
        "guide_lo": args.guide_lo, "guide_hi": args.guide_hi,
        "ebm_steps": [6, 10, 14, 18], "ebm_blo": 2, "ebm_bhi": 19,
        "ebm_eta": args.ebm_eta, "max_u": args.max_u, "max_seq_len": args.max_seq_len,
        "seed_offset": args.seed_offset,
    }
    sp = out_dir / "spec.json"
    jdump(spec, sp)

    t0 = time.time()
    log(f"[eval_rl] evaluating ddpm_base + {arms} on MATH-500 (n={spec['n_prompts']} x K={spec['k']}, "
        f"cap={spec['max_new_tokens']}) across {len(gpu_list)} GPU(s)...")
    procs = []
    for r, g in enumerate(gpu_list):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(g))
        lf = open(logs_dir / f"rank{r}.log", "w")
        p = subprocess.Popen([sys.executable, "-m", "ebcdlm.eval_rl", "worker",
                              str(sp), str(r), str(len(gpu_list))],
                             cwd=str(V.ROOT), env=env, stdout=lf, stderr=subprocess.STDOUT)
        procs.append((r, p, lf))

    codes = {}
    for r, p, lf in procs:
        codes[r] = p.wait()
        lf.close()
    if any(c != 0 for c in codes.values()):
        raise RuntimeError(f"eval_rl workers failed: {codes}; see {logs_dir}")

    merged: dict[str, dict[str, dict]] = {}
    meta: dict[str, dict] = {}
    for r in range(len(gpu_list)):
        sh = jload(out_dir / f"shard_r{r}.json", {})
        meta.update(sh.get("meta", {}))
        for mname, recs in sh.get("results", {}).items():
            merged.setdefault(mname, {}).update(recs)

    summary = summarize(merged, meta, n_boot=200 if args.smoke else 2000)
    jdump(summary, out_dir / "summary.json")
    jdump(merged, out_dir / "per_sample.json")
    write_report(out_dir, summary, spec, time.time() - t0)
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"), flush=True)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run")
    r.add_argument("--smoke", action="store_true")
    r.add_argument("--pilot-dir", type=Path, default=V.RUNS / os.environ.get("RL_RUN", "rl_pilot"))
    r.add_argument("--model-path", type=str, default=V.MODEL_PATH)
    r.add_argument("--arms", type=str, default=",".join(ALL_ARMS))
    r.add_argument("--ckpt-name", type=str, default="best", choices=("best", "last"))
    r.add_argument("--n-prompts", type=int, default=500)
    r.add_argument("--k", type=int, default=1)
    r.add_argument("--max-new-tokens", type=int, default=2048)
    r.add_argument("--eval-bs", type=int, default=32)
    r.add_argument("--guide-lo", type=int, default=4)
    r.add_argument("--guide-hi", type=int, default=24)
    r.add_argument("--ebm-eta", type=float, default=0.25)
    r.add_argument("--max-u", type=float, default=1.5)
    r.add_argument("--max-seq-len", type=int, default=2048)
    r.add_argument("--seed-offset", type=int, default=95000)

    w = sub.add_parser("worker")
    w.add_argument("spec")
    w.add_argument("rank", type=int)
    w.add_argument("world", type=int)
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.cmd == "run":
        run(args)
    else:
        worker(args.spec, args.rank, args.world)


if __name__ == "__main__":
    main()
