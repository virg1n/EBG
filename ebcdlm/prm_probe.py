"""Option 1: Zero-shot compact Math PRM benchmark on the exact held-out Vac branching pairs.

Answers the key diagnostic question in ~1-2 minutes on 1 GPU (using only ~3.1 GB disk for a 1.5B PRM):
  "Does a pretrained Math PRM reach 0.75-0.85+ pair AUC on the exact same ~492 held-out pairs
   where day2b/c1_r2 got 0.579, LoRA-Sigma got 0.627, and the MC oracle is 0.860?"

Default model: HuggingFaceH4/Qwen2.5-Math-1.5B-Instruct-PRM-0.2 (~3.1 GB, AutoModelForTokenClassification).
Also supports Skywork/Skywork-o1-Open-PRM-Qwen-2.5-1.5B (~3.1 GB, trust_remote_code=True).

Usage:
    bash run_prm_probe.sh
    bash run_prm_probe.sh --cleanup-cache
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import cfg2 as C2
from . import cfgv as V
from . import data as D
from .head import _gens, _rewards
from .step1 import eval_branching_scores, is_val, jdump, load_mc_labels


def load_heldout_panel(d2_dir: Path, vac_dir: Path, d3_dir: Path, sigma_tok, block: int):
    """Loads the exact held-out validation branching pairs and decodes their clean token prefixes."""
    base = json.load(open(d2_dir / "baseline.json", encoding="utf-8"))
    from .day2 import expected_keys
    want = expected_keys(base)
    rew = _rewards(d2_dir)
    trajs = {k: dict(g, reward=int(rew[k]["reward"])) for k, g in _gens(d2_dir).items() if k in want and k in rew}
    math_rows = {r["uid"]: r for r in D.load("math_train12k")}
    mc_v, br_pairs = load_mc_labels(vac_dir, d3_dir, min_m=max(1, V.BR_M // 2))

    def has_blocks(g, b):
        return g["blocks"] > b and len(g["tokens"]) >= b * block

    val_br_pairs = [
        (u, b, kp, kn) for (u, b, kp, kn) in br_pairs
        if is_val(u) and kp in trajs and kn in trajs and u in math_rows
        and has_blocks(trajs[kp], b) and has_blocks(trajs[kn], b) and b >= 1
    ]
    val_mc_items = sorted({
        (trajs[tk]["uid"], b, tk, v)
        for (tk, b), v in mc_v.items()
        if tk in trajs and is_val(trajs[tk]["uid"]) and trajs[tk]["uid"] in math_rows
        and has_blocks(trajs[tk], b) and b >= 1
    })
    val_keys = sorted({(trajs[k]["uid"], b, k) for (u, b, kp, kn) in val_br_pairs for k in (kp, kn)}
                      | {(u, b, tk) for (u, b, tk, _) in val_mc_items})

    # Decode each prefix text once
    items = []
    for u, b, k in val_keys:
        pref_toks = trajs[k]["tokens"][:b * block]
        pref_txt = sigma_tok.decode(pref_toks, skip_special_tokens=True)
        items.append({
            "uid": u, "blk": b, "key": k,
            "question": math_rows[u]["question"],
            "prefix_text": pref_txt,
        })
    return {
        "items": items,
        "mc_v": mc_v,
        "val_br_pairs": val_br_pairs,
        "val_mc_items": val_mc_items,
    }


def _extract_step_logits(logits_row: torch.Tensor) -> torch.Tensor:
    """Converts per-token PRM output [L, ...] -> 1D log-odds [L] (higher = more likely correct)."""
    if logits_row.ndim == 1:
        return logits_row.float()
    if logits_row.shape[-1] == 1:
        return logits_row.squeeze(-1).float()
    # Binary classification [neg, pos] -> log-odds (logit_pos - logit_neg)
    return (logits_row[..., 1] - logits_row[..., 0]).float()


def _find_step_positions(tok, input_ids: list[int], prompt_len: int) -> list[int]:
    """Finds token positions ending a paragraph/step break ('\\n\\n') inside the assistant response."""
    L = len(input_ids)
    pos = []
    for idx in range(max(1, prompt_len), L):
        piece = tok.decode([input_ids[idx]], skip_special_tokens=False)
        if "\n\n" in piece or (idx > prompt_len and "\n" in piece and "\n" in tok.decode([input_ids[idx - 1]], skip_special_tokens=False)):
            pos.append(idx)
    if not pos or pos[-1] != L - 1:
        pos.append(L - 1)
    return pos


@torch.no_grad()
def score_with_prm(model, tok, items: list[dict], *, is_skywork: bool = False,
                   batch_size: int = 8, max_len: int = 2048, device: torch.device):
    """Scores every prefix item and returns 3 score maps: {'last', 'min_step', 'mean_step'}."""
    model.eval()
    if tok.pad_token_id is None:
        tok.pad_token = tok.eos_token
    tok.padding_side = "right"

    encoded = []
    for it in items:
        q = it["question"].strip()
        p = it["prefix_text"].strip()
        if is_skywork:
            prompt_str = tok.apply_chat_template(
                [{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True
            )
            full_str = tok.apply_chat_template(
                [{"role": "user", "content": q}, {"role": "assistant", "content": p}],
                tokenize=False, add_generation_prompt=False,
            )
        else:
            prompt_str = q + "\n\n"
            full_str = q + "\n\n" + p + "\n\n"
        p_ids = tok(prompt_str, add_special_tokens=True).input_ids
        f_ids = tok(full_str, add_special_tokens=True, truncation=True, max_length=max_len).input_ids
        encoded.append((it, f_ids, min(len(p_ids), len(f_ids) - 1)))

    # Sort by length for minimal padding
    encoded.sort(key=lambda x: len(x[1]))
    maps = {"last": {}, "min_step": {}, "mean_step": {}}

    for s in range(0, len(encoded), batch_size):
        bt = encoded[s:s + batch_size]
        max_l = max(len(x[1]) for x in bt)
        ids = torch.full((len(bt), max_l), tok.pad_token_id, dtype=torch.long, device=device)
        mask = torch.zeros((len(bt), max_l), dtype=torch.long, device=device)
        for i, (_, f_ids, _) in enumerate(bt):
            ids[i, :len(f_ids)] = torch.tensor(f_ids, dtype=torch.long, device=device)
            mask[i, :len(f_ids)] = 1
        out = model(input_ids=ids, attention_mask=mask)
        raw = out.logits if hasattr(out, "logits") else (out[0] if isinstance(out, (tuple, list)) else out)
        for i, (it, f_ids, plen) in enumerate(bt):
            L = len(f_ids)
            sc = _extract_step_logits(raw[i, :L]).cpu()
            spos = _find_step_positions(tok, f_ids, plen)
            vals = sc[spos].numpy()
            k = (it["key"], it["blk"])
            maps["last"][k] = float(sc[L - 1].item())
            maps["min_step"][k] = float(np.min(vals))
            maps["mean_step"][k] = float(np.mean(vals))
    return maps


def write_report(out_dir: Path, res: dict) -> None:
    lines = [
        f"# Option 1: Zero-Shot Math PRM Probe — `{res['prm_model']}`",
        "",
        f"generated {time.strftime('%Y-%m-%d %H:%M:%S')} | scored {res['n_items']} held-out prefixes "
        f"in {res['secs']:.1f}s",
        "",
        "Reference on the exact same held-out pairs:",
        "- `day2b` / `c1_r2` (PCA head): **0.579**",
        "- `clean_all` (LoRA-Sigma 3B r=16): **0.627**",
        "- `oracle` (M=8 MC continuations): **0.860**",
        "",
        "## 1. Overall Results (Held-Out Branching Pairs)",
        "",
        "| aggregation | pair AUC [95% CI] | oracle | agrees sign(ΔV) | corr with V | MSE vs V |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for agg in ("last", "min_step", "mean_step"):
        r = res["results"][agg]
        lines.append(
            f"| **{agg}** | **{r['pair_auc']:.3f}** [{r['lo']:.3f}, {r['hi']:.3f}] | "
            f"{r['oracle']:.3f} | {r['agrees_oracle']:.3f} ({r['agrees_n']}) | "
            f"{r['corr_V']:.3f} | {r['mse_V']:.4f} |"
        )

    lines += ["", "## 2. Pair AUC by Block", ""]
    all_blks = sorted({int(k) for r in res["results"].values() for k in r["by_block"]})
    if all_blks:
        lines.append("| aggregation | " + " | ".join(f"block {b}" for b in all_blks) + " |")
        lines.append("|---|" + "|".join("---" for _ in all_blks) + "|")
        for agg in ("last", "min_step", "mean_step"):
            bb = res["results"][agg]["by_block"]
            cells = []
            for b in all_blks:
                x = bb.get(str(b))
                cells.append(f"{x['pair_auc']:.3f} (orc {x['oracle']:.3f}, n={x['pairs']})" if x else "—")
            lines.append(f"| {agg} | " + " | ".join(cells) + " |")

    best_agg = max(res["results"], key=lambda a: res["results"][a]["pair_auc"])
    best_auc = res["results"][best_agg]["pair_auc"]
    lines += [
        "",
        "## 3. Takeaway",
        "",
        f"Best zero-shot PRM aggregation: **`{best_agg}` = {best_auc:.3f}** "
        f"(vs `c1_r2 = 0.579`, `LoRA-Sigma = 0.627`, `oracle = {res['results'][best_agg]['oracle']:.3f}`).",
    ]
    (out_dir / "report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--prm-model", type=str, default="HuggingFaceH4/Qwen2.5-Math-1.5B-Instruct-PRM-0.2")
    p.add_argument("--run-name", type=str, default=os.environ.get("PRM_RUN", "prm_probe"))
    p.add_argument("--d2-dir", type=Path, default=V.D2_DIR)
    p.add_argument("--d3-dir", type=Path, default=V.D3_DIR)
    p.add_argument("--vac-dir", type=Path, default=V.RUNS / os.environ.get("VAC_SRC", "vac"))
    p.add_argument("--sigma-path", type=str, default=V.MODEL_PATH)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--max-len", type=int, default=2048)
    p.add_argument("--n-boot", type=int, default=1000)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--cleanup-cache", action="store_true",
                   help="delete the downloaded PRM weights from HF_HOME after scoring to keep 0 GB disk overhead")
    args = p.parse_args()

    from transformers import AutoModel, AutoModelForTokenClassification, AutoTokenizer

    out_dir = V.RUNS / (f"{args.run_name}_smoke" if args.smoke else args.run_name)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device.type == "cuda" else torch.float32

    print(f"[prm_probe] loading Sigma tokenizer from {args.sigma_path}", flush=True)
    sigma_tok = AutoTokenizer.from_pretrained(args.sigma_path, trust_remote_code=True)
    panel = load_heldout_panel(args.d2_dir, args.vac_dir, args.d3_dir, sigma_tok, C2.BLOCK)
    if args.smoke:
        panel["items"] = panel["items"][:16]
    print(f"[prm_probe] held-out items={len(panel['items'])}, pairs={len(panel['val_br_pairs'])}", flush=True)

    is_skywork = "skywork" in args.prm_model.lower()
    print(f"[prm_probe] loading PRM {args.prm_model} (is_skywork={is_skywork})...", flush=True)
    t0 = time.time()
    prm_tok = AutoTokenizer.from_pretrained(args.prm_model, trust_remote_code=is_skywork)
    if is_skywork:
        prm_model = AutoModel.from_pretrained(
            args.prm_model, dtype=dtype, trust_remote_code=True
        ).to(device)
    else:
        prm_model = AutoModelForTokenClassification.from_pretrained(
            args.prm_model, dtype=dtype
        ).to(device)

    maps = score_with_prm(
        prm_model, prm_tok, panel["items"], is_skywork=is_skywork,
        batch_size=args.batch_size, max_len=args.max_len, device=device,
    )
    secs = time.time() - t0
    results = {
        agg: eval_branching_scores(sm, panel, n_boot=200 if args.smoke else args.n_boot)
        for agg, sm in maps.items()
    }
    res = {
        "prm_model": args.prm_model,
        "n_items": len(panel["items"]),
        "secs": secs,
        "results": results,
    }
    jdump(res, out_dir / "metrics.json")
    write_report(out_dir, res)
    print("\n" + (out_dir / "report.md").read_text(encoding="utf-8"), flush=True)

    if args.cleanup_cache:
        hf_home = Path(os.environ.get("HF_HOME", str(V.ROOT / ".cache" / "hf")))
        slug = "models--" + args.prm_model.replace("/", "--")
        target = hf_home / "hub" / slug
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)
            print(f"[prm_probe] cleaned cache: {target}", flush=True)


if __name__ == "__main__":
    main()
