"""Single-block sign policy for the frozen round-2 C1 gradient. Run via run_sign.sh."""
import argparse
import hashlib
from pathlib import Path

import numpy as np

from . import cfgv as V
from . import cfg2 as C2
from . import data as D
from . import vac
from .day1 import noise_seed
from .day2 import require_math_verify
from .guide import arm_label, paired_ci


BLOCK_INDEX = 9
STEP = 4
SCALES = (0.05, 0.2, 0.8, 3.2)
ACTIONS = ("0", "+g", "-g")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def prefix_panel(rows, count, split, base, rng):
    """First count reachable prompts in a fixed random order, no outcome selection."""
    rows = sorted(rows, key=lambda r: r["uid"])
    order = rng.permutation(len(rows))
    panel = []
    for offset in range(0, len(rows), count):
        out = V.RUN_DIR / "prefix" / split / str(offset)
        jobs = []
        for i in order[offset:offset + count]:
            r = rows[i]
            jobs.append(dict(key=r["uid"], uid=r["uid"], gold=r["gold"], user=D.user_text(r),
                             prefix=[], seed=noise_seed(r["uid"], 20301), keep=True,
                             maxtok=V.BLOCK * BLOCK_INDEX))
        reason = vac.gen_stage("prefix_" + split, jobs, base, 1e18, vac.gpus(), out)
        records = vac.recs(out)
        if reason != "complete":
            raise SystemExit(f"Prefix generation interrupted: {reason}")
        for j in jobs:
            r = records[j["key"]]
            if r["finished"]:
                continue
            assert len(r["tokens"]) == BLOCK_INDEX * V.BLOCK
            panel.append(dict(j, item=len(panel), traj=j["uid"], blk=BLOCK_INDEX, prefix=r["tokens"]))
            if len(panel) == count:
                return panel
    raise ValueError(f"{split}: only {len(panel)} prompts reached block {BLOCK_INDEX}, requested {count}")


def collect(tag, panel, arms, base, head, repeats):
    """Resume from saved block tokens and missing (prompt, action, future seed) keys."""
    out = V.RUN_DIR / tag
    labels = [arm_label(*arm) for arm in arms]
    kind = "pilot" if repeats else "calib"
    for attempt in range(2):
        generated = vac.recs(out)
        blocks = vac.recs(out, "blocks*.jsonl")
        todo = []
        for it in panel:
            i = it["item"]
            stored = {l: blocks[f"{i}|{l}"]["tokens"] for l in labels if f"{i}|{l}" in blocks}
            keys = [f"{tag}|{i}|{l}|m{m}" for l in labels for m in range(repeats)]
            done = [k for k in keys if k in generated]
            if len(stored) != len(labels) or len(done) != len(keys):
                todo.append(dict(it, stored=stored, done=done))
        if not todo:
            return
        if vac.STOP.exists():
            raise SystemExit("STOP present; remove it to resume")
        spec = dict(tag=tag, out=str(out), arms=arms, M=repeats, t_star=STEP, head=head,
                    state_features=bool(repeats), **{k: base[k] for k in ("w", "tau", "add_bos")})
        codes = vac.wait(vac.spawn(kind, spec, vac.gpus(), todo))
        if any(codes):
            print(f"{tag}: worker codes {codes}; checking persisted rows", flush=True)
    blocks = vac.recs(out, "blocks*.jsonl")
    generated = vac.recs(out)
    for it in panel:
        for l in labels:
            i = it["item"]
            if f"{i}|{l}" not in blocks or any(f"{tag}|{i}|{l}|m{m}" not in generated for m in range(repeats)):
                raise RuntimeError(f"Incomplete {tag}, item {i}, arm {l}. Rerun to resume.")


def calibrate(panel, base, head):
    arms = [("0", 0)] + [(sign, a) for a in SCALES for sign in ACTIONS[1:]]
    collect("calibration", panel, arms, base, head, 0)
    blocks = vac.recs(V.RUN_DIR / "calibration", "blocks*.jsonl")
    curve = []
    for a in SCALES:
        different = []
        for it in panel:
            k = str(it["item"]) + "|"
            pos, neg = [blocks[k + arm_label(sign, a)]["tokens"] for sign in ACTIONS[1:]]
            different.append(pos != neg)
        curve.append(float(np.mean(different)))
    # Aim for distinct decoded blocks on 25% of states. Smallest amplitude wins ties.
    alpha = SCALES[min(range(len(curve)), key=lambda i: abs(curve[i] - 0.25))]
    vac.jdump(dict(scales=SCALES, fraction_different_blocks=curve, selected=alpha),
              V.RUN_DIR / "calibration.json")
    if max(curve) == 0:
        raise RuntimeError("No calibration prefix changed between signs. See calibration.json.")
    return alpha


def outcomes(split, panel, alpha, repeats, base, head):
    arms = [("0", 0), ("+g", alpha), ("-g", alpha)]
    x, y = [], []
    for start in range(0, len(panel), 64):
        batch = panel[start:start + 64]
        tag = f"{split}_{start:04d}"
        collect(tag, batch, arms, base, head, repeats)
        out = V.RUN_DIR / tag
        blocks = vac.recs(out, "blocks*.jsonl")
        rewards = vac.grade(out, out / "rewards.jsonl")
        for it in batch:
            i = it["item"]
            x.append(blocks[f"{i}|0"]["features"])
            # Identical committed tokens imply the same continuation under shared noise.
            # Use one observed continuation for equivalent actions even across bf16 batches.
            representative = {}
            labels = []
            for arm in arms:
                label = arm_label(*arm)
                tokens = tuple(blocks[f"{i}|{label}"]["tokens"])
                labels.append(representative.setdefault(tokens, label))
            y.append([[rewards[f"{tag}|{i}|{label}|m{m}"]["reward"] for label in labels]
                      for m in range(repeats)])
        discord = np.ptp(np.asarray(y), axis=2) > 0
        print(f"{split}: {len(y)}/{len(panel)} states; {discord.sum()}/{discord.size} discordant triples",
              flush=True)
    return np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def fit(x, y):
    """Two regularized linear heads for paired gains relative to the zero action."""
    mu, sd = x.mean(0), x.std(0).clip(1e-5)
    z = (x - mu) / sd
    gain = (y[:, :, 1:] - y[:, :, :1]).mean(1)
    bias = gain.mean(0)
    weights = np.linalg.solve(z.T @ z + len(x) * np.eye(z.shape[1]), z.T @ (gain - bias))
    return dict(mu=mu, sd=sd, weights=weights, bias=bias)


def choose(model, x):
    gains = ((x - model["mu"]) / model["sd"]) @ model["weights"] + model["bias"]
    return np.column_stack([np.zeros(len(x)), gains]).argmax(1)


def evaluate(model, x, y, train_y, panel):
    choices = choose(model, x)
    values = y.mean(1)
    selected = values[np.arange(len(x)), choices]
    fixed = 1 + train_y[:, :, 1:].mean((0, 1)).argmax()
    baselines = {"zero": values[:, 0], "fixed_sign": values[:, fixed],
                 "random_sign": values[:, 1:].mean(1)}
    groups = [it["uid"] for it in panel]
    return dict(n_prompts=len(panel), policy_accuracy=float(selected.mean()), fixed_sign=ACTIONS[fixed],
                action_counts=dict(zip(ACTIONS, np.bincount(choices, minlength=3).tolist())),
                discordant_triples=int((np.ptp(y, axis=2) > 0).sum()), triples=int(y.shape[0] * y.shape[1]),
                comparisons={name: dict(accuracy=float(score.mean()), delta=paired_ci((selected - score).tolist(), groups, 2000))
                             for name, score in baselines.items()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--eval", type=int, default=200)
    parser.add_argument("--calibration", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=2)
    parser.add_argument("--head", type=Path, default=V.RUNS / "vac" / "heads_r2" / "c1.pt")
    args = parser.parse_args()
    if min(args.train, args.eval, args.calibration, args.repeats) < 1:
        parser.error("All sample counts must be positive")
    if V.SAMPLER != "ddim" or V.STEPS <= STEP or V.CAP < (BLOCK_INDEX + 2) * V.BLOCK:
        parser.error("Requires DDIM, step 4 and room to continue after block 9")
    if V.RUN_NAME in ("vac", "day1", "day2", "day3"):
        parser.error("Use run_sign.sh or set VAC_RUN to a dedicated sign run")
    require_math_verify()
    d2_config = vac.jload(V.D2_DIR / "config.json")
    if d2_config is None or d2_config.get("POOL_TEST") is not False:
        raise SystemExit("Expected a Day-2 train-only collection (POOL_TEST=false) for the held-out comparison")
    base = vac.baseline()
    root = V.RUN_DIR
    root.mkdir(parents=True, exist_ok=True)
    files = [args.head, V.D2_DIR / "proj.pt", D.DATA / "math_train12k.jsonl", D.DATA / "dev_ids.json"]
    identity = dict(version=1, train=args.train, evaluation=args.eval, calibration=args.calibration,
                    repeats=args.repeats, base=base, files=[digest(p) for p in files], model=V.MODEL_PATH,
                    block=V.BLOCK, steps=V.STEPS, schedule=V.SCHEDULE, cap=V.CAP, seed=V.SEED,
                    thinking=C2.ENABLE_THINKING, slots=V.SLOTS)
    saved = vac.jload(root / "identity.json")
    if saved != identity and (saved is not None or any(root.iterdir())):
        raise SystemExit("Run identity differs or directory contains unrelated output. Use a fresh SIGN_RUN.")
    vac.jdump(identity, root / "identity.json")
    head = dict(path=str(args.head.resolve()), type="c1", name="c1_r2")
    rows = [r for r in D.load("math_train12k") if r["level"] in (4, 5)]
    dev = {r["uid"] for r in D.dev_rows(500)}
    train = [r for r in rows if r["uid"].startswith("train/") and r["uid"] not in dev]
    evaluation = [r for r in rows if r["uid"].startswith("test/")]
    rng = np.random.default_rng(V.SEED + 6293)
    panel = prefix_panel(train, args.calibration + args.train, "train", base, rng)
    alpha = calibrate(panel[:args.calibration], base, head)
    x, y = outcomes("train", panel[args.calibration:], alpha, args.repeats, base, head)
    model = fit(x, y)
    np.savez(root / "policy.npz", **model, alpha=alpha, actions=ACTIONS)
    test = prefix_panel(evaluation, args.eval, "eval", base, rng)
    xt, yt = outcomes("eval", test, alpha, args.repeats, base, head)
    result = evaluate(model, xt, yt, y, test)
    result.update(alpha=alpha, train_states=len(x), train_discordant=int((np.ptp(y, axis=2) > 0).sum()))
    vac.jdump(result, root / "result.json")
    lines = ["# Sign selection at block 9, step 4", "",
             f"Held-out prompts reaching block 9: {len(test)}. Paired future seeds per prompt: {args.repeats}.",
             f"Selected alpha: {alpha}. Action counts: {result['action_counts']}.",
             f"Discordant evaluation triples: {result['discordant_triples']} / {result['triples']}.",
             "", f"Learned policy accuracy: {result['policy_accuracy']:.2%}", "",
             "| Control | Accuracy | Policy minus control (pp), 95% prompt bootstrap CI |",
             "|---|---:|---:|"]
    for name, record in result["comparisons"].items():
        d = record["delta"]
        lines.append(f"| {name} | {record['accuracy']:.2%} | {100*d['mean']:+.2f} "
                     f"[{100*d['lo']:+.2f}, {100*d['hi']:+.2f}] |")
    (root / "report.md").write_text("\n".join(lines)+"\n", encoding="utf8")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
