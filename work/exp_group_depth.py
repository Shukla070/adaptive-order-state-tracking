"""A permutation-group task at four layers, stage A: does the number of Householder factors still
matter when the model is deep, and does the full model train at all?

Why (PLAN.md, 16 November). "Only the first layer needs the second factor" is established on Boxes
and not on MIMIC; both are text tasks. A group word problem is the structurally different test:
pure state tracking, no content to copy, and the place the factors were first shown to matter (at
one layer). Before asking WHICH layer needs the factors (stage B, registered separately), this
stage asks whether there is anything to place: at four layers, one factor per layer might already
be enough (depth can stand in for order on a solvable group), or the full model might not train.

Task: boxes_lib.PermGroupTask, as in the shared notebook: the input is a sequence of group
elements, the target at each position is the running product; trained at length 128, evaluated at
length 512 (1 000 sequences), token accuracy by position block.
Model: the pure-PyTorch DeltaProduct of the Boxes and MIMIC runs (width 128, 4 heads x 32),
every shape of a family at the same parameter count (the MLP width absorbs the difference).
Shapes (K = 2 for S3):
  four layers   [1,1,1,1] and [K,K,K,K], seeds 0-4            <- the reading
  one layer     [1] and [K], seeds 0-2                         <- controls: at one layer the
                published pattern is that one factor fails on S3 and two solve it; if that does
                not reproduce here, the fault is in this setup and the reading is void.
A run is SOLVED if its final token accuracy on the trained length (positions 0-127, 128 000
tokens) is 0.99 or more. Outcomes on group tasks are two-sided (a run solves or it does not), so
the reading is on counts of solved runs, not on means.

Reading, registered in PLAN.md before running (coded in read_stage_a):
  BASELINE FAILS          fewer than 4 of 5 [K,K,K,K] runs solve -> not a finding; fix the setup
  ORDER MATTERS AT DEPTH  at least 4 of 5 [K,K,K,K] solve and at most 1 of 5 [1,1,1,1]
  DEPTH SUFFICES          at least 4 of 5 of each solve -> nothing to place on this group
  UNCLEAR                 otherwise
  CONTROLS: AS PUBLISHED if [1] solves 0 of 3 and [K] at least 2 of 3; otherwise NOT AS PUBLISHED.

    python work/exp_group_depth.py --selftest
    python work/exp_group_depth.py --smoke
    nohup python -u work/exp_group_depth.py > results/group_depth.log 2>&1 &
    python work/exp_group_depth.py --summary
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl             # noqa: E402
import exp_boxes_order as eo       # noqa: E402
import exp_mimic_swap as sw        # noqa: E402

MUTANT = None                      # set only by the self-test
ORDER = {"S3": 2}                  # K: the larger number of factors per layer, by group
STEPS = {"S3": 12000}
LAYERS = 4
SEEDS, CONTROL_SEEDS = (0, 1, 2, 3, 4), (0, 1, 2)
SOLVED, MAJORITY = 0.99, 4
REF_D_FF = eo.REF_D_FF             # 455: the MLP width of the full shape, as on Boxes and MIMIC
SMOKE_STEPS = 300
OUT = os.path.join(REPO, "results", "group_depth.json")
CKPT = os.path.join(REPO, "checkpoints", "group_depth")


def shapes_for(group):
    """-> [(shape, seeds, family)]; a family shares one parameter budget."""
    k = ORDER[group]
    return [((1,) * LAYERS, SEEDS, "deep"), ((k,) * LAYERS, SEEDS, "deep"), ((1,), CONTROL_SEEDS, "one"), ((k,), CONTROL_SEEDS, "one")]


def name_of(shape):
    return "".join(str(n) for n in shape)


def run_key(group, shape, seed):
    return f"{group}|delta|shape{name_of(shape)}|seed{seed}"


def args_for(base, shape):
    return argparse.Namespace(**{**vars(base), "layers": len(shape), "n_h": max(shape)})


def widths(vocab, base, group):
    """MLP width per shape: the full shape of each family has width 455, the others are matched to it."""
    out = {}
    for fam in ("deep", "one"):
        fam_shapes = [s for s, _, f in shapes_for(group) if f == fam]
        full = max(fam_shapes, key=sum)
        target = bl.n_params(sw.build_shape(vocab, args_for(base, full), full, REF_D_FF))
        for s in fam_shapes:
            w = REF_D_FF if s == full or MUTANT == "width_unmatched" else sw.width_for(vocab, args_for(base, s), s, target)
            out[s] = (w, target)
    return out

# ----------------------------------------------------------------------------- scores and reading


def scores(final, group_names):
    """final: {position block: token accuracy}. -> accuracy on the trained length, mean beyond it, mean of all."""
    first = group_names[-1] if MUTANT == "in_len_last_block" else group_names[0]
    rest = [final[g] for g in group_names if g != first]
    return {"in_len": final[first], "beyond": sum(rest) / len(rest) if rest else float("nan"),
            "all": sum(final[g] for g in group_names) / len(group_names)}


def solved(in_len):
    return in_len >= (0.5 if MUTANT == "solved_half" else SOLVED)


def read_stage_a(n_full, n_one, of=len(SEEDS)):
    """n_full, n_one: solved runs of [K,K,K,K] and of [1,1,1,1], out of `of` each."""
    need = MAJORITY if of >= len(SEEDS) else of
    if n_full < need and MUTANT != "no_baseline_check":
        return "BASELINE FAILS"
    if n_one <= 1:
        return "ORDER MATTERS AT DEPTH"
    if n_one >= need:
        return "DEPTH SUFFICES"
    return "UNCLEAR"


def read_controls(n_k, n_1, of=len(CONTROL_SEEDS)):
    return "AS PUBLISHED" if n_1 == 0 and n_k >= max(1, of - 1) else "NOT AS PUBLISHED"


def summary(res):
    runs = res["runs"]
    lines = []
    for group in sorted({r["group"] for r in runs.values()}):
        k = ORDER[group]
        lines.append(f"{group}, K = {k}: token accuracy at the end of training; SOLVED = {SOLVED} or more on the trained length (positions 0-127)")
        count = {}
        for shape, seeds, fam in shapes_for(group):
            rs = [r for r in runs.values() if r["group"] == group and tuple(r["shape"]) == shape]
            if not rs:
                continue
            count[shape] = (sum(r["solved"] for r in rs), len(rs))
            lines.append(f"  {str(list(shape)):<13} solved {count[shape][0]}/{len(rs)}   trained length, sorted {sorted(round(r['in_len'], 3) for r in rs)}   "
                         f"beyond it (128-511), sorted {sorted(round(r['beyond'], 3) for r in rs)}   "
                         f"(d_ff {rs[0]['d_ff']}, {rs[0]['params']:,} parameters, {statistics.mean(r['minutes'] for r in rs):.0f} min/run)")
        full, one, ck, c1 = (k,) * LAYERS, (1,) * LAYERS, (k,), (1,)
        if full in count and one in count:
            done = count[full][1] == count[one][1] == len(SEEDS)
            v = read_stage_a(count[full][0], count[one][0], of=min(count[full][1], count[one][1]))
            lines.append(f"{group} STAGE A: {v}   ([{k}]x{LAYERS} solved {count[full][0]}/{count[full][1]}, [1]x{LAYERS} solved {count[one][0]}/{count[one][1]})"
                         + ("" if done else "   [INCOMPLETE]"))
        if ck in count and c1 in count:
            lines.append(f"{group} CONTROLS (one layer): {read_controls(count[ck][0], count[c1][0], of=count[ck][1])}   "
                         f"([1] solved {count[c1][0]}/{count[c1][1]}, [{k}] solved {count[ck][0]}/{count[ck][1]})"
                         + ("" if count[ck][1] == count[c1][1] == len(CONTROL_SEEDS) else "   [INCOMPLETE]"))
        bad = [key for key, r in runs.items() if r["group"] == group and (r.get("diverged") or r.get("truncated"))]
        if bad:
            lines.append(f"  WARNING: diverged or truncated: {', '.join(sorted(bad))}")
    return "\n".join(lines) if lines else "no runs saved yet"


def save_model(path, model, a, task, group, shape, seed, d_ff):
    torch.save({"state_dict": model.state_dict(), "kind": "group_shape", "group": group, "layer_orders": list(shape), "seed": seed,
                "d_ff": d_ff, "build": {k: getattr(a, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")},
                "vocab_size": task.vocab_size}, path)


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location="cpu")
    if ck.get("kind") != "group_shape":
        raise SystemExit("not a saved group-task model")
    a = bl.make_args(models="delta", **ck["build"])
    m = sw.build_shape(ck["vocab_size"], a, tuple(ck["layer_orders"]), ck["d_ff"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device), ck


def train_one(base, task, group, shape, seed, d_ff, steps, bs, device, save_dir=None):
    a = args_for(argparse.Namespace(**{**vars(base), "d_ff": d_ff, "group": group}), shape)
    with sw.Shaped(shape) as cap:
        r = bl.run_one(a, task, "delta", None, d_ff, seed, device, steps, bs)
    sc = scores(r["final"], task.group_names)
    late = [acc[task.group_names[0]] for _, acc in r["curve_eval"]][-4:]
    r.update(group=group, shape=list(shape), layer_orders=sw.layer_orders(cap.model), solved=bool(solved(sc["in_len"])),
             late_in_len=sum(late) / len(late) if late else None, **sc)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
        p = os.path.join(save_dir, f"{group}_shape{name_of(shape)}_seed{seed}.pt")
        save_model(p, cap.model, a, task, group, shape, seed, d_ff)
        r["checkpoint"] = os.path.relpath(p, REPO)
    return r, cap.model, a

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    task = bl.PermGroupTask("S3", train_len=16, eval_len=48, n_eval=20)
    small = bl.make_args(models="delta", d=32, heads=2, head_dim=16, log_every=1000, eval_every=4, quick_n=10)
    plan = shapes_for("S3")
    c.append((f"S3: four-layer shapes [1,1,1,1] and [2,2,2,2] on seeds 0-4, one-layer controls [1] and [2] on seeds 0-2",
              [(s, len(sd), f) for s, sd, f in plan] == [((1, 1, 1, 1), 5, "deep"), ((2, 2, 2, 2), 5, "deep"), ((1,), 3, "one"), ((2,), 3, "one")]))
    w = widths(task.vocab_size, small, "S3")
    ok = True
    sizes = {}
    for s, (width, target) in w.items():
        a = args_for(small, s)
        got = bl.n_params(sw.build_shape(task.vocab_size, a, s, width))
        step = bl.n_params(sw.build_shape(task.vocab_size, a, s, width + 1)) - got
        sizes[s] = got
        ok &= abs(got - target) <= step / 2 and sw.layer_orders(sw.build_shape(task.vocab_size, a, s, width)) == list(s)
    c.append((f"each shape is built with its own factors per layer and matched to its family's parameter budget "
              f"(widths { {name_of(s): v[0] for s, v in w.items()} })", ok and w[(1, 1, 1, 1)][0] > w[(2, 2, 2, 2)][0] == REF_D_FF))
    sc = scores({"a": 0.9, "b": 0.5, "c": 0.3}, ["a", "b", "c"])
    c.append(("scores: the trained length is the first position block (0.9), beyond it the mean of the rest (0.4), all 0.567",
              abs(sc["in_len"] - 0.9) < 1e-12 and abs(sc["beyond"] - 0.4) < 1e-12 and abs(sc["all"] - 1.7 / 3) < 1e-12))
    c.append(("solved: 0.995 on the trained length counts, 0.98 does not", solved(0.995) and not solved(0.98)))
    c.append(("reading: 5 and 0 solved -> ORDER MATTERS AT DEPTH; 5 and 1 -> the same; 5 and 5 -> DEPTH SUFFICES; 3 and 0 -> BASELINE FAILS; "
              "5 and 2 -> UNCLEAR",
              [read_stage_a(5, 0), read_stage_a(5, 1), read_stage_a(5, 5), read_stage_a(3, 0), read_stage_a(5, 2)]
              == ["ORDER MATTERS AT DEPTH", "ORDER MATTERS AT DEPTH", "DEPTH SUFFICES", "BASELINE FAILS", "UNCLEAR"]))
    c.append(("controls: [1] 0 of 3 and [K] 2 of 3 -> AS PUBLISHED; [1] 1 of 3 -> NOT; [K] 1 of 3 -> NOT",
              read_controls(2, 0) == "AS PUBLISHED" and read_controls(3, 1) == "NOT AS PUBLISHED" and read_controls(1, 0) == "NOT AS PUBLISHED"
              and read_controls(0, 0, of=1) == "NOT AS PUBLISHED"))
    with tempfile.TemporaryDirectory() as d:
        r, model, a = train_one(small, task, "S3", (2, 1, 1, 1), 0, 40, 8, 4, "cpu", save_dir=d)
        m2, ck = load_model(os.path.join(d, "S3_shape2111_seed0.pt"))
        b = next(task.eval_batches(4))
        model.eval(); m2.eval()
        with torch.no_grad():
            same = torch.allclose(model(b.x), m2(b.x))
        fresh = sw.build_shape(task.vocab_size, a, (2, 1, 1, 1), 40)
        trained = not all(torch.equal(x, y) for x, y in zip(model.state_dict().values(), fresh.state_dict().values()))
    c.append(("a run trains the shaped model (layers [2,1,1,1]), scores it, saves it, and it reloads to identical outputs",
              r["layer_orders"] == [2, 1, 1, 1] and ck["layer_orders"] == [2, 1, 1, 1] and same and trained and r["steps"] == 8
              and 0.0 <= r["in_len"] <= 1.0 and r["solved"] == solved(r["in_len"]) and r["late_in_len"] is not None
              and abs(r["in_len"] - r["final"][task.group_names[0]]) < 1e-12))
    return c


MUTANTS = ["width_unmatched", "in_len_last_block", "solved_half", "no_baseline_check"]


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks()
    for n, ok in base:
        print(f"  {'ok  ' if ok else 'FAIL'} {n}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        try:
            failed = [n for n, ok in _checks() if not ok]
        except Exception as e:  # noqa: BLE001
            failed = [f"crash: {type(e).__name__}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<18} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nexp_group_depth self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--groups", default="S3")
    ap.add_argument("--steps", type=int, default=0, help="0 = the registered number for the group")
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--quick_n", type=int, default=200)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--save_dir", default=CKPT, help="'' = do not save models")
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_STEPS} steps, seed 0 of every shape; writes nothing to the main results")
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.summary:
        print(summary(eo.load(args.out))); return
    if not selftest():
        sys.exit("self-test fails; refusing to train")
    if args.smoke:
        args.out, args.save_dir, args.steps, args.eval_every = args.out.replace(".json", "_smoke.json"), "", SMOKE_STEPS, 100
        if os.path.exists(args.out):
            os.remove(args.out)
    base = bl.make_args(models="delta", out=args.out, device=args.device, quick_n=args.quick_n, eval_every=args.eval_every)
    res = eo.load(args.out)
    for group in args.groups.split(","):
        task = bl.PermGroupTask(group)
        steps = args.steps or STEPS[group]
        w = widths(task.vocab_size, base, group)
        print(f"\n{task.train_len_desc}; {steps} steps, batch {args.batch_size}", flush=True)
        for s, (width, target) in w.items():
            print(f"    {str(list(s)):<13} d_ff {width}, params {bl.n_params(sw.build_shape(task.vocab_size, args_for(base, s), s, width)):,} (budget {target:,})", flush=True)
        plan = [(shape, seed) for seed in SEEDS for shape, seeds, _ in shapes_for(group) if seed in seeds]
        if args.smoke:
            plan = [(shape, 0) for shape, _, _ in shapes_for(group)]
        for shape, seed in plan:
            key = run_key(group, shape, seed)
            sig = json.dumps({"steps": steps, "bs": args.batch_size, "d_ff": w[shape][0], "lr": base.lr, "wd": base.wd, "warmup": base.warmup,
                              "d": base.d, "heads": base.heads, "head_dim": base.head_dim}, sort_keys=True)
            if res["runs"].get(key, {}).get("sig") == sig:
                continue
            print(f"\n>>> {key}  ({time.strftime('%H:%M')})", flush=True)
            r, _, _ = train_one(base, task, group, shape, seed, w[shape][0], steps, args.batch_size, args.device, args.save_dir or None)
            r["sig"] = sig
            res["runs"][key] = r
            bl.save_results(args.out, res)
            print(f"<<< {key}  trained length {r['in_len']:.4f}  beyond {r['beyond']:.4f}  {'SOLVED' if r['solved'] else 'not solved'}  "
                  f"({r['minutes']:.1f} min)", flush=True)
    s = summary(res)
    print("\n" + s)
    if args.smoke:
        print("(a smoke run: the verdict lines above only show that the summary works; nothing is learned in 300 steps)")
        full = sum(r["minutes"] / r["steps"] * STEPS[r["group"]] * (len(SEEDS) if len(r["shape"]) > 1 else len(CONTROL_SEEDS)) for r in res["runs"].values())
        ok = all(r["steps"] == SMOKE_STEPS and not r["diverged"] and r["layer_orders"] == r["shape"] for r in res["runs"].values())
        print(f"\nSMOKE {'OK' if ok else 'FAILED'}: the full run is estimated at {full / 60:.1f} h (training only; evaluations add to it)")
        sys.exit(0 if ok else 1)
    with open(args.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
