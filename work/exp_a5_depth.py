"""The alternating group A5 at four layers, stage A: does the number of Householder factors matter when
the model is deep, on a group that is not solvable?

Why (PLAN.md, 17 November). On S3, four stacked one-factor layers solved the task in 5 of 5 runs,
although one layer needs two factors: on S3 depth replaced order and there was nothing to place. S3 is
solvable (it breaks into a 2-element and a 3-element part, and stacked layers can take one part each).
A5 is the smallest group that cannot be broken up that way: by the Krohn-Rhodes theorem any stack of
layers that tracks A5 must contain a layer that itself carries A5. In one layer, one factor per token
cannot represent A5 at all: every faithful real representation sends each non-identity element to a
rotation-like matrix that differs from the identity in rank 2 or more, and a single generalised
Householder factor differs from it in rank 1. Whether a stack of one-factor layers finds a way round
this is the question.

Task: running product in A5 (the 60 even permutations of 5 objects), every input drawn uniformly from
all 60 elements; otherwise as boxes_lib.PermGroupTask (trained at length 128, evaluated at 512, 1 000
sequences, token accuracy by position block). Model and training as the S3 stage (work/exp_group_depth.py,
imported): the pure-PyTorch DeltaProduct, width 128, 4 heads x 32, batch 64, constant learning rate
1e-3; 24 000 steps (twice the S3 budget; A5 took 5-20 thousand steps to leave its plateau at one layer
in October). Every shape of a family at the same parameter count.
Shapes:
  four layers   [1,1,1,1] and [2,2,2,2], seeds 0-4               <- the reading
  one layer     [1], [2] and [3], seeds 0-2                       <- controls
A run is SOLVED if its LATE AVERAGE on the trained length (mean of the last four quick evaluations,
200 sequences each, positions 0-127) is 0.99 or more. (Rule recorded 17 November after the S3 stage,
whose two misses were last-step dips.)

Readings, registered in PLAN.md before running (coded in read_stage_a, read_controls):
  DEPTH SUFFICES          at least 4 of 5 [1,1,1,1] solve (a one-factor model that solves needs no baseline)
  ORDER MATTERS AT DEPTH  otherwise, if at least 4 of 5 [2,2,2,2] solve and at most 1 of 5 [1,1,1,1]
  BASELINE FAILS          otherwise, if fewer than 4 of 5 [2,2,2,2] solve
  UNCLEAR                 otherwise
  CONTROLS: TASK SUSPECT if any one-layer [1] run solves (impossible exactly; points to a fault in the
            task or the scoring, and voids the stage); AS EXPECTED if [1] solves 0 of 3 and [3] at least
            2 of 3; ONE LAYER NOT LEARNED otherwise. One-layer [2]: k of 3 reported, not read.

    python work/exp_a5_depth.py --selftest
    python work/exp_a5_depth.py --smoke
    nohup python -u work/exp_a5_depth.py > results/a5_depth.log 2>&1 &
    python work/exp_a5_depth.py --summary
"""
from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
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
import exp_group_depth as gd       # noqa: E402
import exp_mimic_swap as sw        # noqa: E402

MUTANT = None                      # set only by the self-test
GROUP = "A5"
STEPS = 24000
LAYERS = 4
SEEDS, CONTROL_SEEDS = (0, 1, 2, 3, 4), (0, 1, 2)
SOLVED, MAJORITY, LATE = 0.99, 4, 4
REF_D_FF = gd.REF_D_FF
SMOKE_STEPS = 300
OUT = os.path.join(REPO, "results", "a5_depth.json")
CKPT = os.path.join(REPO, "checkpoints", "a5_depth")


def parity(p):
    return sum(p[i] > p[j] for i in range(len(p)) for j in range(i + 1, len(p))) % 2


class AltGroupTask(bl.PermGroupTask):
    """Running product in A_n: as PermGroupTask, restricted to the even permutations."""

    def __init__(self, n=5, train_len=128, eval_len=512, n_eval=1000):
        perms = [p for p in itertools.permutations(range(n)) if parity(p) == 0 or MUTANT == "all_perms"]
        idx = {p: i for i, p in enumerate(perms)}
        self.perms = perms
        self.table = torch.tensor([[idx[tuple(a[b[i]] for i in range(n))] for b in perms] for a in perms])
        self.identity = idx[tuple(range(n))]
        self.vocab_size, self.train_len, self.eval_len, self.n_eval = len(perms), train_len, eval_len, n_eval
        edges = list(range(0, eval_len, train_len)) + [eval_len]
        self.group_names = [f"pos[{a}:{b})" for a, b in zip(edges[:-1], edges[1:])]
        self.train_len_desc = f"A{n}, train length {train_len}, eval length {eval_len}"

    def _make(self, bs, T, gen):
        x, y = super()._make(bs, T, gen)
        if MUTANT == "targets_shifted":
            y = torch.roll(y, 1, dims=1)
        return x, y


def shapes_for():
    """-> [(shape, seeds, family)]; a family shares one parameter budget."""
    return [((1,) * LAYERS, SEEDS, "deep"), ((2,) * LAYERS, SEEDS, "deep"),
            ((1,), CONTROL_SEEDS, "one"), ((2,), CONTROL_SEEDS, "one"), ((3,), CONTROL_SEEDS, "one")]


def widths(vocab, base):
    """MLP width per shape: the largest shape of each family has width 455, the others are matched to it."""
    out = {}
    for fam in ("deep", "one"):
        fam_shapes = [s for s, _, f in shapes_for() if f == fam]
        full = max(fam_shapes, key=sum)
        target = bl.n_params(sw.build_shape(vocab, gd.args_for(base, full), full, REF_D_FF))
        for s in fam_shapes:
            w = REF_D_FF if s == full else sw.width_for(vocab, gd.args_for(base, s), s, target)
            out[s] = (w, target)
    return out

# ----------------------------------------------------------------------------- readings


def late_score(r):
    return r["in_len"] if MUTANT == "decide_on_final" else r["late_in_len"]


def solved(r):
    return late_score(r) is not None and late_score(r) >= SOLVED


def read_stage_a(n_full, n_one, of=len(SEEDS)):
    need = min(MAJORITY, of)
    if MUTANT == "baseline_first" and n_full < need:
        return "BASELINE FAILS"
    if n_one >= need:
        return "DEPTH SUFFICES"
    if n_full >= need and n_one <= 1:
        return "ORDER MATTERS AT DEPTH"
    if n_full < need:
        return "BASELINE FAILS"
    return "UNCLEAR"


def read_controls(n1, n3, of=len(CONTROL_SEEDS)):
    if n1 > 0:
        return "TASK SUSPECT"
    return "AS EXPECTED" if n3 >= max(1, of - 1) else "ONE LAYER NOT LEARNED"


def summary(res):
    runs = res["runs"]
    if not runs:
        return "no runs saved yet"
    lines = [f"{GROUP}: SOLVED = late average (mean of the last {LATE} quick evaluations) of {SOLVED} or more on the trained length (positions 0-127)"]
    count = {}
    for shape, seeds, fam in shapes_for():
        rs = [r for r in runs.values() if tuple(r["shape"]) == shape]
        if not rs:
            continue
        count[shape] = (sum(solved(r) for r in rs), len(rs))
        lines.append(f"  {str(list(shape)):<13} solved {count[shape][0]}/{len(rs)}   late average, sorted {sorted(round(r['late_in_len'], 3) for r in rs if r['late_in_len'] is not None)}   "
                     f"final, sorted {sorted(round(r['in_len'], 3) for r in rs)}   beyond the trained length (final), sorted "
                     f"{sorted(round(r['beyond'], 3) for r in rs)}   (d_ff {rs[0]['d_ff']}, {rs[0]['params']:,} parameters, "
                     f"{statistics.mean(r['minutes'] for r in rs):.0f} min/run)")
    full, one = (2,) * LAYERS, (1,) * LAYERS
    if full in count and one in count:
        done = count[full][1] == count[one][1] == len(SEEDS)
        v = read_stage_a(count[full][0], count[one][0], of=min(count[full][1], count[one][1]))
        lines.append(f"{GROUP} STAGE A: {v}   ([2]x{LAYERS} solved {count[full][0]}/{count[full][1]}, [1]x{LAYERS} solved {count[one][0]}/{count[one][1]})"
                     + ("" if done else "   [INCOMPLETE]"))
    if (1,) in count and (3,) in count:
        done = count[(1,)][1] == count[(3,)][1] == len(CONTROL_SEEDS)
        two = f", [2] solved {count[(2,)][0]}/{count[(2,)][1]} (reported, not read)" if (2,) in count else ""
        lines.append(f"{GROUP} CONTROLS (one layer): {read_controls(count[(1,)][0], count[(3,)][0], of=count[(3,)][1])}   "
                     f"([1] solved {count[(1,)][0]}/{count[(1,)][1]}, [3] solved {count[(3,)][0]}/{count[(3,)][1]}{two})"
                     + ("" if done else "   [INCOMPLETE]"))
    bad = [k for k, r in runs.items() if r.get("diverged") or r.get("truncated")]
    if bad:
        lines.append(f"  WARNING: diverged or truncated: {', '.join(sorted(bad))}")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    t = AltGroupTask()
    perms = t.perms
    order = collections.Counter()
    for i in range(len(perms)):
        k, p = 1, i
        while p != t.identity:
            p, k = int(t.table[i, p]), k + 1
        order[k if i != t.identity else 1] += 1
    nonab = any(int(t.table[a, b]) != int(t.table[b, a]) for a in range(5) for b in range(len(perms)))
    c.append((f"A5: 60 even permutations, closed under the product, element orders {dict(sorted(order.items()))} "
              "(A5's: 1 of order 1, 15 of order 2, 20 of order 3, 24 of order 5), not commutative",
              t.vocab_size == 60 and all(parity(p) == 0 for p in perms) and dict(order) == {1: 1, 2: 15, 3: 20, 5: 24} and nonab
              and int(t.table.min()) >= 0 and int(t.table.max()) < 60))
    small_t = AltGroupTask(train_len=12, eval_len=36, n_eval=8)
    g = torch.Generator().manual_seed(0)
    b = small_t.train_batch(3, g)
    ok = True
    for row in range(3):
        cur = tuple(range(5))
        for s in range(12):
            a = small_t.perms[int(b.x[row, s])]
            cur = tuple(a[cur[i]] for i in range(5))
            ok &= small_t.perms[int(b.y[row, s])] == cur
    eb = next(small_t.eval_batches(4))
    c.append(("targets are the running product g_t o ... o g_1, recomputed from the permutations themselves; the evaluation "
              "sequences have length 36 in three position blocks",
              ok and eb.x.shape == (4, 36) and small_t.group_names == ["pos[0:12)", "pos[12:24)", "pos[24:36)"]
              and sorted(set(eb.group.flatten().tolist())) == [0, 1, 2]))
    plan = shapes_for()
    c.append(("four-layer [1,1,1,1] and [2,2,2,2] on seeds 0-4; one-layer controls [1], [2], [3] on seeds 0-2",
              [(s, len(sd)) for s, sd, _ in plan] == [((1, 1, 1, 1), 5), ((2, 2, 2, 2), 5), ((1,), 3), ((2,), 3), ((3,), 3)]))
    small = bl.make_args(models="delta", d=32, heads=2, head_dim=16, log_every=1000, eval_every=4, quick_n=6)
    w = widths(t.vocab_size, small)
    ok = True
    for s, (width, target) in w.items():
        a = gd.args_for(small, s)
        got = bl.n_params(sw.build_shape(t.vocab_size, a, s, width))
        step = bl.n_params(sw.build_shape(t.vocab_size, a, s, width + 1)) - got
        ok &= abs(got - target) <= step / 2 and sw.layer_orders(sw.build_shape(t.vocab_size, a, s, width)) == list(s)
    c.append((f"each shape has its own factors per layer and its family's parameter budget (widths { {gd.name_of(s): v[0] for s, v in w.items()} })",
              ok and w[(2, 2, 2, 2)][0] == w[(3,)][0] == REF_D_FF and w[(1,)][0] > w[(2,)][0] > w[(3,)][0]))
    r_dip = {"in_len": 0.983, "late_in_len": 0.996}
    r_bad = {"in_len": 0.999, "late_in_len": 0.95}
    c.append(("solved is decided on the late average: a last-step dip (final 0.983, late 0.996) counts; a lucky last step "
              "(final 0.999, late 0.95) does not", solved(r_dip) and not solved(r_bad)))
    c.append(("reading: one-factor 4/5 -> DEPTH SUFFICES even with the baseline at 2/5; 5 and 0 -> ORDER MATTERS AT DEPTH; "
              "3 and 0 -> BASELINE FAILS; 5 and 2 -> UNCLEAR",
              [read_stage_a(2, 4), read_stage_a(5, 0), read_stage_a(5, 1), read_stage_a(3, 0), read_stage_a(5, 2)]
              == ["DEPTH SUFFICES", "ORDER MATTERS AT DEPTH", "ORDER MATTERS AT DEPTH", "BASELINE FAILS", "UNCLEAR"]))
    c.append(("controls: [1] solving at all -> TASK SUSPECT; [1] 0 and [3] 2 of 3 -> AS EXPECTED; [3] 1 of 3 -> ONE LAYER NOT LEARNED",
              read_controls(1, 3) == "TASK SUSPECT" and read_controls(0, 2) == "AS EXPECTED" and read_controls(0, 1) == "ONE LAYER NOT LEARNED"))
    with tempfile.TemporaryDirectory() as d:
        r, model, a = gd.train_one(small, small_t, GROUP, (2, 1, 1, 1), 0, 40, 8, 4, "cpu", save_dir=d)
        m2, ck = gd.load_model(os.path.join(d, f"{GROUP}_shape2111_seed0.pt"))
        model.eval(); m2.eval()
        with torch.no_grad():
            same = torch.allclose(model(eb.x), m2(eb.x))
    c.append(("a run on A5 trains the shaped model (layers [2,1,1,1]), records a late average, saves it, and it reloads to identical outputs",
              r["layer_orders"] == [2, 1, 1, 1] and ck["layer_orders"] == [2, 1, 1, 1] and same and r["late_in_len"] is not None
              and r["steps"] == 8 and m2.blocks[0].mix.delta.n_h == 2))
    return c


MUTANTS = ["all_perms", "targets_shifted", "decide_on_final", "baseline_first"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<16} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nexp_a5_depth self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--eval_every", type=int, default=1000)
    ap.add_argument("--quick_n", type=int, default=200)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--save_dir", default=CKPT, help="'' = do not save models")
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true", help=f"{SMOKE_STEPS} steps, seed 0 of every shape; writes only a smoke file")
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
    task = AltGroupTask()
    w = widths(task.vocab_size, base)
    print(f"\n{task.train_len_desc}; {args.steps} steps, batch {args.batch_size}", flush=True)
    for s, (width, target) in w.items():
        print(f"    {str(list(s)):<13} d_ff {width}, params {bl.n_params(sw.build_shape(task.vocab_size, gd.args_for(base, s), s, width)):,} (budget {target:,})", flush=True)
    plan = [(shape, seed) for seed in SEEDS for shape, seeds, _ in shapes_for() if seed in seeds]
    if args.smoke:
        plan = [(shape, 0) for shape, _, _ in shapes_for()]
    for shape, seed in plan:
        key = gd.run_key(GROUP, shape, seed)
        sig = json.dumps({"steps": args.steps, "bs": args.batch_size, "d_ff": w[shape][0], "lr": base.lr, "wd": base.wd, "warmup": base.warmup,
                          "d": base.d, "heads": base.heads, "head_dim": base.head_dim, "quick_n": args.quick_n, "eval_every": args.eval_every}, sort_keys=True)
        if res["runs"].get(key, {}).get("sig") == sig:
            continue
        print(f"\n>>> {key}  ({time.strftime('%H:%M')})", flush=True)
        r, _, _ = gd.train_one(base, task, GROUP, shape, seed, w[shape][0], args.steps, args.batch_size, args.device, args.save_dir or None)
        r["sig"], r["solved"] = sig, bool(solved(r))
        res["runs"][key] = r
        bl.save_results(args.out, res)
        late = "none" if r["late_in_len"] is None else f"{r['late_in_len']:.4f}"
        print(f"<<< {key}  trained length: late {late} final {r['in_len']:.4f}  beyond {r['beyond']:.4f}  "
              f"{'SOLVED' if r['solved'] else 'not solved'}  ({r['minutes']:.1f} min)", flush=True)
    s = summary(res)
    print("\n" + s)
    if args.smoke:
        print("(a smoke run: the verdict lines above only show that the summary works; nothing is learned in 300 steps)")
        full = sum(r["minutes"] / r["steps"] * STEPS * (len(SEEDS) if len(r["shape"]) > 1 else len(CONTROL_SEEDS)) for r in res["runs"].values())
        ok = all(r["steps"] == SMOKE_STEPS and not r["diverged"] and r["layer_orders"] == r["shape"] for r in res["runs"].values())
        print(f"\nSMOKE {'OK' if ok else 'FAILED'}: the full run is estimated at {full / 60:.1f} h (training only; evaluations add about 10%)")
        sys.exit(0 if ok else 1)
    with open(args.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
