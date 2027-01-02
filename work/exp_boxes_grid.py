"""Boxes: every fixed order per layer, [a, b] with a, b in {1, 2, 3}, at an equal parameter count.

Why (audit of 11 November, Phase 1 item 1). The gate's result on Boxes is a per-layer shape: 2
factors in the first layer, 1 in the second. With two layers and up to three factors there are only
nine such shapes, and so far only four have been trained ([1,1], [2,2], [3,3] in the fixed sweep and
[2,1] as "the layer at the gate's order"). No model with MORE factors in the second layer than in the
first has ever been trained. Two questions follow, and neither needs the gate:

  Q1  Is a factor worth more in the first layer than in the second?  [2,1] v [1,2], [3,1] v [1,3],
      [3,2] v [2,3]: the same total, the layers swapped.
  Q2  Would simply training the nine shapes have found the gate's answer?  The cheapest shape whose
      median is within 0.03 of the best median, and the shapes no other shape beats on both cost and
      accuracy.
  Q3  (check) Does [2,1] keep its accuracy without the wider MLP that parameter matching gives it
      (522 against fixed 2's 455)?  [2,1] at width 455.

Runs. Five new shapes ([1,2], [1,3], [2,3], [3,1], [3,2]) and the width check, seeds 0-4 each: 30
runs of 16 000 steps, the settings of the fixed sweep (exp_boxes_order.py) and of [2,1]
(exp_boxes_gate.py), whose training loop this script calls unchanged. Reused, not re-run: [1,1],
[2,2], [3,3] seeds 0-4 from results/boxes_order.json and [2,1] seeds 0-4 from results/boxes_gate.json
(the self-test shows the builder used here gives boxes_lib's fixed-n network for [n,n]: loaded with
its weights it gives the same output; the initial random draw differs, as between any two seeds). Every score is the late average (mean E over the last 4 quick evaluations,
E = mean exact match on 3, 4 and 5+ operations), never the final step.

The readings and the prediction are registered in PLAN.md before any run.

    python work/exp_boxes_grid.py --selftest
    python work/exp_boxes_grid.py --smoke          # 6 configurations x 150 steps: builds, fits the GPU, trains
    nohup python -u work/exp_boxes_grid.py > results/boxes_grid.log 2>&1 &     # resumable
    python work/exp_boxes_grid.py --summary
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl           # noqa: E402
import exp_boxes_gate as bg      # noqa: E402
import exp_boxes_order as eo     # noqa: E402
import exp_med_gate as mg        # noqa: E402   (exact one-sided Mann-Whitney)

import torch                     # noqa: E402

MUTANT = None                                        # set only by the self-test
NEW_SHAPES = [(1, 2), (1, 3), (2, 3), (3, 1), (3, 2)]
ALL_SHAPES = [(a, b) for a in (1, 2, 3) for b in (1, 2, 3)]
SWAPS = [((2, 1), (1, 2)), ((3, 1), (1, 3)), ((3, 2), (2, 3))]     # (first-heavy, second-heavy), equal totals
SEEDS = (0, 1, 2, 3, 4)
WIDTH_CHECK = ((2, 1), 455)                          # [2,1] with fixed 2's MLP width instead of the matched 522
TOL = 0.03                                           # "as accurate as": the project's tolerance throughout
P_YES = 0.05
TARGET = bg.TARGET_PARAMS
SWEEP_JSON = os.path.join(REPO, "results", "boxes_order.json")
GATE_JSON = os.path.join(REPO, "results", "boxes_gate.json")
OUT = os.path.join(REPO, "results", "boxes_grid.json")
GATE_SHAPE = (2, 1)

# ----------------------------------------------------------------------------- building


def mode_of(shape):
    """Registers the shape with exp_boxes_gate's builder and returns its mode name."""
    a, b = shape
    if MUTANT == "swap_layers":
        a, b = b, a
    m = f"grid{shape[0]}{shape[1]}"
    bg.FIXED_ORDERS[m] = (a, b)
    return m


def width_of(vocab, base, shape):
    """MLP width that brings the shape to the reference parameter count (469,120)."""
    if MUTANT == "no_match":
        return 455
    return bg.matched_d_ff(vocab, base, mode_of(shape), TARGET)


def run_key(shape, d_ff, seed):
    return f"boxes_grid|{shape[0]}{shape[1]}|dff{d_ff}|seed{seed}"

# ----------------------------------------------------------------------------- scores already on disk


def late_of_sweep(run):
    """Late average of a fixed-sweep run (boxes_order.json stores the curve, not the late average)."""
    if MUTANT == "final_not_late":
        return run["extrap"]
    return bg.late_mean(run["curve_eval"])


def reused(sweep_json=SWEEP_JSON, gate_json=GATE_JSON, seeds=SEEDS):
    """{shape: {seed: late E}} for [1,1], [2,2], [3,3] (the sweep) and [2,1] (exp_boxes_gate)."""
    out = {}
    if os.path.exists(sweep_json):
        for r in json.load(open(sweep_json))["runs"].values():
            if r.get("model", "delta") == "delta" and r["seed"] in seeds and r.get("steps") == eo.STEPS:
                out.setdefault((r["n_h"], r["n_h"]), {})[r["seed"]] = late_of_sweep(r)
    if os.path.exists(gate_json):
        for r in json.load(open(gate_json))["runs"].values():
            if r["mode"] == "fixed21" and r["seed"] in seeds and r.get("late_E") is not None:
                out.setdefault(GATE_SHAPE, {})[r["seed"]] = r["late_E"]
    return out


def table(res, extra=None):
    """{shape: sorted late E over SEEDS} for the nine matched shapes, new runs and reused ones together."""
    t = {s: dict(v) for s, v in (extra if extra is not None else reused()).items()}
    for r in res["runs"].values():
        if r.get("matched") and r.get("late_E") is not None:
            t.setdefault(tuple(r["shape"]), {})[r["seed"]] = r["late_E"]
    return {s: sorted(v.values()) for s, v in t.items()}

# ----------------------------------------------------------------------------- readings (pure)


def p_lower(a, b):
    """Exact one-sided Mann-Whitney p that `a` tends to be LOWER than `b` (ties get mid-ranks):
    the share of all ways to pick len(a) of the pooled values whose rank sum is no larger than a's.
    Counted by dynamic programming over doubled mid-ranks, so 15 v 15 is instant (listing the
    155 million splits, as exp_med_gate.mw_p_below does, is not)."""
    pooled = sorted(list(a) + list(b))
    rank2 = {}
    i = 0
    while i < len(pooled):
        j = i
        while j + 1 < len(pooled) and pooled[j + 1] == pooled[i]:
            j += 1
        rank2[pooled[i]] = i + j + 2                  # 2 x mid-rank (ranks from 1)
        i = j + 1
    r_all = [rank2[v] for v in pooled]
    obs = sum(rank2[v] for v in a)
    n, top = len(a), sum(r_all)
    ways = [[0] * (top + 1) for _ in range(n + 1)]   # ways[k][s]: subsets of size k with doubled rank sum s
    ways[0][0] = 1
    for r in r_all:
        for k in range(n, 0, -1):
            wk, wk1 = ways[k], ways[k - 1]
            for sm in range(top, r - 1, -1):
                if wk1[sm - r]:
                    wk[sm] += wk1[sm - r]
    total = sum(ways[n])
    return sum(ways[n][:obs + 1]) / total


def cost(shape):
    return shape[0] if MUTANT == "cost_first_layer_only" else shape[0] + shape[1]


def read_q1(t):
    """Pooled over the three swaps: first-heavy shapes against second-heavy ones (15 v 15 runs)."""
    first = [e for f, _ in SWAPS for e in t.get(f, [])]
    second = [e for _, s in SWAPS for e in t.get(s, [])]
    if MUTANT == "q1_sides_reversed":
        first, second = second, first
    pairs = [(f, s, statistics.median(t[f]), statistics.median(t[s])) for f, s in SWAPS if f in t and s in t]
    higher = sum(mf > ms for _, _, mf, ms in pairs)
    p = p_lower(second, first)                       # small: second-heavy runs tend to score lower
    q = p_lower(first, second)
    if p < P_YES and higher == len(pairs):
        verdict = "FIRST LAYER"
    elif q < P_YES and higher == 0:
        verdict = "SECOND LAYER"
    else:
        verdict = "NO DIFFERENCE SHOWN"
    return verdict, p, q, pairs


def cheapest_within(med, tol=TOL):
    """The cheapest shape whose median is within tol of the best median; ties in cost go to the higher median."""
    best = max(med.values())
    ok = [s for s in med if med[s] >= best - (0.0 if MUTANT == "no_tolerance" else tol)]
    return min(ok, key=lambda s: (cost(s), -med[s]))


def frontier(med):
    """Shapes that no other shape beats on both counts (cost no higher and median higher, or cheaper and no lower)."""
    out = []
    for s in med:
        beaten = any((cost(o) <= cost(s) and med[o] > med[s]) or (cost(o) < cost(s) and med[o] >= med[s]) for o in med if o != s)
        if not beaten:
            out.append(s)
    return sorted(out, key=cost)


def read_q3(matched, unmatched, tol=TOL):
    d = statistics.median(matched) - statistics.median(unmatched)
    return ("KEEPS ACCURACY" if d <= tol else "NEEDS THE WIDER MLP"), d

# ----------------------------------------------------------------------------- summary


def summary(res, extra=None):
    t = table(res, extra)
    lines = ["Boxes, fixed orders per layer [layer 1, layer 2], equal parameters; late averages; seeds 0-4"]
    mins = {}
    for r in res["runs"].values():
        if r.get("matched"):
            mins.setdefault(tuple(r["shape"]), []).append(r["minutes"])
    lines.append(f"  {'shape':<8} {'factors':>7} {'n':>2}  {'median':>6}  sorted late E")
    for s in ALL_SHAPES:
        if s in t:
            src = f"  ({statistics.median(mins[s]):.0f} min/run)" if s in mins else "  (reused)"
            lines.append(f"  [{s[0]}, {s[1]}]   {s[0] + s[1]:>7} {len(t[s]):>2}  {statistics.median(t[s]):>6.3f}  {[round(e, 3) for e in t[s]]}{src}")
    full = {s: v for s, v in t.items() if len(v) == len(SEEDS)}
    missing = [s for s in ALL_SHAPES if s not in full]
    if missing:
        lines.append(f"  INCOMPLETE: {len(missing)} shape(s) without 5 runs: {missing}. No reading until complete.")
        return "\n".join(lines)
    med = {s: statistics.median(v) for s, v in full.items()}
    v, p, q, pairs = read_q1(full)
    lines.append("")
    lines.append(f"Q1  factor in the first layer or the second?  {v}")
    for f, s, mf, ms in pairs:
        lines.append(f"      [{f[0]}, {f[1]}] {mf:.3f}  against  [{s[0]}, {s[1]}] {ms:.3f}   (difference {mf - ms:+.3f}; "
                     f"p second lower {p_lower(full[s], full[f]):.3f})")
    lines.append(f"      pooled 15 v 15: p(second-heavy lower) {p:.3f}; p(first-heavy lower) {q:.3f}")
    c = cheapest_within(med)
    fr = frontier(med)
    best = max(med, key=med.get)
    lines.append(f"Q2  best median [{best[0]}, {best[1]}] {med[best]:.3f}; cheapest within {TOL} of it: [{c[0]}, {c[1]}] "
                 f"({c[0] + c[1]} factors, {med[c]:.3f}) -> {'THE GATE SHAPE' if c == GATE_SHAPE else 'NOT THE GATE SHAPE'}")
    lines.append(f"      not beaten on cost and accuracy: {[list(s) for s in fr]}; the gate's [2, 1] is "
                 f"{'among them' if GATE_SHAPE in fr else 'NOT among them'}")
    w = sorted(r["late_E"] for r in res["runs"].values() if not r.get("matched") and r.get("late_E") is not None)
    if len(w) == len(SEEDS):
        v3, d = read_q3(full[GATE_SHAPE], w)
        lines.append(f"Q3  [2, 1] at MLP width {WIDTH_CHECK[1]}: median {statistics.median(w):.3f} {[round(e, 3) for e in w]} "
                     f"against {med[GATE_SHAPE]:.3f} at the matched width -> {v3} (difference {d:+.3f})")
    else:
        lines.append(f"Q3  width check incomplete ({len(w)} of {len(SEEDS)} runs)")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    small = bl.make_args(d=32, heads=2, head_dim=16, layers=2)
    built = {s: bg.layer_orders(bg.build_model(40, small, mode_of(s), 32)) for s in NEW_SHAPES}
    c.append((f"each new shape is built with its factors in the stated layers ({built[(1, 3)]}, {built[(3, 1)]})",
              all(built[s] == list(s) for s in NEW_SHAPES)))
    base, vocab = bl.make_args(), 123
    w = {s: width_of(vocab, base, s) for s in NEW_SHAPES}
    p = {s: bl.n_params(bg.build_model(vocab, base, mode_of(s), w[s])) for s in NEW_SHAPES}
    c.append((f"matched widths {[w[s] for s in NEW_SHAPES]}: every shape within 0.2% of {TARGET:,}",
              all(abs(p[s] - TARGET) / TARGET < 0.002 for s in NEW_SHAPES) and w[(1, 2)] > w[(1, 3)] > w[(2, 3)]))
    same = True
    for n in (1, 3):
        an = argparse.Namespace(**{**vars(small), "n_h": n})
        bl.set_seed(7); ma = bl.build(40, an, "delta", None, 32)
        shape = (n, n - 1 if n > 1 else 2) if MUTANT == "diag_wrong_shape" else (n, n)
        mb = bg.build_model(40, small, mode_of(shape), 32)
        sa = {k.replace(".mix.delta.", ".mix.delta.base."): v for k, v in ma.state_dict().items()}
        try:
            missing = mb.load_state_dict(sa, strict=False)
            xq = torch.randint(2, 40, (3, 9))
            ma.eval(); mb.eval()
            extra = [k for k in missing.missing_keys if ".gate." not in k]
            same = same and not missing.unexpected_keys and not extra and torch.equal(ma(xq), mb(xq))
        except RuntimeError:
            same = False
    c.append(("[n, n] built here is boxes_lib's fixed-n network, n = 1 and 3: given its weights, the same output "
              "(so the sweep's runs can be reused; their initial draw differs, as between any two seeds)", same))
    # readings on tables with known answers
    hi, lo = [0.90, 0.91, 0.92, 0.93, 0.94], [0.70, 0.71, 0.72, 0.73, 0.74]
    t_first = {**{f: hi for f, _ in SWAPS}, **{s: lo for _, s in SWAPS}}
    t_second = {**{f: lo for f, _ in SWAPS}, **{s: hi for _, s in SWAPS}}
    mix = [0.70, 0.75, 0.80, 0.85, 0.90]
    t_none = {**{f: mix for f, _ in SWAPS}, **{s: [e + 0.001 for e in mix] for _, s in SWAPS}}
    c.append(("Q1: first-heavy clearly higher -> FIRST LAYER; reversed -> SECOND LAYER; the same -> NO DIFFERENCE SHOWN",
              read_q1(t_first)[0] == "FIRST LAYER" and read_q1(t_second)[0] == "SECOND LAYER"
              and read_q1(t_none)[0] == "NO DIFFERENCE SHOWN"))
    ex = [([0.1, 0.2, 0.3], [0.4, 0.5, 0.6, 0.7]), ([0.5, 0.2, 0.9, 0.4], [0.3, 0.8, 0.6]), ([0.5, 0.5, 0.2], [0.5, 0.7, 0.2, 0.9]),
          ([0.61, 0.71, 0.80, 0.83, 0.88], [0.85, 0.86, 0.87, 0.90, 0.90])]
    pl = (lambda x, y: p_lower(y, x)) if MUTANT == "p_wrong_side" else p_lower
    c.append((f"exact one-sided test: equals listing every split on small cases, ties included ({pl(*ex[0]):.4f} = 1/35)",
              all(abs(pl(x, y) - mg.mw_p_below(x, y)) < 1e-12 for x, y in ex) and abs(pl(*ex[0]) - 1 / 35) < 1e-12))
    med = {(1, 1): 0.80, (1, 2): 0.82, (2, 1): 0.88, (2, 2): 0.87, (1, 3): 0.83, (3, 1): 0.89, (2, 3): 0.86, (3, 2): 0.895, (3, 3): 0.90}
    c.append(("Q2: cheapest within 0.03 of the best is [2, 1] on a hand-made table; the unbeaten shapes are [1,1], [2,1], [3,1], [3,2], [3,3]",
              cheapest_within(med) == (2, 1) and frontier(med) == [(1, 1), (2, 1), (3, 1), (3, 2), (3, 3)]))
    c.append(("Q3: 0.02 lower without the wider MLP keeps accuracy; 0.05 lower does not",
              read_q3([0.88] * 5, [0.86] * 5)[0] == "KEEPS ACCURACY" and read_q3([0.88] * 5, [0.83] * 5)[0] == "NEEDS THE WIDER MLP"))
    # scores on disk: the late average, not the final step
    acc = lambda e: {g: e for g in eo.EXTRAP}                                     # noqa: E731
    curve = [(s, acc(e)) for s, e in ((2, 0.1), (4, 0.5), (6, 0.6), (8, 0.7), (10, 0.8), (12, 0.9))]
    d = tempfile.mkdtemp(prefix="grid_")
    sj, gj = os.path.join(d, "s.json"), os.path.join(d, "g.json")
    json.dump({"runs": {"a": {"model": "delta", "n_h": 2, "seed": 0, "steps": eo.STEPS, "curve_eval": curve, "extrap": 0.9},
                        "b": {"model": "delta", "n_h": 2, "seed": 9, "steps": eo.STEPS, "curve_eval": curve, "extrap": 0.9}}}, open(sj, "w"))
    json.dump({"runs": {"x": {"mode": "fixed21", "seed": 1, "late_E": 0.66}, "y": {"mode": "fixed22", "seed": 1, "late_E": 0.5},
                        "z": {"mode": "learned", "seed": 1, "late_E": 0.4}}}, open(gj, "w"))
    ru = reused(sj, gj)
    c.append((f"reused scores: the sweep's late average (0.75, not the final 0.9), seeds 0-4 only, [2,1] from its own file ({ru})",
              set(ru) == {(2, 2), (2, 1)} and abs(ru[(2, 2)][0] - 0.75) < 1e-9 and list(ru[(2, 2)]) == [0] and ru[(2, 1)] == {1: 0.66}))
    # a short real run through the shared training loop, and resuming
    tk = bg.FakeBoxes()
    ab = bl.make_args(d=32, heads=2, head_dim=16, layers=2, log_every=1000, eval_every=2, warmup=2)
    out = os.path.join(d, "grid.json")
    n1 = train(ab, tk, None, [((1, 3), 32, 0, True)], out, None, "cpu", 8, 4, quiet=True)
    r = json.load(open(out))["runs"][run_key((1, 3), 32, 0)]
    n2 = train(ab, tk, None, [((1, 3), 32, 0, True)], out, None, "cpu", 8, 4, quiet=True)
    c.append((f"a run records its shape, layer orders [1, 3], order 2.0 and a late average; a second call trains nothing ({n1}, {n2})",
              r["layer_orders"] == [1, 3] and r["shape"] == [1, 3] and abs(r["order"] - 2.0) < 1e-6 and r["late_E"] is not None
              and n1 == 1 and n2 == 0))
    return c


MUTANTS = ["swap_layers", "no_match", "diag_wrong_shape", "q1_sides_reversed", "no_tolerance", "cost_first_layer_only",
           "final_not_late", "no_resume", "p_wrong_side"]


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
            failed = [f"crash: {type(e).__name__}: {e}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<24} ({len(failed)} fail: {failed[0][:64] if failed else '-'})")
    for s in NEW_SHAPES:                               # leave the builder's table as the real shapes
        mode_of(s)
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nexp_boxes_grid self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- running


def train(base, task, dtask, plan, out, save_dir, device, steps, bs, quiet=False):
    """plan: [(shape, d_ff, seed, matched)]. Trains what is not in `out` yet. -> number of runs trained"""
    res = bl.load_results(out)
    done = 0
    for shape, d_ff, seed, matched in plan:
        k = run_key(shape, d_ff, seed)
        sig = json.dumps({"steps": steps, "bs": bs, "d_ff": d_ff}, sort_keys=True)
        if res["runs"].get(k, {}).get("sig") == sig and MUTANT != "no_resume":
            continue
        if not quiet:
            print(f"\n>>> {k}  ({time.strftime('%H:%M')})", flush=True)
        mode = mode_of(shape)
        r = bg.run(base, task, dtask, mode, 0.0, seed, d_ff, device, steps, bs,
                   log=(lambda *m: None) if quiet else (lambda *m: print(*m, flush=True)),
                   save_path=os.path.join(save_dir, f"grid{shape[0]}{shape[1]}_dff{d_ff}_seed{seed}.pt") if save_dir else None)
        r.update(sig=sig, shape=list(shape), matched=matched)
        res["runs"][k] = r
        bl.save_results(out, res)
        done += 1
        if not quiet:
            late = "n/a" if r["late_E"] is None else f"{r['late_E']:.3f}"
            print(f"<<< {k}  late E {late}  final E {r['extrap']:.3f}  ({r['minutes']:.1f} min)", flush=True)
    return done


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="150 steps of each configuration: it builds, fits the GPU and trains")
    ap.add_argument("--steps", type=int, default=eo.STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--boxes_dir", default=os.path.join(REPO, "boxes_data"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--save_dir", default=os.path.join(REPO, "checkpoints", "boxes_grid"))
    ap.add_argument("--device", default=bl.DEVICE)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.summary:
        s = summary(bl.load_results(a.out))
        print(s)
        return
    if not selftest():
        sys.exit("self-test fails; refusing to train")
    base = bl.make_args(models="delta", steps=a.steps, batch_size=a.batch_size, boxes_dir=a.boxes_dir, out=a.out,
                        device=a.device, quick_n=eo.QUICK_N)
    task = bl.BoxesTask(base.boxes_dir, None, base.max_train_ops, base.train_n, base.eval_per_bucket)
    dtask = bg.dev_task(task, base.boxes_dir)
    widths = {s: width_of(task.vocab_size, base, s) for s in NEW_SHAPES}
    for s in NEW_SHAPES:
        n = bl.n_params(bg.build_model(task.vocab_size, base, mode_of(s), widths[s]))
        print(f"    [{s[0]}, {s[1]}]: MLP width {widths[s]}, {n:,} parameters (target {TARGET:,})", flush=True)
        if abs(n - TARGET) / TARGET >= 0.002:
            sys.exit("a shape is not within 0.2% of the reference parameter count; stopping")
    have = reused()
    short = [s for s in ((1, 1), (2, 2), (3, 3), GATE_SHAPE) if len(have.get(s, {})) < len(SEEDS)]
    if short:
        sys.exit(f"reused runs missing for {short}: results/boxes_order.json and results/boxes_gate.json must be in place")
    plan = []
    for seed in SEEDS:                                   # seeds outermost: a stopped run leaves balanced shapes
        plan += [(s, widths[s], seed, True) for s in NEW_SHAPES]
        plan.append((WIDTH_CHECK[0], WIDTH_CHECK[1], seed, False))
    if a.smoke:
        out = a.out.replace(".json", "_smoke.json")
        if os.path.exists(out):
            os.remove(out)
        sm = bl.make_args(models="delta", steps=150, batch_size=a.batch_size, boxes_dir=a.boxes_dir, device=a.device,
                          quick_n=64, eval_every=30, log_every=50)
        train(sm, task, dtask, [p for p in plan if p[2] == 0], out, None, a.device, 150, a.batch_size)
        rs = json.load(open(out))["runs"]
        known = {1: 14.1, 2: 33.0, 3: 75.1}              # minutes per 16 000-step run of [n, n] (results/boxes_order.json)
        per = sum((known[sh[0]] + known[sh[1]]) / 2 for sh, _, sd, _ in plan if sd == 0)
        bad = [k for k, r in rs.items() if r["diverged"] or r["late_E"] is None]
        print(f"\nSMOKE {'OK' if len(rs) == 6 and not bad else 'FAILED'}: {len(rs)} configurations trained 150 steps on {a.device}"
              f"{'' if not bad else '; problems: ' + str(bad)}. Expected full run, from the earlier runs' times: "
              f"about {per * len(SEEDS) / 60:.0f} h ({per:.0f} min per seed, 5 seeds).")
        return
    n = train(base, task, dtask, plan, a.out, a.save_dir, a.device, a.steps, a.batch_size)
    s = summary(bl.load_results(a.out))
    print(f"\ntrained {n} run(s)\n\n{s}")
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
