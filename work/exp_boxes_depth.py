"""Boxes at four layers: does the number of factors still matter once the model is deeper?

Why (PLAN.md, grid result of 13 November). On two layers, accuracy depends on the FIRST layer having
at least two factors and not on the second layer's order; the gate had pointed there on three tasks.
The claim worth testing is "the higher order is needed only in the first layer", and its value is in
deeper models, where trying every per-layer shape is no longer cheap (3^layers shapes). Before
spending on that, one cheap question: with four layers, does a second factor help at all? A deeper
model edits its memories more often per token (one edit per layer), so depth may simply replace order.

Stage A (this registration): two models, five runs each.
    [1, 1, 1, 1]   one factor in every layer, MLP width 589
    [2, 2, 2, 2]   two factors in every layer, MLP width 455
Each layer is exactly a layer of the two-layer models (same widths), so both have 906,624 parameters;
16 000 steps and every other setting as the fixed sweep and the grid (exp_boxes_gate.run, unchanged).
Score: the late average of E (mean exact match on 3, 4 and 5+ operations over the last 4 quick
evaluations), seeds 0-4. The two-layer [1,1] and [2,2] runs are quoted beside them, not re-run.

The same script can train any per-layer shape at four layers (--shapes), which stage B will use; only
stage A's readings are coded and registered here.

    python work/exp_boxes_depth.py --selftest
    python work/exp_boxes_depth.py --smoke
    nohup python -u work/exp_boxes_depth.py > results/boxes_depth.log 2>&1 &      # resumable
    python work/exp_boxes_depth.py --summary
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
import exp_boxes_grid as G       # noqa: E402   (exact one-sided test, the two-layer runs)
import exp_boxes_order as eo     # noqa: E402

import torch                     # noqa: E402

MUTANT = None                                        # set only by the self-test
LAYERS = 4
ONE, TWO = (1, 1, 1, 1), (2, 2, 2, 2)
STAGE_A = [ONE, TWO]
SEEDS = (0, 1, 2, 3, 4)
WIDTH_ONE = 589                                      # the two-layer models' widths: 589 at one factor,
PER_FACTOR = 134                                     # 134 fewer for each further factor in the layer
TOL = 0.03
P_YES = 0.10
OUT = os.path.join(REPO, "results", "boxes_depth.json")

# ----------------------------------------------------------------------------- building


def name_of(shape):
    return "".join(str(n) for n in shape)


def mode_of(shape):
    built = tuple(reversed(shape)) if MUTANT == "reversed_layers" else tuple(shape)
    m = "depth" + name_of(shape)
    bg.FIXED_ORDERS[m] = built
    return m


def width_of(vocab, base, shape):
    """One MLP width for the whole model, so that it has the parameters of a four-layer [1,1,1,1]
    at width 589. For a uniform shape this is the two-layer models' own width (589, 455, 321)."""
    if MUTANT == "same_width":
        return WIDTH_ONE
    target = bl.n_params(bg.build_model(vocab, base, mode_of((1,) * len(shape)), WIDTH_ONE))
    return bg.matched_d_ff(vocab, base, mode_of(shape), target)


def run_key(shape, d_ff, seed):
    return f"boxes_depth|{name_of(shape)}|dff{d_ff}|seed{seed}"

# ----------------------------------------------------------------------------- readings (pure)


def lates(res, shape):
    v = {r["seed"]: r["late_E"] for r in res["runs"].values()
         if tuple(r["shape"]) == tuple(shape) and r.get("late_E") is not None and r["seed"] in SEEDS}
    return sorted(v.values())


def read_stage_a(one, two, shallow_one, shallow_two):
    """-> (verdict, difference of medians, p that one-factor runs are lower, notes)"""
    m1, m2 = statistics.median(one), statistics.median(two)
    d = m2 - m1
    p = G.p_lower(two, one) if MUTANT == "p_reversed" else G.p_lower(one, two)
    notes = []
    s1, s2 = statistics.median(shallow_one), statistics.median(shallow_two)
    if max(m1, m2) < s1 - TOL and MUTANT != "no_setup_guard":
        return "DEPTH SETUP SUSPECT", d, p, [f"both four-layer medians are more than {TOL} below the two-layer [1,1] ({s1:.3f}): "
                                             "check the four-layer training before reading anything"]
    if m1 >= s2 - TOL:
        notes.append(f"four layers of one factor ({m1:.3f}) reach the two-layer two-factor model ({s2:.3f}) within {TOL}: depth replaces the second factor")
    big = d >= (0.0 if MUTANT == "no_margin" else TOL)
    if big and p < P_YES:
        return "ORDER MATTERS AT DEPTH", d, p, notes
    return "NOT SHOWN AT DEPTH", d, p, notes


def summary(res, shallow=None):
    sh = G.reused() if shallow is None else shallow
    s11, s22 = sorted(sh[(1, 1)].values()), sorted(sh[(2, 2)].values())
    lines = ["Boxes at four layers, uniform orders; late averages, seeds 0-4"]
    shapes = sorted({tuple(r["shape"]) for r in res["runs"].values()})
    for s in shapes:
        v = lates(res, s)
        mins = [r["minutes"] for r in res["runs"].values() if tuple(r["shape"]) == s]
        if v:
            lines.append(f"  {str(list(s)):<14} n {len(v)}  median {statistics.median(v):.3f}  {[round(e, 3) for e in v]}  "
                         f"({statistics.median(mins):.0f} min/run)")
    lines.append(f"  two layers, for reference: [1, 1] {statistics.median(s11):.3f} {[round(e, 3) for e in s11]};  "
                 f"[2, 2] {statistics.median(s22):.3f} {[round(e, 3) for e in s22]}")
    one, two = lates(res, ONE), lates(res, TWO)
    if len(one) < len(SEEDS) or len(two) < len(SEEDS):
        lines.append(f"  INCOMPLETE: {len(one)} and {len(two)} of {len(SEEDS)} runs. No reading until complete.")
        return "\n".join(lines)
    v, d, p, notes = read_stage_a(one, two, s11, s22)
    lines.append("")
    lines.append(f"STAGE A: {v}   (two factors - one factor: {d:+.3f}; p one-factor lower {p:.3f})")
    for n in notes:
        lines.append(f"  note: {n}")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- running


def train(base, task, dtask, plan, out, save_dir, device, steps, bs, quiet=False):
    """plan: [(shape, d_ff, seed)]. Trains what is not in `out` yet. -> number of runs trained"""
    res = bl.load_results(out)
    done = 0
    for shape, d_ff, seed in plan:
        k = run_key(shape, d_ff, seed)
        sig = json.dumps({"steps": steps, "bs": bs, "d_ff": d_ff, "layers": len(shape)}, sort_keys=True)
        if res["runs"].get(k, {}).get("sig") == sig and MUTANT != "no_resume":
            continue
        if not quiet:
            print(f"\n>>> {k}  ({time.strftime('%H:%M')})", flush=True)
        r = bg.run(base, task, dtask, mode_of(shape), 0.0, seed, d_ff, device, steps, bs,
                   log=(lambda *m: None) if quiet else (lambda *m: print(*m, flush=True)),
                   save_path=os.path.join(save_dir, f"depth{name_of(shape)}_dff{d_ff}_seed{seed}.pt") if save_dir else None)
        r.update(sig=sig, shape=list(shape))
        res["runs"][k] = r
        bl.save_results(out, res)
        done += 1
        if not quiet:
            late = "n/a" if r["late_E"] is None else f"{r['late_E']:.3f}"
            print(f"<<< {k}  late E {late}  final E {r['extrap']:.3f}  ({r['minutes']:.1f} min)", flush=True)
    return done

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    small = bl.make_args(d=32, heads=2, head_dim=16, layers=LAYERS)
    mixed = (2, 1, 1, 1)
    lo = {s: bg.layer_orders(bg.build_model(40, small, mode_of(s), 32)) for s in (ONE, TWO, mixed)}
    c.append((f"four-layer models are built with the stated factors in each layer ({lo[mixed]})",
              all(lo[s] == list(s) for s in lo) and len(lo[ONE]) == LAYERS))
    base, vocab = bl.make_args(layers=LAYERS), 123
    w = {s: width_of(vocab, base, s) for s in (ONE, TWO, mixed)}
    p = {s: bl.n_params(bg.build_model(vocab, base, mode_of(s), w[s])) for s in w}
    two_layer = bl.n_params(bg.build_model(vocab, bl.make_args(layers=2), G.mode_of((1, 1)), WIDTH_ONE))
    c.append((f"widths {w[ONE]} / {w[TWO]} (the two-layer models' own) / {w[mixed]} for [2,1,1,1]; all {p[ONE]:,} parameters",
              w[ONE] == WIDTH_ONE and w[TWO] == WIDTH_ONE - PER_FACTOR and p[ONE] == p[TWO]
              and abs(p[mixed] - p[ONE]) / p[ONE] < 0.002 and p[ONE] == 2 * two_layer - 2 * vocab * 128 - 128))
    hi, lo_, mid = [0.90, 0.91, 0.92, 0.93, 0.94], [0.80, 0.81, 0.82, 0.83, 0.84], [0.895, 0.905, 0.915, 0.925, 0.935]
    s11, s22 = [0.61, 0.71, 0.80, 0.83, 0.88], [0.85, 0.86, 0.87, 0.90, 0.90]
    a = read_stage_a(lo_, hi, s11, s22)                 # +0.10, clear
    b = read_stage_a(mid, hi, s11, s22)                 # +0.005, and significant by rank? no: interleaved below
    c2 = read_stage_a([0.60, 0.62, 0.64, 0.66, 0.68], [0.61, 0.63, 0.65, 0.67, 0.69], s11, s22)
    d2 = read_stage_a([0.900, 0.901, 0.902, 0.903, 0.904], [0.910, 0.911, 0.912, 0.913, 0.914], s11, s22)   # all higher, by 0.01
    c.append(("stage A: +0.10 and separated -> ORDER MATTERS; +0.01 with every run higher -> NOT SHOWN (too small); "
              "both far below the two-layer model -> DEPTH SETUP SUSPECT",
              a[0] == "ORDER MATTERS AT DEPTH" and b[0] == "NOT SHOWN AT DEPTH" and d2[0] == "NOT SHOWN AT DEPTH" and d2[2] < 0.01
              and c2[0] == "DEPTH SETUP SUSPECT"))
    c.append(("stage A: the p value is that of one-factor runs being LOWER (small when two factors win, large when they lose)",
              a[2] < 0.01 and read_stage_a(hi, lo_, s11, s22)[2] > 0.99 and read_stage_a(hi, lo_, s11, s22)[0] == "NOT SHOWN AT DEPTH"))
    c.append(("stage A notes when four one-factor layers reach the two-layer two-factor model",
              any("depth replaces" in n for n in read_stage_a(hi, hi, s11, s22)[3]) and not read_stage_a(lo_, hi, s11, s22)[3]))
    tk = bg.FakeBoxes()
    ab = bl.make_args(d=32, heads=2, head_dim=16, layers=LAYERS, log_every=1000, eval_every=2, warmup=2)
    d = tempfile.mkdtemp(prefix="depth_")
    out = os.path.join(d, "depth.json")
    n1 = train(ab, tk, None, [(mixed, 32, 0)], out, d, "cpu", 8, 4, quiet=True)
    r = json.load(open(out))["runs"][run_key(mixed, 32, 0)]
    n2 = train(ab, tk, None, [(mixed, 32, 0)], out, d, "cpu", 8, 4, quiet=True)
    ck = os.path.join(d, "depth2111_dff32_seed0.pt")
    c.append((f"a four-layer run records layer orders [2, 1, 1, 1], order 1.25, a late average and a checkpoint; "
              f"a second call trains nothing ({n1}, {n2})",
              r["layer_orders"] == [2, 1, 1, 1] and abs(r["order"] - 1.25) < 1e-6 and r["late_E"] is not None
              and os.path.exists(ck) and n1 == 1 and n2 == 0))
    res = {"runs": {run_key(s, 1, sd): dict(shape=list(s), seed=sd, late_E=e, minutes=1.0)
                    for s, es in ((ONE, lo_), (TWO, hi)) for sd, e in zip(SEEDS, es)}}
    part = {"runs": dict(list(res["runs"].items())[:7])}
    sh = {(1, 1): dict(zip(SEEDS, s11)), (2, 2): dict(zip(SEEDS, s22))}
    c.append(("summary: a verdict only when both models have five runs",
              "ORDER MATTERS AT DEPTH" in summary(res, sh) and "INCOMPLETE" in summary(part, sh) and "STAGE A" not in summary(part, sh)))
    return c


MUTANTS = ["reversed_layers", "same_width", "p_reversed", "no_setup_guard", "no_margin", "no_resume"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<18} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    for s in STAGE_A:
        mode_of(s)
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nexp_boxes_depth self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="150 steps of each model: it builds, fits the GPU and trains")
    ap.add_argument("--shapes", default="", help="other four-layer shapes, e.g. 2111,1211 (stage B; registered separately)")
    ap.add_argument("--steps", type=int, default=eo.STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--boxes_dir", default=os.path.join(REPO, "boxes_data"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--save_dir", default=os.path.join(REPO, "checkpoints", "boxes_depth"))
    ap.add_argument("--device", default=bl.DEVICE)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.summary:
        print(summary(bl.load_results(a.out)))
        return
    if not selftest():
        sys.exit("self-test fails; refusing to train")
    shapes = [tuple(int(ch) for ch in s) for s in a.shapes.split(",") if s] or STAGE_A
    if any(len(s) != LAYERS or min(s) < 1 or max(s) > 3 for s in shapes):
        sys.exit(f"every shape needs {LAYERS} digits, each 1 to 3")
    base = bl.make_args(models="delta", layers=LAYERS, steps=a.steps, batch_size=a.batch_size, boxes_dir=a.boxes_dir,
                        out=a.out, device=a.device, quick_n=eo.QUICK_N)
    task = bl.BoxesTask(base.boxes_dir, None, base.max_train_ops, base.train_n, base.eval_per_bucket)
    dtask = bg.dev_task(task, base.boxes_dir)
    widths = {s: width_of(task.vocab_size, base, s) for s in shapes}
    ref = bl.n_params(bg.build_model(task.vocab_size, base, mode_of(ONE), WIDTH_ONE))
    for s in shapes:
        n = bl.n_params(bg.build_model(task.vocab_size, base, mode_of(s), widths[s]))
        print(f"    {list(s)}: MLP width {widths[s]}, {n:,} parameters (reference {ref:,})", flush=True)
        if abs(n - ref) / ref >= 0.002:
            sys.exit("a shape is not within 0.2% of the reference parameter count; stopping")
    plan = [(s, widths[s], seed) for seed in SEEDS for s in shapes]        # seeds outermost
    if a.smoke:
        out = a.out.replace(".json", "_smoke.json")
        if os.path.exists(out):
            os.remove(out)
        sm = bl.make_args(models="delta", layers=LAYERS, steps=150, batch_size=a.batch_size, boxes_dir=a.boxes_dir,
                          device=a.device, quick_n=64, eval_every=30, log_every=50)
        train(sm, task, dtask, [p for p in plan if p[2] == 0], out, None, a.device, 150, a.batch_size)
        rs = json.load(open(out))["runs"]
        bad = [k for k, r in rs.items() if r["diverged"] or r["late_E"] is None]
        known = {1: 14.1, 2: 33.0, 3: 75.1}              # minutes per 16 000-step two-layer [n, n] run
        per = sum(sum(known[n] for n in s) / 2 for s in shapes)
        print(f"\nSMOKE {'OK' if len(rs) == len(shapes) and not bad else 'FAILED'}: {len(rs)} model(s) trained 150 steps on {a.device}"
              f"{'' if not bad else '; problems: ' + str(bad)}. Expected full run, from the two-layer runs' times: "
              f"about {per * len(SEEDS) / 60:.0f} h ({per:.0f} min per seed, {len(SEEDS)} seeds).")
        return
    n = train(base, task, dtask, plan, a.out, a.save_dir, a.device, a.steps, a.batch_size)
    s = summary(bl.load_results(a.out))
    print(f"\ntrained {n} run(s)\n\n{s}")
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
