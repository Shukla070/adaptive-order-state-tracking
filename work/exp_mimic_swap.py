"""MIMIC-IV medication task, two layers: which layer should have the second Householder factor?
Trains [2,1] (two factors in layer 1, one in layer 2) and [1,2], and compares them with the saved
[2,2] and [1,1] models.

Why (PLAN.md, 15 November). Two no-training readings of the saved MIMIC models disagree about what
a smaller model needs:
  * the gate (4-8 November) used about 2 factors in layer 1 and about 1.25 in layer 2 and kept
    accuracy, which says a [2,1] model should do as well as [2,2];
  * switching factors off in the trained fixed-2 models (15 November) cost accuracy in BOTH layers
    (median drop 0.88 in layer 1, 0.43 in layer 2), which says [2,1] should lose.
Neither is a trained model of that shape. This run trains them, so it tests both readings, and it
tests on a second task whether the first layer is where the factors are needed (Boxes: yes).

What it does. Same task, training loop, optimiser, steps (32 000), batch (64) and parameter budget
as the fixed-order sweep (work/exp_mimic_order.py): the model is built with two factors per layer
and the layer that gets one factor is rebuilt with one (really fewer parameters and less compute);
the MLP width is set so both shapes have the parameter count of the fixed models. Seeds 0-4,
the two shapes alternating, so an interrupted run stays balanced.
Each trained model is scored at once on the fresh validation examples of the re-score of
12 November (the same 59 235 examples, none in any training-time evaluation set), so its E is
directly comparable with the stored E of the fixed-1 and fixed-2 models. E = mean exact match on
8- and 12-update histories.

Readings, registered in PLAN.md before running (coded in read_swap):
  PLACEMENT  FIRST LAYER if median E of [2,1] exceeds that of [1,2] by 0.03 or more and at least
             4 of 5 [2,1] runs are above the [1,2] median; SECOND LAYER the mirror image;
             NO CLEAR DIFFERENCE otherwise.
  KEEPS      for each shape: KEEPS [2,2]'s ACCURACY if its median E is within 0.03 of the stored
             fixed-2 median; LOSES otherwise.
  Exact one-sided Mann-Whitney p-values are reported beside both, not used to decide.

Data use: reads the task files and writes models only under --data_dir (outside the repository);
logs and results hold fractions and counts only, never example text.

    python work/exp_mimic_swap.py --selftest
    python work/exp_mimic_swap.py --steps 500 --seeds 0 --per_w 500 --out results/mimic_swap_smoke.json --save_dir ""
    nohup python -u work/exp_mimic_swap.py > results/mimic_swap.log 2>&1 &
    python work/exp_mimic_swap.py --summary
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
import exp_med_gate as mg          # noqa: E402
import exp_med_order as mo         # noqa: E402
import exp_mimic_order as emo      # noqa: E402
import mimic_lib as mlb            # noqa: E402
import mimic_screen as m1          # noqa: E402
import rescore_mimic_full as R     # noqa: E402

MUTANT = None                      # set only by the self-test
SHAPES = ((2, 1), (1, 2))
SEEDS = (0, 1, 2, 3, 4)
MARGIN, MAJORITY = 0.03, 4
SMOKE_STEPS, SMOKE_MAX_MIN = 500, 10.0
OUT = os.path.join(REPO, "results", "mimic_swap.json")
RESCORE_JSON = os.path.join(REPO, "results", "mimic_rescore.json")


def name_of(shape):
    return "".join(str(n) for n in shape)


def run_key(shape, seed):
    return f"mimic|delta|shape{name_of(shape)}|seed{seed}"

# ----------------------------------------------------------------------------- the model


def build_shape(vocab, a, shape, d_ff, builder=None):
    """The fixed-order model with shape[i] factors in layer i: built at the largest order, then each
    smaller layer's branch is rebuilt at its own order."""
    builder = builder or bl.build
    shape = tuple(reversed(shape)) if MUTANT == "shape_reversed" else tuple(shape)
    an = argparse.Namespace(**{**vars(a), "n_h": max(shape)})
    m = builder(vocab, an, "delta", None, d_ff)
    if len(shape) != len(m.blocks):
        raise ValueError(f"shape {shape} given for {len(m.blocks)} layers")
    for blk, n in zip(m.blocks, shape):
        if n != an.n_h:
            blk.mix.delta = bl.DeltaProductBranch(an.d, an.heads, an.head_dim, n, an.chunk, an.conv_k)
    return m


def layer_orders(model):
    return [blk.mix.delta.n_h for blk in model.blocks]


def width_for(vocab, a, shape, target):
    """MLP width that brings this shape's parameter count closest to `target`."""
    if MUTANT == "width_unmatched":
        return eo.REF_D_FF
    p1, p2 = (bl.n_params(build_shape(vocab, a, shape, w)) for w in (1, 2))
    slope = p2 - p1
    return max(1, round((target - (p1 - slope)) / slope))


class Shaped:
    """For the duration of one training run, boxes_lib.run_one builds the shaped model; the model
    is kept so it can be scored and saved afterwards."""

    def __init__(self, shape):
        self.shape, self.model = shape, None

    def __enter__(self):
        self._orig = bl.build

        def build(vocab, a, variant, mode, d_ff, attn_causal=True):
            m = build_shape(vocab, a, self.shape, d_ff, self._orig)
            if MUTANT != "capture_none":
                self.model = m
            return m
        bl.build = build
        return self

    def __exit__(self, *exc):
        bl.build = self._orig


def save_model(path, model, a, task, shape, seed, d_ff):
    torch.save({"state_dict": model.state_dict(), "kind": "shape", "layer_orders": list(shape), "seed": seed, "d_ff": d_ff,
                "build": {k: getattr(a, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")},
                "vocab_size": task.vocab_size, "vocab": task.vocab}, path)


def load_shape(path, task, device="cpu"):
    ck = torch.load(path, map_location="cpu")
    if ck.get("kind") != "shape" or ck["vocab"] != task.vocab:
        raise SystemExit("not a shaped MIMIC model for this task's vocabulary")
    a = bl.make_args(models="delta", **ck["build"])
    m = build_shape(task.vocab_size, a, tuple(ck["layer_orders"]), ck["d_ff"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device), ck

# ----------------------------------------------------------------------------- readings


def read_placement(e21, e12):
    m21, m12 = statistics.median(e21), statistics.median(e12)
    margin = 0.0 if MUTANT == "no_margin" else MARGIN
    above21 = sum(e > m12 for e in e21)
    above12 = sum(e > m21 for e in e12)
    need = min(MAJORITY, len(e21))
    if m21 - m12 >= margin and above21 >= need and m21 > m12:
        v = "FIRST LAYER"
    elif m12 - m21 >= margin and above12 >= min(MAJORITY, len(e12)) and m12 > m21:
        v = "SECOND LAYER"
    else:
        v = "NO CLEAR DIFFERENCE"
    return v, m21, m12, above21, above12


def read_keeps(e, ref):
    """ref: the stored E of the fixed-2 models."""
    m, mr = statistics.median(e), statistics.median(ref)
    keeps = m >= mr - MARGIN or MUTANT == "keeps_always"
    return ("KEEPS [2,2]'s ACCURACY" if keeps else "LOSES"), m, mr


def stored_fixed(rescore_json, n_fresh):
    """Sorted E of the saved fixed-1 and fixed-2 models from the re-score, if it used the same sample."""
    if not os.path.exists(rescore_json):
        return {}, "no re-score file"
    old = json.load(open(rescore_json))
    if old["meta"].get("n_fresh") != n_fresh or old["meta"].get("sample_seed") != R.SAMPLE_SEED:
        return {}, "the re-score used a different sample"
    out = {}
    for r in old["runs"].values():
        if r["config"] in ("fixed 1", "fixed 2", "fixed 3"):
            out.setdefault(r["config"], []).append(r["E"])
    return out, "same sample"


def summary(res):
    runs, meta = res["runs"], res.get("meta", {})
    by = {name_of(s): sorted(r["E_fresh"] for r in runs.values() if tuple(r["shape"]) == s and r.get("E_fresh") is not None) for s in SHAPES}
    lines = [f"MIMIC [2,1] against [1,2]: {len(runs)} runs; E on {meta.get('n_fresh')} fresh validation examples (final checkpoint)."]
    for k, es in by.items():
        rs = [r for r in runs.values() if name_of(r["shape"]) == k]
        if es:
            lines.append(f"  [{k[0]},{k[1]}]  n {len(es)}  median {statistics.median(es):.4f}  sorted {[round(e, 4) for e in es]}   "
                         f"(d_ff {rs[0]['d_ff']}, {rs[0]['params']:,} parameters, {statistics.mean(r['minutes'] for r in rs):.0f} min/run; "
                         f"late E on the 1 000 training-time examples, sorted {sorted(round(r['late_E'], 3) for r in rs if r.get('late_E') is not None)})")
    ref, why = stored_fixed(meta.get("rescore_json", RESCORE_JSON), meta.get("n_fresh"))
    for c in sorted(ref):
        lines.append(f"  {c:<7} n {len(ref[c])}  median {statistics.median(ref[c]):.4f}  sorted {[round(e, 4) for e in sorted(ref[c])]}   (stored by the re-score)")
    if not ref:
        lines.append(f"  no stored fixed-order scores to compare with: {why}")
    bad = [k for k, r in runs.items() if r.get("diverged") or r.get("truncated")]
    if bad:
        lines.append(f"  WARNING: diverged or truncated: {', '.join(sorted(bad))}")
    a, b = by["21"], by["12"]
    if a and b:
        v, m21, m12, a21, a12 = read_placement(a, b)
        lines.append(f"PLACEMENT: {v}   ([2,1] {m21:.4f} against [1,2] {m12:.4f}, difference {m21 - m12:+.4f}; {a21}/{len(a)} [2,1] runs above the "
                     f"[1,2] median, {a12}/{len(b)} [1,2] runs above the [2,1] median; p([1,2] below [2,1]) {mg.mw_p_below(b, a):.3f})"
                     + ("" if len(a) == len(b) == len(SEEDS) else "   [INCOMPLETE]"))
    if "fixed 2" in ref:
        for k, es in by.items():
            if es:
                v, m, mr = read_keeps(es, ref["fixed 2"])
                extra = f"; p(below fixed 1) {mg.mw_p_below(es, ref['fixed 1']):.3f}" if "fixed 1" in ref else ""
                lines.append(f"[{k[0]},{k[1]}]: {v}   (median {m:.4f} against fixed-2 {mr:.4f}, difference {m - mr:+.4f}; "
                             f"p(below fixed 2) {mg.mw_p_below(es, ref['fixed 2']):.3f}{extra})")
    return "\n".join(lines)


def smoke_ok(res):
    ok, lines = True, []
    for s in SHAPES:
        rs = [r for r in res["runs"].values() if tuple(r["shape"]) == s]
        if not rs:
            ok = False; lines.append(f"{list(s)}: no run"); continue
        r = rs[0]
        good = (r["steps"] == SMOKE_STEPS and not r["diverged"] and not r["truncated"] and r["layer_orders"] == list(s)
                and r.get("E_fresh") is not None and r["minutes"] <= SMOKE_MAX_MIN)
        ok &= good
        lines.append(f"{list(s)}: {'OK  ' if good else 'FAIL'} steps {r['steps']}  {r['minutes']:.2f} min  diverged {r['diverged']}  "
                     f"layers {r['layer_orders']}  d_ff {r['d_ff']}  params {r['params']:,}  fresh E {r['E_fresh']}")
    ps = {r["params"] for r in res["runs"].values()}
    if len(ps) > 1:
        ok = False; lines.append(f"the two shapes differ in size: {sorted(ps)}")
    return ok, lines

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    task = mlb.MimicTask(mlb._toy_dir(), eval_per_group=10)
    a = bl.make_args(models="delta", d=32, heads=2, head_dim=16, steps=3, batch_size=2, eval_every=0, n_h=2)
    m21, m12 = build_shape(task.vocab_size, a, (2, 1), 48), build_shape(task.vocab_size, a, (1, 2), 48)
    c.append((f"[2,1] has two factors in layer 1 and one in layer 2; [1,2] the reverse ({layer_orders(m21)}, {layer_orders(m12)})",
              layer_orders(m21) == [2, 1] and layer_orders(m12) == [1, 2]))
    one = bl.build(task.vocab_size, argparse.Namespace(**{**vars(a), "n_h": 1}), "delta", None, 48)
    two = bl.build(task.vocab_size, a, "delta", None, 48)
    p = [bl.n_params(x) for x in (one, m21, m12, two)]
    c.append((f"a one-factor layer is really smaller: parameters [1,1] < [2,1] = [1,2] < [2,2] ({p})", p[0] < p[1] == p[2] < p[3]
              and p[1] - p[0] == p[3] - p[1]))
    target = bl.n_params(bl.build(task.vocab_size, a, "delta", None, 60))
    w21, w12 = width_for(task.vocab_size, a, (2, 1), target), width_for(task.vocab_size, a, (1, 2), target)
    got = bl.n_params(build_shape(task.vocab_size, a, (2, 1), w21))
    step = bl.n_params(build_shape(task.vocab_size, a, (2, 1), w21 + 1)) - got
    c.append((f"the MLP width is matched to the parameter budget, the same for both shapes (width {w21}, {got:,} against {target:,})",
              w21 == w12 and abs(got - target) <= step / 2 and w21 > 60))
    with Shaped((2, 1)) as cap:
        bl.run_one(a, task, "delta", None, 48, 0, "cpu", 3, 2)
    restored = bl.build is not None and bl.build.__name__ == "build" and bl.build.__module__ == "boxes_lib"
    with tempfile.TemporaryDirectory() as d:
        pth = os.path.join(d, "m.pt")
        if cap.model is not None:
            save_model(pth, cap.model, a, task, (2, 1), 0, 48)
            m2, ck = load_shape(pth, task)
            b = next(task.eval_batches(2))
            cap.model.eval(); m2.eval()
            with torch.no_grad():
                same = torch.allclose(cap.model(b.x), m2(b.x)) and layer_orders(m2) == [2, 1] and ck["layer_orders"] == [2, 1]
            trained = not all(torch.equal(x, y) for x, y in zip(cap.model.state_dict().values(),
                                                                   build_shape(task.vocab_size, a, (2, 1), 48).state_dict().values()))
            shaped = layer_orders(cap.model) == [2, 1]
        else:
            same = trained = shaped = False
    c.append(("the training loop trains the shaped model; it is captured, saved and reloads to identical outputs; "
              "the builder is put back afterwards", same and trained and shaped and restored))
    f = read_placement([0.88, 0.87, 0.89, 0.80, 0.86], [0.82, 0.83, 0.81, 0.84, 0.80])
    s = read_placement([0.82, 0.83, 0.81, 0.84, 0.80], [0.88, 0.87, 0.89, 0.80, 0.86])
    n1 = read_placement([0.85, 0.86, 0.84, 0.87, 0.85], [0.83, 0.84, 0.83, 0.85, 0.84])       # +0.01: under the margin
    n2 = read_placement([0.90, 0.90, 0.90, 0.80, 0.80], [0.86, 0.86, 0.86, 0.86, 0.86])       # +0.04 but 3 of 5 above
    c.append(("placement: +0.05 with 4 of 5 above -> FIRST LAYER; mirrored -> SECOND LAYER; +0.01 -> NO CLEAR DIFFERENCE; "
              "+0.04 with 3 of 5 above -> NO CLEAR DIFFERENCE",
              f[0] == "FIRST LAYER" and f[3] == 4 and s[0] == "SECOND LAYER" and n1[0] == "NO CLEAR DIFFERENCE" and n2[0] == "NO CLEAR DIFFERENCE"))
    ref = [0.80, 0.87, 0.88, 0.89, 0.91]
    c.append(("keeps: median within 0.03 of the fixed-2 median -> KEEPS; 0.04 below -> LOSES",
              read_keeps([0.84, 0.85, 0.86, 0.87, 0.90], ref)[0].startswith("KEEPS") and read_keeps([0.80, 0.83, 0.84, 0.85, 0.86], ref)[0] == "LOSES"))
    c.append(("the order of runs alternates the two shapes within each seed",
              [(s_, name_of(sh)) for s_ in (0, 1) for sh in SHAPES] == [(0, "21"), (0, "12"), (1, "21"), (1, "12")]))
    c.append(("the data folder may not be inside the repository", not m1.data_dir_ok(os.path.join(REPO, "data"))))
    return c


MUTANTS = ["shape_reversed", "width_unmatched", "capture_none", "no_margin", "keeps_always"]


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
    print(f"\nexp_mimic_swap self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default=",".join(str(s) for s in SEEDS))
    ap.add_argument("--steps", type=int, default=emo.STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--data_dir", default=emo.DEFAULT_DATA)
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--quick_n", type=int, default=emo.QUICK_N)
    ap.add_argument("--per_w", type=int, default=20000, help="fresh examples per history length, as the re-score used")
    ap.add_argument("--eval_per_group", type=int, default=R.EVAL_PER_GROUP, help="as the training runs used; change only in a test")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--rescore_json", default=RESCORE_JSON)
    ap.add_argument("--save_dir", default=None, help="default <data_dir>/models; '' = do not save")
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--smoke_ok", metavar="JSON")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.summary:
        print(summary(eo.load(args.out))); return
    if args.smoke_ok:
        ok, lines = smoke_ok(eo.load(args.smoke_ok))
        print("\n".join(lines)); print("SMOKE", "OK" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    if not selftest():
        sys.exit("self-test fails; refusing to train")
    if not m1.data_dir_ok(args.data_dir):
        sys.exit("the data folder is inside the repository: refusing (data use agreement)")
    save_dir = os.path.join(args.data_dir, "models") if args.save_dir is None else args.save_dir
    if save_dir and not m1.data_dir_ok(save_dir):
        sys.exit("models trained on MIMIC must be saved outside the repository")
    with open(os.path.join(args.data_dir, "summary.json")) as f:
        gen = json.load(f)
    seeds = [int(x) for x in args.seeds.split(",")]
    base = bl.make_args(models="delta", steps=args.steps, batch_size=args.batch_size, out=args.out, device=args.device,
                        quick_n=args.quick_n, eval_every=args.eval_every, train_n=None, n_h=2)
    task = mlb.MimicTask(args.data_dir, "dev")
    print(f"    {task.train_len_desc}", flush=True)
    rows = [json.loads(l) for l in open(os.path.join(args.data_dir, "dev.jsonl"))]
    fresh = R.fresh_sample(rows, R.eval_plan(rows, per_group=args.eval_per_group), args.per_w)
    if not fresh:
        sys.exit("no fresh validation examples: nothing to score the trained models on")
    print(f"    fresh validation examples for the final score: {len(fresh)}", flush=True)
    target = eo.reference_target(task.vocab_size, base)
    width = {s: width_for(task.vocab_size, base, s, target) for s in SHAPES}
    for s in SHAPES:
        print(f"    {list(s)}: d_ff {width[s]}, params {bl.n_params(build_shape(task.vocab_size, base, s, width[s])):,} (budget {target:,})", flush=True)
    res = eo.load(args.out)
    res["meta"] = dict(data_dir=os.path.abspath(args.data_dir), vocab=task.vocab_size, n_unk=task.n_unk, train_n=len(task.train),
                       n_fresh=len(fresh), per_w=args.per_w, sample_seed=R.SAMPLE_SEED, target_params=target,
                       rescore_json=args.rescore_json)
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    for s in seeds:
        for shape in SHAPES:
            a = argparse.Namespace(**{**vars(base), "d_ff": width[shape]})
            key = run_key(shape, s)
            sig = mo.signature(a, args.data_dir, "dev", gen.get("seed")) + f"|shape{name_of(shape)}|per_w{args.per_w}"
            if res["runs"].get(key, {}).get("sig") == sig:
                continue
            print(f"\n>>> {key}  ({time.strftime('%H:%M')})", flush=True)
            with Shaped(shape) as cap:
                r = bl.run_one(a, task, "delta", None, a.d_ff, s, a.device, a.steps, a.batch_size)
            ok, _ = R.score_rows(cap.model, task, rows, fresh, 32, a.device)
            t = R.tally(rows, ok)
            cap.model.train()
            try:
                late = emo.late_E(r["curve_eval"])
            except ValueError:
                late = None
            r.update(shape=list(shape), layer_orders=layer_orders(cap.model), sig=sig, extrap=mlb.E(r["final"]), late_E=late,
                     E_fresh=R.E_of(t), fresh={k: list(v) for k, v in t.items()}, half_width=R.half_width(t),
                     late_loss=mo.late_train_loss(r["curve_loss"], r["steps"]))
            if save_dir:
                p = os.path.join(save_dir, f"shape{name_of(shape)}_seed{s}.pt")
                save_model(p, cap.model, a, task, shape, s, a.d_ff)
                r["checkpoint"] = os.path.basename(p)
            res["runs"][key] = r
            bl.save_results(args.out, res)
            print(f"<<< {key}  " + "  ".join(f"{k} {x:.3f}" for k, x in r["final"].items() if k in mlb.W_GROUPS)
                  + f"   fresh E {r['E_fresh']:.4f} +/- {r['half_width']:.4f}  ({r['minutes']:.1f} min)", flush=True)
    s = summary(res)
    print("\n" + s)
    with open(args.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
