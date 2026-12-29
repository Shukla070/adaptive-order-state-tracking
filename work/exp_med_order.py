"""Medication-tracking order sweep (Synthea): does the number of Householder factors per token
(n_h) matter on the medical task?

The Boxes order sweep (work/exp_boxes_order.py) moved to the medication task of
work/med_synthea.py, loaded by work/med_lib.py. Everything that decides is imported from the
Boxes sweep unchanged -- E, the decision rule, the convergence check, the parameter matching --
so the two sweeps are judged by the same code. What differs:
  * data: --med_dir (a med_synthea.py output folder), evaluated on --eval_split (default dev;
    test is kept for the end);
  * the decision uses each run's LATE AVERAGE: the mean of E over its last 4 quick evaluations
    (standing rule since 23 October: Boxes' final-step E swings by ~0.03); the final full
    evaluation is reported beside it;
  * evaluation groups: ops=0 .. ops>=5 (E = mean of ops=3, ops=4, ops>=5, as Boxes) plus
    list-length groups len=0 .. len>=7 (report only; they do not enter E);
  * the run signature includes the data folder, its generation settings and the eval split,
    so a different data version is never mistaken for a finished run.

The rule, its thresholds and the run counts are fixed in the pre-registration in PLAN.md before
the sweep runs. Amendment of 31 October (before any run): UNINFORMATIVE when no run's E reaches
the shortcut floor of the eval split plus 0.10 (work/med_baselines.py: the fraction of the
extrapolation buckets that copying the starting list, listing the last visit's renewed and
started drugs, or answering "none" gets right) -- the Boxes rule's 0.10 was a margin above a
copy baseline of ~0.04; here the shortcuts reach ~0.45. The report-only group "hard>=3" holds
the extrapolation examples no shortcut answers.

Usage
  python work/exp_med_order.py --selftest
  python work/exp_med_order.py --med_dir med_data/v1 --steps 500 --seeds 0 --out results/med_order_smoke.json
  nohup python -u work/exp_med_order.py --med_dir med_data/v1 > results/med_order.log 2>&1 &
  python work/exp_med_order.py --summary
"""

import argparse
import json
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import boxes_lib as bl  # noqa: E402
import exp_boxes_order as eo  # noqa: E402
import med_lib as ml  # noqa: E402

STEPS, QUICK_N = eo.STEPS, eo.QUICK_N
MUTANT = None


def run_key(n_h, seed):
    return f"med|delta|nh{n_h}|seed{seed}"


def E(final):
    if MUTANT == "E_all_groups":
        return sum(final.values()) / len(final)
    return eo.extrap_score(final)


LATE_K = 4
FLOOR_MARGIN = 0.10   # UNINFORMATIVE below shortcut floor + this margin (amendment 31 October)


SMOKE_STEPS, SMOKE_MAX_MIN = 500, 4.0   # Boxes float32 ~0.09 s/step; n_h=3 slower; plus a full evaluation. RAM spill ~8x -> >= 6 min


def smoke_ok(res, orders=(1, 2, 3)):
    """GPU smoke gate before the overnight sweep: one run per order, SMOKE_STEPS steps, not diverged
    or truncated, every E bucket evaluated, at most SMOKE_MAX_MIN minutes (WSL spilling to RAM runs
    ~8x slower). -> (ok, lines)."""
    ok, lines = True, []
    for n in orders:
        rs = [r for r in res["runs"].values() if r["n_h"] == n]
        if not rs:
            ok = False; lines.append(f"n_h={n}: no run"); continue
        r = rs[0]
        good = (r["steps"] == SMOKE_STEPS and not r["diverged"] and not r["truncated"]
                and all(g in r["final"] for g in eo.EXTRAP)
                and (MUTANT == "smoke_ignores_time" or r["minutes"] <= SMOKE_MAX_MIN))
        ok &= good
        lines.append(f"n_h={n}: {'OK  ' if good else 'FAIL'} steps {r['steps']}  {r['minutes']:.2f} min  "
                     f"diverged {r['diverged']}  E final {E(r['final']):.3f}")
    return ok, lines


def decide_med(scores, rises, below):
    """The Boxes rule (eo.decide, eo.verdict_with_convergence), with UNINFORMATIVE when no run's E
    reaches `below` (= shortcut floor + FLOOR_MARGIN). -> (verdict, m1, per)."""
    v, m1, per = eo.decide(scores)
    top = max(max(xs) for xs in scores.values())
    if MUTANT == "floor_strict":
        if top <= below:
            v = "UNINFORMATIVE"
    elif MUTANT != "floor_ignored" and top < below:
        v = "UNINFORMATIVE"
    if MUTANT == "convergence_ignored":
        return v, m1, per
    return eo.verdict_with_convergence(v, rises), m1, per


def late_E(curve):
    """Mean E over the last LATE_K quick evaluations of one run (curve_eval)."""
    k = 3 if MUTANT == "late_E_last3" else LATE_K
    es = sorted(eo.curve_E(curve).items())
    if len(es) < k:
        raise ValueError(f"only {len(es)} quick evaluations; the late average needs {k}")
    return sum(e for _, e in es[-k:]) / k


def late_train_loss(curve_loss, total_steps, frac=0.75):
    """Mean logged training loss over steps > frac * T (the C0 rule's input); None if no such point."""
    if MUTANT == "late_loss_inclusive":
        sel = [l for st, l in curve_loss if st >= frac * total_steps]
    else:
        sel = [l for st, l in curve_loss if st > frac * total_steps]
    return sum(sel) / len(sel) if sel else None


def signature(a, med_dir, eval_split, gen_settings):
    d = {k: getattr(a, k, None) for k in bl.SIG_KEYS}
    if MUTANT != "sig_ignores_data":
        d.update(med_dir=os.path.abspath(med_dir), eval_split=eval_split, gen=gen_settings)
    return json.dumps(d, sort_keys=True)


def summary(res):
    runs = res["runs"]
    if not runs:
        print("no runs saved yet")
        return
    orders = sorted({r["n_h"] for r in runs.values()})
    conds = list(next(iter(runs.values()))["final"])
    print(f"\n{'=' * 78}\nMEDICATION ORDER SWEEP  (exact match; per-run values sorted, then median)\n{'=' * 78}")
    meta = res.get("meta", {})
    if meta:
        print(f"  data {meta.get('med_dir')}  eval {meta.get('eval_split')}  vocab {meta.get('vocab')}  "
              f"UNK tokens in eval {meta.get('n_unk')}")
        sc = meta.get("shortcut")
        if sc:
            print("  shortcuts on the eval split (E over ops=3, ops=4, ops>=5): "
                  + "  ".join(f"{k} {v:.3f}" for k, v in sc["E"].items())
                  + f"   -> UNINFORMATIVE below E {meta['uninformative_below']:.3f};  hard>=3 holds {sc['n_hard']} of {sc['n_extrap']}")
    scores, rises = {}, {}
    for n in orders:
        rs = [r for r in runs.values() if r["n_h"] == n]
        print(f"\n  n_h = {n}: {len(rs)} runs, params {rs[0]['params']:,}, d_ff {rs[0]['d_ff']}, "
              f"{statistics.median(r['minutes'] for r in rs):.1f} min/run"
              + "".join(f"  seed{r['seed']}:" + ("truncated" if r["truncated"] else "") + ("DIVERGED" if r["diverged"] else "")
                        for r in rs if r["truncated"] or r["diverged"]))
        for c in conds:
            vals = sorted(r["final"][c] for r in rs)
            tag = "" if c.startswith("ops") else "   (report only)"
            print(f"     {c:<8} [{' '.join(f'{v:.3f}' for v in vals)}]   median {statistics.median(vals):.3f}{tag}")
        fin = [E(r["final"]) for r in rs]
        print(f"     {'E final':<8} [{' '.join(f'{v:.3f}' for v in sorted(fin))}]   median {statistics.median(fin):.3f}   (report only)")
        if all(len(r["curve_eval"]) >= LATE_K for r in rs):
            scores[n] = [late_E(r["curve_eval"]) for r in rs]
            print(f"     {'E late':<8} [{' '.join(f'{v:.3f}' for v in sorted(scores[n]))}]   median {statistics.median(scores[n]):.3f}   <- decides")
        else:
            print(f"     E late   needs {LATE_K} quick evaluations per run; not available (smoke run?)")
        lates = [r["late_loss"] for r in rs if r.get("late_loss") is not None]
        if lates:
            print(f"     late training loss (steps > 75% of T) [{' '.join(f'{v:.5f}' for v in sorted(lates))}]   median {statistics.median(lates):.5f}")
        curves = [r["curve_eval"] for r in rs if r["curve_eval"]]
        if curves:
            rises[n] = eo.late_rise(curves, rs[0]["steps"])
            print(f"     rise over the last quarter: {rises[n]:+.3f}" + ("   <- STILL RISING" if rises[n] > eo.LATE_RISE else ""))
    if 1 in scores and len(scores) > 1:
        if "uninformative_below" not in meta:
            print("\n  no shortcut floor recorded in this file; decision not computed")
            print()
            return
        v, m1, per = decide_med(scores, rises, meta["uninformative_below"])
        n_min = min(len(x) for x in scores.values())
        print(f"\n  DECISION (Boxes sweep rule on late averages, floor amended 31 Oct; E = mean of {', '.join(eo.EXTRAP)}):  {v}"
              + ("" if n_min >= 5 else f"   [PROVISIONAL: only {n_min} run(s) for some order]"))
        print(f"     m1 (median E at n_h=1) = {m1:.3f}")
        for k, p in per.items():
            print(f"     n_h={k}: gain {p['gain']:+.3f}, {p['above']}/{p['n']} runs above m1")
        if v == "NOT CONVERGED":
            rest = decide_med(scores, {}, meta["uninformative_below"])[0]
            print(f"     the rest of the rule, convergence check left out: {rest}"
                  "   (applies only to the 32 000-step rerun: no third rerun, pre-registered 1 November)")
    print()

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    final = {"ops=0": 1.0, "ops=1": 0.9, "ops=2": 0.8, "ops=3": 0.6, "ops=4": 0.5, "ops>=5": 0.4,
             "len=0": 0.0, "len1-2": 0.0, "len5-6": 0.0}
    c.append(("E: mean of ops=3, ops=4, ops>=5 only (0.5); length groups do not enter", abs(E(final) - 0.5) < 1e-12))
    a = bl.make_args(n_h=2, d_ff=455, steps=16000, batch_size=64)
    s1 = signature(a, "med_data/v1", "dev", {"window": 8})
    s2 = signature(a, "med_data/v2", "dev", {"window": 8})
    s3 = signature(a, "med_data/v1", "test", {"window": 8})
    s4 = signature(a, "med_data/v1", "dev", {"window": 12})
    c.append(("signature: changes with the data folder, the eval split and the generation settings",
              len({s1, s2, s3, s4}) == 4))
    c.append(("keys: med runs never collide with Boxes runs", run_key(2, 0) != eo.run_key(2, 0)))
    curve = [(st, {**{g: 0.0 for g in ("ops=0", "ops=1", "ops=2")}, "ops=3": v, "ops=4": v, "ops>=5": v})
             for st, v in zip(range(2000, 16001, 2000), [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8])]
    c.append(("late E: mean over the last 4 quick evaluations (0.65), unsorted input", abs(late_E(curve[::-1]) - 0.65) < 1e-12))
    c.append(("late training loss: points after 12 000 of 16 000 (3.0)",
              late_train_loss([(11500, 9.0), (12000, 9.0), (12500, 2.0), (16000, 4.0)], 16000) == 3.0))
    v1 = decide_med({1: [0.50] * 5, 2: [0.54] * 5}, {}, 0.55)[0]      # Boxes rule alone: INCONCLUSIVE
    v2 = decide_med({1: [0.60] * 5, 2: [0.70] * 5}, {}, 0.55)[0]
    v3 = decide_med({1: [0.55] * 5, 2: [0.55] * 5}, {}, 0.55)[0]      # reaching the floor exactly is enough
    c.append(("floor: best run 0.54 < 0.55 -> UNINFORMATIVE; 0.60 vs 0.70 -> ORDER MATTERS; 0.55 = floor -> NO GAIN",
              (v1, v2, v3) == ("UNINFORMATIVE", "ORDER MATTERS", "NO GAIN")))
    v4 = decide_med({1: [0.80] * 5, 3: [0.79] * 5}, {1: 0.0, 3: 0.067}, 0.55)[0]
    v5 = decide_med({1: [0.80] * 5, 3: [0.79] * 5}, {1: 0.0, 3: 0.02}, 0.55)[0]
    v6 = decide_med({1: [0.80] * 5, 3: [0.79] * 5}, {}, 0.55)[0]
    c.append(("convergence: a rise of 0.067 -> NOT CONVERGED; 0.02 -> NO GAIN; left out -> NO GAIN",
              (v4, v5, v6) == ("NOT CONVERGED", "NO GAIN", "NO GAIN")))
    fin = {g: 0.1 for g in eo.EXTRAP}
    mk = lambda n, mins, steps=500: dict(n_h=n, steps=steps, minutes=mins, diverged=False, truncated=False, final=fin)  # noqa: E731
    good = {"runs": {f"k{n}": mk(n, 1.2) for n in (1, 2, 3)}}
    slow = {"runs": {**good["runs"], "k3": mk(3, 9.5)}}
    short = {"runs": {**good["runs"], "k2": mk(2, 1.0, steps=120)}}
    c.append(("smoke gate: 3 orders at 1.2 min pass; one at 9.5 min (RAM spill) fails; one stopped at 120 steps fails",
              smoke_ok(good)[0] and not smoke_ok(slow)[0] and not smoke_ok(short)[0]))
    return c


MUTANTS = ["E_all_groups", "sig_ignores_data", "late_E_last3", "late_loss_inclusive", "floor_ignored", "floor_strict", "smoke_ignores_time",
           "convergence_ignored"]


def selftest():
    global MUTANT
    print("M1  the medical task loader (work/med_lib.py)")
    ok = ml.selftest()
    print("M2  the sweep's own pieces")
    MUTANT = None
    base = _checks()
    for n, good in base:
        print(f"  {'ok  ' if good else 'FAIL'} {n}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        failed = [n for n, good in _checks() if not good]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<18} ({len(failed)} fail: {failed[0] if failed else '-'})")
    ok &= all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nexp_med_order self-test: {'ALL PASS' if ok else 'FAILURES'}")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orders", default="1,2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--med_dir", default=os.path.join(REPO, "med_data", "v1"))
    ap.add_argument("--eval_split", default="dev", choices=["dev", "test"])
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--quick_n", type=int, default=QUICK_N)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "med_order.json"))
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summary", action="store_true", help="re-print the saved results, train nothing")
    ap.add_argument("--smoke_ok", metavar="JSON", help="exit 0 iff the GPU smoke file passes the gate")
    args = ap.parse_args()

    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.summary:
        summary(eo.load(args.out))
        return
    if args.smoke_ok:
        ok, lines = smoke_ok(eo.load(args.smoke_ok))
        print("\n".join(lines)); print("SMOKE", "OK" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    if not selftest():
        sys.exit("self-test fails; refusing to train")

    with open(os.path.join(args.med_dir, "summary.json")) as f:
        gen = json.load(f).get("settings")
    if not gen:
        sys.exit(f"{args.med_dir}/summary.json has no generation settings; regenerate with work/med_synthea.py")
    orders = [int(x) for x in args.orders.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    base = bl.make_args(models="delta", steps=args.steps, batch_size=args.batch_size, out=args.out,
                        device=args.device, quick_n=args.quick_n, eval_every=args.eval_every)
    task = ml.MedTask(args.med_dir, args.eval_split, base.max_train_ops, base.train_n, base.eval_per_bucket)
    print(f"    {task.train_len_desc}", flush=True)
    missing = [g for g in eo.EXTRAP if g not in task.group_names]
    if missing:
        sys.exit(f"the eval split has no examples in {missing}; E is undefined")
    below = task.shortcut["E_any"] + FLOOR_MARGIN
    print(f"    shortcut floor on {args.eval_split}: E_any {task.shortcut['E_any']:.3f} -> UNINFORMATIVE below {below:.3f}; "
          f"hard>=3 holds {task.shortcut['n_hard']} of {task.shortcut['n_extrap']}", flush=True)
    target = eo.reference_target(task.vocab_size, base)
    print(f"    parameter target {target:,} (the Boxes n_h=2 reference model at this vocabulary, {task.vocab_size})", flush=True)
    cfg = {}
    for n in orders:
        a = argparse.Namespace(**{**vars(base), "n_h": n})
        a.d_ff = eo.matched_d_ff(task.vocab_size, a, target)
        cfg[n] = a
        print(f"    n_h={n}: d_ff {a.d_ff}, params {bl.n_params(bl.build(task.vocab_size, a, 'delta', None, a.d_ff)):,}", flush=True)

    res = eo.load(args.out)
    res["meta"] = dict(med_dir=os.path.abspath(args.med_dir), eval_split=args.eval_split, gen=gen,
                       vocab=task.vocab_size, n_unk=task.n_unk, train_n=len(task.train),
                       eval_sizes={n: len(task.eval_sets[i]) for i, n in enumerate(task.group_names)},
                       shortcut=task.shortcut, uninformative_below=below)
    for s in seeds:
        for n in orders:
            a = cfg[n]
            key = run_key(n, s)
            sig = signature(a, args.med_dir, args.eval_split, gen)
            if res["runs"].get(key, {}).get("sig") == sig:
                continue
            print(f"\n>>> {key}  ({time.strftime('%H:%M')})", flush=True)
            r = bl.run_one(a, task, "delta", None, a.d_ff, s, a.device, a.steps, a.batch_size)
            r.update(n_h=n, sig=sig, extrap=E(r["final"]), late_loss=late_train_loss(r["curve_loss"], r["steps"]))
            res["runs"][key] = r
            bl.save_results(args.out, res)
            print(f"<<< {key}  " + "  ".join(f"{k} {x:.3f}" for k, x in r["final"].items())
                  + f"   E {r['extrap']:.3f}  ({r['minutes']:.1f} min)", flush=True)
    summary(res)


if __name__ == "__main__":
    main()
