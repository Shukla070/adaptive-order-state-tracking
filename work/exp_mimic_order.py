"""Fixed-order sweep on the MIMIC-IV medication task: does the number of Householder factors per
token (n_h) matter on real hospital medication histories?

The Synthea sweep (work/exp_med_order.py) on the MIMIC task of work/mimic_task.py, loaded by
work/mimic_lib.py. Training loop, model, optimiser, parameter matching and the decision rule are
imported unchanged (boxes_lib.run_one, exp_boxes_order.decide / verdict_with_convergence). What
differs:
  * data: --data_dir (default ~/mimic_task/v1; credentialed, outside the repository; refused if
    inside it); training on every four-update window;
  * E = mean exact match over the 8- and 12-update dev histories (mimic_lib.E); late average over
    the last 4 quick evaluations; the convergence check uses this E;
  * UNINFORMATIVE also when no run's E reaches the shortcut floor + 0.10 (as the Synthea sweep);
  * every trained model is saved (--save_dir, default <data_dir>/models: models trained on
    credentialed data stay with it), for the per-medicine scorer;
  * nothing prints or stores example text: logs and results hold group accuracies only.

The thresholds, run counts and what follows are pre-registered in PLAN.md before the sweep runs.

  python work/exp_mimic_order.py --selftest
  python work/exp_mimic_order.py --steps 500 --seeds 0 --out results/mimic_order_smoke.json --save_dir ""
  nohup python -u work/exp_mimic_order.py > results/mimic_order.log 2>&1 &
  python work/exp_mimic_order.py --summary
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import boxes_lib as bl          # noqa: E402
import exp_boxes_order as eo    # noqa: E402
import exp_med_order as mo      # noqa: E402
import mimic_lib as mlb         # noqa: E402
import mimic_screen as m1       # noqa: E402

STEPS, QUICK_N, LATE_K, FLOOR_MARGIN = 32000, 500, 4, 0.10
SMOKE_STEPS, SMOKE_MAX_MIN = 500, 10.0
MUTANT = None
DEFAULT_DATA = os.path.expanduser("~/mimic_task/v1")


def run_key(n_h, seed):
    return f"mimic|delta|nh{n_h}|seed{seed}"


def curve_E(curve):
    return {int(st): mlb.E(acc) for st, acc in curve}


def late_E(curve):
    es = sorted(curve_E(curve).items())
    if len(es) < LATE_K:
        raise ValueError(f"only {len(es)} quick evaluations; the late average needs {LATE_K}")
    k = 3 if MUTANT == "late_E_last3" else LATE_K
    return sum(e for _, e in es[-k:]) / k


def late_rise(curves, steps):
    """As exp_boxes_order.late_rise, with the MIMIC E."""
    Es = [curve_E(c) for c in curves]
    common = sorted(set.intersection(*(set(e) for e in Es)))
    early = [st for st in common if st <= 0.75 * steps]
    if not early or common[-1] == early[-1]:
        return float("nan")
    return statistics.median(e[common[-1]] for e in Es) - statistics.median(e[early[-1]] for e in Es)


def decide(scores, rises, below):
    v, m1_, per = eo.decide(scores)
    top = max(max(xs) for xs in scores.values())
    if MUTANT != "floor_ignored" and top < below:
        v = "UNINFORMATIVE"
    return eo.verdict_with_convergence(v, rises), m1_, per


class Capture:
    """Keeps the model boxes_lib.run_one builds, so it can be saved after training (run_one returns
    only numbers). Patches bl.build for the duration of one run."""

    def __init__(self):
        self.model = None

    def __enter__(self):
        self._orig = bl.build

        def build(*a, **k):
            m = self._orig(*a, **k)
            if MUTANT != "capture_none":
                self.model = m
            return m
        bl.build = build
        return self

    def __exit__(self, *exc):
        bl.build = self._orig


def save_model(path, model, a, task, n_h, seed, d_ff):
    torch.save({"state_dict": model.state_dict(), "kind": "fixed", "n_h": n_h, "seed": seed, "d_ff": d_ff,
                "build": {k: getattr(a, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")},
                "vocab_size": task.vocab_size, "vocab": task.vocab}, path)


def load_fixed(path, task, device="cpu"):
    ck = torch.load(path, map_location="cpu")
    if ck["vocab"] != task.vocab:
        raise SystemExit("checkpoint vocabulary differs from the rebuilt task's: not the data it was trained on")
    a = bl.make_args(models="delta", n_h=ck["n_h"], **ck["build"])
    m = bl.build(task.vocab_size, a, "delta", None, ck["d_ff"])
    m.load_state_dict(ck["state_dict"])
    return m.to(device), ck


def smoke_ok(res, orders=(1, 2, 3)):
    ok, lines = True, []
    for n in orders:
        rs = [r for r in res["runs"].values() if r["n_h"] == n]
        if not rs:
            ok = False; lines.append(f"n_h={n}: no run"); continue
        r = rs[0]
        good = (r["steps"] == SMOKE_STEPS and not r["diverged"] and not r["truncated"]
                and all(g in r["final"] for g in mlb.EXTRAP) and r["minutes"] <= SMOKE_MAX_MIN)
        ok &= good
        lines.append(f"n_h={n}: {'OK  ' if good else 'FAIL'} steps {r['steps']}  {r['minutes']:.2f} min  "
                     f"diverged {r['diverged']}  E {mlb.E(r['final']):.3f}")
    return ok, lines


def summary(res):
    runs = res["runs"]
    if not runs:
        print("no runs saved yet"); return
    meta = res.get("meta", {})
    print("=" * 78 + "\nMIMIC-IV MEDICATION ORDER SWEEP  (exact match; per-run values sorted, then median)\n" + "=" * 78)
    if meta:
        print(f"  data {meta.get('data_dir')}  eval {meta.get('eval_split')}  vocab {meta.get('vocab')}  "
              f"UNK tokens in eval {meta.get('n_unk')}  train {meta.get('train_n')}")
        print(f"  shortcut floor (E over W8, W12) {meta.get('shortcut_E')}  -> UNINFORMATIVE below {meta.get('below')}")
    orders = sorted({r["n_h"] for r in runs.values()})
    scores, rises = {}, {}
    for n in orders:
        rs = [r for r in runs.values() if r["n_h"] == n]
        print(f"\n  n_h = {n}: {len(rs)} runs, params {rs[0]['params']:,}, d_ff {rs[0]['d_ff']}, "
              f"{statistics.mean(r['minutes'] for r in rs):.1f} min/run")
        for g in rs[0]["final"]:
            vals = sorted(round(r["final"][g], 3) for r in rs)
            print(f"     {g:<8} {vals}   median {statistics.median(vals):.3f}")
        try:
            scores[n] = [late_E(r["curve_eval"]) for r in rs]
            print(f"     E late   {sorted(round(x, 3) for x in scores[n])}   median {statistics.median(scores[n]):.3f}   <- decides")
        except ValueError as e:
            print(f"     E late   n/a ({e})")
        ll = [r["late_loss"] for r in rs if r.get("late_loss") is not None]
        if ll:
            print(f"     late training loss {sorted(round(x, 5) for x in ll)}   median {statistics.median(ll):.5f}")
        rises[n] = late_rise([r["curve_eval"] for r in rs], rs[0]["steps"])
        print(f"     rise over the last quarter: {rises[n]:+.3f}")
    if 1 in scores and len(scores) > 1 and meta.get("below") is not None:
        v, m1_, per = decide(scores, rises, meta["below"])
        print(f"\n  DECISION (Boxes rule on late averages; E = mean exact match over W8, W12):  {v}")
        print(f"     m1 = {m1_:.3f}")
        for k, p in per.items():
            print(f"     n_h={k}: gain {p['gain']:+.3f}, {p['above']}/{p['n']} runs above m1")


# ----------------------------------------------------------------------------- self-test

def _checks():
    c = []
    curve = [(st, {"W4": 0.9, "W8": v, "W12": v}) for st, v in ((2000, 0.1), (4000, 0.5), (6000, 0.6), (8000, 0.7), (10000, 0.8))]
    c.append(("late E: mean over the last 4 evaluations of the W8/W12 mean (0.65)", abs(late_E(curve) - 0.65) < 1e-12))
    sc = {1: [0.50, 0.51, 0.52, 0.53, 0.54], 2: [0.58, 0.59, 0.60, 0.61, 0.62]}
    c.append(("decision: +0.08 with 5/5 above -> ORDER MATTERS; everything below the floor -> UNINFORMATIVE",
              decide(sc, {1: 0.0, 2: 0.0}, 0.15)[0] == "ORDER MATTERS" and decide(sc, {1: 0.0, 2: 0.0}, 0.70)[0] == "UNINFORMATIVE"))
    task = mlb.MimicTask(mlb._toy_dir(), eval_per_group=10)
    a = bl.make_args(models="delta", d=32, heads=2, head_dim=16, steps=3, batch_size=2, eval_every=0, n_h=2)
    with Capture() as cap:
        bl.run_one(a, task, "delta", None, 48, 0, "cpu", 3, 2)
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "m.pt")
        if cap.model is not None:
            save_model(p, cap.model, a, task, 2, 0, 48)
            m2, _ = load_fixed(p, task)
            b = next(task.eval_batches(2))
            cap.model.eval(); m2.eval()
            with torch.no_grad():
                same = torch.allclose(cap.model(b.x), m2(b.x))
            trained = not all(torch.equal(x, y) for x, y in zip(cap.model.state_dict().values(),
                                                                   bl.build(task.vocab_size, a, "delta", None, 48).state_dict().values()))
        else:
            same = trained = False
    c.append(("the trained model is captured, saved and reloads to identical outputs", same and trained))
    c.append(("the data folder may not be inside the repository", not m1.data_dir_ok(os.path.join(REPO, "data"))))
    return c


MUTANTS = ["late_E_last3", "floor_ignored", "capture_none"]


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks()
    for n, ok in base:
        print(f"  {'ok  ' if ok else 'FAIL'} {n}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        failed = [n for n, ok in _checks() if not ok]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m} ({len(failed)} fail)")
    ok = all(g for _, g in base) and caught == len(MUTANTS) and mlb.selftest()
    print(f"\nexp_mimic_order self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught; mimic_lib included)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--orders", default="1,2,3")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--data_dir", default=DEFAULT_DATA)
    ap.add_argument("--eval_split", default="dev", choices=["dev", "test"])
    ap.add_argument("--eval_every", type=int, default=2000)
    ap.add_argument("--quick_n", type=int, default=QUICK_N)
    ap.add_argument("--train_n", type=int, default=0, help="a fixed random subset of the training rows (0 = all)")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "mimic_order.json"))
    ap.add_argument("--save_dir", default=None, help="default <data_dir>/models; '' = do not save")
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--smoke_ok", metavar="JSON")
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    if args.summary:
        summary(eo.load(args.out)); return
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
    orders = [int(x) for x in args.orders.split(",")]
    seeds = [int(x) for x in args.seeds.split(",")]
    base = bl.make_args(models="delta", steps=args.steps, batch_size=args.batch_size, out=args.out, device=args.device,
                        quick_n=args.quick_n, eval_every=args.eval_every, train_n=args.train_n or None)
    task = mlb.MimicTask(args.data_dir, args.eval_split, train_n=args.train_n or None)
    print(f"    {task.train_len_desc}", flush=True)
    below = task.shortcut["E_any"] + FLOOR_MARGIN
    print(f"    shortcut floor (W8, W12): {task.shortcut['E_any']:.3f} -> UNINFORMATIVE below {below:.3f}", flush=True)
    target = eo.reference_target(task.vocab_size, base)
    cfg = {}
    for n in orders:
        a = argparse.Namespace(**{**vars(base), "n_h": n})
        a.d_ff = eo.matched_d_ff(task.vocab_size, a, target)
        cfg[n] = a
        print(f"    n_h={n}: d_ff {a.d_ff}, params {bl.n_params(bl.build(task.vocab_size, a, 'delta', None, a.d_ff)):,}", flush=True)
    res = eo.load(args.out)
    res["meta"] = dict(data_dir=os.path.abspath(args.data_dir), eval_split=args.eval_split, vocab=task.vocab_size,
                       n_unk=task.n_unk, train_n=len(task.train), shortcut_E=round(task.shortcut["E_any"], 4),
                       below=round(below, 4), eval_sizes={n: len(task.eval_sets[i]) for i, n in enumerate(task.group_names)})
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)
    for s in seeds:
        for n in orders:
            a = cfg[n]
            key = run_key(n, s)
            sig = mo.signature(a, args.data_dir, args.eval_split, gen.get("seed"))
            if res["runs"].get(key, {}).get("sig") == sig:
                continue
            print(f"\n>>> {key}  ({time.strftime('%H:%M')})", flush=True)
            with Capture() as cap:
                r = bl.run_one(a, task, "delta", None, a.d_ff, s, a.device, a.steps, a.batch_size)
            r.update(n_h=n, sig=sig, extrap=mlb.E(r["final"]), late_loss=mo.late_train_loss(r["curve_loss"], r["steps"]))
            if save_dir:
                p = os.path.join(save_dir, f"fixed_nh{n}_seed{s}.pt")
                save_model(p, cap.model, a, task, n, s, a.d_ff)
                r["checkpoint"] = p
            res["runs"][key] = r
            bl.save_results(args.out, res)
            print(f"<<< {key}  " + "  ".join(f"{k} {x:.3f}" for k, x in r["final"].items())
                  + f"   E {r['extrap']:.3f}  ({r['minutes']:.1f} min)", flush=True)
    summary(res)


if __name__ == "__main__":
    main()
