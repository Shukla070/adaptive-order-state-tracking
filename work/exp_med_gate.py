"""The learned gate on the medication task (Synthea): given up to K = 3 factors on a task where one
is enough, does the gate settle at about one factor with equal accuracy, using the penalty
strength set by the C0 rule? This is also C0's prospective test (PLAN.md Part 7, finish line 1(b)).

Pre-registered in PLAN.md ("The gate on the medication task", 3 November) before any run.

Everything not named here is identical to the medical fixed-order sweep at 32 000 steps
(work/exp_med_order.py, results/med_order_32k.json): data med_data/v1, the dev split, Shashwat's
model (pure PyTorch, float32), optimiser, constant learning rate, seed scheme, 32 000 steps,
quick evaluation every 2 000 steps, parameter count 503 680.

The gate is the Boxes one (work/exp_boxes_gate.py, unchanged): src/gating.py's halting gate with
the S5 recipe -- open start (bias 4), hard straight-through gates from step 1, first factor always
on, budget penalty gamma * mean order over non-padding tokens (averaged over the 2 layers), ramped
linearly from step 1 to gamma over 4 000 steps. Its parameters are taken out of the MLP width.

  K      3 (the sweep's rule: the order in {2, 3} with the higher median late E; 0.856 > 0.843)
  gamma  C0: median late training loss of the fixed K-1 runs minus that of the fixed K runs,
         from results/med_order_32k.json (computed here, not typed in)
  runs   seeds 0-4, checkpoints saved

Read-out, per run: E late (as the sweep), order = mean factors per non-padding token with hard
gates on the full dev evaluation, the order and largest halting logit at steps 250, 500, 1 000,
4 000 (logged every 250 steps up to 4 000), and the order by token kind and by evaluation group.

Decision (5 runs; references: the 5 fixed n_h = 1 runs at 32 000 steps)
  UNINFORMATIVE          no run reaches the shortcut floor + 0.10 (0.551 on dev)
  LOSES ACCURACY         median E late < median E late of fixed 1 - 0.03, or the gate's runs
                         are below fixed 1 at one-sided exact Mann-Whitney p < 0.05
  otherwise, by the median order:
    GATE FINDS THE ORDER   <= 1.25   (at least 87.5% of the two optional factors closed)
    PARTIAL SAVING         between
    ACCURACY, NO SAVING    >= 2.75   (at most 12.5% closed)
  C0 passes its prospective test only with GATE FINDS THE ORDER.
  Convergence (median quick-eval E rising > 0.03 over the last quarter) is reported, not acted
  on: there is no rerun.

Usage
  python work/exp_med_gate.py --selftest
  python -u work/exp_med_gate.py --steps 300 --seeds 0 --out results/med_gate_smoke.json --save_dir ""   # smoke
  nohup bash work/run_med_gate.sh > results/med_gate_driver.log 2>&1 &
  python work/exp_med_gate.py --summary
"""

import argparse
import copy
import itertools
import json
import math
import os
import statistics
import sys
import time
from math import comb

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl  # noqa: E402
import exp_boxes_order as eo  # noqa: E402
import exp_boxes_gate as bg  # noqa: E402
import exp_med_order as mo  # noqa: E402
import med_lib as ml  # noqa: E402

import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

K = 3
STEPS, SEEDS = 32000, (0, 1, 2, 3, 4)
FIXED_JSON = os.path.join(REPO, "results", "med_order_32k.json")
ACC_TOL, P_BELOW = 0.03, 0.05
ORDER_CLOSES, ORDER_OPEN = 1.25, 2.75
EARLY_STEPS, DENSE_UNTIL, DENSE_EVERY = (250, 500, 1000, 4000), 4000, 250
SMOKE_STEPS, SMOKE_MAX_MIN = 300, 6.0
MUTANT = None

# ----------------------------------------------------------------------------- references and gamma


def fixed_runs(path=FIXED_JSON):
    with open(path) as f:
        d = json.load(f)
    return d, [r for r in d["runs"].values()]


def c0_gamma(runs, k=K):
    """Median late training loss of fixed k-1 minus that of fixed k (the C0 rule)."""
    lo = statistics.median(r["late_loss"] for r in runs if r["n_h"] == k - 1)
    hi = statistics.median(r["late_loss"] for r in runs if r["n_h"] == k)
    return hi - lo if MUTANT == "c0_reversed" else lo - hi


def ref_late_E(runs, n_h=1):
    return [mo.late_E(r["curve_eval"]) for r in runs if r["n_h"] == n_h]


def mw_p_below(a, b):
    """Exact one-sided Mann-Whitney p that a lies below b (ties 1/2): the share of splits of the
    pooled values whose U(a > b) is at most the observed one."""
    pool, n = list(a) + list(b), len(a)

    def U(idx):
        s = set(idx)
        xa = [pool[i] for i in idx]
        xb = [pool[i] for i in range(len(pool)) if i not in s]
        return sum((x > y) + 0.5 * (x == y) for x in xa for y in xb)

    u0 = U(range(n))
    us = [U(c) for c in itertools.combinations(range(len(pool)), n)]
    if MUTANT == "mw_greater":
        return sum(u >= u0 - 1e-12 for u in us) / len(us)
    return sum(u <= u0 + 1e-12 for u in us) / len(us)


def decide(gate_E, gate_order, ref1_E, floor_below):
    """-> (verdict, details). gate_E, ref1_E: late E per run; gate_order: order per run."""
    if max(gate_E) < floor_below:
        return "UNINFORMATIVE", {}
    m1, mg, mo_ = statistics.median(ref1_E), statistics.median(gate_E), statistics.median(gate_order)
    p = mw_p_below(gate_E, ref1_E)
    acc_ok = mg >= m1 - ACC_TOL and (MUTANT == "acc_ignores_mw" or p >= P_BELOW)
    det = dict(median_E=mg, median_E_fixed1=m1, bar=m1 - ACC_TOL, p_below_fixed1=p, median_order=mo_)
    if not acc_ok:
        return "LOSES ACCURACY", det
    closes = mo_ < ORDER_CLOSES if MUTANT == "closes_strict" else mo_ <= ORDER_CLOSES
    if closes:
        return "GATE FINDS THE ORDER", det
    if mo_ >= ORDER_OPEN:
        return "ACCURACY, NO SAVING", det
    return "PARTIAL SAVING", det

# ----------------------------------------------------------------------------- model


def build(vocab, a, d_ff, mode="learned", k=K):
    """Shashwat's LM at n_h = k, each layer's branch wrapped by the Boxes gate wrapper."""
    an = argparse.Namespace(**{**vars(a), "n_h": (k - 1 if MUTANT == "k_minus_one" else k)})
    m = bl.build(vocab, an, "delta", None, d_ff)
    blocks = m.blocks[:1] if MUTANT == "gate_first_layer_only" else m.blocks
    for blk in blocks:
        blk.mix.delta = bg.GatedBranch(blk.mix.delta, mode, an.d)
    return m


def matched_d_ff(vocab, a, target, k=K):
    p1, p2 = bl.n_params(build(vocab, a, 1, k=k)), bl.n_params(build(vocab, a, 2, k=k))
    slope = p2 - p1
    return max(1, round((target - (p1 - slope)) / slope))


def zmax(model):
    return max(br.gate.last_logits.detach().max().item() for br in bg.branches(model))


def run(a, task, gamma, seed, d_ff, device, steps, bs, log=print, save_path=None):
    """Mirrors boxes_lib.run_one and exp_boxes_gate.run (seed handling, optimiser, schedule,
    clipping, batch generator) with the gate's budget penalty."""
    bl.set_seed(seed)
    model = build(task.vocab_size, a, d_ff).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)

    def lr_at(s):
        w = min(1.0, (s + 1) / a.warmup)
        return w * (0.5 * (1 + math.cos(math.pi * s / steps)) if a.lr_schedule == "cosine" else 1.0)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator().manual_seed(seed * 7919 + 1)
    t0, curve_loss, curve_eval, curve_order, early, diverged = time.time(), [], [], [], {}, False
    run_l, run_o = [], []
    for step in range(1, steps + 1):
        b = bl.Batch(*[t.to(device) for t in task.train_batch(bs, gen)])
        tl = F.cross_entropy(model(b.x)[b.mask], b.y[b.mask])
        order = bg.mean_order(model, b.kinds >= 0)
        gw = bg.budget_weight(step, gamma)
        loss = tl + gw * order if gw > 0 else tl
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        if not math.isfinite(loss.item()):
            diverged = True
            log(f"  [gate seed{seed}] loss not finite at step {step}; stopping")
            break
        run_l.append(tl.item()); run_o.append(order.item())
        if step in EARLY_STEPS:
            early[str(step)] = {"order": order.item(), "task_loss": tl.item(), "zmax": zmax(model)}
        if step % a.log_every == 0 or (step <= DENSE_UNTIL and step % DENSE_EVERY == 0):
            curve_loss.append((step, sum(run_l) / len(run_l), sum(run_o) / len(run_o), zmax(model)))
            log(f"  [gate seed{seed}] step {step:6d}  task {curve_loss[-1][1]:.4f}  order {curve_loss[-1][2]:.3f}"
                f"  zmax {curve_loss[-1][3]:.2f}  gamma_eff {gw:.6f}  {(time.time() - t0) / 60:.1f} min")
            run_l, run_o = [], []
        if a.eval_every and step % a.eval_every == 0:
            acc, o, _, _ = bg.evaluate(model, task, "learned", device, n=a.quick_n)
            curve_eval.append((step, acc))
            curve_order.append((step, o))
            log(f"  [gate seed{seed}]   quick-eval E {eo.extrap_score(acc):.3f}  hard {acc.get('hard>=3', float('nan')):.3f}  order {o:.3f}")
    final, order, by_kind, by_group = bg.evaluate(model, task, "learned", device)
    by_kind = {("visits" if k == "operation" else k): v for k, v in by_kind.items()}   # Boxes' name for kind 1
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "gamma": gamma, "seed": seed, "d_ff": d_ff, "K": K,
                    "build": {k: getattr(a, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")},
                    "vocab_size": task.vocab_size}, save_path)
    lates = [(st, l) for st, l, _, _ in curve_loss]
    return {"seed": seed, "gamma": gamma, "K": K, "params": bl.n_params(model), "d_ff": d_ff, "steps": step,
            "diverged": diverged, "truncated": False, "minutes": (time.time() - t0) / 60, "final": final,
            "extrap": eo.extrap_score(final) if all(c in final for c in eo.EXTRAP) else None,
            "order": order, "order_by_kind": by_kind, "order_by_group": by_group, "early": early,
            "curve_loss": curve_loss, "curve_eval": curve_eval, "curve_order": curve_order,
            "late_E": mo.late_E(curve_eval) if len(curve_eval) >= mo.LATE_K else None,
            "late_loss": mo.late_train_loss(lates, steps), "checkpoint": save_path or None}

# ----------------------------------------------------------------------------- read-out


def smoke_ok(res):
    rs = list(res["runs"].values())
    ok = len(rs) >= 1
    lines = []
    for r in rs:
        good = (r["steps"] == SMOKE_STEPS and not r["diverged"] and r["minutes"] <= SMOKE_MAX_MIN
                and all(g in r["final"] for g in eo.EXTRAP) and "250" in r["early"]
                and 1.0 <= r["order"] <= K)
        ok &= good
        lines.append(f"seed {r['seed']}: {'OK  ' if good else 'FAIL'} steps {r['steps']}  {r['minutes']:.2f} min  "
                     f"order {r['order']:.3f}  early {r['early'].get('250')}")
    return ok, lines


def summary(res, fixed_path=FIXED_JSON):
    rs = sorted(res["runs"].values(), key=lambda r: r["seed"])
    if not rs:
        print("no runs saved yet"); return
    meta = res.get("meta", {})
    print(f"\n{'=' * 78}\nTHE GATE ON THE MEDICATION TASK  (K = {K}, gamma = {meta.get('gamma')}, by the C0 rule)\n{'=' * 78}")
    _, fixed = fixed_runs(fixed_path)
    ref1 = ref_late_E(fixed, 1)
    print(f"  fixed n_h = 1 late E (reference): {sorted(round(x, 3) for x in ref1)}  median {statistics.median(ref1):.3f}")
    for r in rs:
        e = r["early"]
        print(f"  seed {r['seed']}: E late {r['late_E'] if r['late_E'] is None else round(r['late_E'], 3)}  "
              f"order {r['order']:.3f}  hard {r['final'].get('hard>=3', float('nan')):.3f}  "
              f"early order " + " ".join(f"{s}:{e[s]['order']:.2f}" for s in sorted(e, key=int)) +
              f"  zmax end {r['curve_loss'][-1][3]:.1f}  {r['minutes']:.0f} min")
        print(f"          order by kind {({k: round(v, 3) for k, v in r['order_by_kind'].items()})}")
    if len(rs) < len(SEEDS) or any(r["late_E"] is None for r in rs):
        print(f"\n  {len(rs)} of {len(SEEDS)} runs: no decision yet"); return
    gE, gO = [r["late_E"] for r in rs], [r["order"] for r in rs]
    v, det = decide(gE, gO, ref1, meta["uninformative_below"])
    rise = eo.late_rise([r["curve_eval"] for r in rs], rs[0]["steps"])
    closed = sum(o <= ORDER_CLOSES for o in gO)
    lo, hi = wilson(closed, len(gO))
    print(f"\n  orders {sorted(round(o, 3) for o in gO)}; runs at order <= {ORDER_CLOSES}: {closed}/{len(gO)} [{lo:.2f}, {hi:.2f}]")
    print(f"  late E {sorted(round(x, 3) for x in gE)}; median {statistics.median(gE):.3f}")
    print(f"  DECISION (pre-registered 3 November): {v}   {({k: round(x, 4) for k, x in det.items()})}")
    print(f"  C0 prospective test: {'PASSES' if v == 'GATE FINDS THE ORDER' else 'does not pass'}")
    print(f"  convergence (reported, not acted on): median quick-eval E rise over the last quarter {rise:+.3f}")


def wilson(k, n, z=1.96):
    if n == 0:
        return 0.0, 1.0
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, c - h), min(1.0, c + h)

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    a = bl.make_args(models="delta", steps=100, batch_size=4)
    # the gate is in every layer and starts with every factor open (hard gates): order exactly K
    torch.manual_seed(0)
    m = build(258, a, 300)
    x = torch.randint(0, 258, (2, 12))
    with torch.no_grad():
        m(x)
    ns = [br.last_n for br in bg.branches(m)]
    c.append(("gated in both layers, K = 3, every factor open at init (order exactly 3.0)",
              len([blk for blk in m.blocks if isinstance(blk.mix.delta, bg.GatedBranch)]) == 2
              and all(br.base.n_h == K for br in bg.branches(m)) and all(float(n.float().mean()) == 3.0 for n in ns)))
    # with every gate open the wrapped model equals the plain n_h = 3 model, bit for bit
    torch.manual_seed(1)
    plain = bl.build(258, argparse.Namespace(**{**vars(a), "n_h": K}), "delta", None, 300)
    wrapped = copy.deepcopy(plain)
    for blk in wrapped.blocks:
        blk.mix.delta = bg.GatedBranch(blk.mix.delta, "open", a.d)
    if MUTANT == "k_minus_one":
        wrapped = build(258, a, 300, mode="open")
    with torch.no_grad():
        same = torch.equal(plain(x), wrapped(x))
    c.append(("open gates: identical output to the plain n_h = 3 model", same))
    # parameter matching to the sweep's 503 680 at vocabulary 258
    d_ff = matched_d_ff(258, a, 503680)
    p = bl.n_params(build(258, a, d_ff))
    slope = bl.n_params(build(258, a, 2)) - bl.n_params(build(258, a, 1))
    c.append((f"parameters matched to 503 680 within one MLP unit ({p:,} at d_ff {d_ff})", abs(p - 503680) <= slope))
    # C0 from a small fake sweep
    fake = [dict(n_h=n, late_loss=v) for n, vs in ((1, [5, 6, 7]), (2, [3, 4, 9]), (3, [1, 2, 8])) for v in vs]
    c.append(("C0: median L(2) - median L(3) = 4 - 2 = 2 (K = 3)", c0_gamma(fake) == 2))
    # Mann-Whitney, one-sided below
    c.append(("MW below: [1..5] all below [6..10] -> p = 1/252; reversed -> 1",
              abs(mw_p_below([1, 2, 3, 4, 5], [6, 7, 8, 9, 10]) - 1 / comb(10, 5)) < 1e-12
              and mw_p_below([6, 7, 8, 9, 10], [1, 2, 3, 4, 5]) == 1.0))
    # decisions
    ref = [0.85, 0.84, 0.86, 0.83, 0.87]
    d1 = decide([0.85] * 5, [1.10] * 5, ref, 0.55)[0]
    d2 = decide([0.85] * 5, [2.90] * 5, ref, 0.55)[0]
    d3 = decide([0.85] * 5, [2.00] * 5, ref, 0.55)[0]
    d4 = decide([0.79] * 5, [1.10] * 5, ref, 0.55)[0]
    ref_hi = [0.86, 0.87, 0.88, 0.89, 0.90]                                   # median 0.88, bar 0.85
    d5 = decide([0.851, 0.852, 0.853, 0.854, 0.855], [1.0] * 5, ref_hi, 0.55)[0]   # above the bar, every run below fixed 1
    d6 = decide([0.85] * 5, [1.25] * 5, ref, 0.55)[0]
    d7 = decide([0.50] * 5, [1.0] * 5, ref, 0.55)[0]
    c.append(("decide: 1.10 -> FINDS; 2.90 -> NO SAVING; 2.00 -> PARTIAL; E 0.79 -> LOSES",
              (d1, d2, d3, d4) == ("GATE FINDS THE ORDER", "ACCURACY, NO SAVING", "PARTIAL SAVING", "LOSES ACCURACY")))
    c.append(("decide: at the bar but every run below fixed 1 (p = 1/252) -> LOSES; order exactly 1.25 -> FINDS; best run 0.50 -> UNINFORMATIVE",
              (d5, d6, d7) == ("LOSES ACCURACY", "GATE FINDS THE ORDER", "UNINFORMATIVE")))
    return c


def _anchors():
    """Numbers recorded in PLAN.md, from the real sweep file."""
    if not os.path.exists(FIXED_JSON):
        return []
    _, runs = fixed_runs()
    g = c0_gamma(runs)
    r1 = ref_late_E(runs, 1)
    return [("anchor: C0 gamma from the 32 000-step sweep = 0.000126 (K = 3)", abs(g - 0.000126) < 5e-7),
            ("anchor: fixed n_h = 1 median late E 0.852 (5 runs)", len(r1) == 5 and abs(statistics.median(r1) - 0.852) < 5e-4)]


MUTANTS = ["c0_reversed", "mw_greater", "acc_ignores_mw", "closes_strict", "k_minus_one", "gate_first_layer_only"]


def selftest():
    global MUTANT
    print("G0  the medical task and sweep pieces (work/exp_med_order.py, work/med_lib.py)")
    ok = mo.selftest()
    print("G1  this script")
    MUTANT = None
    base = _checks() + _anchors()
    for n, good in base:
        print(f"  {'ok  ' if good else 'FAIL'} {n}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        try:
            failed = [n for n, good in _checks() + _anchors() if not good]
        except Exception as e:  # noqa: BLE001
            failed = [f"crash: {type(e).__name__}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<24} ({len(failed)} fail: {failed[0] if failed else '-'})")
    ok &= all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nexp_med_gate self-test: {'ALL PASS' if ok else 'FAILURES'}  ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--med_dir", default=os.path.join(REPO, "med_data", "v1"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "med_gate.json"))
    ap.add_argument("--save_dir", default=os.path.join(REPO, "checkpoints", "med_gate"))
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

    _, fixed = fixed_runs()
    gamma = c0_gamma(fixed)
    if gamma <= 0:
        sys.exit(f"C0 gives gamma {gamma:.6g} <= 0: as registered, the fallback applies; no run")
    with open(os.path.join(args.med_dir, "summary.json")) as f:
        gen = json.load(f)["settings"]
    base = bl.make_args(models="delta", steps=args.steps, batch_size=args.batch_size, out=args.out,
                        device=args.device, quick_n=mo.QUICK_N, eval_every=2000)
    task = ml.MedTask(args.med_dir, "dev", base.max_train_ops, base.train_n, base.eval_per_bucket)
    target = eo.reference_target(task.vocab_size, base)
    d_ff = matched_d_ff(task.vocab_size, base, target)
    params = bl.n_params(build(task.vocab_size, base, d_ff))
    below = task.shortcut["E_any"] + mo.FLOOR_MARGIN
    print(f"    {task.train_len_desc}\n    K {K}, gamma (C0) {gamma:.6g}, d_ff {d_ff}, params {params:,} (target {target:,}); "
          f"UNINFORMATIVE below {below:.3f}", flush=True)
    res = eo.load(args.out)
    res["meta"] = dict(gamma=gamma, K=K, d_ff=d_ff, params=params, target=target, gen=gen, med_dir=os.path.abspath(args.med_dir),
                       uninformative_below=below, shortcut=task.shortcut)
    for s in [int(x) for x in args.seeds.split(",")]:
        key = f"med|gate|K{K}|seed{s}"
        sig = json.dumps(dict(steps=args.steps, seed=s, gamma=round(gamma, 12), K=K, d_ff=d_ff, gen=gen,
                              med_dir=os.path.abspath(args.med_dir)), sort_keys=True)
        if res["runs"].get(key, {}).get("sig") == sig:
            continue
        print(f"\n>>> {key}  ({time.strftime('%H:%M')})", flush=True)
        save = os.path.join(args.save_dir, f"gate_K{K}_seed{s}.pt") if args.save_dir else None
        r = run(base, task, gamma, s, d_ff, args.device, args.steps, args.batch_size,
                log=lambda m: print(m, flush=True), save_path=save)
        r["sig"] = sig
        res["runs"][key] = r
        bl.save_results(args.out, res)
        print(f"<<< {key}  E {r['extrap']:.3f}  hard {r['final'].get('hard>=3', float('nan')):.3f}  order {r['order']:.3f}"
              f"  ({r['minutes']:.1f} min)", flush=True)
    summary(res)


if __name__ == "__main__":
    main()
