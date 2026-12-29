"""The learned gate on the MIMIC-IV medication task: given up to K = 3 factors per token, does the
gate keep the accuracy of the fixed 3-factor model while using fewer factors per token?

Pre-registered in PLAN.md ("The gate on the MIMIC-IV medication task -- pre-registered 7 November")
before any run. The penalty strength is chosen on the dev split from a small grid (the fallback
recorded when the C0 rule failed its prospective test on Synthea, 3 November).

Everything not named here is identical to the MIMIC fixed-order sweep at 32 000 steps
(work/exp_mimic_order.py, results/mimic_order.json): data ~/mimic_task/v1 (credentialed, outside
the repository), the dev split, Shashwat's model (pure PyTorch, float32), optimiser, constant
learning rate, seed scheme, batch 64, 32 000 steps, quick evaluation every 2 000 steps on 500
examples per group, parameter count 1 728 640 (the gate's parameters come out of the MLP width).

The gate is the Synthea / Boxes one, unchanged (work/exp_med_gate.build -> exp_boxes_gate.GatedBranch):
open start (bias 4), hard straight-through gates from step 1, first factor always on, penalty
gamma * mean order over non-padding tokens (averaged over the 2 layers), ramped over 4 000 steps.

  Stage 1 (probe)  gamma in {0.001, 0.003, 0.01} x seeds 0, 1 (6 runs, interleaved by seed).
                   Chosen gamma: the LARGEST gamma whose mean late E over its 2 runs is at least
                   the fixed 3-factor median late E - 0.03. None qualifies -> stage 2 is not run.
  Stage 2 (final)  the chosen gamma x seeds 2, 3, 4. The decision uses all 5 runs at that gamma.

Late E = mean over the last 4 quick evaluations of the mean exact match on W8 and W12 (as the sweep).
Order = mean factors per non-padding token, hard gates, final evaluation, pooled over the W4, W8
and W12 groups (2 000 examples each, every example once).

Decision (5 runs at the chosen gamma; reference: the 5 fixed n_h = 3 runs at 32 000 steps)
  UNINFORMATIVE              no run reaches the shortcut floor + 0.10
  LOSES ACCURACY             median late E < fixed-3 median - 0.03, or the gate's runs lie below
                             fixed 3 at one-sided exact Mann-Whitney p < 0.05
  otherwise, by the median order:
    ACCURACY WITH SAVING     <= 2.0   (at least half of the two optional factors closed)
    ACCURACY, SMALL SAVING   between
    ACCURACY, NO SAVING      >= 2.75
  Convergence is reported, not acted on.

The order is a factor count, not a speedup: timing is a separate, pre-registered step.

Usage (from the repo root)
  python work/exp_mimic_gate.py --selftest
  python -u work/exp_mimic_gate.py --stage probe --steps 300 --seeds 0 --gammas 0.003 \\
      --out results/mimic_gate_smoke.json --save_dir ""                                  # smoke
  nohup bash work/run_mimic_gate.sh >> results/mimic_gate_driver.log 2>&1 &
  python work/exp_mimic_gate.py --summary
"""
from __future__ import annotations

import argparse
import json
import math
import os
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl          # noqa: E402
import exp_boxes_order as eo    # noqa: E402
import exp_boxes_gate as bg     # noqa: E402
import exp_med_gate as mg       # noqa: E402
import exp_mimic_order as emo   # noqa: E402
import mimic_lib as mlb         # noqa: E402
import mimic_screen as m1       # noqa: E402

import torch                    # noqa: E402
import torch.nn as nn           # noqa: E402
import torch.nn.functional as F  # noqa: E402

K = 3
STEPS, QUICK_N, EVAL_EVERY = 32000, 500, 2000
GAMMAS = (0.001, 0.003, 0.01)
PROBE_SEEDS, FINAL_SEEDS = (0, 1), (2, 3, 4)
FIXED_JSON = os.path.join(REPO, "results", "mimic_order.json")
ACC_TOL, P_BELOW = 0.03, 0.05
ORDER_SAVES, ORDER_OPEN = 2.0, 2.75
EARLY_STEPS, DENSE_UNTIL, DENSE_EVERY = (250, 500, 1000, 4000), 4000, 250
SMOKE_STEPS, SMOKE_MAX_MIN = 300, 8.0
NO_GAMMA_EXIT = 3                   # exit code: no gamma qualifies (stage 2 not run, as registered)
DEFAULT_DATA = emo.DEFAULT_DATA
MUTANT = None

# ----------------------------------------------------------------------------- references, choice, decision


def fixed_late(path=FIXED_JSON):
    """{n_h: [late E per run]} from the fixed-order sweep."""
    with open(path) as f:
        runs = json.load(f)["runs"].values()
    out = {}
    for r in runs:
        out.setdefault(r["n_h"], []).append(emo.late_E(r["curve_eval"]))
    return out


def choose_gamma(probe, bar):
    """probe: {gamma: [late E of its runs]} -> the largest gamma whose mean late E >= bar, else None."""
    ok = [g for g, v in probe.items() if sum(v) / len(v) >= bar]
    if not ok:
        return None
    return min(ok) if MUTANT == "choose_smallest" else max(ok)


def decide(gate_E, gate_order, refs, below):
    """-> (verdict, details). refs: {n_h: [late E]} of the fixed sweep; the reference is fixed 3."""
    if max(gate_E) < below:
        return "UNINFORMATIVE", {}
    ref = refs[1] if MUTANT == "ref_fixed1" else refs[K]
    m3, mgt, mo_ = statistics.median(ref), statistics.median(gate_E), statistics.median(gate_order)
    p = mg.mw_p_below(gate_E, ref)
    det = dict(median_E=mgt, median_E_fixed3=m3, bar=m3 - ACC_TOL, p_below_fixed3=p, median_order=mo_)
    if mgt < m3 - ACC_TOL or (MUTANT != "ignore_mw" and p < P_BELOW):
        return "LOSES ACCURACY", det
    saves = mo_ < ORDER_SAVES if MUTANT == "saves_strict" else mo_ <= ORDER_SAVES
    if saves:
        return "ACCURACY WITH SAVING", det
    if mo_ >= ORDER_OPEN:
        return "ACCURACY, NO SAVING", det
    return "ACCURACY, SMALL SAVING", det


def run_key(gamma, seed):
    return f"mimic|gate|K{K}|g{gamma:g}|seed{seed}"


def probe_table(res, gammas=GAMMAS, seeds=PROBE_SEEDS):
    """{gamma: [late E]} when every probe run is finished, else None."""
    out = {}
    for g in gammas:
        rs = [res["runs"].get(run_key(g, s)) for s in seeds]
        if MUTANT != "probe_incomplete_ok" and any(r is None or r.get("late_E") is None for r in rs):
            return None
        out[g] = [r["late_E"] for r in rs if r is not None and r.get("late_E") is not None]
    return out

# ----------------------------------------------------------------------------- evaluation


@torch.no_grad()
def evaluate(model, task, device, n=None):
    """exp_boxes_gate.evaluate (same accuracies, order by kind and by group), plus the order pooled
    over the W groups only (each example once) and per layer.
    -> acc, order_all, by_kind, by_group, order_W, order_W_layers"""
    model.eval()
    G = len(task.group_names)
    names = bg.KIND_NAMES
    W_idx = {i for i, g in enumerate(task.group_names) if g in mlb.W_GROUPS}
    if MUTANT == "order_all_groups":
        W_idx = set(range(G))
    right, total = torch.zeros(G), torch.zeros(G)
    osum, ocnt = torch.zeros(len(names)), torch.zeros(len(names))
    gsum, gcnt = torch.zeros(G), torch.zeros(G)
    L = len(bg.branches(model))
    wsum, wcnt = torch.zeros(L), torch.zeros(())
    for b in task.eval_batches(n):
        bd = bl.Batch(*[t.to(device) for t in b])
        r, t = bl.score(model(bd.x), bd, task.metric, G)
        right, total = right + r, total + t
        per_layer = torch.stack([br.last_n for br in bg.branches(model)]).float().cpu()   # (L, B, T)
        nt = per_layer.mean(0)
        for ki in range(len(names)):
            sel = b.kinds == ki
            osum[ki] += nt[sel].sum(); ocnt[ki] += sel.sum()
        valid = b.kinds >= 0
        for gi in range(G):
            sel = valid & (b.group == gi)
            gsum[gi] += nt[sel].sum(); gcnt[gi] += sel.sum()
            if gi in W_idx:
                wsum += per_layer[:, sel].sum(-1); wcnt += sel.sum()
    model.train()
    acc = {g: (right[i] / total[i]).item() if total[i] > 0 else float("nan") for i, g in enumerate(task.group_names)}
    by_kind = {("visits" if names[i] == "operation" else names[i]): (osum[i] / ocnt[i]).item()
               for i in range(len(names)) if ocnt[i] > 0}
    order_all = (osum.sum() / ocnt.sum()).item()
    by_group = {g: (gsum[i] / gcnt[i]).item() for i, g in enumerate(task.group_names) if gcnt[i] > 0}
    layers = (wsum / wcnt).tolist() if wcnt > 0 else [float("nan")] * L
    return acc, order_all, by_kind, by_group, sum(layers) / L, layers

# ----------------------------------------------------------------------------- training


def run(a, task, gamma, seed, d_ff, device, steps, bs, log=print, save_path=None):
    """exp_med_gate.run (itself mirroring boxes_lib.run_one) with the MIMIC score and evaluation."""
    bl.set_seed(seed)
    model = mg.build(task.vocab_size, a, d_ff).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)

    def lr_at(s):
        w = min(1.0, (s + 1) / a.warmup)
        return w * (0.5 * (1 + math.cos(math.pi * s / steps)) if a.lr_schedule == "cosine" else 1.0)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gen = torch.Generator().manual_seed(seed * 7919 + 1)
    t0, curve_loss, curve_eval, curve_order, early, diverged = time.time(), [], [], [], {}, False
    run_l, run_o, step = [], [], 0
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
            log(f"  [gate g{gamma:g} seed{seed}] loss not finite at step {step}; stopping")
            break
        run_l.append(tl.item()); run_o.append(order.item())
        if step in EARLY_STEPS:
            early[str(step)] = {"order": order.item(), "task_loss": tl.item(), "zmax": mg.zmax(model)}
        if step % a.log_every == 0 or (step <= DENSE_UNTIL and step % DENSE_EVERY == 0):
            curve_loss.append((step, sum(run_l) / len(run_l), sum(run_o) / len(run_o), mg.zmax(model)))
            log(f"  [gate g{gamma:g} seed{seed}] step {step:6d}  task {curve_loss[-1][1]:.4f}  order {curve_loss[-1][2]:.3f}"
                f"  zmax {curve_loss[-1][3]:.2f}  gamma_eff {gw:.6f}  {(time.time() - t0) / 60:.1f} min")
            run_l, run_o = [], []
        if a.eval_every and step % a.eval_every == 0:
            acc, _, _, _, oW, _ = evaluate(model, task, device, n=a.quick_n)
            curve_eval.append((step, acc))
            curve_order.append((step, oW))
            log(f"  [gate g{gamma:g} seed{seed}]   quick-eval E {mlb.E(acc):.3f}  W4 {acc.get('W4', float('nan')):.3f}  order {oW:.3f}")
    final, order_all, by_kind, by_group, order_W, layers = evaluate(model, task, device)
    if save_path:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        ck = {"state_dict": model.state_dict(), "kind": "gate", "gamma": gamma, "seed": seed, "d_ff": d_ff, "K": K,
              "build": {k: getattr(a, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")},
              "vocab_size": task.vocab_size, "vocab": task.vocab}
        if MUTANT == "save_without_vocab":
            ck.pop("vocab")
        torch.save(ck, save_path)
    lates = [(st, l) for st, l, _, _ in curve_loss]
    late_order = (sum(o for _, o in curve_order[-emo.LATE_K:]) / emo.LATE_K) if len(curve_order) >= emo.LATE_K else None
    return {"seed": seed, "gamma": gamma, "K": K, "params": bl.n_params(model), "d_ff": d_ff, "steps": step,
            "diverged": diverged, "minutes": (time.time() - t0) / 60, "final": final, "E_final": mlb.E(final),
            "order": order_W, "order_layers": layers, "order_all_groups": order_all, "late_order": late_order,
            "order_by_kind": by_kind, "order_by_group": by_group, "early": early,
            "curve_loss": curve_loss, "curve_eval": curve_eval, "curve_order": curve_order,
            "late_E": emo.late_E(curve_eval) if len(curve_eval) >= emo.LATE_K else None,
            "late_loss": emo.mo.late_train_loss(lates, steps), "checkpoint": save_path or None}

# ----------------------------------------------------------------------------- read-out


def smoke_ok(res):
    rs = list(res["runs"].values())
    ok, lines = len(rs) >= 1, []
    for r in rs:
        good = (r["steps"] == SMOKE_STEPS and not r["diverged"] and r["minutes"] <= SMOKE_MAX_MIN
                and all(g in r["final"] for g in mlb.EXTRAP) and "250" in r["early"]
                and 1.0 <= r["order"] <= K and len(r["order_layers"]) == 2)
        ok &= good
        lines.append(f"g{r['gamma']:g} seed {r['seed']}: {'OK  ' if good else 'FAIL'} steps {r['steps']}  {r['minutes']:.2f} min  "
                     f"order {r['order']:.3f} (layers {[round(x, 2) for x in r['order_layers']]})  early {r['early'].get('250')}")
    return ok, lines


def _fmt(x, nd=3):
    return "n/a" if x is None else f"{x:.{nd}f}"


def summary(res, fixed_path=FIXED_JSON):
    runs = res["runs"]
    if not runs:
        print("no runs saved yet"); return
    meta = res.get("meta", {})
    refs = fixed_late(fixed_path)
    bar = statistics.median(refs[K]) - ACC_TOL
    print(f"{'=' * 78}\nTHE GATE ON THE MIMIC-IV MEDICATION TASK  (K = {K}; pre-registered 7 November)\n{'=' * 78}")
    for n in sorted(refs):
        print(f"  fixed n_h = {n} late E: {sorted(round(x, 3) for x in refs[n])}  median {statistics.median(refs[n]):.3f}")
    print(f"  accuracy bar (fixed-3 median - {ACC_TOL}): {bar:.3f};  UNINFORMATIVE below {meta.get('uninformative_below')}")
    print("\n  stage 1 (probe), seeds " + ", ".join(map(str, PROBE_SEEDS)))
    for g in GAMMAS:
        for s in PROBE_SEEDS:
            r = runs.get(run_key(g, s))
            if r:
                print(f"    gamma {g:<6g} seed {s}: late E {_fmt(r['late_E'])}  order {r['order']:.3f} "
                      f"(layers {[round(x, 2) for x in r['order_layers']]}; late {_fmt(r['late_order'])})  {r['minutes']:.0f} min")
    probe = probe_table(res)
    if probe is None:
        print("    probe incomplete: no gamma chosen yet"); return
    for g, v in probe.items():
        print(f"    gamma {g:<6g} mean late E {sum(v) / len(v):.3f}  {'qualifies' if sum(v) / len(v) >= bar else '-'}")
    chosen = choose_gamma(probe, bar)
    print(f"  CHOSEN GAMMA: {chosen if chosen is not None else 'none qualifies -> stage 2 is not run (as registered)'}")
    if chosen is None:
        return
    rs = [runs.get(run_key(chosen, s)) for s in PROBE_SEEDS + FINAL_SEEDS]
    if any(r is None or r.get("late_E") is None for r in rs):
        print(f"\n  stage 2: {sum(r is not None for r in rs) - len(PROBE_SEEDS)} of {len(FINAL_SEEDS)} runs: no decision yet"); return
    gE, gO = [r["late_E"] for r in rs], [r["order"] for r in rs]
    v, det = decide(gE, gO, refs, meta["uninformative_below"])
    print(f"\n  stage 2 at gamma {chosen:g}, seeds 0-4:")
    for r in rs:
        print(f"    seed {r['seed']}: late E {r['late_E']:.3f}  order {r['order']:.3f}  layers {[round(x, 3) for x in r['order_layers']]}"
              f"  by kind {({k: round(x, 2) for k, x in r['order_by_kind'].items()})}")
    print(f"  late E {sorted(round(x, 3) for x in gE)}  median {statistics.median(gE):.3f}")
    print(f"  order  {sorted(round(x, 3) for x in gO)}  median {statistics.median(gO):.3f};  "
          f"runs <= {ORDER_SAVES}: {sum(o <= ORDER_SAVES for o in gO)}/{len(gO)} {tuple(round(x, 2) for x in mg.wilson(sum(o <= ORDER_SAVES for o in gO), len(gO)))}")
    print(f"  DECISION: {v}   {({k: round(x, 4) for k, x in det.items()})}")
    new = [r["late_E"] for r in rs if r["seed"] in FINAL_SEEDS]
    print(f"  check, the 3 runs not used to choose gamma: late E {sorted(round(x, 3) for x in new)}  median {statistics.median(new):.3f}")
    for n in sorted(refs):
        print(f"  reported: gate below fixed {n}? one-sided exact Mann-Whitney p {mg.mw_p_below(gE, refs[n]):.3f}")
    rise = emo.late_rise([r["curve_eval"] for r in rs], rs[0]["steps"])
    print(f"  convergence (reported, not acted on): median quick-eval E rise over the last quarter {rise:+.3f}")

# ----------------------------------------------------------------------------- self-test


def _toy():
    d = mlb._toy_dir()
    task = mlb.MimicTask(d, eval_per_group=10)
    a = bl.make_args(models="delta", d=32, heads=2, head_dim=16, steps=8, batch_size=2, eval_every=2,
                     quick_n=4, log_every=4)
    return task, a, d


def _checks():
    c = []
    probe = {0.001: [0.86, 0.85], 0.003: [0.85, 0.84], 0.01: [0.80, 0.82]}
    c.append(("choose: the largest gamma with mean late E >= bar (bar 0.839 -> 0.003); none above 0.9 -> None",
              choose_gamma(probe, 0.839) == 0.003 and choose_gamma(probe, 0.9) is None))
    refs = {1: [0.80, 0.82, 0.83, 0.84, 0.85], 3: [0.85, 0.86, 0.87, 0.88, 0.89]}    # fixed-3 median 0.87, bar 0.84
    d = lambda E, O: decide(E, O, refs, 0.107)[0]                                     # noqa: E731
    c.append(("decide: E kept, order 1.5 -> WITH SAVING; 2.0 exactly -> WITH SAVING; 2.5 -> SMALL; 2.9 -> NO SAVING",
              (d([0.87] * 5, [1.5] * 5), d([0.87] * 5, [2.0] * 5), d([0.87] * 5, [2.5] * 5), d([0.87] * 5, [2.9] * 5))
              == ("ACCURACY WITH SAVING", "ACCURACY WITH SAVING", "ACCURACY, SMALL SAVING", "ACCURACY, NO SAVING")))
    c.append(("decide: median 0.835 (above fixed 1's bar, below fixed 3's 0.84) -> LOSES; all runs below fixed 3 but "
              "above the bar (p = 1/252) -> LOSES; best run 0.10 -> UNINFORMATIVE",
              (d([0.835] * 5, [1.2] * 5), d([0.841, 0.842, 0.843, 0.844, 0.845], [1.2] * 5), d([0.10] * 5, [1.0] * 5))
              == ("LOSES ACCURACY", "LOSES ACCURACY", "UNINFORMATIVE")))
    res = {"runs": {run_key(g, s): {"late_E": 0.8} for g in GAMMAS for s in PROBE_SEEDS}}
    full = probe_table(res) is not None
    del res["runs"][run_key(0.01, 1)]
    c.append(("gamma is chosen only when all 6 probe runs are finished", full and probe_table(res) is None))
    # evaluation: same as exp_boxes_gate.evaluate; the W order is an independent recount
    task, a, toy_dir = _toy()
    torch.manual_seed(3)
    m = mg.build(task.vocab_size, a, 40)
    for br in bg.branches(m):
        for p in br.gate.parameters():
            p.data.normal_(0, 3.0)                       # gates mixed open / closed
    # one example per group: the W groups, the change groups and the length groups then hold different
    # examples, so pooling over every group would give a different order from pooling over W only
    t1 = mlb.MimicTask(toy_dir, eval_per_group=1, vocab=task.vocab)
    acc, oa, bk, bgp, oW, layers = evaluate(m, t1, "cpu")
    acc0, oa0, bk0, bgp0 = bg.evaluate(m, t1, "learned", "cpu")
    bk0 = {("visits" if k == "operation" else k): v for k, v in bk0.items()}
    c.append(("evaluation: accuracies and orders identical to exp_boxes_gate.evaluate",
              acc == acc0 and abs(oa - oa0) < 1e-6 and bk == bk0 and bgp == bgp0))
    s, n, per = 0.0, 0, [0.0, 0.0]
    m.eval()
    with torch.no_grad():
        for gi, g in enumerate(t1.group_names):
            if g not in mlb.W_GROUPS:
                continue
            for ids, P, _ in t1.eval_sets[gi]:
                m(torch.tensor(ids[:-1])[None])           # the model's input is the example minus its last token
                for li, br in enumerate(bg.branches(m)):
                    per[li] += float(br.last_n[0].float().sum())
                n += len(ids) - 1
    ref_layers = [x / n for x in per]
    mixed = 1.05 < oW < 2.95
    c.append((f"order: pooled over W4, W8, W12 tokens only, per layer, matches a one-example-at-a-time recount "
              f"({oW:.4f}; gates mixed: {mixed})",
              mixed and all(abs(x - y) < 1e-5 for x, y in zip(layers, ref_layers)) and abs(oW - sum(ref_layers) / 2) < 1e-5))
    # a short real run: curves, late averages, a checkpoint the per-medicine scorer can load
    import score_med_drugs as smd
    with tempfile.TemporaryDirectory() as dd:
        p = os.path.join(dd, "g.pt")
        r = run(a, task, 0.003, 0, 40, "cpu", 8, 2, log=lambda *_: None, save_path=p)
        try:
            t2 = mlb.MimicTask(toy_dir, eval_per_group=10, vocab=torch.load(p, map_location="cpu")["vocab"])
            m2, ck = smd.load_any(p, t2, "cpu")
            b = next(task.eval_batches(2))
            r_model = mg.build(task.vocab_size, a, 40)
            r_model.load_state_dict(torch.load(p, map_location="cpu")["state_dict"])
            r_model.eval(); m2.eval()
            with torch.no_grad():
                same = torch.equal(r_model(b.x), m2(b.x))
            loads = same and ck["kind"] == "gate" and ck["gamma"] == 0.003
        except Exception:  # noqa: BLE001
            loads = False
    c.append(("run: 4 quick evaluations -> late E and late order; early order at 250-step marks absent in 8 steps; "
              "the checkpoint loads in the per-medicine scorer",
              r["late_E"] is not None and r["late_order"] is not None and len(r["curve_eval"]) == 4
              and r["steps"] == 8 and len(r["order_layers"]) == 2 and loads))
    return c


MUTANTS = ["choose_smallest", "ref_fixed1", "ignore_mw", "saves_strict", "probe_incomplete_ok",
           "order_all_groups", "save_without_vocab"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<20} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS) and mlb.selftest()
    print(f"\nexp_mimic_gate self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, "
          f"{caught}/{len(MUTANTS)} broken versions caught; mimic_lib included)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=["probe", "final"])
    ap.add_argument("--gammas", default=",".join(f"{g:g}" for g in GAMMAS), help="probe stage only")
    ap.add_argument("--seeds", default=None, help="default: 0,1 (probe) or 2,3,4 (final)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--data_dir", default=DEFAULT_DATA)
    ap.add_argument("--out", default=os.path.join(REPO, "results", "mimic_gate.json"))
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
    if not args.stage:
        ap.error("--stage probe|final is required to train")
    if not selftest():
        sys.exit("self-test fails; refusing to train")
    if not m1.data_dir_ok(args.data_dir):
        sys.exit("the data folder is inside the repository: refusing (data use agreement)")
    save_dir = os.path.join(args.data_dir, "models") if args.save_dir is None else args.save_dir
    if save_dir and not m1.data_dir_ok(save_dir):
        sys.exit("models trained on MIMIC must be saved outside the repository")
    refs = fixed_late()
    if any(len(refs.get(n, [])) != 5 for n in (1, 2, 3)):
        sys.exit("the fixed sweep (results/mimic_order.json) must have 5 runs at n_h 1, 2 and 3")
    res = eo.load(args.out)
    if args.stage == "probe":
        gammas = [float(x) for x in args.gammas.split(",")]
        seeds = [int(x) for x in (args.seeds or ",".join(map(str, PROBE_SEEDS))).split(",")]
        plan = [(g, s) for s in seeds for g in gammas]
    else:
        probe = probe_table(res)
        if probe is None:
            sys.exit("stage 2: the probe stage is not complete")
        bar = statistics.median(refs[K]) - ACC_TOL
        chosen = choose_gamma(probe, bar)
        print("    probe: " + "; ".join(f"gamma {g:g} mean late E {sum(v) / len(v):.3f}" for g, v in probe.items())
              + f"; bar {bar:.3f} -> chosen {chosen}", flush=True)
        if chosen is None:
            print("NO GAMMA QUALIFIES: as registered, stage 2 is not run", flush=True)
            sys.exit(NO_GAMMA_EXIT)
        seeds = [int(x) for x in (args.seeds or ",".join(map(str, FINAL_SEEDS))).split(",")]
        plan = [(chosen, s) for s in seeds]
    with open(os.path.join(args.data_dir, "summary.json")) as f:
        gen = json.load(f)
    base = bl.make_args(models="delta", steps=args.steps, batch_size=args.batch_size, out=args.out,
                        device=args.device, quick_n=QUICK_N, eval_every=EVAL_EVERY)
    task = mlb.MimicTask(args.data_dir, "dev")
    target = eo.reference_target(task.vocab_size, base)
    d_ff = mg.matched_d_ff(task.vocab_size, base, target)
    params = bl.n_params(mg.build(task.vocab_size, base, d_ff))
    below = task.shortcut["E_any"] + emo.FLOOR_MARGIN
    print(f"    {task.train_len_desc}\n    K {K}, d_ff {d_ff}, params {params:,} (target {target:,}); "
          f"UNINFORMATIVE below {below:.3f}", flush=True)
    res.setdefault("meta", {}).update(K=K, d_ff=d_ff, params=params, target=target, data_dir=os.path.abspath(args.data_dir),
                                      uninformative_below=below, vocab=task.vocab_size)
    if args.stage == "final":
        res["meta"]["chosen_gamma"] = plan[0][0]
    for g, s in plan:
        key = run_key(g, s)
        sig = json.dumps(dict(steps=args.steps, seed=s, gamma=g, K=K, d_ff=d_ff, gen_seed=gen.get("seed"),
                              data_dir=os.path.abspath(args.data_dir)), sort_keys=True)
        if res["runs"].get(key, {}).get("sig") == sig:
            continue
        print(f"\n>>> {key}  ({time.strftime('%H:%M')})", flush=True)
        save = os.path.join(save_dir, f"gate_K{K}_g{g:g}_seed{s}.pt") if save_dir else None
        r = run(base, task, g, s, d_ff, args.device, args.steps, args.batch_size,
                log=lambda m: print(m, flush=True), save_path=save)
        r["sig"] = sig
        res["runs"][key] = r
        bl.save_results(args.out, res)
        print(f"<<< {key}  E {r['E_final']:.3f}  late E {_fmt(r['late_E'])}  order {r['order']:.3f}"
              f"  layers {[round(x, 3) for x in r['order_layers']]}  ({r['minutes']:.1f} min)", flush=True)
    summary(res)


if __name__ == "__main__":
    main()
