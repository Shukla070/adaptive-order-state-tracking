#!/usr/bin/env python3
"""Penalty strength without a search -- retrospective screen of candidate rules
(PLAN.md Part 7, "Penalty strength without a search (finish line 1) -- amendment
and screen, pre-registered 27 October").

CPU only; reads existing result files, trains nothing.

  python work/analyse_penalty_rules.py --selftest      known-answer checks + mutants
  python work/analyse_penalty_rules.py --run           the analysis (only after the
                                                       self-test has been shown)

Rules screened (definitions fixed in PLAN before any number was computed):
  R1  gamma = kappa * late training loss of the full-order reference; kappa fitted
      once on Boxes (Boxes -> 0.003) and frozen.  S5 PASS iff
      L_ref(S5)/L_ref(Boxes) in [16.7, 66.7).
  R2  tolerance controller, tau = 0.5: lands in the range of the largest tested
      gamma whose median late loss ratio r <= 1 + tau, provided every smaller tested
      gamma also has r <= 1 + tau.  S5 cannot reach PASS from existing logs.
  C0  control (not adoptable): gamma = late L(K_max - 1) - late L(K_max), kappa = 1.
"""
import argparse
import itertools
import json
import math
import os
import re
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
RES = os.path.join(REPO, "results")

BOXES_GAMMAS = (0.001, 0.003, 0.01, 0.03, 0.1)
BOXES_TARGET = 0.003                 # R1's kappa is fitted so that Boxes gets this
S5_RANGE = (0.05, 0.2)               # PASS within a factor 2 of the recipe's 0.1
LATE_BAR = 0.825                     # fixed-2 median late E (8 runs) - 0.03
MW_ALPHA = 0.05
PROBE_MAX_RUNS = 3
TAU = 0.5
TAU_ROBUST = (0.25, 1.0)
LATE_N = 4                           # quick evaluations in the late average
LATE_FRAC = 0.75                     # late training loss: logged steps > 75% of T
EXTRAP = ("ops=3", "ops=4", "ops>=5")
ORDER_SETTLE_TOL = 0.05              # timing read-out: order within this of its final value

MUTANT = None                        # set only by the self-test


# ----------------------------------------------------------------------------- primitives

def extrap_score(acc):
    keys = EXTRAP + ("ops=2",) if MUTANT == "extrap_includes_2" else EXTRAP
    return sum(acc[k] for k in keys) / len(keys)


def late_E(curve_eval, n=LATE_N):
    """Mean E over the last n quick evaluations; None if fewer than n."""
    if MUTANT == "late_E_last3":
        n = 3
    if len(curve_eval) < n:
        return None
    return sum(extrap_score(acc) for _, acc in curve_eval[-n:]) / n


def late_loss(points, total_steps, frac=LATE_FRAC):
    """Mean task loss over logged points with step > frac * total_steps.
    points: [(step, task_loss, ...)]; extra fields (order, ...) are ignored."""
    if MUTANT == "late_loss_inclusive":
        sel = [p[1] for p in points if p[0] >= frac * total_steps]
    elif MUTANT == "late_loss_uses_order":
        sel = [p[2] for p in points if p[0] > frac * total_steps]
    else:
        sel = [p[1] for p in points if p[0] > frac * total_steps]
    if not sel:
        raise ValueError("no late points")
    return sum(sel) / len(sel)


def mw_p_less(a, b):
    """Exact one-sided Mann-Whitney p for 'a is stochastically smaller than b':
    the fraction of all splits of the pooled values whose U (pairs with a > b, ties
    1/2) is <= the observed U.  Enumerates every split."""
    pooled, na = list(a) + list(b), len(a)

    def U(ia):
        sa = set(ia)
        xa = [pooled[i] for i in ia]
        xb = [pooled[i] for i in range(len(pooled)) if i not in sa]
        return sum((x > y) + 0.5 * (x == y) for x in xa for y in xb)

    u0 = U(range(na))
    us = [U(c) for c in itertools.combinations(range(len(pooled)), na)]
    lo = sum(u <= u0 + 1e-12 for u in us) / len(us)
    hi = sum(u >= u0 - 1e-12 for u in us) / len(us)
    if MUTANT == "mw_two_sided":
        return min(1.0, 2 * min(lo, hi))
    if MUTANT == "mw_reversed":
        return hi
    return lo


def ranges(gammas):
    """{gamma: (lo, hi)}: each tested gamma covers up to the geometric midpoint with
    its neighbours, and half a decade beyond the end values.  Intervals [lo, hi)."""
    g = sorted(gammas)
    if MUTANT == "ranges_arithmetic":
        mids = [(x + y) / 2 for x, y in zip(g, g[1:])]
    else:
        mids = [math.sqrt(x * y) for x, y in zip(g, g[1:])]
    edges = [g[0] / math.sqrt(10)] + mids + [g[-1] * math.sqrt(10)]
    return {x: (edges[i], edges[i + 1]) for i, x in enumerate(g)}


def which_range(value, gammas):
    """The tested gamma whose range contains value, or None (UNTESTED)."""
    for gam, (lo, hi) in ranges(gammas).items():
        inside = lo <= value <= hi if MUTANT == "range_upper_inclusive" else lo <= value < hi
        if inside:
            return gam
    return None


def s5_status(value):
    lo, hi = S5_RANGE
    if MUTANT == "s5_upper_inclusive":
        return "PASS" if lo <= value <= hi else "UNTESTED"
    return "PASS" if lo <= value < hi else "UNTESTED"


# ----------------------------------------------------------------------------- labels and rules

def boxes_label(late_Es, ref2_late_Es):
    """WORKS iff median late E >= LATE_BAR and not significantly below fixed 2
    (one-sided exact Mann-Whitney p >= MW_ALPHA); else LOSES.  Returns
    (label, median, p, probe_only)."""
    med = statistics.median(late_Es)
    p = mw_p_less(late_Es, ref2_late_Es)
    if MUTANT == "label_no_mw":
        ok = med >= LATE_BAR - 1e-12
    else:
        ok = med >= LATE_BAR - 1e-12 and p >= MW_ALPHA
    return ("WORKS" if ok else "LOSES"), med, p, len(late_Es) <= PROBE_MAX_RUNS


def label_24oct(late_Es, orders):
    """The plain 24 October rule, reported beside the label (not used)."""
    return "WORKS" if (statistics.median(late_Es) >= LATE_BAR - 1e-12
                       and statistics.median(orders) <= 1.6) else "NOT"


def boxes_status(value, labels):
    """labels: {gamma: 'WORKS'|'LOSES'} -> ('PASS'|'FAIL'|'UNTESTED', gamma or None)."""
    gam = which_range(value, list(labels))
    if gam is None:
        return "UNTESTED", None
    return ("PASS" if labels[gam] == "WORKS" else "FAIL"), gam


def r1_gamma(l_ref_task, l_ref_boxes):
    """R1: kappa fitted on Boxes (gamma_Boxes = BOXES_TARGET), applied to the task."""
    kappa = BOXES_TARGET / l_ref_boxes
    if MUTANT == "r1_inverted":
        kappa = BOXES_TARGET * l_ref_boxes
        return kappa / l_ref_task
    return kappa * l_ref_task


def c0_gamma(l_lower, l_max):
    """C0: late loss of fixed (K_max - 1) minus late loss of fixed K_max."""
    if MUTANT == "c0_sign":
        return l_max - l_lower
    return l_lower - l_max


def r2_landing(r_by_gamma, tau):
    """Largest tested gamma with r <= 1 + tau, provided every smaller tested gamma also
    has r <= 1 + tau.  Returns a gamma, 'INCONCLUSIVE' (not monotone) or 'UNTESTED_LOW'."""
    gs = sorted(r_by_gamma)
    ok = [r_by_gamma[g] <= 1 + tau + 1e-12 for g in gs]
    if not ok[0] and MUTANT != "r2_no_prefix":
        return "UNTESTED_LOW" if not any(ok) else "INCONCLUSIVE"
    if not any(ok):
        return "UNTESTED_LOW"
    last = max(i for i, o in enumerate(ok) if o)
    if MUTANT != "r2_no_prefix" and not all(ok[: last + 1]):
        return "INCONCLUSIVE"
    return gs[last]


def verdict(boxes, s5):
    """boxes: PASS|FAIL|UNTESTED|INCONCLUSIVE ; s5: PASS|UNTESTED."""
    if boxes == "FAIL":
        return "FAIL"
    if boxes == "PASS" and s5 == "PASS":
        return "PASS"
    return "INCONCLUSIVE"


def settle_step(trace, tol=ORDER_SETTLE_TOL):
    """First logged step from which the order stays within tol of its final value.
    trace: [(step, task, order, ...)]."""
    final = trace[-1][2]
    for i in range(len(trace)):
        if all(abs(t[2] - final) <= tol for t in trace[i:]):
            return trace[i][0]
    return trace[-1][0]


def first_violation(trace, ref, tau):
    """First step, among steps logged in both, where task loss > (1+tau) x reference.
    ref: {step: loss}.  None if never."""
    for t in trace:
        s = t[0]
        if s not in ref:
            continue
        base = trace[0][1] if MUTANT == "timing_own_start" else ref[s]
        if t[1] > (1 + tau) * base:
            return s
    return None


# ----------------------------------------------------------------------------- data

def parse_sweep_log(text, arm):
    """[(step, loss)] for one arm of an exp_matched_compute log."""
    pat = re.compile(r"^\s*" + re.escape(arm) + r"\s+step\s+(\d+)\s+loss\s+([0-9.eE+-]+)\s*$")
    return [(int(m.group(1)), float(m.group(2))) for m in map(pat.match, text.splitlines()) if m]


def load_boxes(res=RES):
    with open(os.path.join(res, "boxes_order.json")) as f:
        sweep = json.load(f)["runs"]
    with open(os.path.join(res, "boxes_gate.json")) as f:
        gate = json.load(f)["runs"]
    ref = {1: [], 2: []}
    for k, r in sweep.items():
        nh = r["n_h"]
        if nh in ref:
            ref[nh].append(r)
    ref[2] += [r for r in gate.values() if r["mode"] == "fixed22"]
    learned = {}
    for r in gate.values():
        if r["mode"] == "learned":
            learned.setdefault(r["gamma"], []).append(r)
    return ref, learned


def load_s5(res=RES):
    runs = []
    for fn in ("gate_early_probe_B.json", "gate_early_B20.json", "gate_B_saved.json", "gate_restart.json"):
        with open(os.path.join(res, fn)) as f:
            d = json.load(f)
        for r in d["results"]:
            assert r["mode"] == "learned" and r["gamma"] == 0.1 and r.get("hard_from") == 1, fn
            runs.append(dict(r, source=fn, steps=d["config"]["steps"]))
    with open(os.path.join(res, "sweep_p0.1.log")) as f:
        text = f.read()
    return runs, {a: parse_sweep_log(text, a) for a in ("fixed3", "fixed4")}


def load_a5(res=RES):
    with open(os.path.join(res, "gate_a5_probe.json")) as f:
        probe = json.load(f)["results"]
    with open(os.path.join(res, "gate_a5_smoke_gamma.json")) as f:
        ref = [r for r in json.load(f)["results"] if r["gamma"] == 0.0]
    return probe, ref


def exact_s5(r):
    return r["alloc"].get("corr", 0.0) >= 0.99 and r["token_acc"] >= 0.99


# ----------------------------------------------------------------------------- analysis

def analyse(res=RES, log=print):
    out = {"pre_registration": "PLAN.md Part 7, 27 October amendment", "tau": TAU}
    ref, learned = load_boxes(res)
    T = 16000
    ref2_E = [late_E(r["curve_eval"]) for r in ref[2]]
    ref1_E = [late_E(r["curve_eval"]) for r in ref[1]]
    ref2_L = [late_loss(r["curve_loss"], T) for r in ref[2]]
    ref1_L = [late_loss(r["curve_loss"], T) for r in ref[1]]
    Lb2, Lb1 = statistics.median(ref2_L), statistics.median(ref1_L)
    log(f"Boxes references: fixed 2 n={len(ref2_E)} median late E {statistics.median(ref2_E):.3f}, "
        f"late loss {Lb2:.5f};  fixed 1 n={len(ref1_E)} median late E {statistics.median(ref1_E):.3f}, "
        f"late loss {Lb1:.5f}")
    labels, rows = {}, {}
    for g in BOXES_GAMMAS:
        rs = learned[g]
        Es = [late_E(r["curve_eval"]) for r in rs]
        Ls = [late_loss(r["curve_loss"], T) for r in rs]
        lab, med, p, probe = boxes_label(Es, ref2_E)
        fin = [r for r in rs if r["seed"] >= 10]
        fin_lab = boxes_label([late_E(r["curve_eval"]) for r in fin], ref2_E)[0] if fin else None
        plain = label_24oct(Es, [r["order"] for r in rs])
        labels[g] = lab
        rows[g] = dict(n=len(rs), seeds=sorted(r["seed"] for r in rs), late_E_sorted=sorted(Es),
                       median_late_E=med, mw_p_below_fixed2=p, label=lab, probe_only=probe,
                       label_final_stage_only=fin_lab, label_24oct=plain,
                       orders=sorted(r["order"] for r in rs),
                       late_loss_median=statistics.median(Ls), r=statistics.median(Ls) / Lb2)
        log(f"  gamma {g:<6} n={len(rs)} median late E {med:.3f}  p={p:.4f}  -> {lab}"
            f"{' (probe-only)' if probe else ''}   [final-only: {fin_lab}; 24 Oct: {plain}]"
            f"   late loss {rows[g]['late_loss_median']:.5f}  r {rows[g]['r']:.2f}")
    out["boxes"] = dict(rows={str(g): v for g, v in rows.items()}, ranges={str(g): v for g, v in ranges(BOXES_GAMMAS).items()},
                        fixed2_late_E=sorted(ref2_E), fixed1_late_E=sorted(ref1_E),
                        fixed2_late_loss=Lb2, fixed1_late_loss=Lb1)

    s5, sweep = load_s5(res)
    Ls4 = late_loss(sweep["fixed4"], 20000)
    Ls3 = late_loss(sweep["fixed3"], 20000)
    ex = [r for r in s5 if exact_s5(r)]
    fail = [r for r in s5 if not exact_s5(r)]
    rL_ex = [late_loss(r["loss_trace"], r["steps"]) / Ls4 for r in ex]
    rL_fail = [late_loss(r["loss_trace"], r["steps"]) / Ls4 for r in fail]
    log(f"S5: fixed 4 late loss {Ls4:.5f}, fixed 3 {Ls3:.5f} (one run each; single-batch values); "
        f"gated runs at 0.1: {len(ex)} exact, {len(fail)} not")

    rules = {}
    g1b, g1s = r1_gamma(Lb2, Lb2), r1_gamma(Ls4, Lb2)
    b1 = boxes_status(g1b, labels)
    rules["R1"] = dict(gamma_boxes=g1b, gamma_s5=g1s, ratio=Ls4 / Lb2, boxes=b1[0] + " (fitted, not a test)",
                       s5=s5_status(g1s), verdict=verdict(b1[0], s5_status(g1s)))
    gcb, gcs = c0_gamma(Lb1, Lb2), c0_gamma(Ls3, Ls4)
    bc = boxes_status(gcb, labels)
    rules["C0"] = dict(gamma_boxes=gcb, gamma_s5=gcs, boxes=bc[0], boxes_range=bc[1], s5=s5_status(gcs),
                       verdict=verdict(bc[0], s5_status(gcs)), note="control, not adoptable")
    r_by_g = {g: rows[g]["r"] for g in BOXES_GAMMAS}
    land = {t: r2_landing(r_by_g, t) for t in (TAU,) + TAU_ROBUST}

    def land_status(x):
        if x in ("INCONCLUSIVE", "UNTESTED_LOW"):
            return x if x == "INCONCLUSIVE" else "UNTESTED"
        return "PASS" if labels[x] == "WORKS" else "FAIL"

    b2 = land_status(land[TAU])
    robust = len({land_status(v) for v in land.values()}) == 1
    s5_consistent = statistics.median(rL_ex) <= 1 + TAU if rL_ex else None
    rules["R2"] = dict(landing={str(k): v for k, v in land.items()}, boxes=b2, robust=robust,
                       s5="UNTESTED", s5_consistent=s5_consistent,
                       s5_r_exact_sorted=sorted(rL_ex), s5_r_failed_sorted=sorted(rL_fail),
                       verdict=verdict(b2 if robust else "INCONCLUSIVE", "UNTESTED"))
    out["rules"] = rules
    for k, v in rules.items():
        log(f"{k}: {json.dumps(v, default=str)}")

    # timing read-out (information only)
    timing = {"S5": [], "A5": []}
    ref4 = dict(sweep["fixed4"])
    for r in fail:
        timing["S5"].append(dict(seed=r["seed"], source=r["source"], final_order=r["loss_trace"][-1][2],
                                 settle_step=settle_step(r["loss_trace"]),
                                 first_r_violation=first_violation(r["loss_trace"], ref4, TAU)))
    probe, a5ref = load_a5(res)
    steps = set.intersection(*[{t[0] for t in r["loss_trace"]} for r in a5ref])
    refA = {s: statistics.median(dict((t[0], t[1]) for t in r["loss_trace"])[s] for r in a5ref) for s in steps}
    for r in probe:
        timing["A5"].append(dict(seed=r["seed"], final_order=r["loss_trace"][-1][2],
                                 settle_step=settle_step(r["loss_trace"]),
                                 first_r_violation=first_violation(r["loss_trace"], refA, TAU)))
    out["timing_information_only"] = timing
    for k, v in timing.items():
        log(f"timing {k}: {v}")
    return out



# ----------------------------------------------------------------------------- S5 check runs
# Pre-registered 27 Oct (PLAN.md, second amendment and clarifications): 20 runs per rule,
# seeds 11-30, the gate_early_B20 recipe with only gamma changed, no restarts.

S5_SEEDS = tuple(range(11, 31))
S5_RECIPE = dict(p=0.1, steps=20000, batch=128, lr=0.001, n_heads=12, head_dim=32, n_layers=1, max_order=4,
                 budget_warmup=0, budget_ramp=4000, min_order=1, gate_init="repaired", arms="learned")
S5_REF_K, S5_N = 13, 20              # gate_early_B20: 13 of 20 exact at gamma 0.1
S5_PASS_K, S5_FAIL_K = 13, 6         # PASS k >= 13; FAIL k <= 6 (one-sided Fisher p < 0.05 vs 13/20)
EXACT_TOL = 0.01


def exact_alloc(r):
    """Exact allocation under hard gates on the test set: D=1 tokens mean order in [0.99, 1.01],
    D=4 tokens in [3.99, 4.01], token accuracy >= 0.99."""
    bd = r["alloc"]["by_demand"]
    tol = 0.1 if MUTANT == "exact_loose" else EXACT_TOL
    return (abs(bd["1"]["mean_n_t"] - 1.0) <= tol + 1e-12 and abs(bd["4"]["mean_n_t"] - 4.0) <= tol + 1e-12
            and r["token_acc"] >= 0.99)


def failure_kind(r):
    bd = r["alloc"]["by_demand"]
    if r["token_acc"] < 0.99 and bd["4"]["mean_n_t"] < 4.0 - EXACT_TOL:
        return "5-cycles under-allocated, task not learned"
    if r["token_acc"] < 0.99:
        return "task not learned"
    if bd["1"]["mean_n_t"] > 1.0 + EXACT_TOL:
        return "transpositions over-allocated"
    if bd["4"]["mean_n_t"] < 4.0 - EXACT_TOL:
        return "5-cycles under-allocated"
    return "other"


def fisher_less(k, n, k_ref, n_ref):
    """One-sided Fisher exact p that the arm's rate is below the reference's:
    P(X <= k), X hypergeometric with the table's margins fixed."""
    N, K = n + n_ref, k + k_ref
    tot = math.comb(N, n)
    if MUTANT == "fisher_greater":
        return sum(math.comb(K, x) * math.comb(N - K, n - x) for x in range(k, min(K, n) + 1)) / tot
    return sum(math.comb(K, x) * math.comb(N - K, n - x) for x in range(max(0, n - (N - K)), k + 1)) / tot


def wilson(k, n, z=1.959963984540054):
    p = k / n
    if MUTANT == "wilson_wald":
        h = z * math.sqrt(p * (1 - p) / n)
        return p - h, p + h
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def s5_check_verdict(k):
    if k >= S5_PASS_K:
        return "PASS"
    if (k <= S5_FAIL_K) if MUTANT != "fail_bound_7" else (k <= 7):
        return "FAIL"
    return "INCONCLUSIVE"


def _wall_of(cfg):
    return float(str(cfg.get("logit_walls", "0")).split(",")[0])


def saturation_summary(rs, steps=(500, 4000)):
    """Median largest halting logit and saturated fraction (lambda exactly 1) at the given
    steps and at the end, over runs. loss_trace rows: (step, task, order, |W|, zmax, sat)."""
    out = {}
    for label, pick in [(str(s), s) for s in steps] + [("end", None)]:
        rows = []
        for r in rs:
            tr = r.get("loss_trace") or []
            if not tr:
                continue
            row = tr[-1] if pick is None else next((t for t in tr if t[0] == pick), None)
            if row is not None and row[4] is not None:
                rows.append(row)
        if rows:
            out[label] = {"zmax_median": statistics.median(t[4] for t in rows),
                          "sat_median": statistics.median(t[5] for t in rows),
                          "sat_max": max(t[5] for t in rows), "n": len(rows)}
    return out


def s5_check(d, gamma=None, check_config=True, wall=0.0, seeds=S5_SEEDS):
    """d: an exp_gate_train results JSON. Returns the pre-registered read-out.
    wall: the registered --logit_walls value (0 = off), checked against the file (30 Oct)."""
    cfg = d["config"]
    if check_config:
        bad = {k: (cfg.get(k), v) for k, v in S5_RECIPE.items() if cfg.get(k) != v}
        if str(cfg.get("hard_froms")) not in ("1", "[1]"):
            bad["hard_froms"] = (cfg.get("hard_froms"), "1")
        if bad:
            raise SystemExit(f"not the registered recipe: {bad}")
        if gamma is not None and abs(float(cfg["gammas"]) - gamma) > 1e-12:
            raise SystemExit(f"gamma {cfg['gammas']} is not the registered {gamma}")
        if MUTANT != "wall_unchecked" and (abs(_wall_of(cfg) - wall) > 1e-12
                or any(abs((r.get("logit_wall") or 0.0) - wall) > 1e-12 for r in d["results"])):
            raise SystemExit(f"logit wall {cfg.get('logit_walls')} is not the registered {wall}")
    rs = [r for r in d["results"] if r["mode"] == "learned"]
    if check_config and sorted(r["seed"] for r in rs) != list(seeds):
        raise SystemExit(f"seeds {sorted(r['seed'] for r in rs)} are not the registered {list(seeds)}")
    k, n = sum(exact_alloc(r) for r in rs), len(rs)
    kinds = {}
    for r in rs:
        if not exact_alloc(r):
            kinds[failure_kind(r)] = kinds.get(failure_kind(r), 0) + 1
    return dict(k=k, n=n, wilson95=wilson(k, n), fisher_p_below_ref=fisher_less(k, n, S5_REF_K, S5_N),
                verdict=s5_check_verdict(k), orders_sorted=sorted(round(r["alloc"]["mean_n_t"], 4) for r in rs),
                failures=kinds, saturation=saturation_summary(rs))


CONTROL_ORDER, CONTROL_K = 3.5, 3       # the wall "closes on its own" if >= 3 of 5 runs end at order <= 3.5


def wall_control(d, wall, seeds):
    """The gamma-0 control with the wall on (pre-registered 30 Oct): does the wall alone close the
    gate? Returns final orders, how many closed, the verdict and the saturation summary."""
    cfg = d["config"]
    if abs(float(cfg["gammas"])) > 1e-12 or abs(_wall_of(cfg) - wall) > 1e-12:
        raise SystemExit(f"not the registered control: gammas {cfg['gammas']}, wall {cfg.get('logit_walls')}")
    rs = [r for r in d["results"] if r["mode"] == "learned"]
    if sorted(r["seed"] for r in rs) != list(seeds):
        raise SystemExit(f"seeds {sorted(r['seed'] for r in rs)} are not the registered {list(seeds)}")
    orders = [r["alloc"]["mean_n_t"] for r in rs]
    bound = CONTROL_ORDER - 1e-9 if MUTANT == "control_bound_strict" else CONTROL_ORDER + 1e-12
    closed = sum(o <= bound for o in orders)
    need = 4 if MUTANT == "control_needs_4" else CONTROL_K
    return dict(orders_sorted=sorted(round(o, 4) for o in orders), closed=closed, n=len(rs),
                verdict="WALL CLOSES ON ITS OWN" if closed >= need else "WALL DOES NOT CLOSE ON ITS OWN",
                token_acc=sorted(round(r["token_acc"], 5) for r in rs), saturation=saturation_summary(rs))


SMOKE_STEP, SMOKE_ZMAX = 500, 7.0   # 2 Oct wall runs: largest logit <= 6.00; R1 (no wall) median 20.2 at step 500


def wall_smoke(d, wall):
    """GPU smoke for the walled recipe (30 Oct): every learned run must have logged step 500 with
    largest halting logit <= 7 and no saturated probability.  Returns (ok, lines)."""
    if abs(_wall_of(d["config"]) - wall) > 1e-12:
        raise SystemExit(f"smoke file has wall {d['config'].get('logit_walls')}, expected {wall:g}")
    rs = [r for r in d["results"] if r["mode"] == "learned"]
    ok, lines = len(rs) > 0, []
    for r in rs:
        row = next((t for t in (r.get("loss_trace") or []) if t[0] == SMOKE_STEP), None)
        if row is None or row[4] is None:
            good = MUTANT == "smoke_no_row_ok"
            lines.append(f"seed {r['seed']}: no step-{SMOKE_STEP} logit record")
        else:
            good = row[4] <= SMOKE_ZMAX and (row[5] or 0.0) == 0.0
            lines.append(f"seed {r['seed']}: step {SMOKE_STEP} zmax {row[4]:.2f} sat {row[5]}")
        if MUTANT == "smoke_always_ok":
            good = True
        ok &= good
    return ok, lines


def fingerprint_ok(d, seeds=S5_SEEDS):
    """Step-1 fingerprint against gate_early_B20: task loss and order must MATCH for all 20
    seeds; |W| (logged after the first update, which includes the penalty) is reported only.
    Returns (ok, lines)."""
    lines, ok = [], True
    rs = {r["seed"]: r for r in d["results"] if r["mode"] == "learned"}
    for s in seeds:
        fp = (rs.get(s) or {}).get("fingerprint")
        if not fp or fp.get("verdict") == "NO REFERENCE":
            ok = False; lines.append(f"seed {s}: no fingerprint"); continue
        parts = [p for p in fp["detail"].split("  ") if p.strip()]
        judged = [p for p in parts if p.startswith("task") or p.startswith("n_t")]
        if MUTANT == "fp_counts_W":
            judged = parts
        good = len([p for p in judged if p.startswith("task")]) == 1 and all("<<" not in p for p in judged)
        ok &= good
        lines.append(f"seed {s}: {'MATCH' if good else 'MISMATCH'}   {fp['detail']}")
    return ok, lines

# ----------------------------------------------------------------------------- self-test

def _checks():
    """Known-answer checks.  Returns [(name, ok)]."""
    c = []
    rg = ranges(BOXES_GAMMAS)
    want = [0.001 / math.sqrt(10), math.sqrt(3e-6), math.sqrt(3e-5), math.sqrt(3e-4), math.sqrt(3e-3), 0.1 * math.sqrt(10)]
    got = [rg[0.001][0]] + [rg[g][1] for g in BOXES_GAMMAS]
    c.append(("ranges: geometric midpoints, half a decade at the ends",
              all(abs(a - b) < 1e-12 for a, b in zip(got, want))))
    c.append(("ranges: printed values 0.00032 / 0.0017 / 0.0055 / 0.017 / 0.055 / 0.32",
              [round(x, 2 - int(math.floor(math.log10(x)))) for x in got] == [0.000316, 0.00173, 0.00548, 0.0173, 0.0548, 0.316]))
    mid = math.sqrt(0.003 * 0.01)
    c.append(("which_range: a midpoint belongs to the upper range", which_range(mid, BOXES_GAMMAS) == 0.01
              and which_range(mid * (1 - 1e-9), BOXES_GAMMAS) == 0.003))
    c.append(("which_range: 0.004 -> 0.003, 0.02 -> 0.03, 0.0002 and 0.5 -> None",
              which_range(0.004, BOXES_GAMMAS) == 0.003 and which_range(0.02, BOXES_GAMMAS) == 0.03
              and which_range(0.0002, BOXES_GAMMAS) is None and which_range(0.5, BOXES_GAMMAS) is None))
    c.append(("S5 range [0.05, 0.2): 0.05 PASS, 0.2 UNTESTED, 0.1999 PASS, 0.0499 UNTESTED",
              s5_status(0.05) == "PASS" and s5_status(0.2) == "UNTESTED" and s5_status(0.1999) == "PASS"
              and s5_status(0.0499) == "UNTESTED"))
    # Mann-Whitney, exact, one-sided
    c.append(("MW: a=[1,2] below b=[3,4,5] -> p = 1/C(5,2) = 0.1", abs(mw_p_less([1, 2], [3, 4, 5]) - 0.1) < 1e-12))
    c.append(("MW: a above b -> p = 1", abs(mw_p_less([6, 7], [3, 4, 5]) - 1.0) < 1e-12))
    c.append(("MW: 2 runs vs 8, both below -> p = 1/45", abs(mw_p_less([0, 0.1], list(range(1, 9))) - 1 / 45) < 1e-12))
    c.append(("MW: ties count 1/2 (a=[1], b=[1]) -> p = 1", abs(mw_p_less([1], [1]) - 1.0) < 1e-12))
    try:
        from scipy.stats import mannwhitneyu
        a, b = [0.71, 0.84, 0.80, 0.77, 0.86], [0.90, 0.83, 0.88, 0.79, 0.92, 0.87, 0.85, 0.89]
        sp = mannwhitneyu(a, b, alternative="less", method="exact").pvalue
        c.append(("MW: equals scipy exact one-sided (no ties)", abs(mw_p_less(a, b) - sp) < 1e-12))
    except ImportError:
        pass
    # late averages
    ce = [(s, {"ops=2": 0.0, "ops=3": v, "ops=4": v, "ops>=5": v}) for s, v in
          [(2000, 0.1), (4000, 0.2), (6000, 0.3), (8000, 0.4), (10000, 0.5)]]
    c.append(("late_E: mean of the last 4 evaluations (0.35)", abs(late_E(ce) - 0.35) < 1e-12))
    c.append(("extrap_score: mean of ops 3, 4, >=5 only",
              abs(extrap_score({"ops=2": 1.0, "ops=3": 0.3, "ops=4": 0.6, "ops>=5": 0.9}) - 0.6) < 1e-12))
    pts = [(s, s / 1000.0, 9.9) for s in range(500, 16001, 500)]
    c.append(("late_loss: points after 12 000 of 16 000 (8 points, mean 14.25), order ignored",
              abs(late_loss(pts, 16000) - 14.25) < 1e-12))
    # labels
    ref2 = [0.675, 0.792, 0.836, 0.853, 0.856, 0.872, 0.895, 0.902]
    c.append(("label: median >= 0.825 but all runs below fixed 2 -> LOSES",
              boxes_label([0.826, 0.827, 0.828, 0.829, 0.830, 0.831, 0.832], [0.95] * 8)[0] == "LOSES"))
    c.append(("label: median 0.80 -> LOSES", boxes_label([0.80, 0.80, 0.81], ref2)[0] == "LOSES"))
    c.append(("label: interleaved with fixed 2, median >= 0.825 -> WORKS, probe flag for 3 runs",
              boxes_label([0.84, 0.86, 0.87], ref2)[0] == "WORKS" and boxes_label([0.84, 0.86, 0.87], ref2)[3]))
    c.append(("label: 0.825 exactly with no significance -> WORKS (inclusive bar)",
              boxes_label([0.825] * 5, ref2)[0] == "WORKS"))
    c.append(("status: WORKS range PASS, LOSES range FAIL, outside UNTESTED",
              boxes_status(0.004, {0.003: "WORKS", 0.1: "LOSES", 0.001: "WORKS", 0.01: "LOSES", 0.03: "LOSES"}) == ("PASS", 0.003)
              and boxes_status(0.08, {0.003: "WORKS", 0.1: "LOSES", 0.001: "WORKS", 0.01: "LOSES", 0.03: "LOSES"}) == ("FAIL", 0.1)
              and boxes_status(0.9, {0.003: "WORKS", 0.1: "LOSES", 0.001: "WORKS", 0.01: "LOSES", 0.03: "LOSES"})[0] == "UNTESTED"))
    # rules
    c.append(("R1: Boxes gets exactly 0.003", abs(r1_gamma(0.002, 0.002) - 0.003) < 1e-15))
    c.append(("R1: ratio 30 -> gamma 0.09 -> S5 PASS; ratio 1.5 -> 0.0045 -> UNTESTED",
              s5_status(r1_gamma(0.06, 0.002)) == "PASS" and abs(r1_gamma(0.06, 0.002) - 0.09) < 1e-12
              and s5_status(r1_gamma(0.003, 0.002)) == "UNTESTED"))
    c.append(("R1: S5 PASS iff ratio in [16.7, 66.7)",
              s5_status(r1_gamma(0.002 * 16.6, 0.002)) == "UNTESTED" and s5_status(r1_gamma(0.002 * 16.7, 0.002)) == "PASS"
              and s5_status(r1_gamma(0.002 * 66.6, 0.002)) == "PASS" and s5_status(r1_gamma(0.002 * 66.7, 0.002)) == "UNTESTED"))
    c.append(("C0: gap = L(lower) - L(max), positive", abs(c0_gamma(0.0042, 0.0021) - 0.0021) < 1e-15))
    c.append(("R2: monotone r -> largest gamma with r <= 1.5",
              r2_landing({0.001: 1.1, 0.003: 1.3, 0.01: 1.6, 0.03: 2.0, 0.1: 2.1}, 0.5) == 0.003))
    c.append(("R2: not monotone -> INCONCLUSIVE",
              r2_landing({0.001: 1.1, 0.003: 1.6, 0.01: 1.3, 0.03: 2.0, 0.1: 2.1}, 0.5) == "INCONCLUSIVE"))
    c.append(("R2: smallest gamma already above -> INCONCLUSIVE if a larger one is below, else UNTESTED_LOW",
              r2_landing({0.001: 1.6, 0.003: 1.3}, 0.5) == "INCONCLUSIVE"
              and r2_landing({0.001: 1.6, 0.003: 1.7}, 0.5) == "UNTESTED_LOW"))
    c.append(("R2: all below -> the largest gamma; boundary r = 1.5 counts as within",
              r2_landing({0.001: 1.0, 0.1: 1.5}, 0.5) == 0.1))
    c.append(("R2: tau changes the landing (1.0 -> 0.01, 0.25 -> 0.001)",
              r2_landing({0.001: 1.1, 0.003: 1.3, 0.01: 1.6, 0.03: 2.1}, 1.0) == 0.01
              and r2_landing({0.001: 1.1, 0.003: 1.3, 0.01: 1.6, 0.03: 2.1}, 0.25) == 0.001))
    c.append(("verdict: FAIL dominates; PASS needs both; else INCONCLUSIVE",
              verdict("FAIL", "PASS") == "FAIL" and verdict("PASS", "PASS") == "PASS"
              and verdict("PASS", "UNTESTED") == "INCONCLUSIVE" and verdict("UNTESTED", "PASS") == "INCONCLUSIVE"))
    # timing
    tr = [(1, 4.8, 4.0), (250, 4.0, 1.0), (500, 4.0, 1.0), (2000, 3.9, 1.0), (4000, 3.8, 1.0)]
    refd = {1: 4.8, 250: 4.0, 500: 4.0, 2000: 1.4, 4000: 0.02}
    c.append(("timing: order settles at 250; r first > 1.5 at 2000 (shared steps only)",
              settle_step(tr) == 250 and first_violation(tr, refd, 0.5) == 2000))
    c.append(("timing: steps missing from the reference are skipped",
              first_violation([(1, 4.8, 4.0), (750, 9.0, 1.0), (1000, 1.0, 1.0)], {1: 4.8, 1000: 1.0}, 0.5) is None))
    c.append(("timing: settle needs the order to stay within 0.05 to the end",
              settle_step([(1, 4, 4.0), (250, 1, 1.0), (500, 1, 2.0), (750, 1, 1.02), (1000, 1, 1.0)]) == 750))
    # sweep log parsing
    txt = "  -- fixed4 (n_h=4)\n    fixed4     step     1  loss 4.8670\n    fixed4     step  1000  loss 0.5000\n" \
          "    fixed3     step  1000  loss 0.9000\n"
    c.append(("sweep log: one arm's (step, loss) lines only", parse_sweep_log(txt, "fixed4") == [(1, 4.867), (1000, 0.5)]))
    # S5 check runs (second amendment)
    c.append(("Fisher one-sided vs 13/20 (= scipy): k=6 -> 0.0281, k=7 -> 0.0564, k=13 -> 0.6295",
              abs(fisher_less(6, 20, 13, 20) - 0.0280805) < 1e-6 and abs(fisher_less(7, 20, 13, 20) - 0.0564169) < 1e-6
              and abs(fisher_less(13, 20, 13, 20) - 0.6294732) < 1e-6))   # values from scipy.stats.fisher_exact
    lo, hi = wilson(13, 20)
    c.append(("Wilson 95%: 13/20 -> [0.433, 0.819]; 0/20 lower bound 0", abs(lo - 0.43286) < 1e-4 and abs(hi - 0.81880) < 1e-4
              and abs(wilson(0, 20)[0]) < 1e-12))
    c.append(("S5 verdict: 13 PASS, 12 and 7 INCONCLUSIVE, 6 FAIL",
              [s5_check_verdict(k) for k in (13, 12, 7, 6)] == ["PASS", "INCONCLUSIVE", "INCONCLUSIVE", "FAIL"]))

    def mk(d1, d4, tok):
        return {"alloc": {"by_demand": {"1": {"mean_n_t": d1}, "4": {"mean_n_t": d4}}, "mean_n_t": 0.9 * d1 + 0.1 * d4},
                "token_acc": tok, "mode": "learned"}
    c.append(("exact: 1.0/4.0/0.999 yes; 2.0/4.0 (the 2.199 class) no; 1.0/3.67 no; 1.0/4.0/0.98 no",
              exact_alloc(mk(1.0, 4.0, 0.999)) and not exact_alloc(mk(2.0, 4.0, 0.9998))
              and not exact_alloc(mk(1.0, 3.667, 0.999)) and not exact_alloc(mk(1.0, 4.0, 0.98))
              and exact_alloc(mk(1.0099, 3.9901, 0.99))))
    c.append(("exact: near misses 1.05 / 4.0 and 1.0 / 3.95 are not exact (tolerance 0.01)",
              not exact_alloc(mk(1.05, 4.0, 0.999)) and not exact_alloc(mk(1.0, 3.95, 0.999))))
    c.append(("failure kinds", failure_kind(mk(1.0, 1.0, 0.07)) == "5-cycles under-allocated, task not learned"
              and failure_kind(mk(2.0, 4.0, 0.9998)) == "transpositions over-allocated"))
    fake = {"config": dict(S5_RECIPE, gammas="0.00295", hard_froms="1"),
            "results": [dict(mk(1.0, 4.0, 0.9999), seed=s) for s in range(11, 24)]
                       + [dict(mk(1.0, 1.0, 0.07), seed=s) for s in range(24, 31)]}
    out = s5_check(fake, gamma=0.00295)
    c.append(("s5_check on a fake 13/20 file: k 13, PASS, 7 under-allocated", out["k"] == 13 and out["verdict"] == "PASS"
              and out["failures"] == {"5-cycles under-allocated, task not learned": 7}))
    try:
        s5_check(dict(fake, config=dict(fake["config"], budget_ramp=0)), gamma=0.00295); refused = False
    except SystemExit:
        refused = True
    try:
        s5_check(fake, gamma=0.113); refused_g = False
    except SystemExit:
        refused_g = True
    c.append(("s5_check refuses a different recipe or a different gamma", refused and refused_g))
    det = lambda w: {"verdict": "MATCH" if not w else "MISMATCH",
                     "detail": "task 4.8698 vs 4.8698  n_t 4.0000 vs 4.0000  |W| 0.1900 vs 0.1876" + (" <<" if w else "")}
    fpd = {"results": [{"mode": "learned", "seed": s, "fingerprint": det(s == 15)} for s in range(11, 31)]}
    c.append(("fingerprint: a |W|-only difference is not a mismatch", fingerprint_ok(fpd)[0]))
    bad = {"results": [{"mode": "learned", "seed": s, "fingerprint": {"verdict": "MISMATCH",
           "detail": "task 4.8700 vs 4.8698 <<  n_t 4.0000 vs 4.0000"} if s == 12 else det(False)} for s in range(11, 31)]}
    c.append(("fingerprint: a task-loss mismatch fails; a missing seed fails",
              not fingerprint_ok(bad)[0] and not fingerprint_ok({"results": fpd["results"][:-1]})[0]))
    c.append(("fingerprint: a 5-seed control is judged on its own seeds",
              fingerprint_ok({"results": fpd["results"][:5]}, seeds=range(11, 16))[0]))
    # logit wall experiment (30 Oct)
    walled = dict(fake, config=dict(fake["config"], logit_walls="5"),
                  results=[dict(r, logit_wall=5.0) for r in fake["results"]])
    try:
        s5_check(walled, gamma=0.00295); refused_w = False       # registered wall 0, file has 5
    except SystemExit:
        refused_w = True
    try:
        s5_check(fake, gamma=0.00295, wall=5.0); refused_w2 = False  # registered wall 5, file has none
    except SystemExit:
        refused_w2 = True
    ok_w = s5_check(walled, gamma=0.00295, wall=5.0)["k"] == 13
    c.append(("s5_check: the wall is checked both ways; the walled file reads out with wall 5", refused_w and refused_w2 and ok_w))

    def ctl(orders, wall="5", gam="0"):
        return {"config": dict(S5_RECIPE, gammas=gam, hard_froms="1", logit_walls=wall),
                "results": [dict(mk(o, 4.0, 0.999), seed=s, alloc={"by_demand": {"1": {"mean_n_t": o}, "4": {"mean_n_t": 4.0}},
                                                                   "mean_n_t": o}, loss_trace=[(1, 4.8, 4.0, 0.2, 4.0, 0.0)])
                            for s, o in zip(range(11, 16), orders)]}
    c.append(("control: 3 of 5 at order <= 3.5 -> the wall closes on its own; 2 of 5 -> it does not",
              wall_control(ctl([3.5, 3.0, 1.3, 4.0, 4.0]), 5.0, range(11, 16))["verdict"] == "WALL CLOSES ON ITS OWN"
              and wall_control(ctl([3.6, 3.0, 1.3, 4.0, 4.0]), 5.0, range(11, 16))["verdict"] == "WALL DOES NOT CLOSE ON ITS OWN"))
    try:
        wall_control(ctl([4.0] * 5, gam="0.1"), 5.0, range(11, 16)); refused_c = False
    except SystemExit:
        refused_c = True
    c.append(("control: refuses a file with a penalty", refused_c))
    tr = [(1, 4.8, 4.0, 0.2, 4.0, 0.0), (500, 3.9, 4.0, 9.0, 20.0, 0.5), (4000, 0.01, 4.0, 12.0, 22.0, 0.75),
          (20000, 0.003, 4.0, 14.0, 21.0, 0.7)]
    sm = saturation_summary([{"loss_trace": tr}, {"loss_trace": [(1, 4.8, 4.0, 0.2, 4.0, 0.0), (500, 3.9, 1.3, 9.0, 4.1, 0.0),
                                                               (4000, 0.01, 1.3, 9.0, 5.0, 0.0), (20000, 0.003, 1.3, 9.0, 5.1, 0.0)]}])
    c.append(("saturation summary: medians at 500 / 4000 / end", abs(sm["500"]["sat_median"] - 0.25) < 1e-12
              and abs(sm["4000"]["zmax_median"] - 13.5) < 1e-12 and sm["end"]["sat_max"] == 0.7))
    def smk(rows):
        return dict(config=dict(gammas="0.00295", logit_walls="5"),
                    results=[dict(mode="learned", seed=11, loss_trace=rows)])
    good = wall_smoke(smk([[1, 4.87, 4.0, 0.19, 4.0, 0.0], [500, 3.8, 4.0, 9.0, 5.8, 0.0]]), 5.0)[0]
    high = wall_smoke(smk([[1, 4.87, 4.0, 0.19, 4.0, 0.0], [500, 3.8, 4.0, 9.0, 7.5, 0.0]]), 5.0)[0]
    norow = wall_smoke(smk([[1, 4.87, 4.0, 0.19, 4.0, 0.0], [600, 3.8, 4.0, 9.0, 5.8, 0.0]]), 5.0)[0]
    c.append(("wall smoke: zmax 5.8 at step 500 passes; 7.5 fails; no step-500 record fails",
              good and not high and not norow))
    return c


def _anchor_checks(res=RES):
    """Reproduce numbers already recorded in PLAN.md from the real files (parsing check).
    These are earlier results, not the screen's."""
    c = []
    ref, learned = load_boxes(res)
    r2 = [late_E(r["curve_eval"]) for r in ref[2]]
    sweep2 = [late_E(r["curve_eval"]) for r in ref[2] if "n_h" in r]
    r1 = [late_E(r["curve_eval"]) for r in ref[1]]
    fin01 = [late_E(r["curve_eval"]) for r in learned[0.1] if r["seed"] >= 10]
    fin003 = [late_E(r["curve_eval"]) for r in learned[0.003] if r["seed"] >= 10]
    c.append(("anchor: 8 fixed-2 runs, median late E 0.855 (PLAN 24 Oct)", len(r2) == 8 and round(statistics.median(r2), 3) == 0.855))
    c.append(("anchor: bar = 0.855 - 0.03 = LATE_BAR 0.825", abs(round(statistics.median(r2), 3) - 0.03 - LATE_BAR) < 1e-9))
    c.append(("anchor: 5 sweep fixed-2 runs, median late E 0.872", len(sweep2) == 5 and round(statistics.median(sweep2), 3) == 0.872))
    c.append(("anchor: fixed 1 median late E 0.799", round(statistics.median(r1), 3) == 0.799))
    c.append(("anchor: gamma 0.1 final stage median late E 0.842", round(statistics.median(fin01), 3) == 0.842))
    c.append(("anchor: gamma 0.003 final stage median late E 0.851", round(statistics.median(fin003), 3) == 0.851))
    # PLAN 23 Oct recorded 0.014, which is the normal approximation without continuity
    # correction; the exact value is 4/252 (U = 2 of 25 pairs).  Corrected in PLAN, 27 Oct.
    c.append(("anchor: gamma 0.1 final vs 5 sweep fixed-2 runs, exact one-sided MW p = 4/252 = 0.016",
              abs(mw_p_less(fin01, sweep2) - 4 / 252) < 1e-12))
    c.append(("anchor: gamma 0.1 final vs fixed 1, two-sided exact MW p = 0.69 (PLAN 23 Oct)",
              round(min(1.0, 2 * min(mw_p_less(fin01, r1), mw_p_less(r1, fin01))), 2) == 0.69))
    c.append(("anchor: run counts per gamma 3 / 8 / 2 / 2 / 7",
              [len(learned[g]) for g in BOXES_GAMMAS] == [3, 8, 2, 2, 7]))
    s5, sweep = load_s5(res)
    c.append(("anchor: S5 gated runs 3 + 20 + 3 + 20 = 46", len(s5) == 46))
    b20 = [r for r in s5 if r["source"] == "gate_early_B20.json"]
    c.append(("anchor: B20 exact 13 / 20 (PLAN 7 Oct)", sum(exact_s5(r) for r in b20) == 13))
    rs = [r for r in s5 if r["source"] == "gate_restart.json"]
    c.append(("anchor: restart procedure exact 18 / 20 (PLAN 14 Oct)", sum(exact_s5(r) for r in rs) == 18))
    with open(os.path.join(res, "gate_early_B20.json")) as f:
        b20 = json.load(f)
    o = s5_check(b20, gamma=0.1)
    c.append(("anchor: s5_check on gate_early_B20 itself -> 13/20, PASS, 7 failures (registered recipe accepted)",
              o["k"] == 13 and o["verdict"] == "PASS" and sum(o["failures"].values()) == 7))
    c.append(("anchor: stricter exact criterion gives 18/20 on the restart runs", sum(exact_alloc(r) for r in rs) == 18))
    c.append(("anchor: sweep log has fixed3 and fixed4 at steps 1 and 1000..20000",
              all([s for s, _ in sweep[a]] == [1] + list(range(1000, 20001, 1000)) for a in ("fixed3", "fixed4"))))
    with open(os.path.join(res, "s5check_R1.json")) as f:
        r1 = json.load(f)
    r1s = dict(config=r1["config"], results=[r for r in r1["results"] if r["seed"] == 11])
    ok_r1, lines_r1 = wall_smoke(r1s, 0.0)
    c.append(("anchor: R1 seed 11 (no wall) fails the wall smoke (zmax 21.04 at step 500)",
              not ok_r1 and "21.04" in lines_r1[0]))
    probe, a5ref = load_a5(res)
    c.append(("anchor: A5 probe 3 runs at order 1.000; 2 gamma-0 references at 4.000",
              len(probe) == 3 and all(r["loss_trace"][-1][2] == 1.0 for r in probe)
              and len(a5ref) == 2 and all(r["loss_trace"][-1][2] == 4.0 for r in a5ref)))
    return c


MUTANTS = ["extrap_includes_2", "late_E_last3", "late_loss_inclusive", "late_loss_uses_order",
           "mw_two_sided", "mw_reversed", "ranges_arithmetic", "range_upper_inclusive",
           "s5_upper_inclusive", "label_no_mw", "r1_inverted", "c0_sign", "r2_no_prefix",
           "timing_own_start", "exact_loose", "fisher_greater", "wilson_wald", "fail_bound_7", "fp_counts_W",
           "wall_unchecked", "control_bound_strict", "control_needs_4", "smoke_always_ok",
           "smoke_no_row_ok"]


def selftest(res=RES, log=print):
    global MUTANT
    MUTANT = None
    base = _checks()
    have_data = os.path.exists(os.path.join(res, "boxes_gate.json"))
    anchors = _anchor_checks(res) if have_data else []
    n_fail = 0
    log("PART 1: known-answer checks (synthetic)")
    for name, ok in base:
        log(f"  {'ok  ' if ok else 'FAIL'} {name}")
        n_fail += not ok
    log("PART 2: anchors -- earlier recorded numbers reproduced from the real files")
    if not have_data:
        log("  (result files not found; skipped)")
    for name, ok in anchors:
        log(f"  {'ok  ' if ok else 'FAIL'} {name}")
        n_fail += not ok
    log("PART 3: deliberately broken versions -- each must make some check fail")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        try:
            res_m = _checks() + (_anchor_checks(res) if have_data else [])
            failed = [n for n, ok in res_m if not ok]
        except Exception as e:                       # a crash also counts as caught
            failed = [f"raised {type(e).__name__}"]
        MUTANT = None
        caught += bool(failed)
        log(f"  {'caught ' if failed else 'MISSED '} {m:<24} ({len(failed)} checks fail{': ' + failed[0] if failed else ''})")
    log(f"\n{len(base)} synthetic checks, {len(anchors)} anchors: {'ALL PASS' if n_fail == 0 else f'{n_fail} FAIL'}; "
        f"mutants caught {caught}/{len(MUTANTS)}")
    return n_fail == 0 and caught == len(MUTANTS)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--run", action="store_true")
    ap.add_argument("--results", default=RES)
    ap.add_argument("--out", default=os.path.join(RES, "penalty_rules.json"))
    ap.add_argument("--fingerprint_ok", metavar="JSON", help="exit 0 iff the step-1 fingerprint matches for seeds 11-30")
    ap.add_argument("--s5check", metavar="JSON", help="read out one S5 check arm (pre-registered 27 Oct)")
    ap.add_argument("--gamma", type=float, help="the registered gamma of that arm")
    ap.add_argument("--wall", type=float, default=0.0, help="the registered --logit_walls value of that arm (0 = off)")
    ap.add_argument("--seeds", default="11-30", help="registered seeds, 'a-b' or comma list")
    ap.add_argument("--control", metavar="JSON", help="read out the gamma-0 wall control (pre-registered 30 Oct)")
    ap.add_argument("--wall_smoke", metavar="JSON", help="exit 0 iff the walled smoke run kept zmax <= 7 at step 500")
    a = ap.parse_args()
    if "-" in a.seeds:
        lo, hi = (int(x) for x in a.seeds.split("-")); seeds = tuple(range(lo, hi + 1))
    else:
        seeds = tuple(int(x) for x in a.seeds.split(","))
    if a.control:
        if not selftest(a.results, log=lambda *_: None):
            sys.exit("self-test fails; refusing to read out")
        with open(a.control) as f:
            print(json.dumps(wall_control(json.load(f), a.wall, seeds), indent=1))
        return
    if a.wall_smoke:
        with open(a.wall_smoke) as f:
            ok, lines = wall_smoke(json.load(f), a.wall)
        print("\n".join(lines)); print("WALL SMOKE", "OK" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    if a.fingerprint_ok:
        with open(a.fingerprint_ok) as f:
            ok, lines = fingerprint_ok(json.load(f), seeds=seeds)
        print("\n".join(lines)); print("FINGERPRINT", "OK" if ok else "FAILED")
        sys.exit(0 if ok else 1)
    if a.s5check:
        if a.gamma is None:
            sys.exit("give --gamma, the registered value for this arm")
        if not selftest(a.results, log=lambda *_: None):
            sys.exit("self-test fails; refusing to read out")
        with open(a.s5check) as f:
            out = s5_check(json.load(f), gamma=a.gamma, wall=a.wall, seeds=seeds)
        print(json.dumps(out, indent=1))
        return
    if a.selftest:
        sys.exit(0 if selftest(a.results) else 1)
    if a.run:
        if not selftest(a.results, log=lambda *_: None):
            sys.exit("self-test fails; refusing to run the analysis")
        out = analyse(a.results)
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1, default=str)
        print(f"written: {a.out}")
        return
    ap.print_help()


if __name__ == "__main__":
    main()
