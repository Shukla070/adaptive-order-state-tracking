"""Cut-and-fine-tune on Boxes (architecture finish line 2).

Pre-registered in PLAN.md ("Cut-and-fine-tune on Boxes -- pre-registered 27 October")
before any run. Can a gated model, trained at gamma 0.003, be turned into the fixed
[2, 1] layer the gate pointed to -- by cutting it and fine-tuning briefly -- at
[2, 1]-level accuracy and clearly lower total cost than a gate run plus [2, 1] from
scratch?

Cut (from each of the 8 saved gamma-0.003 gated models, seeds 0-2 and 10-14):
  first layer   gate removed, both factors always on;
  second layer  gate removed, rebuilt with ONE factor: factor 0's rows of the k, v
                and beta projections and its channels of the k and v short
                convolutions are kept, factor 1's are dropped;
  everything else copied unchanged. The MLP width stays the parent's (422), so the
  cut model has fewer parameters than [2, 1] from scratch (width 522); stated.

Arms (8 runs each)
  cut0          no fine-tune; scored by one quick evaluation
  cut2000       fine-tune 2 000 steps, quick evaluation every 250 steps
  cut4000       fine-tune 4 000 steps, quick evaluation every 500 steps
  scratch4000   the same cut architecture from random weights (seeds 0-7),
                4 000 steps, every 500 -- the attribution control
Fine-tune: the training settings of every Boxes run (batch 64, AdamW lr 1e-3
constant, betas 0.9/0.95, weight decay 0.01, warm-up 200, clipping 1.0) with a fresh
optimiser (none was saved) and a data order different from the parent's.
Late E = mean E over the last 4 quick evaluations (500 examples per bucket, the same
examples every Boxes run uses). For cut0, the single quick evaluation.

Decision (per arm), with the Boxes label of the penalty-rule screen:
  passes = label WORKS (median late E >= 0.825 and one-sided exact Mann-Whitney
           p >= 0.05 against the 8 fixed-2 runs)
           AND keeps the parent's accuracy: median over the 8 pairs of
           (arm late E - parent late E) >= -0.03.
           Amended 27 Oct, after the CPU smoke and before any run: for cut0 the
           parent baseline is the parent's own quick-evaluation E with its learned
           gates (same weights, same examples), not its late average.
           For scratch4000 (no parents): median late E - median parent late E >= -0.03.
  CUT WORKS at L*     the shortest of 0 / 2000 / 4000 that passes, provided
                      scratch4000 does not pass
  NOT ATTRIBUTABLE    scratch4000 passes too
  CUT LOSES           no cut arm passes -> our setup first (fresh-optimiser shock,
                      learning rate) before any conclusion

Usage
  python work/exp_boxes_cut.py --selftest
  python -u work/exp_boxes_cut.py --smoke > results/boxes_cut_smoke.log 2>&1
  nohup python -u work/exp_boxes_cut.py > results/boxes_cut.log 2>&1 &
  python work/exp_boxes_cut.py --summary
"""

import argparse
import json
import math
import os
import statistics
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import exp_boxes_gate as eg  # noqa: E402  (imports boxes_lib, exp_boxes_order, torch, src/gating)
import analyse_penalty_rules as apr  # noqa: E402  (the Boxes label and the exact Mann-Whitney)

bl, eo = eg.bl, eg.eo
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402

PARENT_GAMMA = 0.003
PARENT_SEEDS = (0, 1, 2, 10, 11, 12, 13, 14)
SCRATCH_SEEDS = (0, 1, 2, 3, 4, 5, 6, 7)
ARMS = {"cut0": (0, None), "cut2000": (2000, 250), "cut4000": (4000, 500), "scratch4000": (4000, 500)}
SMOKE_ARMS = {"cut0": (0, None), "cut2000": (100, 25), "cut4000": (100, 25), "scratch4000": (100, 25)}
CUT_LAYER = 1                      # the second layer loses its second factor
FT_SEED_OFFSET = 500009            # fine-tune data order differs from the parent's (seed * 7919 + 1)
PAIRED_TOL = 0.03
LATE_N = 4
SLICED = ("k.weight", "v.weight", "b.weight", "ck.conv.weight", "cv.conv.weight")

MUTANT = None                      # set only by the self-test


# ----------------------------------------------------------------------------- the cut

def build_cut(vocab, a, d_ff):
    """[2, 1] with every gate open, at the parent's MLP width."""
    orders = (1, 2) if MUTANT == "cut_layer0" else eg.LAYER_ORDERS
    return eg.build_model(vocab, a, "fixed21", d_ff, orders=orders)


def _factor0(t, n_h_parent):
    """Rows of factor 0 of a factor-major (n_h * C, ...) tensor."""
    C = t.shape[0] // n_h_parent
    if MUTANT == "slice_factor1":
        return t[C:2 * C]
    if MUTANT == "slice_interleaved":
        return t[0::n_h_parent]
    return t[:C]


def cut_state(parent_sd, cut_model, n_h_parent=eg.K):
    """The cut model's state dict, from a gated parent's. Every cut-model tensor comes
    from the parent; every parent tensor is used except the gates and factor 1 of
    the cut layer. Raises on anything unexpected."""
    out, used = {}, set()
    for key, ref in cut_model.state_dict().items():
        if key not in parent_sd:
            raise KeyError(f"{key} missing from the parent")
        t = parent_sd[key]
        if t.shape == ref.shape:
            out[key] = t.clone()
        elif (key.startswith(f"blocks.{CUT_LAYER}.mix.delta.base.") and key.endswith(SLICED)
              and t.shape[0] == n_h_parent * ref.shape[0] and t.shape[1:] == ref.shape[1:]):
            out[key] = _factor0(t, n_h_parent).clone()
            if MUTANT == "conv_second_half" and "conv" in key:
                out[key] = t[ref.shape[0]:].clone()
        else:
            raise ValueError(f"{key}: parent {tuple(t.shape)} vs cut {tuple(ref.shape)}")
        used.add(key)
    left = [k for k in parent_sd if k not in used and ".mix.delta.gate." not in k]
    if left:
        raise ValueError(f"parent tensors not carried over: {left}")
    return out


def load_parent(path, vocab, a, device="cpu"):
    """A saved gamma-0.003 gated model, refused if it is anything else."""
    ck = torch.load(path, map_location=device)
    if ck.get("mode") != "learned" or abs(ck.get("gamma", -1) - PARENT_GAMMA) > 1e-12:
        raise ValueError(f"{path}: mode {ck.get('mode')}, gamma {ck.get('gamma')} -- not a gamma-{PARENT_GAMMA} gated model")
    build = {k: getattr(a, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")}
    if ck.get("build") != build or ck.get("vocab_size") != vocab or ck.get("K") != eg.K:
        raise ValueError(f"{path}: built as {ck.get('build')}, vocab {ck.get('vocab_size')}, K {ck.get('K')}")
    m = eg.build_model(vocab, a, "learned", ck["d_ff"])
    m.load_state_dict(ck["state_dict"], strict=True)
    return m, ck


def make_cut(parent, vocab, a, d_ff):
    cut = build_cut(vocab, a, d_ff)
    cut.load_state_dict(cut_state(parent.state_dict(), cut), strict=True)
    return cut


def force_gates(model, layer_gates):
    """Put a gated model's branches into 'rule' mode with fixed per-factor gates, e.g.
    [(1, 1), (1, 0)]: the parent computing exactly what the cut model should."""
    for br, g in zip(eg.branches(model), layer_gates):
        br.mode = "rule"
        br.ext_fixed = torch.tensor(g, dtype=torch.float32)


def _forced_forward(model, x):
    for br in eg.branches(model):
        br.ext = br.ext_fixed.to(x.device).expand(x.shape[0], x.shape[1], -1)
    return model(x)


# ----------------------------------------------------------------------------- fine-tune

def finetune(model, a, task, seed, steps, eval_every, device, bs=64, log=print):
    """The training settings of every Boxes run, fresh optimiser, own data order.
    Returns curves, late E, timings (training and evaluation separately)."""
    model.to(device).train()
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=a.wd)
    warm = a.warmup

    def lr_at(s):
        return min(1.0, (s + 1) / warm)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)
    gseed = seed * 7919 + 1 if MUTANT == "same_data_order" else (seed + FT_SEED_OFFSET) * 7919 + 1
    gen = torch.Generator().manual_seed(gseed)
    curve_loss, curve_eval, run_l = [], [], []
    t_train = t_eval = 0.0
    sync = (lambda: torch.cuda.synchronize()) if str(device).startswith("cuda") else (lambda: None)
    if steps == 0:
        t0 = time.time()
        acc, _, _, _ = eg.evaluate(model, task, "fixed21", device, n=a.quick_n)
        sync(); t_eval += time.time() - t0
        curve_eval.append((0, acc))
    for step in range(1, steps + 1):
        sync(); t0 = time.time()
        b = bl.Batch(*[t.to(device) for t in task.train_batch(bs, gen)])
        tl = F.cross_entropy(model(b.x)[b.mask], b.y[b.mask])
        opt.zero_grad(set_to_none=True)
        tl.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); sched.step()
        sync(); t_train += time.time() - t0
        if not math.isfinite(tl.item()):
            log(f"    loss not finite at step {step}; stopping")
            break
        run_l.append(tl.item())
        if eval_every and step % eval_every == 0:
            curve_loss.append((step, sum(run_l) / len(run_l)))
            run_l = []
            t0 = time.time()
            acc, _, _, _ = eg.evaluate(model, task, "fixed21", device, n=a.quick_n)
            sync(); t_eval += time.time() - t0
            curve_eval.append((step, acc))
            log(f"    step {step:5d}  task {curve_loss[-1][1]:.4f}  quick-eval E {eo.extrap_score(acc):.3f}")
    n_late = 1 if steps == 0 else LATE_N
    late = apr.late_E(curve_eval, n=n_late) if MUTANT != "late_from_start" else apr.late_E(curve_eval[:LATE_N], n=LATE_N)
    return dict(curve_loss=curve_loss, curve_eval=curve_eval, late_E=late, gen_seed=gseed,
                train_minutes=t_train / 60, eval_minutes=t_eval / 60)


# ----------------------------------------------------------------------------- decision

def arm_passes(arm_late, parent_late, ref2, paired=True):
    """(passes, label, median, p, median paired difference)."""
    lab, med, p, _ = apr.boxes_label(arm_late, ref2)
    if paired:
        d = statistics.median(x - y for x, y in zip(arm_late, parent_late))
    else:
        d = statistics.median(arm_late) - statistics.median(parent_late)
    tol = 0.0 if MUTANT == "paired_strict" else PAIRED_TOL
    return lab == "WORKS" and d >= -tol - 1e-12, lab, med, p, d


def decide(results, ref2):
    """results: {arm: {"late": [...], "parent_late": [...]}} -> (decision, L*, per-arm)."""
    per = {}
    for arm in ("cut0", "cut2000", "cut4000"):
        r = results[arm]
        per[arm] = arm_passes(r["late"], r["parent_late"], ref2, paired=True)
    s = results["scratch4000"]
    per["scratch4000"] = arm_passes(s["late"], s["parent_late"], ref2, paired=False)
    passing = [arm for arm in ("cut0", "cut2000", "cut4000") if per[arm][0]]
    if MUTANT == "longest_first":
        passing = passing[::-1]
    if not passing:
        return "CUT LOSES", None, per
    if per["scratch4000"][0] and MUTANT != "ignore_control":
        return "NOT ATTRIBUTABLE", None, per
    return "CUT WORKS", ARMS[passing[0]][0], per


# ----------------------------------------------------------------------------- self-test

def _checks():
    c = []
    dt = torch.get_default_dtype(); torch.set_default_dtype(torch.float64)
    try:
        _checks_float64(c)
    finally:                                    # fixed 29 Oct: an exception here used to leave float64 as the default
        if MUTANT != "dtype_leak":
            torch.set_default_dtype(dt)
    _checks_rest(c)
    return c


def _checks_float64(c):
    torch.manual_seed(0)
    a = bl.make_args(d=32, heads=2, head_dim=16, layers=2, chunk=8)
    vocab, d_ff = 40, 24
    parent = eg.build_model(vocab, a, "learned", d_ff)
    with torch.no_grad():                       # make every weight non-trivial, gates included
        for p in parent.parameters():
            p.add_(0.05 * torch.randn_like(p))
    cut = make_cut(parent, vocab, a, d_ff)
    x = torch.randint(0, vocab, (3, 20))
    force_gates(parent, [(1, 1), (1, 0)])
    want = _forced_forward(parent, x)
    got = cut(x)
    err = (got - want).abs().max().item()
    c.append(("C1 cut model = parent with first layer open and second layer's factor 2 closed (float64)", err < 1e-9, f"{err:.1e}"))
    force_gates(parent, [(1, 1), (1, 1)])
    other = (cut(x) - _forced_forward(parent, x)).abs().max().item()
    c.append(("C1b control: with the parent's factor 2 open the outputs differ", other > 1e-4, f"{other:.1e}"))
    force_gates(parent, [(1, 0), (1, 0)])
    other0 = (cut(x) - _forced_forward(parent, x)).abs().max().item()
    c.append(("C1c control: closing the first layer's factor 2 instead also differs", other0 > 1e-4, f"{other0:.1e}"))
    c.append(("C2 layer orders [2, 1], no gate modules left",
              eg.layer_orders(cut) == [2, 1] and not any(".gate." in k for k in cut.state_dict())))
    gate_p = sum(p.numel() for n, p in parent.named_parameters() if ".mix.delta.gate." in n)
    br = eg.branches(parent)[CUT_LAYER].base
    f1 = sum(getattr(br, m).weight.numel() // 2 for m in ("k", "v", "b")) + sum(getattr(br, m).conv.weight.numel() // 2 for m in ("ck", "cv"))
    c.append(("C2b parameters = parent - gates - the cut layer's factor 1",
              bl.n_params(cut) == bl.n_params(parent) - gate_p - f1, f"{bl.n_params(cut)} vs {bl.n_params(parent)} - {gate_p} - {f1}"))
    sd = dict(parent.state_dict()); sd.pop(next(k for k in sd if k.startswith("blocks.0.mix.delta.base.q")))
    try:
        cut_state(sd, build_cut(vocab, a, d_ff)); refused = False
    except (KeyError, ValueError):
        refused = True
    c.append(("C2c a parent with a missing tensor is refused", refused))


def _checks_rest(c):
    a = bl.make_args(d=32, heads=2, head_dim=16, layers=2, chunk=8)
    vocab, d_ff = 40, 24
    # checkpoint handling
    import tempfile
    pf = eg.build_model(vocab, a, "learned", d_ff)
    with tempfile.TemporaryDirectory() as td:
        build = {k: getattr(a, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")}
        good = {"state_dict": pf.state_dict(), "mode": "learned", "gamma": 0.003, "seed": 10, "d_ff": d_ff,
                "build": build, "vocab_size": vocab, "K": eg.K, "layer_orders": [2, 2]}
        torch.save(good, os.path.join(td, "g.pt"))
        torch.save(dict(good, gamma=0.1), os.path.join(td, "b.pt"))
        torch.save(dict(good, build=dict(build, chunk=16)), os.path.join(td, "c.pt"))
        m, _ = load_parent(os.path.join(td, "g.pt"), vocab, a)
        same = all(torch.equal(m.state_dict()[k], pf.state_dict()[k]) for k in pf.state_dict())
        bad = 0
        for f in ("b.pt", "c.pt"):
            try:
                load_parent(os.path.join(td, f), vocab, a)
            except ValueError:
                bad += 1
        c.append(("C3 a gamma-0.003 checkpoint reloads exactly; another gamma or build is refused", same and bad == 2))

    # fine-tune loop on the fake task
    task = eg.FakeBoxes()
    af = bl.make_args(d=32, heads=2, head_dim=16, layers=2, chunk=8, warmup=2, quick_n=8)
    torch.manual_seed(1)
    mdl = build_cut(task.vocab_size, af, 16)
    real_eval, calls = eg.evaluate, [0]

    def counting_eval(model, task_, mode, device, n=None):      # E = 0.1, 0.2, ... at successive evaluations
        calls[0] += 1
        v = calls[0] / 10
        return {g: v for g in task_.group_names}, 1.5, {}, {}
    eg.evaluate = counting_eval
    try:
        r = finetune(mdl, af, task, seed=3, steps=8, eval_every=1, device="cpu", log=lambda *_: None)
    finally:
        eg.evaluate = real_eval
    c.append(("C4 fine-tune: 8 evaluations, late E = mean of the last 4 (0.65), finite losses",
              len(r["curve_eval"]) == 8 and abs(r["late_E"] - 0.65) < 1e-12
              and all(math.isfinite(l) for _, l in r["curve_loss"]) and len(r["curve_loss"]) == 8))
    c.append(("C4b fine-tune data order differs from the parent run's", r["gen_seed"] != 3 * 7919 + 1))
    r0 = finetune(build_cut(task.vocab_size, af, 16), af, task, seed=3, steps=0, eval_every=None, device="cpu", log=lambda *_: None)
    c.append(("C4c cut0: one evaluation, no training", len(r0["curve_eval"]) == 1 and r0["train_minutes"] == 0.0 and r0["late_E"] is not None))
    gpar = [x.detach().clone() for x in mdl.parameters()]
    finetune(mdl, af, task, seed=3, steps=0, eval_every=None, device="cpu", log=lambda *_: None)
    c.append(("C4d evaluation alone changes no weight", all(torch.equal(p, q) for p, q in zip(gpar, mdl.parameters()))))

    # decision on known answers
    ref2 = [0.675, 0.792, 0.836, 0.853, 0.856, 0.872, 0.895, 0.902]
    par = [0.70, 0.77, 0.85, 0.85, 0.86, 0.86, 0.88, 0.88]
    good = [x + 0.0 for x in par]
    drop = [x - 0.10 for x in par]
    low = [0.40] * 8
    R = lambda c0, c2, c4, s4: {"cut0": {"late": c0, "parent_late": par}, "cut2000": {"late": c2, "parent_late": par},
                                "cut4000": {"late": c4, "parent_late": par}, "scratch4000": {"late": s4, "parent_late": par}}
    c.append(("C5 shortest passing length wins: cut0 drops, cut2000 holds -> CUT WORKS at 2000",
              decide(R(drop, good, good, low), ref2)[:2] == ("CUT WORKS", 2000)))
    c.append(("C5b cut0 holds -> CUT WORKS at 0", decide(R(good, good, good, low), ref2)[:2] == ("CUT WORKS", 0)))
    c.append(("C5c the control passing too -> NOT ATTRIBUTABLE", decide(R(drop, good, good, good), ref2)[0] == "NOT ATTRIBUTABLE"))
    c.append(("C5d nothing passes -> CUT LOSES", decide(R(drop, drop, drop, low), ref2)[0] == "CUT LOSES"))
    near = [x - 0.025 for x in par]
    c.append(("C5e paired tolerance 0.03: a 0.025 drop still passes, a 0.10 drop does not",
              arm_passes(near, par, ref2)[0] and not arm_passes(drop, par, ref2)[0]))
    c.append(("C5f the label still applies: no paired drop but median below 0.825 fails",
              not arm_passes([0.80] * 8, [0.80] * 8, ref2)[0]))
    fake_runs = {f"{arm}|{s}": {"arm": arm, "seed": s, "late_E": 0.87, "parent_late_E": 0.86, "parent_quick_E": 0.89,
                                "train_minutes": 0.0} for arm in ARMS for s in (10, 11)}
    col = collect(fake_runs)
    c.append(("C6 pairing: cut0 against the parent's same-weights quick E, fine-tuned arms against its late average",
              col["cut0"]["parent_late"] == [0.89, 0.89] and col["cut2000"]["parent_late"] == [0.86, 0.86]
              and col["scratch4000"]["parent_late"] == [0.86, 0.86]))


MUTANTS = ["cut_layer0", "slice_factor1", "slice_interleaved", "conv_second_half", "same_data_order",
           "late_from_start", "paired_strict", "longest_first", "ignore_control", "cut0_vs_late",
           "dtype_leak"]


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks()
    base.append(("C7 default dtype is float32 after the checks (training uses it)", torch.get_default_dtype() == torch.float32))
    bad = 0
    print("PART 1: checks")
    for item in base:
        name, ok = item[0], item[1]
        print(f"  {'ok  ' if ok else 'FAIL'} {name}  {item[2] if len(item) > 2 else ''}")
        bad += not ok
    print("PART 2: deliberately broken versions -- each must make some check fail")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        try:
            failed = [it[0] for it in _checks() if not it[1]]
        except Exception as e:                          # a crash also counts as caught
            failed = [f"raised {type(e).__name__}: {e}"[:90]]
        if torch.get_default_dtype() != torch.float32:  # C7: the checks must leave the default precision alone
            failed.append("C7 default dtype left at " + str(torch.get_default_dtype()))
            torch.set_default_dtype(torch.float32)
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught ' if failed else 'MISSED '} {m:<20} ({len(failed)} fail{': ' + failed[0] if failed else ''})")
    print(f"\n{len(base)} checks: {'ALL PASS' if bad == 0 else f'{bad} FAIL'}; mutants caught {caught}/{len(MUTANTS)}")
    return bad == 0 and caught == len(MUTANTS)


# ----------------------------------------------------------------------------- driver

def parent_late_E(seed, path=os.path.join(REPO, "results", "boxes_gate.json")):
    with open(path) as f:
        r = json.load(f)["runs"][eg.key("learned", PARENT_GAMMA, seed)]
    return apr.late_E(r["curve_eval"])


def collect(runs):
    """Per arm: late E, the paired parent baseline, training minutes, sorted by seed.
    Amended 27 Oct before the run: cut0 is paired with its parent's quick-evaluation E under
    the parent's own learned gates (the same weights and the same examples); the fine-tuned
    arms are paired with the parent's late average, as registered."""
    collected = {}
    for arm in ARMS:
        rs = sorted((r for r in runs.values() if r["arm"] == arm), key=lambda r: r["seed"])
        if not rs:
            continue
        same_weights = arm == "cut0" and MUTANT != "cut0_vs_late"
        collected[arm] = {"late": [r["late_E"] for r in rs],
                          "parent_late": [r["parent_quick_E"] if same_weights else r["parent_late_E"] for r in rs],
                          "train_min": [r["train_minutes"] for r in rs], "runs": rs}
    return collected


def summary(res, ref2):
    runs = res["runs"]
    with open(os.path.join(REPO, "results", "boxes_gate.json")) as f:
        ref21 = [apr.late_E(r["curve_eval"]) for r in json.load(f)["runs"].values() if r["mode"] == "fixed21"]
    collected = collect(runs)
    for arm in collected:
        rs = collected[arm]["runs"]
        lab, med, p, _ = apr.boxes_label(collected[arm]["late"], ref2)
        d = [x - y for x, y in zip(collected[arm]["late"], collected[arm]["parent_late"])]
        p21 = apr.mw_p_less(collected[arm]["late"], ref21) if ref21 else float("nan")
        print(f"  {arm:<12} n={len(rs)} late E {' '.join(f'{x:.3f}' for x in sorted(collected[arm]['late']))}  median {med:.3f}  "
              f"p {p:.3f} -> {lab};  paired change median {statistics.median(d):+.3f}  "
              f"train {statistics.median(collected[arm]['train_min']):.1f} min;  "
              f"below [2,1]-from-scratch p {p21:.3f} (reported, not used)")
        if arm == "cut0":
            print("               parent quick E (learned gates) -> cut0 E: "
                  + "  ".join(f"{r['parent_quick_E']:.3f}->{r['late_E']:.3f}" for r in rs))
    if all(arm in collected and len(collected[arm]["late"]) == 8 for arm in ARMS):
        dec, L, per = decide(collected, ref2)
        print(f"\n  DECISION: {dec}" + (f" at {L} fine-tune steps" if L is not None else ""))
        return dec, L, per
    print("  (incomplete)")
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--boxes_dir", default=os.path.join(REPO, "boxes_data"))
    ap.add_argument("--ckpt_dir", default=os.path.join(REPO, "checkpoints", "boxes_gate"))
    ap.add_argument("--save_dir", default=os.path.join(REPO, "checkpoints", "boxes_cut"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--device", default=bl.DEVICE)
    args = ap.parse_args()
    if args.selftest:
        sys.exit(0 if selftest() else 1)
    out = args.out or os.path.join(REPO, "results", "boxes_cut_smoke.json" if args.smoke else "boxes_cut.json")
    ref = eg.references(runs=list(eg.load(os.path.join(REPO, "results", "boxes_gate.json"))["runs"].values()))
    ref2 = ref[2]
    if len(ref2) != 8:
        raise SystemExit(f"expected 8 fixed-2 references, found {len(ref2)}")
    if args.summary:
        summary(eg.load(out), ref2); return
    if not selftest():
        raise SystemExit("self-test fails; refusing to run")
    if torch.get_default_dtype() != torch.float32:
        raise SystemExit(f"default dtype is {torch.get_default_dtype()}, not float32; refusing to train")
    a = bl.make_args(models="delta", batch_size=64, boxes_dir=args.boxes_dir, device=args.device, quick_n=eo.QUICK_N)
    task = bl.BoxesTask(a.boxes_dir, None, a.max_train_ops, a.train_n, a.eval_per_bucket)
    vocab = task.vocab_size
    arms = SMOKE_ARMS if args.smoke else ARMS
    pseeds = (10,) if args.smoke else PARENT_SEEDS
    sseeds = (0,) if args.smoke else SCRATCH_SEEDS
    res = eg.load(out)
    for arm, (steps, every) in arms.items():
        seeds = sseeds if arm == "scratch4000" else pseeds
        for s in seeds:
            k = f"boxes_cut|{arm}|seed{s}"
            sig = json.dumps({"steps": steps, "every": every}, sort_keys=True)
            if res["runs"].get(k, {}).get("sig") == sig:
                continue
            print(f"\n>>> {k}  ({time.strftime('%H:%M')})", flush=True)
            if arm == "scratch4000":
                d_ff = torch.load(os.path.join(args.ckpt_dir, f"learned_g{PARENT_GAMMA}_seed{pseeds[0]}.pt"),
                                  map_location="cpu")["d_ff"]      # the parents' width exactly
                bl.set_seed(s)
                model = build_cut(vocab, a, d_ff)
                plate = statistics.median(parent_late_E(p) for p in PARENT_SEEDS)
                parent_info = {"parent_late_E": plate, "parent_quick_E": None, "forced_quick_E": None}
            else:
                parent, ck = load_parent(os.path.join(args.ckpt_dir, f"learned_g{PARENT_GAMMA}_seed{s}.pt"), vocab, a, args.device)
                parent.to(args.device)
                d_ff = ck["d_ff"]
                model = make_cut(parent, vocab, a, d_ff).to(args.device)
                pq = eo.extrap_score(eg.evaluate(parent, task, "learned", args.device, n=a.quick_n)[0])
                parent_info = {"parent_late_E": parent_late_E(s), "parent_quick_E": pq}
                bl.set_seed(s)
            r = finetune(model, a, task, s, steps, every, args.device, log=lambda *m: print(*m, flush=True))
            final, order, by_kind, by_group = eg.evaluate(model, task, "fixed21", args.device)
            r.update(parent_info, arm=arm, seed=s, steps=steps, d_ff=d_ff, params=bl.n_params(model),
                     dtype=str(next(model.parameters()).dtype),
                     layer_orders=eg.layer_orders(model), final=final, extrap=eo.extrap_score(final), order=order, sig=sig)
            if args.save_dir and not args.smoke:
                os.makedirs(args.save_dir, exist_ok=True)
                torch.save({"state_dict": model.state_dict(), "arm": arm, "seed": s, "d_ff": d_ff,
                            "layer_orders": eg.layer_orders(model)}, os.path.join(args.save_dir, f"{arm}_seed{s}.pt"))
            res["runs"][k] = r
            bl.save_results(out, res)
            print(f"<<< {k}  late E {r['late_E']:.3f}  (parent late {r['parent_late_E']:.3f})  full-test E {r['extrap']:.3f}  "
                  f"train {r['train_minutes']:.1f} min, eval {r['eval_minutes']:.1f} min", flush=True)
    summary(res, ref2)


if __name__ == "__main__":
    main()
