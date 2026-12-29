"""Boxes at four layers, stage B: where must the second factor sit, and does the gate say so?

Stage A (PLAN.md, 14 November): at four layers two factors in every layer beat one in every layer,
0.890 against 0.753, and depth does not replace the second factor. On two layers the second factor
was needed in the first layer only. Two parts, run together:

  Part 1, placement. Four models with exactly ONE two-factor layer:
      [2,1,1,1]  [1,2,1,1]  [1,1,2,1]  [1,1,1,2]      five runs each, seeds 0-4
  all at the parameter count of the stage-A models (906,624; one MLP width, 556). A placement
  "recovers" if its median is within 0.03 of [2,2,2,2]'s.

  Part 2, the gate as predictor. The gated four-layer model (up to two factors in every layer),
  five runs, ONE penalty fixed in advance and no search: gamma = 0.006. The penalty is gamma times
  the order averaged over layers, so one factor in one layer costs gamma / layers per token;
  0.006 / 4 = 0.0015 is the price it had on two-layer Boxes (0.003 / 2). After training, the share
  of tokens on which each layer keeps its second factor is measured on the validation split; the
  gate "selects" a layer if the median share over the five runs is at least one half.

The gate's answer is then compared with part 1's. At four layers there are 16 ways to give layers a
second factor, so this is the first place where a grid is not the obviously cheaper tool.

Everything else as stage A: 16 000 steps, the same settings and training loop (exp_boxes_gate.run),
late averages. The stage-A runs ([1,1,1,1], [2,2,2,2]) are read from results/boxes_depth.json.
Readings and predictions are registered in PLAN.md before any run.

    python work/exp_boxes_place.py --selftest
    python work/exp_boxes_place.py --smoke
    nohup python -u work/exp_boxes_place.py > results/boxes_place.log 2>&1 &      # resumable
    python work/exp_boxes_place.py --summary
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
import exp_boxes_depth as D      # noqa: E402
import exp_boxes_gate as bg      # noqa: E402
import exp_boxes_grid as G       # noqa: E402
import exp_boxes_order as eo     # noqa: E402

import torch                     # noqa: E402

MUTANT = None                                        # set only by the self-test
LAYERS = D.LAYERS
PLACEMENTS = [tuple(2 if i == j else 1 for i in range(LAYERS)) for j in range(LAYERS)]     # second factor in layer j+1
SEEDS = D.SEEDS
GAMMA = 0.006                                        # 0.0015 per factor per layer per token, as on two-layer Boxes
TOL = 0.03
SELECT = 0.5                                         # a layer is selected if it keeps factor 2 on at least half the tokens
OUT = os.path.join(REPO, "results", "boxes_place.json")
DEPTH_JSON = D.OUT

# ----------------------------------------------------------------------------- the gate's per-layer use


@torch.no_grad()
def layer_use(model, task, device):
    """Share of non-padding tokens on which each layer uses its second factor. -> [share per layer]"""
    model.eval()
    brs = bg.branches(model)
    hit, cnt = torch.zeros(len(brs)), 0
    for b in task.eval_batches():
        model(b.x.to(device))
        n = torch.stack([br.last_n for br in brs]).float().cpu()          # (L, B, T)
        valid = torch.ones_like(b.kinds, dtype=torch.bool) if MUTANT == "use_counts_padding" else b.kinds >= 0
        hit += (n[:, valid] >= 2).float().sum(-1)
        cnt += int(valid.sum())
    use = (hit / cnt).tolist()
    return list(reversed(use)) if MUTANT == "use_layers_reversed" else use


def gate_key(d_ff, seed):
    return f"boxes_place|gate|g{GAMMA}|dff{d_ff}|seed{seed}"


def train_gate(base, task, dtask, d_ff, seeds, out, save_dir, device, steps, bs, quiet=False):
    """Gated runs not in `out` yet; each is followed by the per-layer use measured from its checkpoint."""
    res = bl.load_results(out)
    done = 0
    for seed in seeds:
        k = gate_key(d_ff, seed)
        sig = json.dumps({"steps": steps, "bs": bs, "d_ff": d_ff, "layers": LAYERS, "gamma": GAMMA}, sort_keys=True)
        if res["runs"].get(k, {}).get("sig") == sig and MUTANT != "no_resume":
            continue
        if not quiet:
            print(f"\n>>> {k}  ({time.strftime('%H:%M')})", flush=True)
        path = os.path.join(save_dir, f"place_gate_g{GAMMA}_seed{seed}.pt")
        r = bg.run(base, task, dtask, "learned", GAMMA, seed, d_ff, device, steps, bs,
                   log=(lambda *m: None) if quiet else (lambda *m: print(*m, flush=True)), save_path=path)
        model = bg.build_model(task.vocab_size, base, "learned", d_ff).to(device)
        model.load_state_dict(torch.load(path, map_location=device)["state_dict"])
        use = layer_use(model, dtask if dtask is not None else task, device)
        r.update(sig=sig, kind="gate", layer_use=use)
        res["runs"][k] = r
        bl.save_results(out, res)
        done += 1
        if not quiet:
            late = "n/a" if r["late_E"] is None else f"{r['late_E']:.3f}"
            print(f"<<< {k}  late E {late}  order {r['order']:.3f}  second factor kept per layer {[round(u, 3) for u in use]}  "
                  f"({r['minutes']:.1f} min)", flush=True)
    return done

# ----------------------------------------------------------------------------- readings (pure)


def read_placement(med, m_two, tol=TOL):
    """med: {layer (1-based): median late E of the model with its second factor there}.
    -> (verdict, recovering layers)"""
    bar = m_two - (0.0 if MUTANT == "no_tolerance" else tol)
    rec = sorted(j for j, m in med.items() if m >= bar)
    if MUTANT == "first_is_last":
        rec = sorted(LAYERS + 1 - j for j in rec)
    if not rec:
        return "ONE LAYER IS NOT ENOUGH", rec
    if rec == [1]:
        return "FIRST LAYER ONLY", rec
    if 1 in rec:
        return "FIRST LAYER, AND OTHERS", rec
    return "NOT THE FIRST LAYER", rec


def read_gate(use_runs, gate_late, m_two, recovering, tol=TOL):
    """use_runs: per run, the share of tokens keeping factor 2 in each layer. -> (verdict, selected layers, agreeing runs)"""
    L = len(use_runs[0])
    med_use = [statistics.median(u[i] for u in use_runs) for i in range(L)]
    sel = [i + 1 for i, u in enumerate(med_use) if u >= SELECT]
    top_ok = sum((max(range(L), key=lambda i: u[i]) + 1) in recovering for u in use_runs)
    if statistics.median(gate_late) < m_two - tol and MUTANT != "no_accuracy_check":
        return "GATE LOSES ACCURACY", sel, top_ok
    if not recovering:
        return "DEFERRED (no single layer recovers)", sel, top_ok
    hit = [j for j in sel if j in recovering]
    if not hit:
        return "GATE MISSES", sel, top_ok
    if len(sel) == 1 or MUTANT == "extra_layers_ignored":
        return "GATE PREDICTS", sel, top_ok
    return "GATE PREDICTS, NOT THE CHEAPEST", sel, top_ok


def lates(res, shape):
    """Sorted late averages of the fixed runs of one shape (gated runs have no shape and are skipped)."""
    v = {r["seed"]: r["late_E"] for r in res["runs"].values()
         if r.get("kind") != "gate" and tuple(r.get("shape", ())) == tuple(shape) and r.get("late_E") is not None and r["seed"] in SEEDS}
    return sorted(v.values())


def summary(res, depth=None):
    dj = depth if depth is not None else (json.load(open(DEPTH_JSON)) if os.path.exists(DEPTH_JSON) else {"runs": {}})
    one, two = D.lates(dj, D.ONE), D.lates(dj, D.TWO)
    lines = ["Boxes at four layers: one two-factor layer, by position; late averages, seeds 0-4"]
    if len(one) < len(SEEDS) or len(two) < len(SEEDS):
        return "\n".join(lines + ["  the stage-A runs (results/boxes_depth.json) are missing: no reading"])
    m_one, m_two = statistics.median(one), statistics.median(two)
    lines.append(f"  {'[1, 1, 1, 1]':<14} median {m_one:.3f}  {[round(e, 3) for e in one]}  (stage A)")
    med, runs = {}, {}
    for j, s in enumerate(PLACEMENTS, 1):
        v = lates(res, s)
        runs[j] = v
        if v:
            mins = [r["minutes"] for r in res["runs"].values() if tuple(r.get("shape", ())) == s]
            lines.append(f"  {str(list(s)):<14} median {statistics.median(v):.3f}  {[round(e, 3) for e in v]}  n {len(v)}  ({statistics.median(mins):.0f} min/run)")
        if len(v) == len(SEEDS):
            med[j] = statistics.median(v)
    lines.append(f"  {'[2, 2, 2, 2]':<14} median {m_two:.3f}  {[round(e, 3) for e in two]}  (stage A)")
    gr = sorted((r for r in res["runs"].values() if r.get("kind") == "gate" and r.get("late_E") is not None), key=lambda r: r["seed"])
    for r in gr:
        lines.append(f"  gate seed {r['seed']}: late E {r['late_E']:.3f}, factors per token {r['order']:.3f}, "
                     f"second factor kept per layer {[round(u, 3) for u in r['layer_use']]}")
    if len(med) < LAYERS:
        lines.append(f"  INCOMPLETE: {len(med)} of {LAYERS} placements have five runs. No reading until complete.")
        return "\n".join(lines)
    v1, rec = read_placement(med, m_two)
    others = [e for j in range(2, LAYERS + 1) for e in runs[j]]
    lines.append("")
    lines.append(f"PART 1: {v1}   (recovering, i.e. within {TOL} of {m_two:.3f}: layer(s) {rec or 'none'}; "
                 f"p that the other placements are lower than the first: {G.p_lower(others, runs[1]):.3f})")
    if len(gr) < len(SEEDS):
        lines.append(f"PART 2: INCOMPLETE ({len(gr)} of {len(SEEDS)} gated runs)")
        return "\n".join(lines)
    use = [r["layer_use"] for r in gr]
    late = [r["late_E"] for r in gr]
    v2, sel, top_ok = read_gate(use, late, m_two, rec)
    med_use = [round(statistics.median(u[i] for u in use), 3) for i in range(LAYERS)]
    lines.append(f"PART 2: {v2}   (gate median late E {statistics.median(late):.3f}, factors per token "
                 f"{statistics.median(r['order'] for r in gr):.3f}; median share keeping factor 2 per layer {med_use}; "
                 f"selected layer(s) {sel or 'none'}; runs whose most-used layer recovers: {top_ok}/{len(gr)})")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    c.append((f"the four placements put the second factor in layers 1 to 4 in turn ({[D.name_of(s) for s in PLACEMENTS]})",
              [D.name_of(s) for s in PLACEMENTS] == ["2111", "1211", "1121", "1112"]))
    base, vocab = bl.make_args(layers=LAYERS), 123
    ref = bl.n_params(bg.build_model(vocab, base, D.mode_of(D.ONE), D.WIDTH_ONE))
    w = {s: D.width_of(vocab, base, s) for s in PLACEMENTS}
    p = {s: bl.n_params(bg.build_model(vocab, base, D.mode_of(s), w[s])) for s in PLACEMENTS}
    wg = bg.matched_d_ff(vocab, base, "learned", ref)
    pg = bl.n_params(bg.build_model(vocab, base, "learned", wg))
    c.append((f"placements at width {sorted(set(w.values()))} and the gated model at {wg}: all within 0.2% of {ref:,}",
              len(set(w.values())) == 1 and all(abs(x - ref) / ref < 0.002 for x in list(p.values()) + [pg])
              and wg < D.WIDTH_ONE - D.PER_FACTOR))
    m_two = 0.89
    cases = [({1: 0.88, 2: 0.76, 3: 0.75, 4: 0.74}, "FIRST LAYER ONLY", [1]),
             ({1: 0.88, 2: 0.87, 3: 0.75, 4: 0.74}, "FIRST LAYER, AND OTHERS", [1, 2]),
             ({1: 0.76, 2: 0.75, 3: 0.88, 4: 0.74}, "NOT THE FIRST LAYER", [3]),
             ({1: 0.85, 2: 0.80, 3: 0.75, 4: 0.74}, "ONE LAYER IS NOT ENOUGH", [])]
    c.append(("part 1: a placement recovers within 0.03 of [2,2,2,2]; the four verdicts on four hand-made tables",
              all(read_placement(m, m_two) == (v, r) for m, v, r in cases)))
    first = [[0.9, 0.05, 0.02, 0.01]] * 4 + [[0.3, 0.6, 0.0, 0.0]]
    two_l = [[0.9, 0.8, 0.02, 0.01]] * 5
    third = [[0.1, 0.05, 0.9, 0.01]] * 5
    ok_late, bad_late = [0.88] * 5, [0.80] * 5
    c.append(("part 2: gate keeps layer 1 only -> PREDICTS (4 of 5 runs agree); layers 1 and 2 -> NOT THE CHEAPEST; "
              "layer 3 -> MISSES; accuracy lost -> GATE LOSES ACCURACY; no layer recovers -> DEFERRED",
              read_gate(first, ok_late, m_two, [1]) == ("GATE PREDICTS", [1], 4)
              and read_gate(two_l, ok_late, m_two, [1])[:2] == ("GATE PREDICTS, NOT THE CHEAPEST", [1, 2])
              and read_gate(third, ok_late, m_two, [1])[:2] == ("GATE MISSES", [3])
              and read_gate(first, bad_late, m_two, [1])[0] == "GATE LOSES ACCURACY"
              and read_gate(first, ok_late, m_two, [])[0].startswith("DEFERRED")))
    # per-layer use measured on a model whose gates are set by hand: layer 2 always on, the others always off
    small = bl.make_args(d=32, heads=2, head_dim=16, layers=LAYERS)
    tk = bg.FakeBoxes()
    torch.manual_seed(1)
    gm = bg.build_model(tk.vocab_size, small, "learned", 32)
    with torch.no_grad():
        for i, br in enumerate(bg.branches(gm)):
            br.gate.mlp[-1].weight.zero_()
            br.gate.mlp[-1].bias.fill_(8.0 if i == 1 else -8.0)
    use = layer_use(gm, tk, "cpu")
    c.append((f"per-layer use: a model whose second layer alone keeps its second factor reads {[round(u, 2) for u in use]}",
              all(abs(u - t) < 1e-6 for u, t in zip(use, [0.0, 1.0, 0.0, 0.0]))))
    with torch.no_grad():
        for br in bg.branches(gm):
            br.gate.mlp[-1].bias.fill_(-8.0)
        bg.branches(gm)[0].gate.mlp[-1].weight.normal_(0, 3.0)
        bg.branches(gm)[0].gate.mlp[-1].bias.zero_()
    use2 = layer_use(gm, tk, "cpu")
    c.append((f"per-layer use is a share of real tokens: a mixed first layer reads {use2[0]:.3f}, strictly between 0 and 1, "
              "and equals a count made token by token", 0.02 < use2[0] < 0.98 and abs(use2[0] - _slow_use(gm, tk)) < 1e-6))
    # a short gated run through the shared loop, with resume
    ab = bl.make_args(d=32, heads=2, head_dim=16, layers=LAYERS, log_every=1000, eval_every=2, warmup=2)
    d = tempfile.mkdtemp(prefix="place_")
    out = os.path.join(d, "place.json")
    n1 = train_gate(ab, tk, None, 32, [0], out, d, "cpu", 8, 4, quiet=True)
    r = json.load(open(out))["runs"][gate_key(32, 0)]
    n2 = train_gate(ab, tk, None, 32, [0], out, d, "cpu", 8, 4, quiet=True)
    c.append((f"a gated four-layer run records gamma {r['gamma']}, four per-layer shares and a late average; a second call trains nothing ({n1}, {n2})",
              r["gamma"] == GAMMA and len(r["layer_use"]) == LAYERS and r["late_E"] is not None and r["layer_orders"] == [2] * LAYERS
              and n1 == 1 and n2 == 0))
    # summary end to end on made-up results
    mk = lambda s, es: {D.run_key(s, 1, sd): dict(shape=list(s), seed=sd, late_E=e, minutes=1.0) for sd, e in zip(SEEDS, es)}   # noqa: E731
    depth = {"runs": {**mk(D.ONE, [0.67, 0.74, 0.75, 0.79, 0.89]), **mk(D.TWO, [0.73, 0.87, 0.89, 0.90, 0.90])}}
    res = {"runs": {}}
    for s, e in zip(PLACEMENTS, (0.88, 0.76, 0.75, 0.74)):
        res["runs"].update(mk(s, [e - 0.02, e - 0.01, e, e + 0.01, e + 0.02]))
    part = summary(res, depth)
    for sd, u in zip(SEEDS, first):
        res["runs"][gate_key(1, sd)] = dict(kind="gate", seed=sd, late_E=0.88, order=1.25, layer_use=u, minutes=1.0)
    full = summary(res, depth)
    c.append(("summary: part 1 read once the placements are complete, part 2 only with five gated runs",
              "PART 1: FIRST LAYER ONLY" in part and "PART 2: INCOMPLETE" in part
              and "PART 2: GATE PREDICTS " in full and "selected layer(s) [1]" in full))
    return c


@torch.no_grad()
def _slow_use(model, task):
    """Layer 1's share counted example by example (for the self-test)."""
    brs, hit, cnt = bg.branches(model), 0, 0
    for b in task.eval_batches():
        for r in range(b.x.shape[0]):
            T = int((b.kinds[r] >= 0).sum())
            model(b.x[r:r + 1, :T])
            hit += int((brs[0].last_n[0, :T] >= 2).sum())
            cnt += T
    return hit / cnt


MUTANTS = ["use_counts_padding", "use_layers_reversed", "no_tolerance", "first_is_last", "no_accuracy_check",
           "extra_layers_ignored", "no_resume"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<22} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nexp_boxes_place self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="150 steps of each placement and of the gated model")
    ap.add_argument("--steps", type=int, default=eo.STEPS)
    ap.add_argument("--batch_size", type=int, default=64)
    ap.add_argument("--boxes_dir", default=os.path.join(REPO, "boxes_data"))
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--save_dir", default=os.path.join(REPO, "checkpoints", "boxes_place"))
    ap.add_argument("--device", default=bl.DEVICE)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.summary:
        print(summary(bl.load_results(a.out)))
        return
    if not selftest():
        sys.exit("self-test fails; refusing to train")
    if not os.path.exists(DEPTH_JSON):
        sys.exit("results/boxes_depth.json (stage A) must be in place")
    base = bl.make_args(models="delta", layers=LAYERS, steps=a.steps, batch_size=a.batch_size, boxes_dir=a.boxes_dir,
                        out=a.out, device=a.device, quick_n=eo.QUICK_N)
    task = bl.BoxesTask(base.boxes_dir, None, base.max_train_ops, base.train_n, base.eval_per_bucket)
    dtask = bg.dev_task(task, base.boxes_dir)
    ref = bl.n_params(bg.build_model(task.vocab_size, base, D.mode_of(D.ONE), D.WIDTH_ONE))
    widths = {s: D.width_of(task.vocab_size, base, s) for s in PLACEMENTS}
    wg = bg.matched_d_ff(task.vocab_size, base, "learned", ref)
    sizes = {str(list(s)): bl.n_params(bg.build_model(task.vocab_size, base, D.mode_of(s), widths[s])) for s in PLACEMENTS}
    sizes["gated"] = bl.n_params(bg.build_model(task.vocab_size, base, "learned", wg))
    for k, n in sizes.items():
        print(f"    {k}: {n:,} parameters (reference {ref:,}); MLP width {wg if k == 'gated' else widths[PLACEMENTS[0]]}", flush=True)
        if abs(n - ref) / ref >= 0.002:
            sys.exit("a model is not within 0.2% of the reference parameter count; stopping")
    if a.smoke:
        out = a.out.replace(".json", "_smoke.json")
        if os.path.exists(out):
            os.remove(out)
        sm = bl.make_args(models="delta", layers=LAYERS, steps=150, batch_size=a.batch_size, boxes_dir=a.boxes_dir,
                          device=a.device, quick_n=64, eval_every=30, log_every=50)
        sd = os.path.join(tempfile.mkdtemp(prefix="place_smoke_"))
        D.train(sm, task, dtask, [(s, widths[s], 0) for s in PLACEMENTS], out, None, a.device, 150, a.batch_size)
        train_gate(sm, task, dtask, wg, [0], out, sd, a.device, 150, a.batch_size)
        rs = json.load(open(out))["runs"]
        bad = [k for k, r in rs.items() if r["diverged"] or r["late_E"] is None]
        g = rs.get(gate_key(wg, 0), {})
        ok = len(rs) == LAYERS + 1 and not bad and len(g.get("layer_use", [])) == LAYERS
        print(f"\nSMOKE {'OK' if ok else 'FAILED'}: {len(rs)} model(s) trained 150 steps on {a.device}"
              f"{'' if not bad else '; problems: ' + str(bad)}; gate shares {[round(u, 3) for u in g.get('layer_use', [])]}. "
              f"Expected full run: about 13 h for the placements and about 6 h for the gated runs.")
        return
    n = 0
    for seed in SEEDS:                                    # seeds outermost; the gated run of a seed follows its placements
        n += D.train(base, task, dtask, [(s, widths[s], seed) for s in PLACEMENTS], a.out, a.save_dir, a.device, a.steps, a.batch_size)
        n += train_gate(base, task, dtask, wg, [seed], a.out, a.save_dir, a.device, a.steps, a.batch_size)
    s = summary(bl.load_results(a.out))
    print(f"\ntrained {n} run(s)\n\n{s}")
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
