"""Boxes at four layers: (A) does a trained [2,2,2,2] model already show where the second factor is
needed, without the gate?  (B) how much faster is [2,1,1,1] than [2,2,2,2], measured?

No training. Uses the checkpoints saved by exp_boxes_depth.py and exp_boxes_place.py.

Why (PLAN.md, stage B result, 15 November). The gate found, in one run and in 5/5 runs, that only
layer 1 needs the second factor, and [2,1,1,1] matched [2,2,2,2]. Two things are missing before that
can be claimed:

  A  A baseline the gate has not faced: train the full [2,2,2,2] model once, then switch off the
     second factor in one layer at a time and see which layer the model relies on. If this alone
     points to layer 1, the gate's advantage over "train full, then ablate" is at most cost (and one
     [2,2,2,2] run, 65 min, costs about one gated run, 66 min). A second, cheaper reading: the mean
     strength (beta) of the second factor in each layer.
  B  The factor counts (5 micro-steps per token against 8) are not a speedup. [2,1,1,1] is timed
     against [2,2,2,2] with the protocol of the two-layer timing (work/time_boxes_orders.py,
     24 October): same batches, 3 warm-up passes, 30 rounds in a seeded random order, per-round
     ratio, bootstrap 95% interval of the median ratio. [1,1,1,1] and the gated model are reported
     as references; the gated model computes every factor and is expected to be no faster.

Part A, per saved [2,2,2,2] model (seeds 0-4), on the full test evaluation sets (the sets the late
averages come from; final checkpoint) and on the validation sets:
  E with every factor on, and E with the second factor of layer j switched off (j = 1..4), giving
  the drop in E for each layer; and the mean beta of the second factor in each layer.
Switching a factor off sets its strength to zero, which is exactly the identity; the self-test shows
the result equals a model built with one factor in that layer and the remaining weights copied.

Readings, registered in PLAN.md before running (coded below):
  A  POINTS TO LAYER 1            layer 1's drop is the largest in at least 4 of 5 models, its median
                                  drop is at least 0.03, and every other layer's median drop is below 0.03
     LAYER 1, OTHERS ALSO USED    the first two conditions hold, but another layer's median drop is 0.03 or more
     DOES NOT POINT TO LAYER 1    otherwise
     Strength: STRENGTH POINTS TO LAYER 1 if the second factor's mean beta is largest in layer 1 in
     at least 4 of 5 models; otherwise NOT.
  B  per workload, as on two layers: MEASURED SAVING if the 95% interval of time([2,1,1,1]) /
     time([2,2,2,2]) lies entirely below 0.95, else NO CLAIM.

    python work/depth_ablate_time.py --selftest
    python -u work/depth_ablate_time.py > results/boxes_depth_ablate_time.log 2>&1
    (the GPU must be idle; the script refuses to start while a training script is running)
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl           # noqa: E402
import exp_boxes_depth as D      # noqa: E402
import exp_boxes_gate as bg      # noqa: E402
import exp_boxes_order as eo     # noqa: E402
import time_boxes_orders as tb   # noqa: E402   (workloads, rounds, ratios, bootstrap: the 24 October protocol)

import torch                     # noqa: E402
import torch.nn.functional as F  # noqa: E402

MUTANT = None                                        # set only by the self-test
LAYERS = D.LAYERS
SEEDS = D.SEEDS
TOL = 0.03
MAJORITY = 4
SLICED = ("k.weight", "v.weight", "b.weight", "ck.conv.weight", "cv.conv.weight")
CK = {"2222": ("boxes_depth", "depth2222_dff455_seed{s}.pt"), "1111": ("boxes_depth", "depth1111_dff589_seed{s}.pt"),
      "2111": ("boxes_place", "depth2111_dff556_seed{s}.pt"), "gated": ("boxes_place", "place_gate_g0.006_seed{s}.pt")}
OUT = os.path.join(REPO, "results", "boxes_depth_ablate_time.json")

# ----------------------------------------------------------------------------- loading


def load(name, seed, vocab, base, ckpt_root, device="cpu"):
    """A saved four-layer model; refused if its layer orders, width or build differ from what the name says."""
    sub, pat = CK[name]
    path = os.path.join(ckpt_root, sub, pat.format(s=seed))
    ck = torch.load(path, map_location="cpu")
    build = {k: getattr(base, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")}
    if ck.get("build") != build or ck.get("vocab_size") != vocab:
        raise ValueError(f"{path}: built as {ck.get('build')} / vocab {ck.get('vocab_size')}, expected {build} / {vocab}")
    if name == "gated":
        m = bg.build_model(vocab, base, "learned", ck["d_ff"])
    else:
        shape = tuple(int(c) for c in name)
        if tuple(ck.get("layer_orders", ())) != shape:
            raise ValueError(f"{path}: layer orders {ck.get('layer_orders')}, expected {list(shape)}")
        m = bg.build_model(vocab, base, D.mode_of(shape), ck["d_ff"])
    m.load_state_dict(ck["state_dict"], strict=True)
    return m.to(device), path, ck["d_ff"]

# ----------------------------------------------------------------------------- ablation


def set_ablation(model, layer):
    """Switch off the second factor in `layer` (0-based); None restores every factor."""
    for i, br in enumerate(bg.branches(model)):
        if "gates_for" in br.__dict__:
            del br.gates_for
        target = (layer + 1) % LAYERS if MUTANT == "ablate_next_layer" and layer is not None else layer
        if target is not None and i == target:
            def gates_for(x, br=br):
                g = x.new_ones(x.shape[0], x.shape[1], br.base.n_h)
                g[..., (0 if MUTANT == "ablate_first_factor" else 1):] = 0.0
                if MUTANT == "ablate_first_factor":
                    g[..., 1:] = 1.0
                br.last_n = g.sum(-1)
                return g
            br.gates_for = gates_for


def score(model, task, device):
    """E (mean exact match on 3, 4 and 5+ operations) on the task's full evaluation sets."""
    acc, _, _, _ = bg.evaluate(model, task, "open", device)
    return eo.extrap_score(acc)


@torch.no_grad()
def second_strength(model, task, device):
    """Mean beta of the second factor in each layer, over real tokens and heads."""
    model.eval()
    brs = bg.branches(model)
    acc, cnt = torch.zeros(len(brs)), 0
    store = {}
    hooks = [br.base.b.register_forward_hook(lambda mod, inp, out, i=i: store.__setitem__(i, out)) for i, br in enumerate(brs)]
    try:
        for b in task.eval_batches():
            model(b.x.to(device))
            valid = b.kinds >= 0
            for i, br in enumerate(brs):
                B, T, _ = store[i].shape
                beta = 2 * torch.sigmoid(store[i].float().cpu()).reshape(B, T, br.base.n_h, br.base.H)
                f = 0 if MUTANT == "strength_first_factor" else 1
                acc[i] += beta[..., f, :].mean(-1)[valid].sum()
            cnt += int(valid.sum())
    finally:
        for h in hooks:
            h.remove()
    model.train()
    return (acc / cnt).tolist()


def read_ablation(drops, strengths):
    """drops: per model, [drop for layer 1..L]; strengths: per model, [mean beta of factor 2 per layer]."""
    L = len(drops[0])
    med = [statistics.median(d[j] for d in drops) for j in range(L)]
    largest1 = sum(max(range(L), key=lambda j: d[j]) == 0 for d in drops)
    others_used = [j + 1 for j in range(1, L) if med[j] >= TOL]
    if largest1 >= MAJORITY and med[0] >= (0.0 if MUTANT == "no_size_check" else TOL):
        v = "POINTS TO LAYER 1" if not others_used else "LAYER 1, OTHERS ALSO USED"
    else:
        v = "DOES NOT POINT TO LAYER 1"
    s1 = sum(max(range(L), key=lambda j: s[j]) == 0 for s in strengths)
    vs = "STRENGTH POINTS TO LAYER 1" if s1 >= MAJORITY else "STRENGTH DOES NOT POINT TO LAYER 1"
    return v, med, largest1, others_used, vs, s1

# ----------------------------------------------------------------------------- timing


def gpu_busy():
    try:
        out = subprocess.run(["pgrep", "-f", "exp_gate_train.py|exp_boxes_|exp_mimic_|exp_med_"], capture_output=True, text=True)
        return bool(out.stdout.strip())
    except FileNotFoundError:
        return False


def ratio_2111(times):
    """Per-round time([2,1,1,1]) / time([2,2,2,2])."""
    a, b = ("2222", "2111") if MUTANT == "ratio_inverted" else ("2111", "2222")
    return tb.ratios(times, a, b)


def timing(models, wl, base, device, rounds, warmup):
    res = {}
    for w in tb.WORKLOADS:
        if w == "train64":
            passes = {}
            for n, m in models.items():
                mc = copy.deepcopy(m)
                passes[n] = tb.train_pass(mc, torch.optim.AdamW(mc.parameters(), lr=base.lr, betas=(0.9, 0.95), weight_decay=base.wd), wl[w])
        else:
            passes = {n: tb.infer_pass(m, wl[w]) for n, m in models.items()}
        times, orders = tb.run_rounds(passes, rounds=rounds, warmup=warmup, device=device)
        r = ratio_2111(times)
        ci = tb.boot_ci(r)
        entry = {"times": times, "round_orders": orders, "median_s": {n: statistics.median(v) for n, v in times.items()},
                 "ratio_2111_over_2222": {"median": statistics.median(r), "ci95": ci, "decision": tb.decide(ci)}}
        for other in ("1111", "gated"):
            if other in times:
                ro = tb.ratios(times, other, "2222")
                entry[f"ratio_{other}_over_2222"] = {"median": statistics.median(ro), "ci95": tb.boot_ci(ro)}
        res[w] = entry
    return res

# ----------------------------------------------------------------------------- self-test


def _cut_state(parent_sd, cut_model):
    """A one-factor-in-some-layers model's weights from a two-factor parent: factor 1's slices."""
    out = {}
    for key, ref in cut_model.state_dict().items():
        t = parent_sd[key]
        if t.shape == ref.shape:
            out[key] = t.clone()
        elif key.endswith(SLICED) and t.shape[0] == 2 * ref.shape[0]:
            out[key] = t[:ref.shape[0]].clone()
        else:
            raise ValueError(key)
    return out


def _checks():
    c = []
    small = bl.make_args(d=32, heads=2, head_dim=16, layers=LAYERS)
    tk = bg.FakeBoxes()
    torch.manual_seed(3)
    full = bg.build_model(tk.vocab_size, small, D.mode_of((2, 2, 2, 2)), 32)
    with torch.no_grad():                                      # make every second factor matter
        for br in bg.branches(full):
            br.base.b.weight.normal_(0, 1.0)
    full.eval()
    x = next(iter(tk.eval_batches())).x
    same = []
    for j in range(LAYERS):
        shape = tuple(1 if i == j else 2 for i in range(LAYERS))
        cut = bg.build_model(tk.vocab_size, small, D.mode_of(shape), 32)
        cut.load_state_dict(_cut_state(full.state_dict(), cut), strict=True)
        cut.eval()
        set_ablation(full, j)
        with torch.no_grad():
            ya, yc = full(x), cut(x)
        same.append(torch.allclose(ya, yc, atol=1e-5, rtol=1e-4))
        ns = [int(br.last_n.min()) for br in bg.branches(full)]
        same.append(ns == [1 if i == j else 2 for i in range(LAYERS)])
    set_ablation(full, None)
    with torch.no_grad():
        y0 = full(x)
    differs = not torch.allclose(y0, ya, atol=1e-4)
    c.append(("switching off layer j's second factor = a model built with one factor in layer j (weights copied), "
              "for j = 1..4; switching back on restores the full model", all(same) and differs
              and [int(br.last_n.min()) for br in bg.branches(full)] == [2] * LAYERS))
    # strength: the mean beta of factor 2 in layer 1 set by hand
    with torch.no_grad():
        for i, br in enumerate(bg.branches(full)):
            br.base.b.weight.zero_()
            H = br.base.H
            if br.base.b.bias is not None:
                br.base.b.bias.zero_()
    # with zero weights beta = 1 everywhere; give layer 1's factor 2 a bias-free shift through the conv-free path
    with torch.no_grad():
        br0 = bg.branches(full)[0]
        w = br0.base.b.weight
        H = br0.base.H
        w[H:2 * H].zero_()
    st = second_strength(full, tk, "cpu")
    c.append((f"strength: with all strengths at beta 1 every layer reads 1.0 ({[round(s, 3) for s in st]})",
              all(abs(s - 1.0) < 1e-6 for s in st)))
    with torch.no_grad():
        bg.branches(full)[2].base.b.weight[H:2 * H].fill_(0.0)
        bg.branches(full)[2].base.b.weight[H:2 * H, 0] = 50.0         # layer 3, factor 2: beta near 2 where x0 > 0
        bg.branches(full)[1].base.b.weight[0:H, 0] = 50.0             # layer 2, factor 1 only: must not count
    st2 = second_strength(full, tk, "cpu")
    c.append((f"strength reads the SECOND factor of each layer: layer 3 moves, layer 2's first factor does not count ({[round(s, 3) for s in st2]})",
              abs(st2[2] - 1.0) > 0.05 and abs(st2[1] - 1.0) < 1e-6 and abs(st2[0] - 1.0) < 1e-6))
    # readings on hand-made drops
    clean = [[0.12, 0.01, 0.0, 0.01]] * 4 + [[0.02, 0.05, 0.0, 0.0]]
    shared = [[0.12, 0.06, 0.01, 0.0]] * 5
    elsewhere = [[0.01, 0.10, 0.02, 0.0]] * 5
    small_ = [[0.02, 0.01, 0.0, 0.0]] * 5
    s_first = [[1.4, 1.0, 0.9, 0.8]] * 5
    s_other = [[0.9, 1.4, 1.0, 0.8]] * 5
    r1, r2, r3, r4 = (read_ablation(d, s_first) for d in (clean, shared, elsewhere, small_))
    c.append(("ablation readings: clean -> POINTS TO LAYER 1 (4 of 5); another layer also needed -> OTHERS ALSO USED; "
              "elsewhere -> DOES NOT POINT; layer 1 largest but under 0.03 -> DOES NOT POINT",
              r1[0] == "POINTS TO LAYER 1" and r1[2] == 4 and r2[0] == "LAYER 1, OTHERS ALSO USED" and r2[3] == [2]
              and r3[0] == "DOES NOT POINT TO LAYER 1" and r4[0] == "DOES NOT POINT TO LAYER 1"))
    c.append(("strength reading: largest in layer 1 in 4 of 5 -> POINTS; otherwise NOT",
              read_ablation(clean, s_first)[4] == "STRENGTH POINTS TO LAYER 1" and read_ablation(clean, s_other)[4].startswith("STRENGTH DOES NOT")))
    # timing harness on CPU: ratio is [2,1,1,1] / [2,2,2,2]
    times = {"2111": [1.0, 1.1, 0.9], "2222": [2.0, 2.0, 2.0]}
    c.append(("timing ratio is time([2,1,1,1]) / time([2,2,2,2])", abs(statistics.median(ratio_2111(times)) - 0.5) < 1e-9))
    # loading refuses a checkpoint whose layer orders do not match its name
    d = tempfile.mkdtemp(prefix="abl_")
    os.makedirs(os.path.join(d, "boxes_depth"))
    torch.save({"state_dict": full.state_dict(), "build": {k: getattr(small, k) for k in ("d", "layers", "heads", "head_dim", "chunk", "conv_k")},
                "vocab_size": tk.vocab_size, "layer_orders": [2, 2, 2, 2], "d_ff": 32},
               os.path.join(d, "boxes_depth", "depth1111_dff589_seed0.pt"))
    try:
        load("1111", 0, tk.vocab_size, small, d)
        refused = False
    except ValueError:
        refused = True
    c.append(("a checkpoint whose layer orders differ from its name is refused", refused))
    return c


MUTANTS = ["ablate_next_layer", "ablate_first_factor", "strength_first_factor", "no_size_check", "ratio_inverted"]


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
    print(f"\ndepth_ablate_time self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--part", choices=["all", "ablate", "time"], default="all")
    ap.add_argument("--ckpt_root", default=os.path.join(REPO, "checkpoints"))
    ap.add_argument("--boxes_dir", default=os.path.join(REPO, "boxes_data"))
    ap.add_argument("--rounds", type=int, default=tb.ROUNDS)
    ap.add_argument("--warmup", type=int, default=tb.WARMUP)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not selftest():
        sys.exit("self-test fails; refusing to run")
    if gpu_busy() and not a.force:
        sys.exit("a training script is running: wait for it to finish")
    dev = a.device
    base = bl.make_args(models="delta", layers=LAYERS, boxes_dir=a.boxes_dir, device=dev)
    task = bl.BoxesTask(base.boxes_dir, None, base.max_train_ops, base.train_n, base.eval_per_bucket)
    dtask = bg.dev_task(task, base.boxes_dir)
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    lines = []
    if a.part in ("all", "ablate"):
        rows = []
        for s in SEEDS:
            m, path, _ = load("2222", s, task.vocab_size, base, a.ckpt_root, dev)
            set_ablation(m, None)
            e0, d0 = score(m, task, dev), score(m, dtask, dev)
            es, ds = [], []
            for j in range(LAYERS):
                set_ablation(m, j)
                es.append(score(m, task, dev)); ds.append(score(m, dtask, dev))
            set_ablation(m, None)
            st = second_strength(m, dtask, dev)
            row = {"seed": s, "checkpoint": path, "E_full": e0, "E_ablated": es, "drop": [e0 - e for e in es],
                   "dev_full": d0, "dev_ablated": ds, "dev_drop": [d0 - e for e in ds], "strength2": st}
            rows.append(row)
            print(f"  [2,2,2,2] seed {s}: E {e0:.3f}; second factor off in layer 1..4 -> {[round(e, 3) for e in es]} "
                  f"(drops {[round(e0 - e, 3) for e in es]}); mean beta of factor 2 {[round(x, 3) for x in st]}", flush=True)
        v, med, l1, others, vs, s1 = read_ablation([r["drop"] for r in rows], [r["strength2"] for r in rows])
        dv = read_ablation([r["dev_drop"] for r in rows], [r["strength2"] for r in rows])
        res["ablation"] = {"rows": rows, "verdict": v, "median_drop": med, "layer1_largest": l1, "others_used": others,
                           "strength_verdict": vs, "strength_layer1_largest": s1, "dev_verdict": dv[0], "dev_median_drop": dv[1]}
        lines += [f"PART A: {v}   (median drop by layer {[round(x, 3) for x in med]}; layer 1 largest in {l1}/5; "
                  f"other layers with median drop >= {TOL}: {others or 'none'})",
                  f"        validation split: {dv[0]} (median drops {[round(x, 3) for x in dv[1]]})",
                  f"        {vs} (layer 1's second factor strongest in {s1}/5)"]
    if a.part in ("all", "time"):
        wl_cpu = tb.make_workloads(task)
        wl = {k: tb.to_dev(v, dev) for k, v in wl_cpu.items()}
        models, info = {}, {}
        for name in ("2222", "2111", "1111", "gated"):
            m, path, dff = load(name, 0, task.vocab_size, base, a.ckpt_root, dev)
            models[name] = m
            info[name] = {"checkpoint": path, "d_ff": dff, "params": bl.n_params(m), "acc_on_infer64": tb.accuracy(m, wl["infer64"], len(task.group_names))}
            print(f"  {name}: d_ff {dff}, {info[name]['params']:,} parameters, exact match on the timed batches {info[name]['acc_on_infer64']:.3f}", flush=True)
        t = timing(models, wl, base, dev, a.rounds, a.warmup)
        res["timing"] = {"device": torch.cuda.get_device_name(0) if str(dev).startswith("cuda") else "cpu", "torch": torch.__version__,
                         "rounds": a.rounds, "models": info, "fingerprints": {k: tb.fingerprint(v) for k, v in wl_cpu.items()}, "workloads": t}
        per = {"infer64": len(wl["infer64"]), "infer1": len(wl["infer1"]), "train64": len(wl["train64"])}
        for w, e in t.items():
            r = e["ratio_2111_over_2222"]
            ms = "  ".join(f"{n} {1000 * s / per[w]:.2f}" for n, s in e["median_s"].items())
            extra = "  ".join(f"{o}/2222 {e[f'ratio_{o}_over_2222']['median']:.3f}" for o in ("1111", "gated") if f"ratio_{o}_over_2222" in e)
            lines.append(f"PART B {w}: ms per {'example' if w == 'infer1' else 'batch'} {ms};  [2,1,1,1]/[2,2,2,2] median "
                         f"{r['median']:.3f} (95% {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}) -> {r['decision']};  {extra}")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    s = "\n".join(lines)
    print("\n" + s)
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
