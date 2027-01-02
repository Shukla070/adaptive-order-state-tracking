"""Switching factors off in trained models, no training: (1) Boxes at four layers, can a trained
[2,2,2,2] be cut to [2,1,1,1] as it stands?  (2) MIMIC-IV at two layers, which layer of a trained
fixed-order model needs its extra factors?

Why (PLAN.md, ablation result of 15 November). On Boxes, switching off the second factor of one layer
at a time in a trained [2,2,2,2] showed that only layer 1 relies on it (drop 0.67-0.92 in layer 1,
at most 0.013 elsewhere, 5/5 models). Two things follow and neither is tested:

  boxes  The layers were switched off one at a time. If layers 2, 3 and 4 can be switched off
         TOGETHER at no cost, the trained [2,2,2,2] already contains a working [2,1,1,1] and no
         second training run is needed to get it.
  mimic  Whether "the first layer needs the factors" holds on a second task is the open question.
         The 5 fixed-2 and 5 fixed-3 MIMIC models are saved, so the same switch-off can be read on
         them at once; the trained comparison ([2,1] against [1,2], about 14 h) is then a test of a
         prediction rather than a first look.

--task boxes, per saved [2,2,2,2] model (seeds 0-4), test and validation evaluation sets, final checkpoint:
  E in full; E with the second factor off in layers 2, 3 and 4 together (the registered reading);
  report only: the same with the FIRST factor off in layers 2-4 instead, the first factor off in one
  layer at a time, and the trained [2,1,1,1] models on the same sets.
  Reading: CUT KEEPS ACCURACY if the drop is below 0.03 in at least 4 of 5 models and its median is
  below 0.03; CUT LOSES ACCURACY otherwise.

--task mimic, per saved fixed-2 and fixed-3 model, on the fresh validation examples of the re-score of
12 November (none in any training-time evaluation set; the same sample), split once into two halves:
  for each layer and each smaller number of factors, every choice of which factors to keep is scored
  on the SELECT half; the best choice is then scored on the REPORT half, and the drop is
  E(full, report half) - E(that choice, report half). Choosing and reporting on different examples
  keeps "best of several" from flattering the result.
  Reading, on the fixed-2 models (layer reduced to one factor): FIRST LAYER if layer 1's median drop is
  0.03 or more, layer 2's is below 0.03, and layer 1's drop is the larger in at least 4 of 5 models;
  SECOND LAYER the mirror image; BOTH LAYERS if both medians are 0.03 or more; NEITHER LAYER if both
  are below; UNCLEAR otherwise. The fixed-3 models are reported beside it, not read.
  Check: each model's E on the two halves together must equal the E stored by the re-score.

Switching a factor off sets its strength to zero, which is exactly the identity; the self-test shows
the result equals a model built without that factor and the remaining weights copied.

Data use (MIMIC): reads dev.jsonl and the saved models on this machine only; writes counts and
fractions, never example text. Refuses a data folder inside the repository.

    python work/factor_ablation.py --selftest
    python -u work/factor_ablation.py --task boxes > results/boxes_cut_joint.log 2>&1
    python work/factor_ablation.py --task mimic --data_dir ~/mimic_task/v1 --limit_models 1 --out results/mimic_ablation_smoke.json   # smoke
    nohup python -u work/factor_ablation.py --task mimic --data_dir ~/mimic_task/v1 > results/mimic_ablation.log 2>&1 &
"""

from __future__ import annotations

import argparse
import collections
import glob
import itertools
import json
import os
import random
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl             # noqa: E402
import depth_ablate_time as A      # noqa: E402
import exp_boxes_depth as D        # noqa: E402
import exp_boxes_gate as bg        # noqa: E402
import exp_mimic_order as emo      # noqa: E402
import mimic_lib as mlb            # noqa: E402
import mimic_screen as m1          # noqa: E402
import rescore_mimic_full as R     # noqa: E402
import score_med_drugs as smd      # noqa: E402

import torch                       # noqa: E402

MUTANT = None                      # set only by the self-test
TOL = 0.03
MAJORITY = 4
SPLIT_SEED = 20261115
MATCH_TOL = 0.002
SLICED = ("k.weight", "v.weight", "b.weight", "ck.conv.weight", "cv.conv.weight")
OUT_BOXES = os.path.join(REPO, "results", "boxes_cut_joint.json")
OUT_MIMIC = os.path.join(REPO, "results", "mimic_ablation.json")
RESCORE_JSON = os.path.join(REPO, "results", "mimic_rescore.json")

# ----------------------------------------------------------------------------- switching factors off


def wrap(model):
    """Give every layer a gated branch (it reuses the layer's own weights; with every factor on the
    output is unchanged), so that factors can be switched off."""
    for blk in model.blocks:
        if not isinstance(blk.mix.delta, bg.GatedBranch):
            blk.mix.delta = bg.GatedBranch(blk.mix.delta, "open", 0)
    return model


def set_mask(model, keep):
    """keep: {layer (0-based): factors to keep (0-based)}; a layer not named keeps every factor.
    None or {} restores the full model."""
    brs = bg.branches(model)
    for br in brs:
        if "gates_for" in br.__dict__:
            del br.gates_for
    for layer, idx in (keep or {}).items():
        br = brs[(layer + 1) % len(brs) if MUTANT == "mask_next_layer" else layer]
        idx = tuple(sorted(idx))
        if not idx or idx[0] < 0 or idx[-1] >= br.base.n_h or len(set(idx)) != len(idx):
            raise ValueError(f"layer {layer}: cannot keep factors {idx} of {br.base.n_h}")
        if MUTANT == "mask_complement":
            idx = tuple(f for f in range(br.base.n_h) if f not in idx) or idx

        def gates_for(x, br=br, idx=idx):
            g = x.new_zeros(x.shape[0], x.shape[1], br.base.n_h)
            g[..., list(idx)] = 1.0
            br.last_n = g.sum(-1)
            return g
        br.gates_for = gates_for


def cut_state(parent_sd, cut_model, keep, parent_orders):
    """Weights for a model built with only the kept factors, taken from the full model (self-test only)."""
    out = {}
    for key, ref in cut_model.state_dict().items():
        t = parent_sd[key]
        layer = int(key.split(".")[1]) if key.startswith("blocks.") and ".mix.delta." in key else None
        if layer in keep and key.split(".mix.delta.")[1].replace("base.", "", 1) in SLICED:
            n = parent_orders[layer]
            t = t.reshape(n, t.shape[0] // n, *t.shape[1:])[list(keep[layer])].reshape(-1, *t.shape[1:])
        if t.shape != ref.shape:
            raise ValueError(key)
        out[key] = t.clone()
    return out

# ----------------------------------------------------------------------------- boxes


def joint_mask(layers, factor=0):
    """Layers 2..L keep one factor (0-based `factor`); layer 1 keeps both."""
    first = 0 if MUTANT == "joint_includes_layer1" else 1
    return {j: (factor,) for j in range(first, layers)}


def read_cut(drops):
    n_ok = sum(d < TOL for d in drops)
    med = statistics.median(drops)
    keeps = med < TOL and (n_ok >= MAJORITY or MUTANT == "cut_no_majority")
    return ("CUT KEEPS ACCURACY" if keeps else "CUT LOSES ACCURACY"), med, n_ok


def boxes_part(a):
    dev = a.device
    base = bl.make_args(models="delta", layers=D.LAYERS, boxes_dir=a.boxes_dir, device=dev)
    task = bl.BoxesTask(base.boxes_dir, None, base.max_train_ops, base.train_n, base.eval_per_bucket)
    dtask = bg.dev_task(task, base.boxes_dir)
    L = D.LAYERS
    configs = {"full": None, "cut": joint_mask(L, 0), "cut_first_off": joint_mask(L, 1)}
    for j in range(L):
        configs[f"first_off_layer{j + 1}"] = {j: (1,)}
    rows = []
    for s in D.SEEDS:
        m, path, _ = A.load("2222", s, task.vocab_size, base, a.ckpt_root, dev)
        row = {"seed": s, "checkpoint": path, "test": {}, "dev": {}}
        for name, mask in configs.items():
            set_mask(m, mask)
            row["test"][name], row["dev"][name] = A.score(m, task, dev), A.score(m, dtask, dev)
            if name == "cut":
                row["factors_per_layer_cut"] = [float(br.last_n.float().mean()) for br in bg.branches(m)]
        set_mask(m, None)
        t, _, _ = A.load("2111", s, task.vocab_size, base, a.ckpt_root, dev)
        row["trained_2111"] = {"test": A.score(t, task, dev), "dev": A.score(t, dtask, dev)}
        rows.append(row)
        f = row["test"]
        print(f"  [2,2,2,2] seed {s}: E {f['full']:.3f}; second factor off in layers 2-4 together {f['cut']:.3f} "
              f"(drop {f['full'] - f['cut']:+.3f}; factors per layer {[round(x, 2) for x in row['factors_per_layer_cut']]}); "
              f"first factor off in layers 2-4 {f['cut_first_off']:.3f}; first factor off in layer 1..4 alone "
              f"{[round(f[f'first_off_layer{j + 1}'], 3) for j in range(L)]}; trained [2,1,1,1] {row['trained_2111']['test']:.3f}", flush=True)
    res = {"rows": rows}
    lines = []
    for split in ("test", "dev"):
        drops = [r[split]["full"] - r[split]["cut"] for r in rows]
        v, med, n_ok = read_cut(drops)
        res[f"{split}_verdict"] = {"verdict": v, "median_drop": med, "below_tol": n_ok, "drops": drops}
        label = "BOXES CUT" if split == "test" else "          validation split"
        lines.append(f"{label}: {v}   (drop with the second factor off in layers 2-4 together, sorted "
                     f"{sorted(round(d, 3) for d in drops)}; median {med:.3f}; below {TOL} in {n_ok}/5)")
    lines.append(f"  E, sorted: full [2,2,2,2] {sorted(round(r['test']['full'], 3) for r in rows)}; cut to [2,1,1,1] "
                 f"{sorted(round(r['test']['cut'], 3) for r in rows)}; trained [2,1,1,1] {sorted(round(r['trained_2111']['test'], 3) for r in rows)}")
    lines.append(f"  report only: FIRST factor off in layers 2-4 together, drop sorted "
                 f"{sorted(round(r['test']['full'] - r['test']['cut_first_off'], 3) for r in rows)}; first factor off in one layer, "
                 f"median drop by layer {[round(statistics.median(r['test']['full'] - r['test'][f'first_off_layer{j + 1}'] for r in rows), 3) for j in range(L)]}")
    return res, lines

# ----------------------------------------------------------------------------- mimic


def split_fresh(rows, fresh, seed=SPLIT_SEED):
    """The fresh examples in two halves, half of each history length in each; the same on every call."""
    rng = random.Random(seed)
    by = collections.defaultdict(list)
    for i in fresh:
        by[rows[i]["n_updates"]].append(i)
    sel, rep = [], []
    for w in sorted(by):
        v = list(by[w])
        rng.shuffle(v)
        h = len(v) // 2
        sel += v[:h]
        rep += v if MUTANT == "split_overlap" else v[h:]
    return sorted(sel), sorted(rep)


def pick(cands):
    """The choice with the highest score on the select half; ties go to the lowest factor numbers."""
    return max(cands, key=lambda s: (cands[s], tuple(-x for x in s)))


def layer_need(ev, n, layers):
    """ev(mask, half) -> E. For each layer and each smaller number of factors m: choose the kept
    factors on the select half, report the drop on the report half.
    -> (per layer {m: {...}}, full E on each half, drop with every layer at its chosen single factor)"""
    full = {h: ev(None, h) for h in ("select", "report")}
    out, single = [], {}
    for j in range(layers):
        per = {}
        for m in range(1, n):
            half = "report" if MUTANT == "choose_on_report" else "select"
            cands = {sub: ev({j: sub}, half) for sub in itertools.combinations(range(n), m)}
            best = pick(cands)
            e_rep = ev({j: best}, "report")
            per[str(m)] = {"scores_choosing": {",".join(str(x + 1) for x in k): v for k, v in cands.items()},
                      "kept": [x + 1 for x in best], "E_report": e_rep, "drop": full["report"] - e_rep}
            if m == 1:
                single[j] = best
        out.append(per)
    joint = full["report"] - ev(single, "report") if n > 1 else 0.0
    return out, full, joint


def read_two(d1, d2):
    """d1, d2: per model, the drop when layer 1 / layer 2 is reduced to one factor."""
    m1_, m2_ = statistics.median(d1), statistics.median(d2)
    first = sum(x > y for x, y in zip(d1, d2))
    second = sum(y > x for x, y in zip(d1, d2))
    size = 0.0 if MUTANT == "no_size_check" else TOL
    if m1_ >= size and m2_ < TOL:
        v = "FIRST LAYER" if first >= MAJORITY else "UNCLEAR"
    elif m2_ >= size and m1_ < TOL:
        v = "SECOND LAYER" if second >= MAJORITY else "UNCLEAR"
    elif m1_ >= TOL and m2_ >= TOL:
        v = "BOTH LAYERS"
    else:
        v = "NEITHER LAYER"
    return v, m1_, m2_, first


def E_counts(rows, ok):
    t = R.tally(rows, ok)
    return R.E_of(t), {g: list(t[g]) for g in mlb.W_GROUPS if g in t}


def mimic_model(model, task, rows, sel, rep, bs, device):
    """One saved model -> its record. Scores are cached by (mask, half)."""
    wrap(model)
    brs = bg.branches(model)
    n, layers = brs[0].base.n_h, len(brs)
    idx = {"select": sel, "report": sel if MUTANT == "report_on_select" else rep}
    counts = {}

    def ev(mask, half):
        set_mask(model, mask)
        ok, _ = R.score_rows(model, task, rows, idx[half], bs, device)
        e, c = E_counts(rows, ok)
        if mask is None:
            counts[half] = c
        return e
    per, full, joint = layer_need(ev, n, layers)
    set_mask(model, None)
    both = {g: [counts["select"][g][0] + counts["report"][g][0], counts["select"][g][1] + counts["report"][g][1]] for g in counts["select"]}
    e_all = sum(both[g][0] / both[g][1] for g in mlb.EXTRAP) / len(mlb.EXTRAP)
    return {"n_h": n, "layers": per, "E_full": full, "E_full_all": e_all, "counts_full": counts, "joint_single_drop": joint}


def mimic_summary(res):
    runs = res["runs"]
    lines = [f"MIMIC switch-off on saved models: {len(runs)} models; {res['meta']['n_select']} examples to choose, "
             f"{res['meta']['n_report']} to report, none in any training-time evaluation set."]
    bad = [k for k, r in runs.items() if r["match"] == "MISMATCH"]
    none = [k for k, r in runs.items() if r["match"] == "NO RECORD"]
    if bad:
        lines.append(f"  WARNING: {len(bad)} model(s) do not reproduce the E stored by the re-score: {', '.join(sorted(bad))}")
    if none:
        lines.append(f"  note: {len(none)} model(s) have no stored re-score E to check against (a different sample, or no re-score file)")
    if not bad and not none:
        lines.append(f"  every model's E on the two halves together equals the E stored by the re-score (within {MATCH_TOL})")
    for n in (2, 3):
        rs = [r for _, r in sorted(runs.items()) if r["n_h"] == n]
        if not rs:
            continue
        lines.append(f"  fixed {n} ({len(rs)} models; full E on the report half, sorted {sorted(round(r['E_full']['report'], 4) for r in rs)})")
        for m in range(n - 1, 0, -1):
            for j in range(len(rs[0]["layers"])):
                ds = [r["layers"][j][str(m)]["drop"] for r in rs]
                lines.append(f"    layer {j + 1} reduced to {m} factor{'s' if m > 1 else ''}: drop sorted {sorted(round(d, 4) for d in ds)}, median {statistics.median(ds):.4f}")
        lines.append(f"    both layers reduced to one factor: drop sorted {sorted(round(r['joint_single_drop'], 4) for r in rs)}")
        if len(rs[0]["layers"]) == 2:
            v, a1, a2, first = read_two([r["layers"][0]["1"]["drop"] for r in rs], [r["layers"][1]["1"]["drop"] for r in rs])
            tag = "MIMIC ABLATION" if n == 2 else "    report only, fixed 3"
            lines.append(f"{tag}: {v}   (to one factor: layer 1 median drop {a1:.4f}, layer 2 {a2:.4f}; layer 1 larger in {first}/{len(rs)})")
    return "\n".join(lines)


def mimic_part(a):
    if not m1.data_dir_ok(a.data_dir):
        sys.exit("the MIMIC data folder is inside the repository: refusing (data use agreement)")
    paths = sorted(glob.glob(os.path.join(a.models_dir or os.path.join(a.data_dir, "models"), "*.pt")))
    rows = [json.loads(l) for l in open(os.path.join(a.data_dir, "dev.jsonl"))]
    sets = R.eval_plan(rows, per_group=a.eval_per_group)
    fresh = R.fresh_sample(rows, sets, a.per_w)
    sel, rep = split_fresh(rows, fresh)
    meta = dict(per_w=a.per_w, n_fresh=len(fresh), n_select=len(sel), n_report=len(rep), n_dev=len(rows),
                sample_seed=R.SAMPLE_SEED, split_seed=SPLIT_SEED)
    print(f"dev rows {len(rows)}; fresh sample {len(fresh)}: {len(sel)} to choose, {len(rep)} to report", flush=True)
    res = {"runs": {}, "meta": meta}
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if old.get("meta") == meta:
            res["runs"] = old["runs"]
    old_r = json.load(open(a.rescore_json)) if os.path.exists(a.rescore_json) else {"runs": {}, "meta": {}}
    stored = old_r["runs"]
    stored_ok = bool(stored) and all(old_r["meta"].get(k) == meta[k] for k in ("per_w", "n_fresh", "sample_seed", "n_dev"))
    task, done = None, 0
    for p in paths:
        ck = torch.load(p, map_location="cpu")
        if ck.get("kind") != "fixed" or ck.get("n_h") not in (2, 3) or "vocab" not in ck:
            continue
        if a.limit_models and done >= a.limit_models:
            break
        done += 1
        key = R.model_key(ck)
        if key in res["runs"]:
            print(f"  already done: {key}", flush=True); continue
        if task is None or task.vocab != ck["vocab"]:
            task = mlb.MimicTask(a.data_dir, "dev", eval_per_group=10, vocab=ck["vocab"])
        t0 = time.time()
        model, _ = smd.load_any(p, task, a.device)
        r = mimic_model(model, task, rows, sel, rep, a.bs, a.device)
        rec = stored.get(key, {}).get("E") if stored_ok else None
        r.update(seed=ck["seed"], checkpoint=os.path.basename(p), E_rescore=rec, minutes=(time.time() - t0) / 60,
                 match="NO RECORD" if rec is None else ("MATCH" if abs(rec - r["E_full_all"]) <= MATCH_TOL else "MISMATCH"))
        res["runs"][key] = r
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
        one = "  ".join(f"layer {j + 1} to 1: {r['layers'][j]['1']['drop']:+.4f} (kept factor {r['layers'][j]['1']['kept'][0]})" for j in range(len(r["layers"])))
        print(f"  {key:<24} E {r['E_full_all']:.4f} (re-score {rec if rec is None else round(rec, 4)}: {r['match']})   {one}   ({r['minutes']:.1f} min)", flush=True)
        del model
    if not res["runs"]:
        sys.exit("no fixed-2 or fixed-3 MIMIC model found; give --models_dir")
    return res, mimic_summary(res).split("\n")

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    # 1. boxes builder, two factors, four layers: a mask equals a model built without the factor
    small = bl.make_args(d=32, heads=2, head_dim=16, layers=D.LAYERS)
    tk = bg.FakeBoxes()
    torch.manual_seed(3)
    full = bg.build_model(tk.vocab_size, small, D.mode_of((2, 2, 2, 2)), 32)
    with torch.no_grad():
        for br in bg.branches(full):
            br.base.b.weight.normal_(0, 1.0)
    full.eval()
    x = next(iter(tk.eval_batches())).x
    with torch.no_grad():
        y_full = full(x)
    same = []
    cases = [({1: (0,), 2: (0,), 3: (0,)}, (2, 1, 1, 1)), ({1: (1,), 2: (1,), 3: (1,)}, (2, 1, 1, 1)), ({0: (1,)}, (1, 2, 2, 2)), ({2: (0,)}, (2, 2, 1, 2))]
    for keep, shape in cases:
        cut = bg.build_model(tk.vocab_size, small, D.mode_of(shape), 32)
        cut.load_state_dict(cut_state(full.state_dict(), cut, keep, [2] * D.LAYERS), strict=True)
        cut.eval()
        set_mask(full, keep)
        with torch.no_grad():
            ya, yc = full(x), cut(x)
        same.append(torch.allclose(ya, yc, atol=1e-5, rtol=1e-4) and not torch.allclose(ya, y_full, atol=1e-4))
        same.append([int(br.last_n.min()) for br in bg.branches(full)] == list(shape))
    set_mask(full, None)
    with torch.no_grad():
        back = torch.equal(full(x), y_full)
    c.append(("boxes: factors switched off (layers 2-4 together, either factor; one layer alone) = a model built without "
              "them, weights copied; restoring gives the full model exactly", all(same) and back))
    jm = joint_mask(D.LAYERS)
    set_mask(full, jm)
    with torch.no_grad():
        full(x)
    c.append((f"the cut switches off the second factor in layers 2, 3 and 4 and leaves layer 1 whole ({sorted(jm)})",
              [int(br.last_n.min()) for br in bg.branches(full)] == [2, 1, 1, 1]))
    set_mask(full, None)
    r_ok, r_one, r_bad = read_cut([0.0, 0.01, -0.01, 0.02, 0.2]), read_cut([0.0, 0.01, 0.02, 0.2, 0.2]), read_cut([0.1] * 5)
    c.append(("cut reading: 4 of 5 below 0.03 -> KEEPS; 3 of 5 (median still below) -> LOSES; all 0.1 -> LOSES",
              r_ok[0] == "CUT KEEPS ACCURACY" and r_ok[2] == 4 and r_one[0] == "CUT LOSES ACCURACY" and r_bad[0] == "CUT LOSES ACCURACY"))
    # 2. the MIMIC builder (plain branches, three factors), wrapped
    d, rows = R._toy()
    task = mlb.MimicTask(d, eval_per_group=6)
    a3 = bl.make_args(models="delta", d=32, heads=2, head_dim=16, n_h=3)
    torch.manual_seed(5)
    m3 = bl.build(task.vocab_size, a3, "delta", None, 40)
    with torch.no_grad():
        for blk in m3.blocks:
            blk.mix.delta.b.weight.normal_(0, 1.0)
    m3.eval()
    enc = [task.encode(r, grow=False) for r in rows[:6]]
    xb = task._collate(enc, lambda _b: 0).x
    with torch.no_grad():
        y_plain = m3(xb)
    wrap(m3)
    with torch.no_grad():
        y_wrap = m3(xb)
    c.append(("mimic: making the layers switchable leaves the model's output unchanged, bit for bit", torch.equal(y_plain, y_wrap)))
    ok3 = []
    for keep, n_cut in (({0: (0, 2), 1: (0, 2)}, 2), ({0: (1,), 1: (1,)}, 1), ({0: (1, 2), 1: (1, 2)}, 2)):
        ac = bl.make_args(models="delta", d=32, heads=2, head_dim=16, n_h=n_cut)
        cut = wrap(bl.build(task.vocab_size, ac, "delta", None, 40))
        cut.load_state_dict(cut_state(m3.state_dict(), cut, keep, [3, 3]), strict=True)
        cut.eval()
        set_mask(m3, keep)
        with torch.no_grad():
            ya, yc = m3(xb), cut(xb)
        ok3.append(torch.allclose(ya, yc, atol=1e-5, rtol=1e-4) and not torch.allclose(ya, y_plain, atol=1e-4))
    set_mask(m3, None)
    c.append(("mimic: of three factors, keeping 1 and 3, only 2, or 2 and 3 = a model built with those factors' weights", all(ok3)))
    try:
        set_mask(m3, {0: (3,)}); bad = False
    except ValueError:
        bad = True
    set_mask(m3, None)
    c.append(("a factor that does not exist is refused", bad))
    # 3. the split
    sets = R.eval_plan(rows, per_group=6)
    fresh = R.fresh_sample(rows, sets, 0)
    sel, rep = split_fresh(rows, fresh)
    cw = lambda v: collections.Counter(rows[i]["n_updates"] for i in v)      # noqa: E731
    c.append((f"the two halves share no example, together are the fresh sample, and each history length is halved ({len(sel)} + {len(rep)})",
              not (set(sel) & set(rep)) and sorted(sel + rep) == fresh and all(abs(cw(sel)[w] - cw(rep)[w]) <= 1 for w in cw(fresh))
              and split_fresh(rows, fresh) == (sel, rep)))
    # 4. choose on one half, report on the other (a made-up scorer where the halves disagree)
    table = {"select": {None: 0.90, (0,): 0.80, (1,): 0.70}, "report": {None: 0.90, (0,): 0.60, (1,): 0.88}}

    def ev(mask, half):
        return table[half][None if mask is None else mask[0]]
    per, fullE, _ = layer_need(ev, 2, 1)
    c.append((f"the kept factor is chosen on the select half and its drop read on the report half (kept {per[0]['1']['kept']}, drop {per[0]['1']['drop']:.2f})",
              per[0]["1"]["kept"] == [1] and abs(per[0]["1"]["drop"] - 0.30) < 1e-9))
    c.append(("ties go to the lowest factor numbers", pick({(0, 1): 0.5, (0, 2): 0.5, (1, 2): 0.5}) == (0, 1)))
    # 5. readings
    f = read_two([0.10, 0.12, 0.08, 0.09, 0.0], [0.0, 0.01, 0.0, 0.02, 0.05])
    s = read_two([0.0, 0.01, 0.0, 0.02, 0.05], [0.10, 0.12, 0.08, 0.09, 0.0])
    b = read_two([0.1] * 5, [0.2] * 5)
    nn_ = read_two([0.02, 0.01, 0.02, 0.01, 0.02], [0.0] * 5)
    u = read_two([0.10, 0.0, 0.08, 0.0, 0.05], [0.0, 0.02, 0.0, 0.02, 0.06])
    c.append(("mimic reading: FIRST LAYER (4 of 5), SECOND LAYER, BOTH, NEITHER (layer 1 larger but under 0.03), UNCLEAR (median clear, 2 of 5)",
              f[0] == "FIRST LAYER" and f[3] == 4 and s[0] == "SECOND LAYER" and b[0] == "BOTH LAYERS" and nn_[0] == "NEITHER LAYER" and u[0] == "UNCLEAR"))
    # 6. one model end to end on made-up records, with a stand-in that answers right or wrong per example
    #    depending on the real layers' output, so that switching factors off changes the score
    torch.manual_seed(7)
    a2 = bl.make_args(models="delta", d=32, heads=2, head_dim=16, n_h=2)
    net = bl.build(task.vocab_size, a2, "delta", None, 40)
    with torch.no_grad():
        for blk in net.blocks:
            blk.mix.delta.b.weight.normal_(0, 1.0)
    all_enc = [task.encode(r, grow=False) for r in rows]

    class _Probe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.net, self.orc, self.cut = net, smd._Oracle([e[0].tolist() for e in all_enc], task.vocab_size), 0.0
            self.blocks = net.blocks

        def stat(self, x):
            return self.net(x)[:, :12].float().sum((1, 2))

        def forward(self, x):
            lo = self.orc(x).clone()
            wrong = self.stat(x) > self.cut
            lo[wrong] = torch.roll(lo[wrong], 1, -1)
            return lo
    pr = _Probe().eval()
    with torch.no_grad():
        pr.cut = float(torch.cat([pr.stat(torch.as_tensor(e[0])[None]) for e in all_enc]).median())
    rec = mimic_model(pr, task, rows, sel, rep, 4, "cpu")
    set_mask(pr, {1: tuple(k - 1 for k in rec["layers"][1]["1"]["kept"])})
    ok, _ = R.score_rows(pr, task, rows, rep, 4, "cpu")
    set_mask(pr, None)
    okf, _ = R.score_rows(pr, task, rows, sel + rep, 4, "cpu")
    e_indep, e_all = E_counts(rows, ok)[0], E_counts(rows, okf)[0]
    drops = [rec["layers"][j]["1"]["drop"] for j in range(2)]
    text = json.dumps(rec)
    c.append((f"one model end to end (full E {rec['E_full']['report']:.3f}, drops {[round(x, 3) for x in drops]}): layer 2's drop = full - masked on the "
              "report half, recomputed; E on both halves = E on the whole sample; the record holds no example text",
              abs((rec["E_full"]["report"] - e_indep) - rec["layers"][1]["1"]["drop"]) < 1e-9 and abs(rec["E_full_all"] - e_all) < 1e-9
              and 0.1 < rec["E_full"]["report"] < 0.9 and any(abs(x) > 1e-6 for x in drops)
              and abs(rec["E_full"]["report"] - rec["E_full"]["select"]) > 1e-9
              and "patient" not in text and "Visit" not in text and len(rec["layers"]) == 2))
    return c


MUTANTS = ["mask_next_layer", "mask_complement", "joint_includes_layer1", "cut_no_majority", "split_overlap",
           "choose_on_report", "no_size_check", "report_on_select"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<22} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nfactor_ablation self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--task", choices=["boxes", "mimic"])
    ap.add_argument("--ckpt_root", default=os.path.join(REPO, "checkpoints"))
    ap.add_argument("--boxes_dir", default=os.path.join(REPO, "boxes_data"))
    ap.add_argument("--data_dir", default=os.path.expanduser("~/mimic_task/v1"))
    ap.add_argument("--models_dir", help="folder of saved MIMIC models (default <data_dir>/models)")
    ap.add_argument("--per_w", type=int, default=20000, help="fresh examples per history length, as the re-score used")
    ap.add_argument("--eval_per_group", type=int, default=R.EVAL_PER_GROUP, help="as the training runs used; change only in a test")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit_models", type=int, default=0, help="only the first N models (a test)")
    ap.add_argument("--rescore_json", default=RESCORE_JSON)
    ap.add_argument("--out")
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.task:
        sys.exit("give --task boxes or --task mimic")
    if not selftest():
        sys.exit("self-test fails; refusing to run")
    if A.gpu_busy() and not a.force:
        sys.exit("a training script is running: wait for it to finish")
    a.out = a.out or (OUT_BOXES if a.task == "boxes" else OUT_MIMIC)
    if a.task == "boxes":
        res, lines = boxes_part(a)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
    else:
        res, lines = mimic_part(a)
    s = "\n".join(lines)
    print("\n" + s)
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
