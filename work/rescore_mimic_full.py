"""Re-score the saved MIMIC-IV models on validation examples that no earlier score used.

Why (audit of 11 November, item 2). Every MIMIC decision so far rests on the same 1 000 validation
examples: the training runs' quick evaluation scores the first 500 examples of the W8 and of the W12
evaluation set, and the late average smooths over checkpoints, not over examples. One example is
0.001 of E; the gate passed its bar by 0.005. The penalty strength was also chosen on those examples.
All 15 fixed and 9 gated models are saved, so they can be scored again, with no training, on
examples that were never looked at.

What it does, for every checkpoint in --models_dir:
  1. VERIFY. Rebuilds the evaluation sets the training run used (MimicTask's seeded sample, as row
     numbers) and re-scores W4, W8 and W12 on them. These must reproduce the 'final' scores stored
     in results/mimic_order.json / mimic_gate.json; a mismatch means the checkpoint, the data or
     this script is not what the run used, and the model is flagged.
  2. FRESH. Scores a fixed random sample of --per_w examples per history length drawn from the
     validation rows that are in NONE of the training-time evaluation sets (any group), the same
     sample for every model. Teacher-forced exact match, as the training run scores (it equals
     greedy exact match: score_med_drugs.py cross-checks that). E = mean of W8 and W12.
     Gated models: factors per token per layer on the same examples.
Then a summary: sorted E per configuration, medians, the bar (fixed-3 median - 0.03) on fresh
examples, and the exact one-sided Mann-Whitney test of the gate against each fixed order.

REPORT ONLY. The registered verdicts (4 and 8 November) stand as written; this is a check of how
far they depend on the 1 000 examples. Its reading is registered in PLAN.md before it is run.

Data use: reads dev.jsonl on this machine only; writes counts and fractions, never example text.
Refuses a data folder inside the repository.

    python work/rescore_mimic_full.py --selftest
    python work/rescore_mimic_full.py --data_dir ~/mimic_task/v1 --limit_models 1 --per_w 500   # smoke
    nohup python -u work/rescore_mimic_full.py --data_dir ~/mimic_task/v1 > results/mimic_rescore.log 2>&1 &
    python work/rescore_mimic_full.py --summary

Resumable: a model already in --out with the same sample is skipped.
"""

from __future__ import annotations

import argparse
import collections
import glob
import json
import math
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
import boxes_lib as bl           # noqa: E402
import exp_boxes_gate as bg      # noqa: E402
import exp_med_gate as mg        # noqa: E402
import exp_mimic_gate as emg     # noqa: E402
import exp_mimic_order as emo    # noqa: E402
import mimic_lib as mlb          # noqa: E402
import mimic_screen as m1        # noqa: E402
import score_med_drugs as smd    # noqa: E402

import torch                     # noqa: E402

MUTANT = None                    # set only by the self-test
EVAL_PER_GROUP, TASK_SEED = 2000, 1234      # MimicTask's defaults, which every training run used
SAMPLE_SEED = 20261111
VERIFY_TOL = 0.002               # 4 of 2 000 examples: batches are ordered differently here (rounding only)
MARGIN = 0.03                    # the bar of the 7 November registration: fixed-3 median - 0.03
FIXED_JSON = os.path.join(REPO, "results", "mimic_order.json")
GATE_JSON = os.path.join(REPO, "results", "mimic_gate.json")
OUT = os.path.join(REPO, "results", "mimic_rescore.json")

# ----------------------------------------------------------------------------- which examples


def eval_plan(rows, per_group=EVAL_PER_GROUP, seed=TASK_SEED):
    """The evaluation sets MimicTask builds, as row numbers: {group name: [row, ...]} in its order.
    random.sample picks positions, so sampling row numbers picks the rows MimicTask sampled."""
    rng = random.Random(seed + (1 if MUTANT == "plan_wrong_seed" else 0))
    fam = collections.defaultdict(list)
    for i, r in enumerate(rows):
        for k in mlb.group_keys(r):
            fam[k].append(i)
    names = mlb.W_GROUPS + [n for n, _, _ in mlb.CHG] + [n for n, _, _ in mlb.LEN]
    sets = {}
    for n in names:
        if fam[n]:
            sets[n] = list(fam[n]) if len(fam[n]) <= per_group else rng.sample(fam[n], per_group)
    return sets


def fresh_sample(rows, sets, per_w, seed=SAMPLE_SEED):
    """At most per_w rows per history length that are in none of the training-time evaluation sets;
    the same rows on every call. per_w = 0: all of them. -> sorted row numbers"""
    used = set() if MUTANT == "fresh_includes_used" else {i for v in sets.values() for i in v}
    rng = random.Random() if MUTANT == "sample_unseeded" else random.Random(seed)
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        if i not in used:
            by[r["n_updates"]].append(i)
    keep = []
    for w in sorted(by):
        keep += by[w] if (not per_w or len(by[w]) <= per_w) else rng.sample(by[w], per_w)
    return sorted(keep)

# ----------------------------------------------------------------------------- scoring


def score_rows(model, task, rows, idx, bs=32, device="cpu", want_order=False):
    """Teacher-forced exact match of each row in idx (all answer positions right, as bl.score).
    -> ({row: bool}, [factors per token per layer] or None). Longest rows first, so a batch that
    does not fit the GPU fails at once."""
    model.eval()
    enc = [(i, task.encode(rows[i], grow=False)) for i in idx]
    enc.sort(key=lambda e: -len(e[1][0]))
    ok = {}
    L = len(bg.branches(model)) if want_order else 0
    osum, ocnt = torch.zeros(L), 0
    with torch.no_grad():
        for s in range(0, len(enc), bs):
            part = enc[s:s + bs]
            b = task._collate([e for _, e in part], lambda _b: 0)
            hit = model(b.x.to(device)).argmax(-1).cpu() == b.y
            mask = b.mask.clone()
            if MUTANT == "score_all_positions":
                mask = b.kinds >= 0
            if MUTANT == "drop_last_answer_token":
                for r in range(mask.shape[0]):
                    mask[r, int(mask[r].nonzero().max())] = False
            row_ok = (hit | ~mask).all(1)
            for (i, _), v in zip(part, row_ok.tolist()):
                ok[i] = bool(v)
            if want_order:
                per_layer = torch.stack([br.last_n for br in bg.branches(model)]).float().cpu()   # (L, B, T)
                valid = torch.ones_like(b.kinds, dtype=torch.bool) if MUTANT == "order_counts_padding" else b.kinds >= 0
                osum += per_layer[:, valid].sum(-1)
                ocnt += int(valid.sum())
    return ok, ((osum / ocnt).tolist() if want_order and ocnt else None)


def tally(rows, ok):
    """{group: [right, n]} over the three families (history length, changes, list length)."""
    out = collections.defaultdict(lambda: [0, 0])
    for i, v in ok.items():
        keys = mlb.group_keys(rows[i])
        if MUTANT == "double_count":
            keys = keys + keys[:1]
        for k in keys:
            out[k][0] += int(v)
            out[k][1] += 1
    return {k: v for k, v in sorted(out.items())}


def acc(t, g):
    return t[g][0] / t[g][1] if g in t and t[g][1] else float("nan")


def E_of(t):
    return sum(acc(t, g) for g in mlb.EXTRAP) / len(mlb.EXTRAP)


def half_width(t):
    """95% half-width of one model's E from the examples alone (binomial, W8 and W12 independent)."""
    v = 0.0
    for g in mlb.EXTRAP:
        p, n = acc(t, g), t[g][1]
        v += p * (1 - p) / n
    return 1.96 * math.sqrt(v) / len(mlb.EXTRAP)


def verify(model, task, rows, sets, recorded, bs, device):
    """Re-score the training run's own W evaluation sets; they must give the stored final scores."""
    out, good = {}, True
    for g in mlb.W_GROUPS:
        if g not in sets:
            continue
        ok, _ = score_rows(model, task, rows, sets[g], bs, device)
        now = sum(ok.values()) / len(ok)
        rec = (recorded or {}).get(g)
        match = rec is not None and abs(now - rec) <= VERIFY_TOL
        if MUTANT == "verify_always_match":
            match = True
        out[g] = {"now": now, "recorded": rec, "n": len(ok)}
        good = good and match
    out["status"] = "MATCH" if good else ("NO RECORD" if not recorded else "MISMATCH")
    return out

# ----------------------------------------------------------------------------- models and records


def recorded_finals(fixed_json=FIXED_JSON, gate_json=GATE_JSON):
    rec = {}
    for p in (fixed_json, gate_json):
        if os.path.exists(p):
            for k, r in json.load(open(p))["runs"].items():
                rec[k] = r.get("final")
    return rec


def model_key(ck):
    return emo.run_key(ck["n_h"], ck["seed"]) if ck.get("kind") == "fixed" else emg.run_key(ck["gamma"], ck["seed"])


def config_of(ck):
    return f"fixed {ck['n_h']}" if ck.get("kind") == "fixed" else f"gate {ck['gamma']:g}"

# ----------------------------------------------------------------------------- summary


def summary(res):
    runs = res["runs"]
    by = collections.defaultdict(list)
    bad = [k for k, r in runs.items() if r["verify"]["status"] != "MATCH"]
    for k, r in runs.items():
        by[r["config"]].append(r)
    lines = [f"MIMIC re-score on fresh validation examples: {len(runs)} models, {res['meta']['n_fresh']} examples "
             f"({res['meta']['per_w']} per history length), none of them in any earlier score. REPORT ONLY."]
    if bad:
        lines.append(f"  WARNING: {len(bad)} model(s) did not reproduce their stored scores: {', '.join(sorted(bad))}")
    hw = statistics.median(r["half_width"] for r in runs.values()) if runs else float("nan")
    lines.append(f"  one model's E is known to about +/- {hw:.4f} from the examples (95%)")
    lines.append(f"  {'configuration':<12} {'n':>2}  {'median E':>8}  sorted E{'':<34} W4 / W8 / W12 (medians)")
    med = {}
    for c in sorted(by):
        es = sorted(r["E"] for r in by[c])
        med[c] = statistics.median(es)
        ws = " / ".join(f"{statistics.median(acc(r['fresh'], g) for r in by[c]):.3f}" for g in mlb.W_GROUPS)
        lines.append(f"  {c:<12} {len(es):>2}  {med[c]:>8.4f}  {str([round(e, 4) for e in es]):<42} {ws}")
    for c in sorted(by):
        if c.startswith("gate"):
            lay = [r["order_layers"] for r in by[c] if r.get("order_layers")]
            if lay:
                tot = sorted(round(sum(x) / len(x), 3) for x in lay)
                lines.append(f"  {c}: factors per token {tot}; layer 1 {sorted(round(x[0], 2) for x in lay)}, "
                             f"layer 2 {sorted(round(x[1], 2) for x in lay)}")
    if "fixed 3" in med:
        bar = med["fixed 3"] - MARGIN
        lines.append(f"  bar on fresh examples: fixed-3 median {med['fixed 3']:.4f} - {MARGIN} = {bar:.4f}")
        for c in sorted(by):
            if not c.startswith("gate"):
                continue
            ge = [r["E"] for r in by[c]]
            ps = "  ".join(f"p(below fixed {n}) {mg.mw_p_below(ge, [r['E'] for r in by[f'fixed {n}']]):.3f}"
                           for n in (1, 2, 3) if f"fixed {n}" in by)
            lines.append(f"  {c}: median {med[c]:.4f} ({'at or above' if med[c] >= bar else 'BELOW'} the bar by "
                         f"{abs(med[c] - bar):.4f}); {ps}")
            unsel = [r["E"] for r in by[c] if r["seed"] not in emg.PROBE_SEEDS]
            if unsel and len(unsel) < len(ge):
                lines.append(f"      runs not used to choose the penalty (seeds {sorted(r['seed'] for r in by[c] if r['seed'] not in emg.PROBE_SEEDS)}): "
                             f"{sorted(round(e, 4) for e in unsel)}, median {statistics.median(unsel):.4f}")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- self-test


def _toy(n=90, seed=7):
    """A made-up validation split in mimic_task.py's format (no real data): n rows over W 4/8/12."""
    rng = random.Random(seed)
    drugs = [f"d{i}" for i in range(14)]

    def row(W):
        state = set(rng.sample(drugs, rng.randint(0, 5)))
        start, visits, numops = sorted(state), [], 0
        for _ in range(W):
            d = rng.choice(drugs)
            if rng.random() < 0.3:
                visits.append("no medication changes")
            elif d in state:
                state.discard(d); visits.append(f"stopped {d}"); numops += 1
            else:
                state.add(d); visits.append(f"started {d}"); numops += 1
        s = "At the start the patient takes " + (" and ".join(start) if start else "no medications") + ". "
        s += " ".join(f"Visit {i + 1} (day 1): {v}." for i, v in enumerate(visits)) + " Medications now:"
        ans = " and ".join(sorted(state)) or "none"
        return dict(sentence_masked=s + " <extra_id_0> .", masked_content="<extra_id_0> " + ans, prompt=s,
                    answer=ans + " .", numops=numops, n_start=len(start), n_final=len(state), n_updates=W)
    d = tempfile.mkdtemp(prefix="rescore_")
    rows = {"train": [row(4) for _ in range(12)], "dev": [row(rng.choice([4, 8, 12])) for _ in range(n)]}
    for k, rs in rows.items():
        with open(os.path.join(d, f"{k}.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(r) for r in rs) + "\n")
    return d, rows["dev"]


def _checks():
    c = []
    d, rows = _toy()
    PG = 6
    task = mlb.MimicTask(d, eval_per_group=PG)
    sets = eval_plan(rows, per_group=PG)
    same = list(sets) == task.group_names and all(
        len(sets[n]) == len(task.eval_sets[gi])
        and all((task.encode(rows[i], grow=False)[0] == e[0]).all() if len(task.encode(rows[i], grow=False)[0]) == len(e[0]) else False
                for i, e in zip(sets[n], task.eval_sets[gi]))
        for gi, n in enumerate(task.group_names))
    c.append((f"the rebuilt evaluation sets are MimicTask's, group by group, row by row ({len(sets)} groups, some sampled: "
              f"{any(len(v) == PG for v in sets.values())})", same and any(len(v) == PG for v in sets.values())))
    used = {i for v in sets.values() for i in v}
    fresh = fresh_sample(rows, sets, 8)
    c.append((f"fresh examples: none is in a training-time evaluation set; at most 8 per history length ({len(fresh)})",
              not (set(fresh) & used) and len(fresh) > 0
              and max(collections.Counter(rows[i]["n_updates"] for i in fresh).values()) <= 8))
    c.append(("the fresh sample is the same on every call and changes with the seed",
              fresh_sample(rows, sets, 8) == fresh and fresh_sample(rows, sets, 8, seed=1) != fresh))
    # scoring against a stand-in whose answers are known: A right; B wrong only inside the prompt (still right);
    # C wrong at the last answer token; D wrong at the first answer token
    uniq = {}
    for i in range(len(rows)):
        uniq.setdefault(rows[i]["prompt"], i)
    pick = list(uniq.values())[:8]
    encs = {i: task.encode(rows[i], grow=False) for i in pick}
    A, B, C, D = pick[0:2], pick[2:4], pick[4:6], pick[6:8]
    wrong = task.vocab["<unk>"]
    over = {}
    for i in B:
        over[tuple(encs[i][0][:3].tolist())] = wrong
    for i in C:
        over[tuple(encs[i][0][:-1].tolist())] = wrong
    for i in D:
        over[tuple(encs[i][0][:encs[i][1]].tolist())] = wrong
    orc = smd._Oracle([e[0].tolist() for e in encs.values()], task.vocab_size, over)
    ok, _ = score_rows(orc, task, rows, pick, bs=3)
    want = {**{i: True for i in A + B}, **{i: False for i in C + D}}
    one = dict(zip(pick, smd.teacher_forced_exact(orc, [encs[i] for i in pick])))
    c.append((f"exact match: only the answer positions count, the first and the last included; batched = one at a time "
              f"({sum(ok.values())} of {len(ok)} right)", ok == want and ok == one))
    t = tally(rows, {i: True for i in fresh})
    fams = [mlb.W_GROUPS, [n for n, _, _ in mlb.CHG], [n for n, _, _ in mlb.LEN]]
    c.append(("each example is counted once in each family of groups",
              all(sum(t[g][1] for g in f if g in t) == len(fresh) for f in fams)))
    # end to end against the training code's own evaluation, fixed and gated
    a = bl.make_args(models="delta", d=32, heads=2, head_dim=16, steps=3, batch_size=2, eval_every=0, n_h=2)
    all_enc = [task.encode(r, grow=False) for r in rows]
    over2 = {tuple(e[0][:e[1]].tolist()): wrong for j, e in enumerate(all_enc) if j % 2}      # every other row wrong
    fx = smd._Oracle([e[0].tolist() for e in all_enc], task.vocab_size, over2)
    rec, _ = bl.evaluate(fx, task, "cpu")
    v = verify(fx, task, rows, sets, rec, 4, "cpu")
    tam = dict(rec); tam["W8"] = rec["W8"] + 0.5 if rec["W8"] < 0.5 else rec["W8"] - 0.5
    v2 = verify(fx, task, rows, sets, tam, 4, "cpu")
    c.append((f"verify: reproduces the training code's W scores (W4 {v['W4']['now']:.3f}, W8 {v['W8']['now']:.3f}, "
              f"W12 {v['W12']['now']:.3f}, not all equal); a wrong stored score is a MISMATCH",
              v["status"] == "MATCH" and all(abs(v[g]["now"] - rec[g]) < 1e-6 for g in mlb.W_GROUPS)
              and len({round(v[g]["now"], 3) for g in mlb.W_GROUPS}) > 1 and 0 < v["W8"]["now"] < 1 and v2["status"] == "MISMATCH"))
    torch.manual_seed(3)
    gm = mg.build(task.vocab_size, a, 40)
    with torch.no_grad():
        for br in bg.branches(gm):
            br.gate.mlp[-1].weight.normal_(0, 2.0)
    ref = emg.evaluate(gm, task, "cpu")
    w_rows = [i for g in mlb.W_GROUPS for i in sets[g]]
    _, layers = score_rows(gm, task, rows, w_rows, bs=4, want_order=True)
    mixed = any(abs(x - round(x)) > 1e-3 for x in ref[5])
    c.append((f"gate: factors per token per layer = exp_mimic_gate.evaluate's ({[round(x, 3) for x in layers]}; mixed: {mixed})",
              mixed and all(abs(x - y) < 1e-5 for x, y in zip(layers, ref[5]))))
    return c


MUTANTS = ["plan_wrong_seed", "fresh_includes_used", "sample_unseeded", "score_all_positions",
           "drop_last_answer_token", "double_count", "verify_always_match", "order_counts_padding"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<24} ({len(failed)} fail: {failed[0][:60] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nrescore_mimic_full self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, "
          f"{caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--data_dir", default=os.path.expanduser("~/mimic_task/v1"))
    ap.add_argument("--models_dir", help="folder of saved models (default <data_dir>/models)")
    ap.add_argument("--per_w", type=int, default=20000, help="fresh examples per history length (0 = all, hours per model)")
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--limit_models", type=int, default=0, help="score only the first N models (a test)")
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--fixed_json", default=FIXED_JSON)
    ap.add_argument("--gate_json", default=GATE_JSON)
    ap.add_argument("--eval_per_group", type=int, default=EVAL_PER_GROUP, help="as the training runs used; change only in a test")
    ap.add_argument("--device", default=bl.DEVICE)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.summary:
        print(summary(json.load(open(a.out)))); return
    if not m1.data_dir_ok(a.data_dir):
        sys.exit("the MIMIC data folder is inside the repository: refusing (data use agreement)")
    if not selftest():
        sys.exit("self-test fails; refusing to score")
    paths = sorted(glob.glob(os.path.join(a.models_dir or os.path.join(a.data_dir, "models"), "*.pt")))
    if not paths:
        sys.exit("no saved models found; give --models_dir")
    if a.limit_models:
        paths = paths[:a.limit_models]
    rows = [json.loads(l) for l in open(os.path.join(a.data_dir, "dev.jsonl"))]
    sets = eval_plan(rows, per_group=a.eval_per_group)
    fresh = fresh_sample(rows, sets, a.per_w)
    n_w = collections.Counter(rows[i]["n_updates"] for i in fresh)
    meta = dict(per_w=a.per_w, n_fresh=len(fresh), by_w={f"W{k}": v for k, v in sorted(n_w.items())}, n_dev=len(rows),
                n_used=len({i for v in sets.values() for i in v}), sample_seed=SAMPLE_SEED, limit_models=a.limit_models)
    print(f"dev rows {len(rows)}; in a training-time evaluation set {meta['n_used']}; fresh sample {len(fresh)} {meta['by_w']}", flush=True)
    res = {"runs": {}, "meta": meta}
    if os.path.exists(a.out):
        old = json.load(open(a.out))
        if all(old["meta"].get(k) == meta[k] for k in ("per_w", "n_fresh", "sample_seed", "n_dev")):
            res["runs"] = old["runs"]
    rec = recorded_finals(a.fixed_json, a.gate_json)
    task = None
    for p in paths:
        ck = torch.load(p, map_location="cpu")
        if "vocab" not in ck or ck.get("kind") not in ("fixed", "gate"):
            print(f"  skipped (not a fixed or gated MIMIC model): {p}", flush=True); continue
        key = model_key(ck)
        if key in res["runs"]:
            print(f"  already scored: {key}", flush=True); continue
        if task is None or task.vocab != ck["vocab"]:
            task = mlb.MimicTask(a.data_dir, "dev", eval_per_group=10, vocab=ck["vocab"])
        t0 = time.time()
        model, _ = smd.load_any(p, task, a.device)
        gate = ck.get("kind") == "gate"
        v = verify(model, task, rows, sets, rec.get(key), a.bs, a.device)
        ok, layers = score_rows(model, task, rows, fresh, a.bs, a.device, want_order=gate)
        t = tally(rows, ok)
        r = dict(config=config_of(ck), seed=ck["seed"], kind=ck["kind"], n_h=ck.get("n_h"), gamma=ck.get("gamma"),
                 verify=v, fresh={k: list(x) for k, x in t.items()}, E=E_of(t), half_width=half_width(t),
                 order_layers=layers, minutes=(time.time() - t0) / 60, checkpoint=os.path.basename(p))
        res["runs"][key] = r
        with open(a.out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.out + ".tmp", a.out)
        print(f"  {key:<28} verify {v['status']:<8} " + " ".join(f"{g} {v[g]['now']:.4f}/{v[g]['recorded'] if v[g]['recorded'] is None else round(v[g]['recorded'], 4)}"
                                                               for g in mlb.W_GROUPS if g in v)
              + f"   fresh E {r['E']:.4f} +/- {r['half_width']:.4f}  ({r['minutes']:.1f} min)", flush=True)
        del model
    print()
    print(summary(res))
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(summary(res) + "\n")


if __name__ == "__main__":
    main()
