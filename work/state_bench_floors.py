"""Shortcut floors for the clinical state-tracking benchmark. RUN LOCALLY: reads the streams written by
work/state_bench_build.py (outside the repository) and prints aggregate scores only.

Before any model is trained (PLAN.md, "Shortcut floors — registered 22 November"), this scores the dev split
with rules that do NOT track the state, so that every later model is read against them.

  Shortcuts (decide the verdict):
    bag       order-blind: on if the drug was started and its stop token never appeared        (T1, T2)
    first     the first value seen for the drip                                                 (T3)
    mode      the most common value seen for the drip                                           (T3)
    recent32  answers from the last 32 tokens only; when the drug is not in them, the best fixed
              answer chosen on dev itself (generous on purpose)                                 (T1, T2, T3)
  Descriptions (not shortcuts):
    last      the drug's last event decides: tracking that does not count overlapping orders     (T1, T2)
    window128, window512: like recent32 with a longer memory; how much needs more than k tokens
    exact     the replay from the stream. Must be 1.000 on T1 and T3 (else the reader or the
              builder is wrong); on T2 it shows how many alerts are answerable from the tokens
              (an interacting drug outside the vocabulary is written as drug_other)
    ignore    a list that ignores stops; must be 0.5 (STATE ACCURACY's construction)

Score: STATE ACCURACY (mean of the accuracies on ACTIVE and STOPPED, ON and ENDED, ON and OFF_AFTER).
Distance: tokens from the event that decides the answer back to the query.

Verdict per task: STOP if a sanity check fails; SHORTCUT if the best shortcut reaches 0.95 state accuracy;
otherwise NEEDS TRACKING. A SHORTCUT task is judged on the queries its best shortcut cannot see (amended 23
November, PLAN.md): for bag, the drug (T1) or a warfarin / interacting drug (T2) was stopped at least once
before the query; for recentK and windowK, the deciding event lies more than K tokens back; for first and
mode, the drip's value changed at least once. Both kinds are in it and the shortcut scores at most 0.5 there
(checked; else STOP). Judged if each kind has at least 500 dev queries, else report-only. (The registered
version used the queries the shortcut gets wrong; those held one kind only, so answering YES scored 1.0.)
The subsets (stream and query numbers only) are written next to the streams, outside the repository.

    python work/state_bench_floors.py --selftest
    python work/state_bench_floors.py --streams ~/mimic_task/state_bench/v2
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
import tempfile
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import state_bench_build as B      # noqa: E402
import mimic_screen as m1          # noqa: E402

MUTANT = None                      # set only by the self-test
STREAMS = os.path.expanduser("~/mimic_task/state_bench/v2")
OUT = os.path.join(B.REPO, "results", "state_bench_floors.json")
BAR = 0.95
MIN_SUBSET = 1000                  # the registered rule (22 Nov), kept for the record
MIN_PER_KIND = 500                 # amended 23 Nov: the judged subset needs both kinds
WINDOWS = (32, 128, 512)
FAR = 512
GAPSET = {g for _, g in B.GAPS} | {"DT5"}
PAIRS = {"T1": ("ACTIVE", "STOPPED"), "T2": ("ON", "ENDED"), "T3": ("ON", "OFF_AFTER")}
SHORTCUTS = {"T1": ("bag", "recent32"), "T2": ("bag", "recent32"), "T3": ("first", "mode", "recent32")}
DEFAULTS = {"T1": ("YES", "NO"), "T2": ("YES", "NO"), "T3": B.VALUES}


def is_w(t):
    return B.has(t, B.WARFARIN) and not t.endswith("_local")


def is_i(t):
    return (MUTANT == "t2_any_drug" or B.has(t, B.INTERACT)) and not t.endswith("_local") and t != "drug_other"


def within(dist, k):
    return dist is not None and (dist < k if MUTANT == "window_strict" else dist <= k)


def _rec(lb, sidx, li, preds, dist, last_ans, stopped_before=False, changed=False):
    return {"s": sidx, "q": li, "task": lb[2], "kind": lb[3], "ans": lb[1], "pred": preds, "dist": dist, "last": last_ans,
            "stopped_before": stopped_before, "changed": changed}

# ----------------------------------------------------------------------------- readers


def scan_med(tokens, labels, sidx=0):
    """One medication stream -> one record per query, with every rule's answer."""
    at = collections.defaultdict(list)
    for li, lb in enumerate(labels):
        at[lb[0]].append((li, lb))
    cnt, ever, stopped = collections.Counter(), set(), set()
    first_kind, last_kind, last_pos, n_ev_at = {}, {}, {}, {}
    w_on = i_on = 0
    alert_pos = None
    n_ev = 0
    out = []

    def event(kind, d, p):
        nonlocal w_on, i_on, alert_pos, n_ev
        n_ev += 1
        if kind == "+":
            cnt[d] += 1
            ever.add(d)
        else:
            cnt[d] -= 1
            stopped.add(d)
        first_kind.setdefault(d, kind)
        last_kind[d] = kind
        last_pos[d] = p
        n_ev_at[d] = n_ev
        if is_w(d):
            w_on += 1 if kind == "+" else -1
        if is_i(d):
            i_on += 1 if kind == "+" else -1
        if is_w(d) or is_i(d):
            alert_pos = p

    def dist_to(p, d_pos, d):
        if d_pos is None:
            return None
        return (n_ev - n_ev_at.get(d, n_ev)) if MUTANT == "distance_events" else p - d_pos

    def ask(p):
        for li, lb in at.get(p, []):
            task = lb[2]
            if task == "T1":
                d = tokens[p]
                yn = lambda b: "YES" if b else "NO"          # noqa: E731
                lk = (first_kind if MUTANT == "last_uses_first" else last_kind).get(d)
                preds = {"exact": yn(cnt[d] > 0), "ignore": yn(d in ever), "bag": yn(d in ever and d not in stopped),
                         "last": yn(lk == "+")}
                out.append(_rec(lb, sidx, li, preds, dist_to(p, last_pos.get(d), d), preds["last"], stopped_before=d in stopped))
            else:
                W = [d for d in ever if is_w(d)]
                I_ = [d for d in ever if is_i(d)]
                lkd = first_kind if MUTANT == "last_uses_first" else last_kind
                yn = lambda b: "YES" if b else "NO"          # noqa: E731
                preds = {"exact": yn(w_on > 0 and i_on > 0), "ignore": yn(bool(W) and bool(I_)),
                         "bag": yn(any(d not in stopped for d in W) and any(d not in stopped for d in I_)),
                         "last": yn(any(lkd[d] == "+" for d in W) and any(lkd[d] == "+" for d in I_))}
                out.append(_rec(lb, sidx, li, preds, None if alert_pos is None else p - alert_pos, preds["last"],
                                stopped_before=any(d in stopped for d in W + I_)))

    i, n = 0, len(tokens)
    while i < n:
        t = tokens[i]
        if t in ("+", "-"):
            event(t, tokens[i + 1], i + 1)
            i += 2
        elif t == "?":
            if MUTANT == "query_as_event":
                event("+", tokens[i + 1], i + 1)
            ask(i + 1)
            i += 2
        elif t == "?ALERT":
            ask(i)
            i += 1
        else:
            i += 1                                        # a gap token
    return out


def scan_icu(tokens, labels, sidx=0):
    """One ICU stream -> one record per query."""
    at = collections.defaultdict(list)
    for li, lb in enumerate(labels):
        at[lb[0]].append((li, lb))
    last, first, last_band, pos = {}, {}, {}, {}
    seen = collections.defaultdict(collections.Counter)
    out = []
    i, n = 0, len(tokens)
    while i < n:
        t = tokens[i]
        if t in GAPSET:
            i += 1
            continue
        if t == "?":
            p, d = i + 1, tokens[i + 1]
            for li, lb in at.get(p, []):
                mode = seen[d].most_common(1)[0][0] if seen[d] else "OFF"
                preds = {"exact": last.get(d, "OFF"), "ignore": last_band.get(d, "OFF"), "first": first.get(d, "OFF"), "mode": mode}
                out.append(_rec(lb, sidx, li, preds, (p - pos[d]) if d in pos else None, preds["exact"], changed=len(seen[d]) > 1))
            i += 2
            continue
        d, v = t, tokens[i + 1]
        last[d] = v
        first.setdefault(d, v)
        if v != "OFF":
            last_band[d] = v
        seen[d][v] += 1
        pos[d] = i + 1
        i += 2
    return out

# ----------------------------------------------------------------------------- scores


def state_acc(recs, task, correct):
    """correct(rec) -> bool; mean over the two state kinds (None if one is missing)."""
    accs = []
    for k in PAIRS[task]:
        sel = [r for r in recs if r["task"] == task and r["kind"] == k]
        if not sel:
            return None, {}
        accs.append(sum(correct(r) for r in sel) / len(sel))
    return sum(accs) / 2, dict(zip(PAIRS[task], accs))


def windowed(task, k):
    """Best fixed answer when the drug is not in the last k tokens: returns (rule fn, chosen default) builder."""
    def fn(recs):
        best = None
        for c in DEFAULTS[task]:
            f = lambda r, c=c: (r["last"] if within(r["dist"], k) else c) == r["ans"]     # noqa: E731
            sa, per = state_acc(recs, task, f)
            if sa is not None and (best is None or sa > best[0]):
                best = (sa, per, c, f)
        return best
    return fn


def verdict(best_short, min_kind, sane, blind_score=0.5):
    """min_kind: the smaller kind's count in the subset the shortcut cannot see; blind_score: the shortcut there."""
    if not sane:
        return "STOP"
    reached = best_short > BAR if MUTANT == "threshold_flip" else best_short >= BAR
    if not reached:
        return "NEEDS TRACKING"
    if blind_score is None or blind_score > 0.5 + 1e-9:
        return "STOP"                                  # the subset does not take the shortcut away
    return "SHORTCUT, judged on the hard subset" if min_kind >= MIN_PER_KIND else "SHORTCUT, report only"


def blind_subset(st, name, wrong):
    """The state queries the shortcut `name` cannot see (both kinds)."""
    if MUTANT == "one_kind_subset":
        return wrong
    if name.startswith("recent") or name.startswith("window"):
        k = int(name.replace("recent", "").replace("window", ""))
        return [r for r in st if r["dist"] is not None and r["dist"] > k]
    if name == "bag":
        return [r for r in st if r["stopped_before"]]
    return [r for r in st if r["changed"]]           # first, mode


def q(xs):
    if not xs:
        return None
    a = np.asarray(xs, float)
    return [round(float(np.percentile(a, p)), 1) for p in (10, 50, 90)] + [round(float(a.max()), 1)]


def analyse(recs):
    res, subsets = {}, {}
    for task in ("T1", "T2", "T3"):
        tr = [r for r in recs if r["task"] == task]
        st = [r for r in tr if r["kind"] in PAIRS[task]]
        if not st:
            continue
        rules = {}
        for name in (["exact", "ignore", "bag", "last"] if task != "T3" else ["exact", "ignore", "first", "mode"]):
            sa, per = state_acc(tr, task, lambda r, n=name: r["pred"][n] == r["ans"])
            rules[name] = {"state_accuracy": None if sa is None else round(sa, 4), "per_kind": {k: round(v, 4) for k, v in per.items()}}
        fns = {}
        for k in WINDOWS:
            best = windowed(task, k)(tr)
            nm = "recent32" if k == 32 else f"window{k}"
            if best:
                rules[nm] = {"state_accuracy": round(best[0], 4), "per_kind": {kk: round(v, 4) for kk, v in best[1].items()},
                             "default": best[2]}
                fns[nm] = best[3]
        exact_all = sum(r["pred"]["exact"] == r["ans"] for r in tr) / len(tr)
        ign = rules["ignore"]["state_accuracy"]
        sane = (exact_all == 1.0 if task != "T2" else exact_all >= 0.99) and ign is not None and abs(ign - 0.5) < 1e-9
        short = {n: rules[n]["state_accuracy"] for n in SHORTCUTS[task] if n in rules and rules[n]["state_accuracy"] is not None}
        best_name = max(short, key=short.get)
        sub_name = "bag" if MUTANT == "subset_wrong_rule" and task != "T3" else best_name
        if sub_name in fns:
            wrong = [r for r in st if not fns[sub_name](r)]
        else:
            wrong = [r for r in st if r["pred"][sub_name] != r["ans"]]
        blind = blind_subset(st, best_name, wrong)
        kinds_b = {k: sum(r["kind"] == k for r in blind) for k in PAIRS[task]}
        right_b = fns[sub_name] if sub_name in fns else (lambda r, n=sub_name: r["pred"][n] == r["ans"])
        blind_score = state_acc(blind, task, right_b)[0]
        far = [r for r in st if r["dist"] is not None and r["dist"] > FAR]
        cnt_sub = [r for r in st if r["pred"]["exact"] != r["pred"].get("last", r["pred"]["exact"])]
        dists = {k: q([r["dist"] for r in st if r["kind"] == k and r["dist"] is not None]) for k in PAIRS[task]}
        shares = {f"over_{k}": round(sum(r["dist"] is not None and r["dist"] > k for r in st) / len(st), 4) for k in (32, 128, 512, 2048)}
        desc = {"state_queries": m1.sup(len(st)), "all_queries": m1.sup(len(tr)), "exact_all_queries": round(exact_all, 4),
                "distance_by_kind": dists, "distance_shares": shares}
        if task in ("T1", "T2"):
            desc["share_last_wrong (counting needed)"] = round(sum(r["pred"]["last"] != r["ans"] for r in st) / len(st), 4)
            desc["share_bag_wrong (order needed)"] = round(sum(r["pred"]["bag"] != r["ans"] for r in st) / len(st), 4)
        else:
            on = [r for r in st if r["kind"] == "ON"]
            desc["share_on_changed_since_start"] = round(sum(r["pred"]["first"] != r["ans"] for r in on) / max(1, len(on)), 4)
        v = verdict(short[best_name], min(kinds_b.values()), sane, blind_score)
        res[task] = {"rules": rules, "describe": desc, "sanity_pass": sane, "best_shortcut": best_name,
                     "best_shortcut_state_accuracy": short[best_name],
                     "judged_subset": {"kinds": {k: m1.sup(v_) for k, v_ in kinds_b.items()},
                                       "shortcut_there": None if blind_score is None else round(blind_score, 4)},
                     "subsets": {"shortcut_wrong": m1.sup(len(wrong)), f"far_over_{FAR}": m1.sup(len(far)),
                                 "counting": m1.sup(len(cnt_sub)) if task == "T1" else None},
                     "verdict": v}
        subsets[task] = {"judged": [[r["s"], r["q"]] for r in blind] if v.startswith("SHORTCUT") else [],
                         "shortcut_wrong": [[r["s"], r["q"]] for r in wrong], f"far_over_{FAR}": [[r["s"], r["q"]] for r in far],
                         "counting": [[r["s"], r["q"]] for r in cnt_sub] if task == "T1" else []}
    return res, subsets


def run(streams, split):
    t0 = time.time()
    recs = []
    for kind, scan in (("med", scan_med), ("icu", scan_icu)):
        path = os.path.join(streams, f"{kind}_{split}.jsonl")
        with open(path) as f:
            for sidx, line in enumerate(f):
                j = json.loads(line)
                for r in scan(j["tokens"], j["labels"], sidx):
                    r["file"] = kind
                    recs.append(r)
    res, subsets = analyse(recs)
    res = {"split": split, "bar": BAR, "min_per_kind": MIN_PER_KIND, "tasks": res, "minutes": round((time.time() - t0) / 60, 1)}
    return res, {t: {"file": "med" if t != "T3" else "icu", **s} for t, s in subsets.items()}


def summary(res):
    L_ = [f"Shortcut floors on {res['split']} (state accuracy; a list that ignores stops scores 0.5)"]
    for task, r in res["tasks"].items():
        ru = r["rules"]
        L_.append(f"  {task}: " + "; ".join(f"{n} {v['state_accuracy']}" + (f" (else {v['default']})" if "default" in v else "")
                                           for n, v in ru.items()))
        d = r["describe"]
        L_.append(f"      state queries {d['state_queries']}; exact on all queries {d['exact_all_queries']}; distance (tokens) "
                  f"{d['distance_by_kind']}; beyond 32 / 128 / 512 / 2048: {list(d['distance_shares'].values())}")
        extra = {k: v for k, v in d.items() if k.startswith("share_")}
        L_.append(f"      {extra}; subsets {r['subsets']}")
        L_.append(f"      queries {r['best_shortcut']} cannot see: {r['judged_subset']['kinds']}, where it scores {r['judged_subset']['shortcut_there']}")
        L_.append(f"      best shortcut {r['best_shortcut']} {r['best_shortcut_state_accuracy']}; sanity {'pass' if r['sanity_pass'] else 'FAIL'}"
                  f"  ->  {r['verdict']}")
    L_.append(f"FLOORS DONE ({res['minutes']} min)")
    return "\n".join(L_)

# ----------------------------------------------------------------------------- self-test


def _synthetic_med(rng):
    names = ["warfarin", "fluconazole", "metronidazole_local", "amiodarone", "drug_a", "drug_b", "drug_c"]
    disch = 400 * B.H
    orders = []
    for _ in range(rng.randint(4, 14)):
        tok = rng.choice(names)
        s = rng.randrange(0, 300) * B.H
        e = s + rng.randrange(1, 150) * B.H if rng.random() < 0.85 else None
        orders.append((s, e, tok, B.has(tok, B.WARFARIN) and not tok.endswith("_local"), B.has(tok, B.INTERACT) and not tok.endswith("_local")))
    return disch, orders, {"drugs": names, "index": set(names)}


def _synthetic_icu(rng):
    drips = ["nore", "prop", "fent", "vaso", "insu", "hepa"]
    rows = []
    for link in range(rng.randint(2, 12)):
        d, t = rng.choice(drips), float(rng.randrange(0, 60))
        for _ in range(rng.randint(1, 6)):
            dur = rng.randint(1, 6) if rng.random() < 0.8 else rng.randint(30, 80)     # some long steady infusions
            rows.append((t, t + dur, d, rng.uniform(0, 4), f"L{link}"))
            t += dur
    return rows, {d: [1.0, 2.0, 3.0] for d in drips}, {"drips": drips, "dindex": set(drips)}


def _builder_streams(n=60):
    med, icu = [], []
    for seed in range(n):
        rng = random.Random(seed)
        disch, orders, vocab = _synthetic_med(rng)
        med.append(B.med_stream(0.0, disch, orders, vocab, random.Random(seed + 1), 8, True, collections.Counter()))
        rows, bands, v2 = _synthetic_icu(rng)
        icu.append(B.icu_stream(0.0, rows, bands, v2, random.Random(seed + 2), 8, collections.Counter()))
    return med, icu


def _checks():
    c = []
    # 1. a hand-made medication stream: one drug, two overlapping orders
    tk = ["+", "a", "DT0", "+", "a", "-", "a", "?", "a", "-", "a", "?", "a"]
    lb = [[8, "YES", "T1", "ACTIVE", 0, 3], [12, "NO", "T1", "STOPPED", 0, 4]]
    r = scan_med(tk, lb)
    got = [(x["pred"]["exact"], x["pred"]["last"], x["pred"]["bag"], x["dist"]) for x in r]
    c.append((f"med by hand: exact counts overlapping orders, last and bag miss the still-running order, distance in tokens ({got})",
              got == [("YES", "NO", "NO", 2), ("NO", "NO", "NO", 2)]))
    # 2. streams made by the builder itself: the replay matches every label; ignoring stops scores 0.5
    med, icu = _builder_streams()
    recs = [x for s, (t_, l_) in enumerate(med) for x in scan_med(t_, l_, s)] + [x for s, (t_, l_) in enumerate(icu) for x in scan_icu(t_, l_, s)]
    kinds = collections.Counter((x["task"], x["kind"]) for x in recs)
    exact = all(x["pred"]["exact"] == x["ans"] for x in recs)
    ign = {t: state_acc(recs, t, lambda x: x["pred"]["ignore"] == x["ans"])[0] for t in PAIRS}
    c.append((f"builder streams: the replay matches every label ({len(recs)} queries, kinds {dict(kinds)}); ignoring stops scores {ign}",
              exact and all(v == 0.5 for v in ign.values()) and all(kinds[(t, k)] > 0 for t in PAIRS for k in PAIRS[t])))
    # 3. a hand-made ICU stream
    tk = ["nore", "B1", "DT0", "nore", "B3", "prop", "B2", "nore", "B3", "?", "nore", "nore", "OFF", "?", "nore"]
    lb = [[10, "B3", "T3", "ON", 0, 4], [14, "OFF", "T3", "OFF_AFTER", 0, 5]]
    r = scan_icu(tk, lb)
    got = [(x["pred"]["exact"], x["pred"]["first"], x["pred"]["mode"], x["pred"]["ignore"], x["dist"]) for x in r]
    c.append((f"icu by hand: exact, first, mode, ignore-stops and distance ({got})",
              got == [("B3", "B1", "B3", "B3", 2), ("OFF", "B1", "B3", "B3", 2)]))
    # 4. the window edge: an event exactly k tokens back is inside
    c.append(("window: an event exactly k tokens back is inside, k + 1 is outside", within(32, 32) and not within(33, 32) and not within(None, 32)))
    # 5. the verdict rule
    c.append(("verdict: 0.95 with 500 of each kind is a judged SHORTCUT, 0.9499 needs tracking, 499 of one kind is report-only, "
              "a failed sanity or a subset where the shortcut still scores above 0.5 stops",
              verdict(0.95, 500, True) == "SHORTCUT, judged on the hard subset" and verdict(0.9499, 5000, True) == "NEEDS TRACKING"
              and verdict(0.97, 499, True) == "SHORTCUT, report only" and verdict(0.99, 5000, False) == "STOP"
              and verdict(0.99, 5000, True, 0.62) == "STOP"))
    # 6. end to end on files: sanity passes, subsets point at queries the best shortcut gets wrong, nothing identifying
    with tempfile.TemporaryDirectory() as d:
        for kind, data in (("med", med), ("icu", icu)):
            with open(os.path.join(d, f"{kind}_dev.jsonl"), "w") as f:
                for t_, l_ in data:
                    f.write(json.dumps({"tokens": t_, "labels": l_}) + "\n")
        res, subs = run(d, "dev")
    ok = all(res["tasks"][t]["sanity_pass"] for t in PAIRS)
    t1 = res["tasks"]["T1"]
    name = t1["best_shortcut"]

    def right(x):
        if name.startswith("recent") or name.startswith("window"):
            k = int(name.replace("recent", "").replace("window", ""))
            return (x["last"] if within(x["dist"], k) else t1["rules"][name]["default"]) == x["ans"]
        return x["pred"][name] == x["ans"]
    t1_all = [y for s, (t_, l_) in enumerate(med) for y in scan_med(t_, l_, s) if y["task"] == "T1" and y["kind"] in PAIRS["T1"]]
    wrong_ids = {(y["s"], y["q"]) for y in t1_all if not right(y)}
    listed = {tuple(z) for z in subs["T1"]["shortcut_wrong"]}
    bad = len(listed ^ wrong_ids)                     # listed but right, or wrong but not listed
    c.append((f"end to end: sanity passes on builder streams, the T1 hard subset holds only queries its best shortcut "
              f"({t1['best_shortcut']}) gets wrong ({len(subs['T1']['shortcut_wrong'])} queries, {bad} wrongly included)",
              ok and bad == 0 and len(subs["T1"]["shortcut_wrong"]) > 0))
    c.append(("the summary holds no identifier or date", m1.LEAK_RE.search(json.dumps(res)) is None))
    # 7. the subset a shortcut cannot see holds both kinds, and the shortcut scores at most 0.5 there
    t1r = [y for y in recs if y["task"] == "T1" and y["kind"] in PAIRS["T1"]]
    t3r = [y for y in recs if y["task"] == "T3" and y["kind"] in PAIRS["T3"]]
    out7 = []
    for task, rr, name, right_ in (("T1", t1r, "bag", lambda r: r["pred"]["bag"] == r["ans"]),
                                   ("T1", t1r, "recent32", lambda r: (r["last"] if within(r["dist"], 32) else "NO") == r["ans"]),
                                   ("T3", t3r, "first", lambda r: r["pred"]["first"] == r["ans"]),
                                   ("T3", t3r, "recent32", lambda r: (r["last"] if within(r["dist"], 32) else "OFF") == r["ans"])):
        wrong = [r for r in rr if not right_(r)]
        b = blind_subset(rr, name, wrong)
        ks = {k: sum(r["kind"] == k for r in b) for k in PAIRS[task]}
        sc = state_acc(b, task, right_)[0]
        out7.append((task, name, ks, None if sc is None else round(sc, 3)))
    c.append((f"the queries a shortcut cannot see hold both kinds and it scores at most 0.5 there ({out7})",
              all(min(ks.values()) > 0 and sc is not None and sc <= 0.5 + 1e-9 for _, _, ks, sc in out7)))
    return c


MUTANTS = ["query_as_event", "last_uses_first", "distance_events", "window_strict", "t2_any_drug", "threshold_flip",
           "subset_wrong_rule", "one_kind_subset"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<16} ({len(failed)} fail: {failed[0][:70] if failed else '-'})", flush=True)
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nstate_bench_floors self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--streams", default=STREAMS)
    ap.add_argument("--split", default="dev", choices=["dev"], help="dev only: the test split is not scored until the end")
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    streams = os.path.expanduser(a.streams)
    if not m1.data_dir_ok(streams):
        sys.exit("the streams must be outside the repository (data use agreement)")
    if not selftest():
        sys.exit("self-test fails; refusing to run")
    res, subs = run(streams, a.split)
    if m1.LEAK_RE.search(json.dumps(res)):
        sys.exit("STOPPED: the summary contains something shaped like an identifier or a date; nothing written to the repository")
    with open(os.path.join(streams, f"floors_{a.split}_subsets.json"), "w") as f:
        json.dump(subs, f)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    s = summary(res)
    print("\n" + s)
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
