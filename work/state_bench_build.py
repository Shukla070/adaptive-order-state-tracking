"""Builder for the clinical state-tracking benchmark on MIMIC-IV. RUN LOCALLY: it reads credentialed data
and writes the streams OUTSIDE the repository; only the aggregate counts it prints may be shared.

Two kinds of stream, both built from the tables with exact labels (claude/MEDICAL_APPLICATIONS.md, section 8;
PLAN.md, "benchmark builder"):

  med  one per hospital admission (prescriptions, MAIN and ADDITIVE rows, the medication task's name rules):
       events "+ drug" (an order starts) and "- drug" (an order stops before discharge), in time order, with
       time-gap tokens. A drug is active while at least one of its orders is running, so one "- drug" need not
       switch it off: the state is a count per drug. Orders given by a local route (skin, eye, vagina, nose,
       inhaled ...) get the suffix "_local", so the route is visible in the token.
       T1 queries "? drug" -> YES / NO, of three kinds: ACTIVE (answer YES), STOPPED (started earlier in the
       admission and no longer running: NO) and NEVER (not started in this admission: NO).
       T2 queries "?ALERT" in warfarin admissions -> YES if warfarin is active together with a systemic
       interacting drug (amiodarone, fluconazole, miconazole, co-trimoxazole, metronidazole, rifampin), of kinds
       ON (YES), ENDED (both were active together earlier, not now: NO) and WARFARIN_ONLY (NO).
  icu  one per ICU stay (inputevents rows with a rate whose order category is a drip, medication items only; the
       carrier fluids are dropped): every change is one pair "drug value", where value is the drug's current
       rate band (B1-B4, quartiles of that drug's rates in the TRAINING split, in its most common unit) or OFF.
       A rate change of the same order is an overwrite, not a stop. One pair per drug per time.
       T3 queries "? drug" -> B1 / B2 / B3 / B4 / OFF, of kinds ON (a band), OFF_AFTER (it ran earlier in the
       stay, now off) and NEVER (OFF).
Queries never put their answer into the stream: the label sits on the query's last token. The positions of
the queries are random (seeded per stream) among the moments between timestamps.

Scores the trainer will use (fixed here so that the benchmark has them before any model): STATE ACCURACY =
mean of the accuracy on the two kinds that a list ignoring stops gets wrong and right (T1: ACTIVE and STOPPED;
T2: ON and ENDED; T3: ON and OFF_AFTER). Such a list scores 0.5 by construction; the builder checks that on dev.

Split by patient with the medication task's seed (80/10/10). The test split is written but nothing is scored on
it until the end of the project. Vocabulary and rate bands come from the training split only.

    python work/state_bench_build.py --selftest
    python work/state_bench_build.py --mimic_dir ~/mimic/3.1 --limit_adm 3000 --out_dir ~/mimic_task/state_bench/smoke --summary results/state_bench_build_smoke.json
    nohup python -u work/state_bench_build.py --mimic_dir ~/mimic/3.1 > results/state_bench_build_v2.log 2>&1 &

v2 (22 November): an order that stopped before the admission began is set aside (v1 moved its start to the
admission time and never wrote its stop, so the drug read as active for the whole stay). Streams go to
~/mimic_task/state_bench/v2/; v1's record stays in results/state_bench_build.json.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import os
import random
import sys
import tempfile
import time
from datetime import datetime, timedelta

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import lab_signal_screen as L      # noqa: E402
import mimic_screen as m1          # noqa: E402
import mimic_task as mt            # noqa: E402

MUTANT = None                      # set only by the self-test
H = 3600.0
SEED = 20261120
WARFARIN = ("warfarin", "coumadin", "jantoven")
INTERACT = ("amiodarone", "fluconazole", "miconazole", "sulfameth", "trimethoprim", "metronidazole", "rifampin")
SYSTEMIC = ("PO", "ORAL", "NG", "OG", "G TUBE", "J TUBE", "NG/OG", "PEG", "IV", "IM", "SC", "SUBCUT", "PR", "SL", "ENTERAL")
FLUID_WORDS = ("nacl", "sodium chloride", "dextrose", "d5w", "solution", "sterile water", "free water", "piggyback",
               "lactated ringer", "lr ", "plasmalyte", "plasma-lyte", "bolus", "carrier")
ICU = {"icustays": "icu/icustays.csv.gz", "d_items": "icu/d_items.csv.gz", "inputevents": "icu/inputevents.csv.gz"}
GAPS = ((1, "DT0"), (4, "DT1"), (12, "DT2"), (24, "DT3"), (72, "DT4"))
VALUES = ("B1", "B2", "B3", "B4", "OFF")
P_NEVER, P_WARF_ONLY = 0.15, 0.3
OUT_DIR = os.path.expanduser("~/mimic_task/state_bench/v2")         # v2 (22 Nov): orders ended before admission set aside
SUMMARY = os.path.join(REPO, "results", "state_bench_build_v2.json")


def has(name, words):
    n = name.lower()
    return any(w in n for w in words)


def systemic(route):
    r = (route or "").strip().upper()
    return MUTANT == "local_counts" or any(r == s or r.startswith(s + " ") or r.startswith(s + "/") for s in SYSTEMIC)


def gap_token(dt):
    if dt <= 0:
        return None
    h = dt / H
    for lim, tok in GAPS:
        if h < lim:
            return tok
    return "DT5"


def q(xs):
    if not len(xs):
        return None
    a = np.asarray(xs, float)
    return [round(float(np.percentile(a, p)), 1) for p in (10, 50, 90)] + [round(float(a.max()), 1)]

# ----------------------------------------------------------------------------- med streams


def med_events(admit, disch, orders):
    """orders: [(start, stop or None, token, is_warfarin, is_interacting)] -> list of groups
    (time, [(kind '+'/'-', order index)]) in time order; within a time, stops before starts."""
    ev = collections.defaultdict(list)
    for k, (s, e, _, _, _) in enumerate(orders):
        ev[s].append(("+", k))
        if e is not None and s < e < disch:
            ev[e].append(("-", k))
    return [(t, sorted(ev[t], key=lambda z: z[0] != "-")) for t in sorted(ev)]


def med_stream(admit, disch, orders, vocab, rng, nq, warf_adm, stats):
    """-> (tokens, labels). labels: [pos, answer, task, kind, since, events_so_far]."""
    groups = med_events(admit, disch, orders)
    cnt, ever = collections.Counter(), set()
    last = {}
    warf_n = inter_n = 0
    ever_both = False
    both_prev = False
    last_alert_ev = 0
    tokens, labels = [], []
    n_ev = 0
    prev_t = admit
    chosen = set(rng.sample(range(len(groups)), min(nq, len(groups))))
    chosen_alert = set(rng.sample(range(len(groups)), min(nq // 2, len(groups)))) if warf_adm else set()
    top = [d for d in vocab["drugs"][:100]]
    for g, (t, evs) in enumerate(groups):
        gt = gap_token(t - prev_t)
        if gt:
            tokens.append(gt)
        prev_t = t
        for kind, k in evs:
            _, _, tok, is_w, is_i = orders[k]
            if kind == "+":
                cnt[tok] += 1
                ever.add(tok)
            else:
                if MUTANT == "count_ignored":
                    cnt[tok] = 0
                else:
                    cnt[tok] -= 1
            if is_w:
                warf_n += 1 if kind == "+" else -1
            if is_i:
                inter_n += 1 if kind == "+" else -1
            n_ev += 1
            last[tok] = n_ev
            if is_w or is_i:
                last_alert_ev = n_ev
            tokens += [kind, tok if tok in vocab["index"] else "drug_other"]
        both = warf_n > 0 and inter_n > 0
        if both and not both_prev:
            stats["alert_episodes"] += 1
        if both_prev and not both:
            stats["alert_episodes_ended"] += 1
        both_prev = both
        ever_both |= both
        if g in chosen:
            act = [d for d in ever if cnt[d] > 0 and d in vocab["index"]]
            stp = [d for d in ever if cnt[d] <= 0 and d in vocab["index"]]
            nev = [d for d in top if d not in ever]
            pick = None
            if nev and rng.random() < P_NEVER:
                pick = ("NEVER", rng.choice(nev))
            else:
                opts = [o for o in (("ACTIVE", act), ("STOPPED", stp)) if o[1]]
                if opts:
                    kname, pool = rng.choice(opts)
                    pick = (kname, rng.choice(sorted(pool)))
            if pick:
                kname, d = pick
                tokens += ["?", d]
                labels.append([len(tokens) - 1, "YES" if kname == "ACTIVE" else "NO", "T1", kname, n_ev - last.get(d, 0), n_ev])
                if MUTANT == "answer_in_stream":
                    tokens.append(labels[-1][1])
        if g in chosen_alert and (warf_n > 0 or ever_both):
            kname = "ON" if both else ("ENDED" if ever_both else "WARFARIN_ONLY")
            if kname != "WARFARIN_ONLY" or rng.random() < P_WARF_ONLY:
                tokens.append("?ALERT")
                labels.append([len(tokens) - 1, "YES" if both else "NO", "T2", kname, n_ev - last_alert_ev, n_ev])
    return tokens, labels


def med_orders(rows, admit, disch):
    """rows: [(start str, stop str, type, drug, route)] -> orders for med_stream, and counts set aside."""
    out, aside = [], collections.Counter()
    for s, e, typ, drug, route in rows:
        if typ not in mt.KEEP_TYPES:
            aside["base_rows"] += 1; continue
        st, en = L._ts(s), L._ts(e)
        if st is None:
            aside["no_start"] += 1; continue
        if en is not None and en <= st:
            aside["stop_not_after_start"] += 1; continue
        if en is not None and en <= admit and MUTANT != "keep_ended_before_admission":
            aside["ended_before_admission"] += 1; continue      # stopped before the stay began: never active in it
        if st >= disch:
            aside["after_discharge"] += 1; continue
        name = mt.token(m1.norm_drug(drug))
        sysr = systemic(route)
        tok = name if sysr else name + "_local"
        is_w = has(name, WARFARIN) and sysr
        is_i = has(name, INTERACT) and sysr
        if is_i and not sysr:
            aside["interacting_local"] += 1
        out.append((max(st, admit), en, tok, is_w, is_i))
    return out, aside

# ----------------------------------------------------------------------------- icu streams


def drip_items(d_items_rows):
    """-> {itemid: label} for medication items (not fluids or carriers)."""
    keep = {}
    for itemid, label, category in d_items_rows:
        lab = label.lower()
        if "fluid" in (category or "").lower() or has(lab + " ", FLUID_WORDS):
            continue
        keep[int(itemid)] = label
    return keep


def make_bands(train_rates):
    """{drug: [rates in its main unit]} -> {drug: three quartile edges}."""
    out = {}
    for d, rs in train_rates.items():
        a = np.asarray(rs, float)
        if len(a) >= 20:
            out[d] = [float(np.percentile(a, p)) for p in (25, 50, 75)]
    return out


def band(edges, rate):
    return VALUES[int(np.searchsorted(edges, rate, side="right"))]


def icu_events(rows, bands):
    """rows: [(start, end, drug, rate, link)] -> list of (time, [(drug, value)]) with one pair per drug per time."""
    starts = collections.defaultdict(list)
    ends = collections.defaultdict(list)
    for r in rows:
        starts[r[0]].append(r)
        ends[r[1]].append(r)
    continuing = {(r[4], r[0]) for r in rows}           # (link, time) at which some row of that order starts
    active = collections.defaultdict(dict)               # drug -> {link: (value, set_time)}
    out = []
    for t in sorted(set(starts) | set(ends)):
        touched = []
        for s, e, d, rate, link in ends.get(t, []):
            if (link, t) in continuing and MUTANT != "pair_per_row":
                continue                                  # a rate change: the next row overwrites
            active[d].pop(link, None)
            touched.append(d)
            if MUTANT == "pair_per_row" and not active[d]:
                out.append((t, [(d, "OFF")]))
        for s, e, d, rate, link in starts.get(t, []):
            active[d][link] = (band(bands[d], rate), t)
            touched.append(d)
        pairs = []
        for d in dict.fromkeys(touched):
            if active[d]:
                v = max(active[d].values(), key=lambda z: z[1])[0]
            else:
                v = "OFF"
            pairs.append((d, v))
        out.append((t, pairs))
    return out


def icu_stream(intime, rows, bands, vocab, rng, nq, stats):
    groups = icu_events(rows, bands)
    cur, ran, last = {}, set(), {}
    tokens, labels = [], []
    n_ev, prev_t = 0, intime
    changes = 0
    best_on = 0
    chosen = set(rng.sample(range(len(groups)), min(nq, len(groups))))
    top = vocab["drips"][:60]
    for g, (t, pairs) in enumerate(groups):
        gt = gap_token(t - prev_t)
        if gt:
            tokens.append(gt)
        prev_t = t
        for d, v in pairs:
            if cur.get(d, "OFF") != "OFF" and v != "OFF":
                changes += 1
            cur[d] = v
            if v != "OFF":
                ran.add(d)
            n_ev += 1
            last[d] = n_ev
            tokens += [d if d in vocab["dindex"] else "drip_other", v]
        best_on = max(best_on, sum(v != "OFF" for v in cur.values()))
        if g in chosen:
            on = [d for d in ran if cur.get(d, "OFF") != "OFF" and d in vocab["dindex"]]
            off = [d for d in ran if cur.get(d, "OFF") == "OFF" and d in vocab["dindex"]]
            nev = [d for d in top if d not in ran]
            pick = None
            if nev and rng.random() < P_NEVER:
                pick = ("NEVER", rng.choice(nev))
            else:
                opts = [o for o in (("ON", on), ("OFF_AFTER", off)) if o[1]]
                if opts:
                    kname, pool = rng.choice(opts)
                    pick = (kname, rng.choice(sorted(pool)))
            if pick:
                kname, d = pick
                tokens += ["?", d]
                labels.append([len(tokens) - 1, cur.get(d, "OFF"), "T3", kname, n_ev - last.get(d, 0), n_ev])
                if MUTANT == "answer_in_stream":
                    tokens.append(labels[-1][1])
    stats["stays_viable"] += int(best_on >= 2 and changes >= 20)
    return tokens, labels

# ----------------------------------------------------------------------------- scores the trainer will use


def state_accuracy(labels, pred_fn):
    """labels: [(answer, task, kind)]; pred_fn(task, kind) -> answer of a fixed rule. Mean accuracy over the two
    kinds per task that a list ignoring stops gets right and wrong."""
    pairs = {"T1": ("ACTIVE", "STOPPED"), "T2": ("ON", "ENDED"), "T3": ("ON", "OFF_AFTER")}
    out = {}
    for task, kinds in pairs.items():
        accs = []
        for k in kinds:
            sel = [a for a, t, kk in labels if t == task and kk == k]
            if sel:
                accs.append(sum(pred_fn(task, k, a) == a for a in sel) / len(sel))
        out[task] = sum(accs) / len(accs) if len(accs) == 2 else None
    return out


def ignore_stops(task, kind, answer):
    """A list that never removes anything: whatever was ever started is still on (for T3 it remembers the last band
    set, which for ON queries is the right one)."""
    if task in ("T1", "T2"):
        return "NO" if kind in ("NEVER", "WARFARIN_ONLY") else "YES"
    return "OFF" if kind == "NEVER" else (answer if kind == "ON" else "B2")

# ----------------------------------------------------------------------------- the build


def build(mimic_dir, out_dir, train_adm, eval_adm, nq, nq_icu, min_count, limit_adm=0, verbose=True, parts=4):
    say = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    for f in [L.FILES["admissions"], L.FILES["prescriptions"]] + list(ICU.values()):
        if not os.path.exists(os.path.join(mimic_dir, f)):
            raise SystemExit(f"not found under {mimic_dir}: {f}")
    os.makedirs(out_dir, exist_ok=True)
    adm = {}
    for subj, hadm, a, b in m1.rows(os.path.join(mimic_dir, L.FILES["admissions"]), ["subject_id", "hadm_id", "admittime", "dischtime"]):
        ta, tb = L._ts(a), L._ts(b)
        if hadm and ta and tb and tb > ta:
            adm[int(hadm)] = (subj, ta, tb)
    splits = mt.make_splits({v[0] for v in adm.values()})
    if MUTANT == "split_by_admission":
        hs = sorted(adm); random.Random(1).shuffle(hs)
        split_of = {h: ("train" if i < 0.8 * len(hs) else "dev" if i < 0.9 * len(hs) else "test") for i, h in enumerate(hs)}
    else:
        split_of = {h: splits[adm[h][0]] for h in adm}
    rng = random.Random(SEED)
    chosen = {}
    for sp, k in (("train", train_adm), ("dev", eval_adm), ("test", eval_adm)):
        hs = sorted(h for h in adm if split_of[h] == sp)
        for h in rng.sample(hs, min(k, limit_adm or k, len(hs))):
            chosen[h] = sp
    stats = {sp: collections.Counter() for sp in ("train", "dev", "test")}
    # ---- med: vocabulary from the training split (one pass), then the streams (one pass per part)
    rx_path = os.path.join(mimic_dir, L.FILES["prescriptions"])
    cols = ["hadm_id", "starttime", "stoptime", "drug_type", "drug", "route"]
    freq = collections.Counter()
    warf_adm = set()
    seen = collections.defaultdict(set)
    for hadm, s, e, typ, drug, route in m1.rows(rx_path, cols):
        if not hadm or int(hadm) not in chosen or typ not in mt.KEEP_TYPES:
            continue
        h = int(hadm)
        name = mt.token(m1.norm_drug(drug))
        tok = name if systemic(route) else name + "_local"
        if has(name, WARFARIN):
            warf_adm.add(h)
        if chosen[h] == "train" and tok not in seen[h]:
            seen[h].add(tok)
            freq[tok] += 1
    seen = None
    forced = sorted(t for t in freq if has(t, WARFARIN + INTERACT) and not t.endswith("_local"))
    drugs = [t for t, n in freq.most_common() if n >= min_count]
    drugs += [t for t in forced if t not in drugs]
    say(f"admissions sampled: {m1.fmt(len(chosen))}; medicine vocabulary {len(drugs)} (seen at least {min_count} times in train, plus "
        f"{len(forced)} warfarin / interacting names) ({(time.time() - t0) / 60:.1f} min)", flush=True)
    vocab = {"drugs": drugs, "index": set(drugs)}
    files = {sp: open(os.path.join(out_dir, f"med_{sp}.jsonl"), "w") for sp in ("train", "dev", "test")}
    lens = collections.defaultdict(list)
    lab_rows = collections.defaultdict(list)
    for part in range(parts):
        per = collections.defaultdict(list)
        for hadm, s, e, typ, drug, route in m1.rows(rx_path, cols):
            if hadm and int(hadm) in chosen and int(hadm) % parts == part:
                per[int(hadm)].append((s, e, typ, drug, route))
        for h in sorted(per):
            sp = chosen[h]
            _, admit, disch = adm[h]
            orders, aside = med_orders(per[h], admit, disch)
            stats[sp].update({f"aside_{k}": v for k, v in aside.items()})
            if not orders:
                continue
            toks, labs = med_stream(admit, disch, orders, vocab, random.Random(SEED * 7919 + h), nq, h in warf_adm, stats[sp])
            files[sp].write(json.dumps({"tokens": toks, "labels": labs}) + "\n")
            stats[sp]["med_streams"] += 1
            stats[sp]["warfarin_streams"] += int(h in warf_adm)
            lens[("med", sp)].append(len(toks))
            for lb in labs:
                stats[sp][f"q_{lb[2]}_{lb[3]}"] += 1
                lab_rows[sp].append((lb[1], lb[2], lb[3]))
        say(f"  med part {part + 1}/{parts} written ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for f in files.values():
        f.close()
    # ---- icu
    items = drip_items(m1.rows(os.path.join(mimic_dir, ICU["d_items"]), ["itemid", "label", "category"]))
    stay_of = {}
    for stay, hadm, intime in m1.rows(os.path.join(mimic_dir, ICU["icustays"]), ["stay_id", "hadm_id", "intime"]):
        if hadm and int(hadm) in adm:
            stay_of[int(stay)] = (split_of[int(hadm)], L._ts(intime))
    rows = collections.defaultdict(list)
    units = collections.defaultdict(collections.Counter)
    icols = ["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "linkorderid", "ordercategoryname"]
    for stay, s, e, itemid, rate, uom, link, cat in m1.rows(os.path.join(mimic_dir, ICU["inputevents"]), icols):
        if not stay or not rate or int(stay) not in stay_of or "drip" not in (cat or "").lower() or int(itemid) not in items:
            continue
        st, en = L._ts(s), L._ts(e)
        if st is None or en is None or en <= st:
            continue
        d = mt.token(items[int(itemid)].lower())
        rows[int(stay)].append((st, en, d, float(rate), uom, link))
        units[d][uom] += 1
    main_unit = {d: c.most_common(1)[0][0] for d, c in units.items()}
    train_rates = collections.defaultdict(list)
    drip_freq = collections.Counter()
    for stay, rs in rows.items():
        if stay_of[stay][0] == "train" or MUTANT == "bands_all_splits":
            for st, en, d, rate, uom, link in rs:
                if uom == main_unit[d]:
                    train_rates[d].append(rate)
        if stay_of[stay][0] == "train":
            drip_freq.update({d for _, _, d, _, _, _ in rs})
    bands = make_bands(train_rates)
    drips = [d for d, n in drip_freq.most_common() if n >= min_count and d in bands]
    vocab.update(drips=drips, dindex=set(drips))
    ifiles = {sp: open(os.path.join(out_dir, f"icu_{sp}.jsonl"), "w") for sp in ("train", "dev", "test")}
    written = collections.Counter()
    for stay in sorted(rows):
        sp, intime = stay_of[stay]
        if limit_adm and written[sp] >= limit_adm:
            continue
        written[sp] += 1
        rs = [(st, en, d, rate, link) for st, en, d, rate, uom, link in rows[stay] if d in bands and uom == main_unit[d]]
        if not rs:
            continue
        toks, labs = icu_stream(intime or min(r[0] for r in rs), rs, bands, vocab, random.Random(SEED * 104729 + stay), nq_icu, stats[sp])
        ifiles[sp].write(json.dumps({"tokens": toks, "labels": labs}) + "\n")
        stats[sp]["icu_streams"] += 1
        lens[("icu", sp)].append(len(toks))
        for lb in labs:
            stats[sp][f"q_{lb[2]}_{lb[3]}"] += 1
            lab_rows[sp].append((lb[1], lb[2], lb[3]))
    for f in ifiles.values():
        f.close()
    with open(os.path.join(out_dir, "vocab.json"), "w") as f:
        json.dump({"drugs": drugs, "drips": drips, "values": list(VALUES), "gaps": [g for _, g in GAPS] + ["DT5"]}, f)
    with open(os.path.join(out_dir, "bands.json"), "w") as f:
        json.dump({d: {"edges": e, "unit": main_unit[d]} for d, e in bands.items()}, f)
    res = {"meta": dict(train_adm=train_adm, eval_adm=eval_adm, limit_adm=limit_adm, nq=nq, nq_icu=nq_icu, min_count=min_count, seed=SEED,
                        medicine_vocab=len(drugs), drip_vocab=len(drips), drips_kept=drips[:30],
                        patients_in_two_splits=_overlap(chosen, adm), out_dir_inside_repo=not m1.data_dir_ok(out_dir)),
           "splits": {}, "minutes": None}
    for sp in ("train", "dev", "test"):
        c = stats[sp]
        res["splits"][sp] = {k: m1.sup(v) for k, v in sorted(c.items())}
        res["splits"][sp]["med_tokens"] = q(lens[("med", sp)])
        res["splits"][sp]["icu_tokens"] = q(lens[("icu", sp)])
    res["dev_ignore_stops_state_accuracy"] = state_accuracy(lab_rows["dev"], ignore_stops)
    res["recount"] = {"T2_alert_episodes_ended_train_dev": stats["train"]["alert_episodes_ended"] + stats["dev"]["alert_episodes_ended"],
                      "T3_stays_viable_train_dev": stats["train"]["stays_viable"] + stats["dev"]["stays_viable"]}
    res["minutes"] = (time.time() - t0) / 60
    return res


def _overlap(chosen, adm):
    by = collections.defaultdict(set)
    for h, sp in chosen.items():
        by[adm[h][0]].add(sp)
    return sum(len(v) > 1 for v in by.values())


def summary(res):
    m, s = res["meta"], res["splits"]
    lines = [f"State-tracking benchmark build: medicine vocabulary {m['medicine_vocab']}, drip vocabulary {m['drip_vocab']}; "
             f"patients in two splits {m['patients_in_two_splits']}; streams written outside the repository: {not m['out_dir_inside_repo']}"]
    for sp in ("train", "dev", "test"):
        c = s[sp]
        lines.append(f"  {sp:<5} med streams {c.get('med_streams', 0)} (warfarin {c.get('warfarin_streams', 0)}), tokens {c['med_tokens']}; "
                     f"icu streams {c.get('icu_streams', 0)}, tokens {c['icu_tokens']}")
        lines.append(f"        queries T1 active {c.get('q_T1_ACTIVE', 0)} stopped {c.get('q_T1_STOPPED', 0)} never {c.get('q_T1_NEVER', 0)}; "
                     f"T2 on {c.get('q_T2_ON', 0)} ended {c.get('q_T2_ENDED', 0)} warfarin-only {c.get('q_T2_WARFARIN_ONLY', 0)}; "
                     f"T3 on {c.get('q_T3_ON', 0)} off-after {c.get('q_T3_OFF_AFTER', 0)} never {c.get('q_T3_NEVER', 0)}")
    r = res["recount"]
    lines.append(f"  recount: T2 alert episodes ending by a stop (systemic routes only, train + dev) {m1.sup(r['T2_alert_episodes_ended_train_dev'])}; "
                 f"T3 stays with >= 2 medication drips at once and >= 20 rate changes (train + dev) {m1.sup(r['T3_stays_viable_train_dev'])}")
    lines.append("  orders set aside as ended before admission (train / dev / test): "
                 + " / ".join(str(s[sp].get("aside_ended_before_admission", 0)) for sp in ("train", "dev", "test")))
    lines.append(f"  a list that ignores stops, dev state accuracy (must be 0.5): {res['dev_ignore_stops_state_accuracy']}")
    lines.append(f"  drips kept (most frequent): {', '.join(m['drips_kept'])}")
    lines.append(f"BUILD DONE ({res['minutes']:.0f} min)")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- self-test


def _write_tables(d, n=60):
    os.makedirs(os.path.join(d, "hosp"), exist_ok=True)
    os.makedirs(os.path.join(d, "icu"), exist_ok=True)
    T0 = datetime(2150, 1, 1)
    rx_cols = m1._fake_tables()["prescriptions"][0]
    iso = lambda x: x.isoformat(sep=" ")          # noqa: E731
    adm, rx, stays, inp = [], [], [], []
    for p in range(n):
        subj, hadm, stay = str(10000000 + p // 2), str(2000000 + p), str(30000000 + p)
        a0 = T0 + timedelta(days=20 * p)
        a1 = a0 + timedelta(hours=400)
        adm.append([subj, hadm, iso(a0), iso(a1)] + [""] * 12)

        def order(drug, s_h, e_h, route="PO"):
            r = [""] * len(rx_cols)
            r[0], r[1], r[6], r[7], r[8], r[9] = subj, hadm, iso(a0 + timedelta(hours=s_h)), iso(a0 + timedelta(hours=e_h)) if e_h else "", "MAIN", drug
            r[rx_cols.index("route")] = route
            rx.append(r)
        order("Warfarin", 10, 200)
        order("Fluconazole", 50, 100)
        order("Metronidazole", 120, 300, route="TP")           # local: must not raise the alert
        order("Acetaminophen", 5, 60)
        order("Acetaminophen", 40, 120)                        # overlaps: still active after 60 h
        order("Lisinopril", 30, 35)
        stays.append([subj, hadm, stay, "MICU", "MICU", iso(a0), iso(a0 + timedelta(hours=48)), "2"])
        for k, r_ in enumerate((0.05 + 0.01 * p, 0.10 + 0.01 * p, 0.20 + 0.01 * p)):   # one order, two rate changes, then off
            s = a0 + timedelta(hours=k)
            inp.append([subj, hadm, stay, iso(s), iso(s + timedelta(hours=1)), "221906", f"{r_:.3f}", "mcg/kg/min", "1", "01-Drips"])
        inp.append([subj, hadm, stay, iso(a0 + timedelta(hours=1)), iso(a0 + timedelta(hours=5)), "222168", f"{20 + p}", "mcg/kg/min", "2", "01-Drips"])
        inp.append([subj, hadm, stay, iso(a0 + timedelta(hours=1)), iso(a0 + timedelta(hours=5)), "225158", "50", "mL/hour", "2", "01-Drips"])
        inp.append([subj, hadm, stay, iso(a0 + timedelta(hours=2)), iso(a0 + timedelta(hours=3)), "222168", "999", "mcg/kg/min", "9", "05-Med Bolus"])
    tables = {L.FILES["admissions"]: (m1._fake_tables()["admissions"][0], adm), L.FILES["prescriptions"]: (rx_cols, rx),
              ICU["icustays"]: (["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime", "los"], stays),
              ICU["inputevents"]: (["subject_id", "hadm_id", "stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "linkorderid",
                                    "ordercategoryname"], inp),
              ICU["d_items"]: (["itemid", "label", "category"], [["221906", "Norepinephrine", "Medications"], ["222168", "Propofol", "Medications"],
                                                                  ["225158", "NaCl 0.9%", "Fluids/Intake"]])}
    for path, (c, r) in tables.items():
        with gzip.open(os.path.join(d, path), "wt", newline="") as f:
            w = csv.writer(f); w.writerow(c); w.writerows(r)


def _replay_med(admit, disch, orders, t):
    """Independent answer for T1/T2 at time t (after all events at t): (active tokens, alert)."""
    act = collections.Counter()
    w = i = 0
    for s, e, tok, is_w, is_i in orders:
        if s <= t and (e is None or e >= disch or t < e):
            act[tok] += 1
            w += is_w
            i += is_i
    return {k for k, v in act.items() if v > 0}, (w > 0 and i > 0)


def _checks():
    c = []
    H_ = H
    a0, a1 = 0.0, 400 * H_
    rows = [("2150-01-01 10:00:00", "2150-01-09 08:00:00", "MAIN", "Warfarin", "PO"),
            ("2150-01-03 02:00:00", "2150-01-05 04:00:00", "MAIN", "Fluconazole", "PO"),
            ("2150-01-06 00:00:00", "2150-01-13 12:00:00", "MAIN", "Metronidazole", "TP"),
            ("2150-01-01 05:00:00", "2150-01-03 12:00:00", "MAIN", "Acetaminophen", "PO"),
            ("2150-01-02 16:00:00", "2150-01-06 00:00:00", "MAIN", "Acetaminophen", "PO"),
            ("2150-01-02 06:00:00", "2150-01-02 11:00:00", "BASE", "Sodium Chloride", "IV"),
            ("2149-12-31 20:00:00", "2149-12-31 23:00:00", "MAIN", "Lisinopril", "PO")]       # ended before admission
    base = L._ts("2150-01-01 00:00:00")
    orders, aside = med_orders(rows, base, base + 400 * H_)
    toks = [o[2] for o in orders]
    c.append((f"orders: base rows and an order ended before admission set aside, local route marked and not interacting ({toks}, {dict(aside)})",
              toks == ["warfarin", "fluconazole", "metronidazole_local", "acetaminophen", "acetaminophen"] and aside["base_rows"] == 1
              and aside["ended_before_admission"] == 1
              and [o[4] for o in orders] == [False, True, False, False, False] and orders[0][3]))
    vocab = {"drugs": ["acetaminophen", "warfarin", "fluconazole", "metronidazole_local", "lisinopril"], "index": None}
    vocab["index"] = set(vocab["drugs"])
    ok, kinds = True, collections.Counter()
    groups = med_events(base, base + 400 * H_, orders)
    ev_times = [t for t, evs in groups for _ in evs]
    for seed in range(20):                       # many query placements, so every moment is asked about
        st = collections.Counter()
        tk, lb = med_stream(base, base + 400 * H_, orders, vocab, random.Random(seed), 50, True, st)
        for pos, ans, task, kind, since, n_ev in lb:
            act, alert = _replay_med(base, base + 400 * H_, orders, ev_times[n_ev - 1])
            if task == "T1":
                ok &= (ans == "YES") == (tk[pos] in act) and tk[pos - 1] == "?" and (kind == "ACTIVE") == (ans == "YES")
            else:
                ok &= (ans == "YES") == alert and tk[pos] == "?ALERT"
            kinds[(task, kind)] += 1
    c.append((f"med labels agree with an independent replay at every query; queries of each kind present ({dict(kinds)})",
              ok and kinds[("T1", "STOPPED")] > 0 and kinds[("T1", "ACTIVE")] > 0 and kinds[("T2", "ON")] > 0 and kinds[("T2", "ENDED")] > 0))
    n_events = sum(len(e) for _, e in groups)
    n_gap = sum(t in [g_ for _, g_ in GAPS] + ["DT5"] for t in tk)
    n_q = sum(t in ("?",) for t in tk) * 2 + sum(t == "?ALERT" for t in tk)
    c.append((f"no answer enters the stream: tokens = 2 per event + gap tokens + query tokens ({len(tk)} = {2 * n_events} + {n_gap} + {n_q})",
              len(tk) == 2 * n_events + n_gap + n_q and "YES" not in tk and "NO" not in tk))
    c.append((f"alert episodes: one, ending when fluconazole stops; the local metronidazole does not start another ({st['alert_episodes']}, {st['alert_episodes_ended']})",
              st["alert_episodes"] == 1 and st["alert_episodes_ended"] == 1))
    bands = {"nore": [1.0, 2.0, 3.0], "prop": [10.0, 20.0, 30.0]}
    rows3 = [(0.0, 10.0, "nore", 0.5, "a"), (10.0, 20.0, "nore", 2.5, "a"), (20.0, 30.0, "nore", 3.5, "a"), (5.0, 15.0, "prop", 25.0, "b")]
    ev = icu_events(rows3, bands)
    flat = [(t, d, v) for t, ps in ev for d, v in ps]
    c.append((f"icu: a rate change of the same order overwrites (no OFF between), the order's end gives OFF, one pair per drug per time ({flat})",
              flat == [(0.0, "nore", "B1"), (5.0, "prop", "B3"), (10.0, "nore", "B3"), (15.0, "prop", "OFF"), (20.0, "nore", "B4"), (30.0, "nore", "OFF")]))
    c.append(("bands: quartile edges, value by edge", band([1.0, 2.0, 3.0], 0.5) == "B1" and band([1.0, 2.0, 3.0], 2.0) == "B3" and band([1.0, 2.0, 3.0], 9) == "B4"))
    lab = [("YES", "T1", "ACTIVE"), ("NO", "T1", "STOPPED"), ("YES", "T2", "ON"), ("NO", "T2", "ENDED"), ("B2", "T3", "ON"), ("OFF", "T3", "OFF_AFTER")]
    c.append(("a list that ignores stops scores 0.5 state accuracy on every task", state_accuracy(lab, ignore_stops) == {"T1": 0.5, "T2": 0.5, "T3": 0.5}))
    with tempfile.TemporaryDirectory() as d:
        _write_tables(d)
        out = os.path.join(d, "out")
        res = build(d, out, train_adm=100, eval_adm=100, nq=6, nq_icu=4, min_count=1, verbose=False)
        icu_dev = [json.loads(l) for l in open(os.path.join(out, "icu_dev.jsonl"))]
        bands_j = json.load(open(os.path.join(out, "bands.json")))
    edges = bands_j.get("norepinephrine", {}).get("edges", [0, 0, 0])
    sp_of = mt.make_splits({str(10000000 + p // 2) for p in range(60)})
    train_r = [r_ + 0.01 * p for p in range(60) if sp_of[str(10000000 + p // 2)] == "train" for r_ in (0.05, 0.10, 0.20)]
    want = [float(np.percentile(train_r, x)) for x in (25, 50, 75)]
    pedges = bands_j.get("propofol", {}).get("edges", [0, 0, 999])
    c.append((f"build: fluids and boluses dropped from the drips ({sorted(bands_j)}); no patient in two splits; streams in all three splits",
              sorted(bands_j) == ["norepinephrine", "propofol"] and res["meta"]["patients_in_two_splits"] == 0
              and all(res["splits"][sp].get("med_streams", 0) for sp in ("train", "dev", "test"))))
    c.append((f"bands are the quartiles of the training split's rates only (norepinephrine {[round(x, 3) for x in edges]} against "
              f"{[round(x, 3) for x in want]}); the propofol bolus of 999 is not a drip ({pedges})",
              np.allclose(edges, want) and pedges[2] < 100))
    c.append(("the summary holds no identifier or date", m1.LEAK_RE.search(json.dumps(res)) is None))
    c.append((f"dev: a list that ignores stops scores 0.5 ({res['dev_ignore_stops_state_accuracy']})",
              all(v in (0.5, None) for v in res["dev_ignore_stops_state_accuracy"].values()) and res["dev_ignore_stops_state_accuracy"]["T1"] == 0.5))
    return c


MUTANTS = ["count_ignored", "local_counts", "pair_per_row", "answer_in_stream", "split_by_admission", "bands_all_splits",
           "keep_ended_before_admission"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<20} ({len(failed)} fail: {failed[0][:70] if failed else '-'})", flush=True)
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nstate_bench_build self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mimic_dir", default=os.path.expanduser("~/mimic/3.1"))
    ap.add_argument("--out_dir", default=OUT_DIR)
    ap.add_argument("--summary", default=SUMMARY)
    ap.add_argument("--train_adm", type=int, default=150000)
    ap.add_argument("--eval_adm", type=int, default=20000, help="admissions sampled for dev and for test, each")
    ap.add_argument("--nq", type=int, default=8, help="T1 queries per medication stream (T2: half as many, in warfarin admissions)")
    ap.add_argument("--nq_icu", type=int, default=8)
    ap.add_argument("--min_count", type=int, default=20)
    ap.add_argument("--limit_adm", type=int, default=0)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    out_dir = os.path.expanduser(a.out_dir)
    if not m1.data_dir_ok(a.mimic_dir) or not m1.data_dir_ok(out_dir):
        sys.exit("the MIMIC folder and the output folder must be outside the repository (data use agreement)")
    if not selftest():
        sys.exit("self-test fails; refusing to build")
    res = build(os.path.expanduser(a.mimic_dir), out_dir, a.train_adm, a.eval_adm, a.nq, a.nq_icu, a.min_count, a.limit_adm)
    if m1.LEAK_RE.search(json.dumps(res)):
        sys.exit("STOPPED: the summary contains something shaped like an identifier or a date; nothing written to the repository")
    with open(a.summary, "w") as f:
        json.dump(res, f, indent=1)
    s = summary(res)
    print("\n" + s)
    with open(a.summary.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
