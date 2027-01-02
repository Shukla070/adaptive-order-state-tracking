"""Selects a small set of hospital stays for the local medication-status demo (work/clinic_app.py).

RUN LOCALLY. Reads the MIMIC-IV tables and the benchmark's vocabulary and dose bands; writes one JSON file outside
the repository. Only stays of patients in the VALIDATION part of the benchmark's patient split are eligible, so no
exported patient was used to train any model. No identifiers and no calendar dates are written: times are hours
from admission, plus the admission's clock time of day; ICU order links are renumbered. Prints counts only.

Chosen to show what the tool must get right: a medicine stopped and restarted, two overlapping orders of one
medicine, a warfarin interaction that starts and later ends, and ICU infusions titrated over time.

    python work/clinic_export.py --selftest
    python work/clinic_export.py --mimic_dir ~/mimic/3.1
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import re
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import lab_signal_screen as L      # noqa: E402
import mimic_screen as m1          # noqa: E402
import mimic_task as mt            # noqa: E402
import state_bench_build as B      # noqa: E402

MUTANT = None                      # set only by the self-test
OUT = os.path.expanduser("~/mimic_task/clinic/patients.json")
STREAMS = B.OUT_DIR
N_PATIENTS = 12
MAX_MED_TOK, MAX_ICU_TOK = 1500, 2500
MIN_MED_EVENTS = 10
SEED = 20261124
H = B.H
ADM_TYPES = (("EMER", "Emergency"), ("URGENT", "Urgent"), ("ELECTIVE", "Elective"), ("OBSERVATION", "Observation"),
             ("SURGICAL SAME DAY", "Same-day surgery"))


def plain_type(s):
    u = (s or "").upper()
    for key, name in ADM_TYPES:
        if key in u:
            return name
    return (s or "").title() or "Admission"


def med_flags(groups, orders):
    """Record facts that make a stay a good demonstration: restart, overlapping orders, an interaction that ends."""
    cnt = collections.Counter()
    stopped_once, restart, overlap = set(), False, False
    w = i = 0
    alert_on = alert_ended = False
    for _, evs in groups:
        for kind, k in evs:
            tok, is_w, is_i = orders[k][2], orders[k][3], orders[k][4]
            if kind == "+":
                if tok in stopped_once and cnt[tok] == 0:
                    restart = True
                cnt[tok] += 1
                overlap |= cnt[tok] >= 2
            else:
                cnt[tok] -= 1
                if cnt[tok] == 0:
                    stopped_once.add(tok)
            w += (1 if kind == "+" else -1) * is_w
            i += (1 if kind == "+" else -1) * is_i
        both = w > 0 and i > 0
        alert_ended |= alert_on and not both
        alert_on = both
    return {"restart": restart, "overlap": overlap, "alert_ended": alert_ended, "events": sum(len(e) for _, e in groups)}


def icu_flags(groups):
    cur, best, changes = {}, 0, 0
    for _, pairs in groups:
        for d, v in pairs:
            if cur.get(d, "OFF") != "OFF" and v != "OFF" and v != cur[d]:
                changes += 1
            cur[d] = v
        best = max(best, sum(v != "OFF" for v in cur.values()))
    return {"most_at_once": best, "level_changes": changes}


def export(mimic_dir, streams, out, n=N_PATIENTS, seed=SEED, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    vj = json.load(open(os.path.join(streams, "vocab.json")))
    vocab = {"drugs": vj["drugs"], "index": set(vj["drugs"]), "drips": vj["drips"], "dindex": set(vj["drips"])}
    bands_j = json.load(open(os.path.join(streams, "bands.json")))
    edges = {d: v["edges"] for d, v in bands_j.items()}
    # admissions and the benchmark's patient split (same rule and seed as state_bench_build)
    adm, atype = {}, {}
    for subj, hadm, a, b, typ in m1.rows(os.path.join(mimic_dir, L.FILES["admissions"]),
                                         ["subject_id", "hadm_id", "admittime", "dischtime", "admission_type"]):
        ta, tb = L._ts(a), L._ts(b)
        if hadm and ta and tb and tb > ta:
            adm[int(hadm)] = (subj, ta, tb, a)
            atype[int(hadm)] = typ
    splits = mt.make_splits({v[0] for v in adm.values()})
    eligible = {h for h, v in adm.items() if MUTANT == "include_train" or splits[v[0]] == "dev"}
    demo = {}
    pfile = os.path.join(mimic_dir, L.FILES["patients"])
    if os.path.exists(pfile):
        subs = {adm[h][0] for h in eligible}
        for subj, sex, age in m1.rows(pfile, ["subject_id", "gender", "anchor_age"]):
            if subj in subs:
                demo[subj] = (sex, int(age) if age else None)
    # ICU stays of eligible admissions
    stays = collections.defaultdict(list)
    for stay, hadm, intime, outtime, unit in m1.rows(os.path.join(mimic_dir, B.ICU["icustays"]),
                                                    ["stay_id", "hadm_id", "intime", "outtime", "first_careunit"]):
        if hadm and int(hadm) in eligible and L._ts(intime):
            stays[int(hadm)].append((int(stay), L._ts(intime), L._ts(outtime), unit))
    # prescriptions: pass 1 finds eligible stays with systemic warfarin; pass 2 keeps rows of the candidates only
    rx_path = os.path.join(mimic_dir, L.FILES["prescriptions"])
    cols = ["hadm_id", "starttime", "stoptime", "drug_type", "drug", "route"]
    warf = set()
    for hadm, s, e, typ, drug, route in m1.rows(rx_path, cols):
        if hadm and int(hadm) in eligible and B.has(drug, B.WARFARIN) and B.systemic(route):
            warf.add(int(hadm))
    cand = (set(stays) | warf) & eligible
    rx = collections.defaultdict(list)
    for hadm, s, e, typ, drug, route in m1.rows(rx_path, cols):
        if hadm and int(hadm) in cand:
            rx[int(hadm)].append((s, e, typ, drug, route))
    # ICU infusions of the candidates' stays, filtered exactly as the benchmark filters them
    items = B.drip_items(m1.rows(os.path.join(mimic_dir, B.ICU["d_items"]), ["itemid", "label", "category"]))
    stay_ids = {s[0] for h in cand for s in stays.get(h, [])}
    irows = collections.defaultdict(list)
    icols = ["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "linkorderid", "ordercategoryname"]
    for stay, s, e, itemid, rate, uom, link, cat in m1.rows(os.path.join(mimic_dir, B.ICU["inputevents"]), icols):
        if not stay or int(stay) not in stay_ids or not rate or int(itemid) not in items:
            continue
        if MUTANT != "keep_fluids" and "drip" not in (cat or "").lower():
            continue
        st, en = L._ts(s), L._ts(e)
        if st is None or en is None or en <= st:
            continue
        d = mt.token(items[int(itemid)].lower())
        if d in edges and uom == bands_j[d]["unit"] or MUTANT == "keep_fluids":
            irows[int(stay)].append((st, en, d, float(rate), link, items[int(itemid)], uom))
    # describe every candidate
    described = []
    for h in sorted(cand):
        subj, admit, disch, a_str = adm[h]
        orders, disp = [], []
        for row in rx.get(h, []):
            o, _ = B.med_orders([row], admit, disch)
            if o:
                orders.append(o[0])
                disp.append((row[3], (row[4] or "").strip()))
        if not orders:
            continue
        groups = B.med_events(admit, disch, orders)
        mtoks, _ = B.med_stream(admit, disch, orders, vocab, random.Random(0), 0, False, collections.Counter())
        mf = med_flags(groups, orders)
        icu = None
        for stay, intime, outtime, unit in sorted(stays.get(h, []), key=lambda z: z[1]):
            rs = irows.get(stay, [])
            if not rs:
                continue
            links = {}
            rows5 = [(st, en, d, rate, links.setdefault(lk, len(links))) for st, en, d, rate, lk, _, _ in rs]
            ig = B.icu_events(rows5, edges) if MUTANT != "keep_fluids" else []
            itoks, _ = B.icu_stream(intime, rows5, edges, vocab, random.Random(0), 0, collections.Counter()) if MUTANT != "keep_fluids" else ([], [])
            icu = {"stay": (intime, outtime, unit), "rows": rs, "rows5": rows5, "flags": icu_flags(ig), "tokens": len(itoks)}
            break
        if mf["events"] < MIN_MED_EVENTS or len(mtoks) > MAX_MED_TOK or (icu and icu["tokens"] > MAX_ICU_TOK):
            continue
        described.append((h, orders, disp, mf, icu, len(mtoks)))
    # choose: interactions that end, then restarts with overlapping orders, then titrated ICU stays
    rng = random.Random(seed)
    rng.shuffle(described)
    picked, used = [], set()

    def take(pred, k):
        for row in described:
            if len(picked) >= n or k <= 0:
                return
            if row[0] not in used and pred(row):
                picked.append(row)
                used.add(row[0])
                k -= 1
    icu_rich = lambda r: r[4] is not None and r[4]["flags"]["most_at_once"] >= 2 and r[4]["flags"]["level_changes"] >= 5  # noqa: E731
    take(lambda r: r[3]["alert_ended"] and r[4] is not None, n // 4)
    take(lambda r: r[3]["alert_ended"], n // 3 - len(picked))
    take(lambda r: r[3]["restart"] and r[3]["overlap"] and icu_rich(r), n // 3)
    take(lambda r: icu_rich(r) and r[3]["restart"], n)
    take(icu_rich, n)
    take(lambda r: True, n)
    # write: hours from admission, no identifiers, no dates
    patients = []
    for j, (h, orders, disp, mf, icu, ntok) in enumerate(picked):
        subj, admit, disch, a_str = adm[h]
        sex, age = demo.get(subj, (None, None))
        clock = (admit % 86400) / H
        p = {"id": f"P{j + 1:02d}", "bed": j + 1, "age": age, "sex": sex, "admission": plain_type(atype.get(h)),
             "admit_clock_h": round(clock, 4), "los_h": round((disch - admit) / H, 4), "flags": mf,
             "med": {"disch_h": round((disch - admit) / H, 4),
                     "orders": [[round((s - admit) / H, 4), None if e is None else round((e - admit) / H, 4), tok, bool(w), bool(i), name, route]
                                for (s, e, tok, w, i), (name, route) in zip(orders, disp)]},
             "icu": None}
        if icu:
            intime, outtime, unit = icu["stay"]
            links = {}
            p["icu"] = {"in_h": round((intime - admit) / H, 4), "out_h": None if outtime is None else round((outtime - admit) / H, 4),
                        "unit": unit, "flags": icu["flags"],
                        "rows": [[round((st - admit) / H, 4), round((en - admit) / H, 4), d, rate,
                                  (lk if MUTANT == "keep_ids" else links.setdefault(lk, len(links))), label, uom]
                                 for st, en, d, rate, lk, label, uom in icu["rows"]]}
        patients.append(p)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump({"patients": patients}, f)
    stats = {"eligible_admissions": len(eligible), "candidates": len(cand), "described": len(described), "exported": len(patients),
             "with_icu": sum(p["icu"] is not None for p in patients), "with_interaction_that_ends": sum(p["flags"]["alert_ended"] for p in patients),
             "with_restart": sum(p["flags"]["restart"] for p in patients), "with_overlap": sum(p["flags"]["overlap"] for p in patients)}
    say("clinic export: " + ", ".join(f"{k.replace('_', ' ')} {m1.fmt(v) if v >= 10 else v}" for k, v in stats.items()))
    return stats, picked, adm

# ----------------------------------------------------------------------------- self-test


def _fake(d):
    mimic, streams = os.path.join(d, "mimic"), os.path.join(d, "streams")
    B._write_tables(mimic, n=120)
    import csv, gzip                                    # noqa: E401  give the order links realistic 7-digit numbers
    path = os.path.join(mimic, B.ICU["inputevents"])
    with gzip.open(path, "rt", newline="") as f:
        rows = list(csv.reader(f))
    k = rows[0].index("linkorderid")
    for r in rows[1:]:
        r[k] = str(5550000 + int(r[k]) * 7 + int(r[rows[0].index("stay_id")]) % 1000)
    with gzip.open(path, "wt", newline="") as f:
        csv.writer(f).writerows(rows)
    B.build(mimic, streams, train_adm=80, eval_adm=20, nq=4, nq_icu=4, min_count=1, verbose=False)
    return mimic, streams


def _checks():
    c = []
    with tempfile.TemporaryDirectory() as d:
        mimic, streams = _fake(d)
        out = os.path.join(d, "clinic", "patients.json")
        stats, picked, adm = export(mimic, streams, out, n=6, verbose=False)
        text = open(out).read()
        js = json.loads(text)
        subs = {v[0] for v in adm.values()}
        splits = mt.make_splits(subs)
        dev_only = all(splits[adm[h][0]] == "dev" for h, *_ in picked)
        c.append((f"only validation-split stays exported ({len(picked)} of {stats['eligible_admissions']} eligible)", dev_only and len(picked) > 0))
        # identifiers and dates: none of the fake tables' subject / admission / stay / order-link numbers, no dates
        ids = set()
        for path, col in ((L.FILES["admissions"], ["subject_id", "hadm_id"]), (B.ICU["icustays"], ["stay_id"]),
                          (B.ICU["inputevents"], ["linkorderid"])):
            for row in m1.rows(os.path.join(mimic, path), col):
                ids.update(x for x in row if x)
        nums = set(re.findall(r"(?<![\d.])\d+(?![\d.])", text))
        leaked = sorted((ids & nums) - {str(i) for i in range(100)})
        c.append((f"no identifier or calendar date written (identifier-shaped numbers found: {leaked[:5]})",
                  not leaked and re.search(r"\d{4}-\d{2}-\d{2}", text) is None))
        # the exported orders reproduce the benchmark's orders exactly
        ok = True
        for p, (h, orders, *_r) in zip(js["patients"], picked):
            subj, admit, disch, _ = adm[h]
            again = [(admit + s * H, None if e is None else admit + e * H, tok, w, i) for s, e, tok, w, i, _, _ in p["med"]["orders"]]
            ok &= len(again) == len(orders) and all(abs(a[0] - b[0]) < 1 and ((a[1] is None) == (b[1] is None)) and a[2:] == b[2:]
                                                    for a, b in zip(again, orders))
        c.append(("exported orders equal the benchmark's orders (start, stop, medicine, warfarin / interacting flags)", ok))
        icu_ok = all(p["icu"] is None or all(r[2] in ("norepinephrine", "propofol") and r[6] == "mcg/kg/min" and r[3] < 900
                                             for r in p["icu"]["rows"]) for p in js["patients"])
        c.append((f"ICU rows are medication infusions only (no fluids, no bolus), in the dose band's unit "
                  f"({sorted({r[2] for p in js['patients'] if p['icu'] for r in p['icu']['rows']})})",
                  icu_ok and any(p["icu"] for p in js["patients"])))
        c.append((f"plain admission type and record facts present ({js['patients'][0]['admission']}, {js['patients'][0]['flags']})",
                  all(set(p["flags"]) >= {"restart", "overlap", "alert_ended"} for p in js["patients"])))
    return c


MUTANTS = ["include_train", "keep_ids", "keep_fluids"]


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks()
    for name, ok in base:
        print(f"  {'ok  ' if ok else 'FAIL'} {name}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        try:
            failed = [n_ for n_, ok in _checks() if not ok]
        except Exception as e:  # noqa: BLE001
            failed = [f"crash: {type(e).__name__}: {e}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<14} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nclinic_export self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mimic_dir", default="~/mimic/3.1")
    ap.add_argument("--streams", default=STREAMS)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--n", type=int, default=N_PATIENTS)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    mimic_dir, out = os.path.expanduser(a.mimic_dir), os.path.expanduser(a.out)
    if not (m1.data_dir_ok(mimic_dir) and m1.data_dir_ok(out)):
        sys.exit("the data and the export must stay outside the repository")
    if not selftest():
        sys.exit("self-test fails; refusing to run")
    export(mimic_dir, os.path.expanduser(a.streams), out, n=a.n)


if __name__ == "__main__":
    main()
