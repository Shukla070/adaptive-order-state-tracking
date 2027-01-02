"""Screen of candidate medical tracking tasks on Synthea (1 November): how often the events that
could need more than one factor per token actually occur.

Synthetic data only (Synthea CSV export). Pure Python. Counts, per the definitions below:
  new start      a drug row starting at time t, lasting at least a day, whose drug is not on the
                 list just before t (a row ending exactly at t counts as on the list, so renewals
                 are not new starts)
  switch         a new start at t while another drug with the same reason code stops at t
  group start    >= 2 new drugs with the same reason code starting at the same t
  group stop     >= 2 drugs with the same reason code leaving the list at t, none with that reason
                 left on it after t
  facility stay  an encounter of class inpatient, snf, hospice or home; a transfer is a stay at
                 one organisation followed within a day by a stay at another
  concurrency    at the organisation with the most stays: patients present at each stay's start
  regimen change for patients with asthma / COPD drugs: changes of the set of those drugs on the
                 list over time
Rows lasting less than a day are drugs given within a visit and never count as on the list.

    python work/screen_medical_tasks.py --selftest
    python work/screen_medical_tasks.py --csv_dir <synthea csv dir> --out results/medical_task_screen.json
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import os
import statistics
import sys
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import med_synthea as ms  # noqa: E402

MUTANT = None
DAY = timedelta(days=1)
STAY_CLASSES = ("inpatient", "snf", "hospice", "home")
RESP = ("asthma", "obstructive bronchitis", "emphysema")


def _t(s):
    return datetime.strptime(s[:19], "%Y-%m-%dT%H:%M:%S")


def _lasting(row):
    s, e = row[0], row[1]
    if MUTANT == "sameday_included":
        return True
    return not e or _t(e) - _t(s) >= DAY


def on_list_before(rows, t):
    if MUTANT == "renewal_counted_as_start":
        return {r[2] for r in rows if r[0] < t and (not r[1] or r[1] > t)}
    return {r[2] for r in rows if r[0] < t and (not r[1] or r[1] >= t)}


def on_list_after(rows, t):
    return {(r[2], r[3]) for r in rows if r[0] <= t and (not r[1] or r[1] > t)}


def med_events(rows):
    """rows of one patient: (start, stop, drug, reason_code, reason_text). -> Counter of events."""
    rows = [r for r in rows if _lasting(r)]
    c = collections.Counter()
    starts, stops = collections.defaultdict(list), collections.defaultdict(list)
    for r in rows:
        starts[r[0]].append(r)
        if r[1]:
            stops[r[1]].append(r)
    for t, S in starts.items():
        before = on_list_before(rows, t)
        new = {}
        for r in S:
            if r[2] not in before:
                new.setdefault(r[2], r[3])
        stopping_reasons = {(r[2], r[3]) for r in stops.get(t, [])}
        after = on_list_after(rows, t)
        gone = {(d, rc) for d, rc in stopping_reasons if (d, rc) not in after}
        by_reason = collections.Counter(rc for rc in new.values() if rc)
        for d, rc in new.items():
            c["new_start"] += 1
            if rc and any(rc == rc2 and d != d2 for d2, rc2 in gone):
                c["switch"] += 1
        c["group_start"] += sum(1 for rc, k in by_reason.items() if k >= 2)
    for t, S in stops.items():
        after = on_list_after(rows, t)
        before = {(r[2], r[3]) for r in rows if r[0] < t and r[1] and r[1] >= t} | \
                 {(r[2], r[3]) for r in rows if r[0] < t and not r[1]}
        gone = {(d, rc) for d, rc in before if (d, rc) not in after and d not in {a for a, _ in after}}
        byr = collections.defaultdict(set)
        for d, rc in gone:
            byr[rc].add(d)
        for rc, ds in byr.items():
            left = MUTANT != "group_stop_ignores_remaining" and any(rc2 == rc for _, rc2 in after)
            if rc and len(ds) >= 2 and not left:
                c["group_stop"] += 1
    return c


def regimen_changes(rows):
    """Changes of the set of respiratory drugs on the list over time (one patient)."""
    rows = [r for r in rows if _lasting(r) and any(k in r[4].lower() for k in RESP)]
    if not rows:
        return None
    times = sorted({r[0] for r in rows} | {r[1] for r in rows if r[1]})
    prev, n = None, 0
    for t in times:
        a = frozenset(r[2] for r in rows if r[0] <= t and (not r[1] or r[1] > t))
        if prev is not None and a != prev:
            n += 1
        prev = a
    return n - 1 if prev == frozenset() and n else n      # leaving the list at the end is not a regimen change


def facility(stays):
    """stays: {patient: [(start, stop, class, organisation)]} -> dict of counts."""
    out = collections.Counter()
    orgs = collections.Counter()
    for p, v in stays.items():
        v = sorted(v)
        out["stays"] += len(v)
        for s in v:
            orgs[s[3]] += 1
        for a, b in zip(v, v[1:]):
            gap = _t(b[0]) - _t(a[1])
            if b[3] != a[3] and timedelta(0) <= gap and (MUTANT == "transfer_gap_unbounded" or gap <= DAY):
                out["transfer"] += 1
    if not orgs:
        return dict(out, organisations=0)
    top = orgs.most_common(1)[0][0]
    iv = sorted((_t(s[0]), _t(s[1])) for v in stays.values() for s in v if s[3] == top)
    occ = [sum(1 for a, b in iv if a <= t < b) for t, _ in iv]
    return dict(out, organisations=len(orgs), stays_busiest=len(iv),
                present_median=statistics.median(occ), present_max=max(occ))


def screen(csv_dir):
    names = {}
    meds = collections.defaultdict(list)
    with open(os.path.join(csv_dir, "medications.csv"), newline="") as f:
        r = csv.reader(f)
        h = next(r)
        I = {c: h.index(c) for c in ("START", "STOP", "PATIENT", "DESCRIPTION", "REASONCODE", "REASONDESCRIPTION")}
        for x in r:
            d = x[I["DESCRIPTION"]]
            n = names.get(d) or names.setdefault(d, ms.drug_name(d))
            meds[x[I["PATIENT"]]].append((x[I["START"]], x[I["STOP"]], n, x[I["REASONCODE"]], x[I["REASONDESCRIPTION"]]))
    stays = collections.defaultdict(list)
    with open(os.path.join(csv_dir, "encounters.csv"), newline="") as f:
        r = csv.reader(f)
        h = next(r)
        I = {c: h.index(c) for c in ("START", "STOP", "PATIENT", "ORGANIZATION", "ENCOUNTERCLASS")}
        for x in r:
            if x[I["ENCOUNTERCLASS"]] in STAY_CLASSES:
                stays[x[I["PATIENT"]]].append((x[I["START"]], x[I["STOP"]], x[I["ENCOUNTERCLASS"]], x[I["ORGANIZATION"]]))
    ev = collections.Counter()
    for rows in meds.values():
        ev.update(med_events(rows))
    reg = [x for x in (regimen_changes(rows) for rows in meds.values()) if x is not None]
    return dict(patients_with_medications=len(meds), medication_rows=sum(map(len, meds.values())),
                events=dict(ev), switch_share_of_new_starts=ev["switch"] / ev["new_start"],
                respiratory_patients=len(reg),
                respiratory_regimen_changes=dict(median=statistics.median(reg), p90=sorted(reg)[int(.9 * len(reg))], max=max(reg)),
                facility=facility(stays))

# ----------------------------------------------------------------------------- self-test


def _toy():
    A, B = "195967001", "38341003"       # two reason codes
    rows = [
        # lisinopril renewed at day 10: not a new start
        ("2020-01-01T00:00:00", "2020-01-10T00:00:00", "lisinopril", B, "Hypertension"),
        ("2020-01-10T00:00:00", "", "lisinopril", B, "Hypertension"),
        # asthma: albuterol + fluticasone start together (group start of 2) on day 2
        ("2020-01-02T00:00:00", "2020-03-01T00:00:00", "albuterol", A, "Childhood asthma"),
        ("2020-01-02T00:00:00", "2020-02-01T00:00:00", "fluticasone", A, "Childhood asthma"),
        # day 30 (2020-02-01): fluticasone stops and budesonide starts for the same reason: a switch
        ("2020-02-01T00:00:00", "2020-03-01T00:00:00", "budesonide", A, "Childhood asthma"),
        # day 60 (2020-03-01): albuterol and budesonide stop together, nothing for asthma left: group stop
        # gout (reason C): x, y, z start together (group start of 3); x and y stop on 2020-05-01 while z
        # stays on the list -> NOT a group stop
        ("2020-04-01T00:00:00", "2020-05-01T00:00:00", "x", "90560007", "Gout"),
        ("2020-04-01T00:00:00", "2020-05-01T00:00:00", "y", "90560007", "Gout"),
        ("2020-04-01T00:00:00", "", "z", "90560007", "Gout"),
        # a drug given within a visit: never on the list, never an event
        ("2020-01-05T10:00:00", "2020-01-05T11:00:00", "fluoride", "", ""),
    ]
    stays = {"p": [("2020-01-01T00:00:00", "2020-01-05T00:00:00", "inpatient", "H1"),
                   ("2020-01-05T12:00:00", "2020-01-20T00:00:00", "snf", "S1"),           # transfer (12 h later)
                   ("2020-06-01T00:00:00", "2020-06-03T00:00:00", "inpatient", "H2")],   # not a transfer (months later)
             "q": [("2020-01-02T00:00:00", "2020-01-03T00:00:00", "inpatient", "H1")]}
    return rows, stays


def _checks():
    rows, stays = _toy()
    ev = med_events(rows)
    c = []
    c.append(("new starts: lisinopril, albuterol, fluticasone, budesonide, x, y, z = 7 (renewal and same-day drug excluded)",
              ev["new_start"] == 7))
    c.append(("switch: budesonide replacing fluticasone for the same reason = 1", ev["switch"] == 1))
    c.append(("group start: albuterol + fluticasone, and x + y + z = 2", ev["group_start"] == 2))
    c.append(("group stop: albuterol + budesonide (none left) = 1; x + y with z still on the list is not one",
              ev["group_stop"] == 1))
    c.append(("regimen changes (asthma drugs): {alb, flu} -> {alb, bud} = 1 (leaving the list at the end not counted)",
              regimen_changes(rows) == 1))
    f = facility(stays)
    c.append(("facility: 4 stays, 1 transfer (12 h), busiest H1 with 2 stays, at most 2 present",
              f["stays"] == 4 and f["transfer"] == 1 and f["stays_busiest"] == 2 and f["present_max"] == 2))
    return c


MUTANTS = ["renewal_counted_as_start", "sameday_included", "group_stop_ignores_remaining", "transfer_gap_unbounded"]


def selftest(log=print):
    global MUTANT
    MUTANT = None
    base = _checks()
    for n, ok in base:
        log(f"  {'ok  ' if ok else 'FAIL'} {n}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        try:
            failed = [n for n, ok in _checks() if not ok]
        except Exception as e:  # noqa: BLE001
            failed = [f"crash: {e}"]
        MUTANT = None
        caught += bool(failed)
        log(f"  {'caught' if failed else 'MISSED'}  {m:<30} ({len(failed)} fail: {failed[0] if failed else '-'})")
    good = all(ok for _, ok in base) and caught == len(MUTANTS)
    log(f"\nscreen_medical_tasks: {len(base)} checks: {'ALL PASS' if all(ok for _, ok in base) else 'FAILURES'}; "
        f"mutants caught {caught}/{len(MUTANTS)}")
    return good


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--csv_dir")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.csv_dir:
        ap.print_help(); return
    if not selftest(log=lambda *_: None):
        sys.exit("self-test fails; refusing to run")
    out = screen(a.csv_dir)
    print(json.dumps(out, indent=1))
    if a.out:
        with open(a.out, "w") as f:
            json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
