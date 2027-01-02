"""Census for the clinical state-tracking benchmark: how much state there is to track in MIMIC-IV, and
whether each of the three proposed tasks has enough of it. RUN LOCALLY: it reads credentialed data;
only the aggregate counts it prints may be shared. No model is trained.

Tasks (claude/MEDICAL_APPLICATIONS.md, section 8):
  T1  "is drug X active now?"            prescriptions
  T2  "is warfarin active together with an interacting drug?"   prescriptions
  T3  "what rate is drug X running at now?" (ICU drips)          icu/inputevents
What each task needs is the state CHANGING in ways a model must follow: stops (T1, T2) and rate changes
(T3), many of them, over long histories. The census counts exactly that, on the train and dev splits only
(patient split with the medication task's seed; the test split is not read past its assignment).

  T1  per admission (a fixed random sample): distinct medicines, order starts, stops before discharge;
      share of (medicine, hour) pairs after a medicine's first start at which it is no longer active
      (what "ever started" gets wrong)
  T2  warfarin admissions: hours with warfarin and an interacting drug both active; ALERT EPISODES (maximal
      runs of such hours); episodes that END before discharge because one drug stopped; hours at which
      "both ever started" is true but "both active now" is false (false alarms of a list that ignores stops)
      Interacting drugs: CYP2C9 moderate inhibitors amiodarone, fluconazole, miconazole (FDA table of drugs
      that interact with CYP enzymes); co-trimoxazole and metronidazole (warfarin label, StatPearls); the
      inducer rifampin (FDA table).
  T3  per ICU stay: drips (inputevents rows with a rate), rate changes (a new row of the same order),
      starts, stops, distinct drugs, most drips running at once, stay length; and per drug: rows, stays, rate
      unit. Drug names come from d_items (a dictionary, not patient data).

Viability, registered in PLAN.md before running (coded in viable):
  T1 VIABLE if, in the sampled admissions, at least 20% of (medicine, hour) pairs after first start are
     stopped ones (otherwise "ever started" is nearly always right and T1 tests little).
  T2 VIABLE if at least 500 alert episodes end by a stop before discharge (train and dev together).
  T3 VIABLE if at least 2 000 stays have 2 or more drips running at once AND 20 or more rate changes.

    python work/state_bench_census.py --selftest
    python work/state_bench_census.py --mimic_dir ~/mimic/3.1 > results/state_bench_census.log 2>&1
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
WARFARIN = ("warfarin", "coumadin", "jantoven")
INTERACT = ("amiodarone", "fluconazole", "miconazole", "sulfameth", "trimethoprim", "metronidazole", "rifampin")
T1_SAMPLE = 20000
T1_MIN, T2_MIN, T3_MIN = 0.20, 500, 2000
T3_CONC, T3_CHANGES = 2, 20
ICU = {"icustays": "icu/icustays.csv.gz", "d_items": "icu/d_items.csv.gz", "inputevents": "icu/inputevents.csv.gz"}
OUT = os.path.join(REPO, "results", "state_bench_census.json")


def has(name, words):
    n = name.lower()
    return any(w in n for w in words)


def q(xs):
    """Quantiles 10/50/90 and the maximum, as plain numbers."""
    if not len(xs):
        return None
    a = np.asarray(xs, float)
    return [round(float(np.percentile(a, p)), 1) for p in (10, 50, 90)] + [round(float(a.max()), 1)]


def hour_grid(admit, disch):
    return np.arange(admit, disch, H)


def active_on(grid, intervals):
    """Boolean per grid hour: inside any [start, stop)."""
    on = np.zeros(len(grid), bool)
    for s, e in intervals:
        on |= (grid >= s) & (grid < e)
    return on


def ever_on(grid, intervals):
    if not intervals:
        return np.zeros(len(grid), bool)
    return grid >= min(s for s, _ in intervals)


def episodes(on):
    """(number of maximal runs of True, how many of them end before the last hour)."""
    if not on.any():
        return 0, 0
    d = np.diff(np.concatenate([[0], on.astype(int), [0]]))
    starts, ends = np.flatnonzero(d == 1), np.flatnonzero(d == -1)
    return len(starts), int(np.sum(ends < len(on)))

# ----------------------------------------------------------------------------- T1, T2


def med_census(mimic_dir, adm, split_of, rng):
    """Two passes over prescriptions, so that only the admissions counted are held in memory: the T1 sample
    and the warfarin admissions."""
    path = os.path.join(mimic_dir, L.FILES["prescriptions"])
    pool = sorted(h for h in adm if split_of[h] != "test")
    t1_hs = set(rng.sample(pool, min(T1_SAMPLE, len(pool))))
    warf = set()
    for hadm, typ, drug in m1.rows(path, ["hadm_id", "drug_type", "drug"]):
        if hadm and typ in mt.KEEP_TYPES and has(drug, WARFARIN) and int(hadm) in adm and split_of[int(hadm)] != "test":
            warf.add(int(hadm))
    keep = t1_hs | warf
    per = collections.defaultdict(list)
    for hadm, s, e, typ, drug in m1.rows(path, m1.NEED["prescriptions"]):
        if not hadm or int(hadm) not in keep or typ not in mt.KEEP_TYPES:
            continue
        h = int(hadm)
        _, admit, disch = adm[h]
        st, en = L._ts(s), L._ts(e)
        if st is None or (en is not None and en < st) or st >= disch:
            continue
        per[h].append((m1.norm_drug(drug), max(st, admit), disch if en is None or en > disch else en))
    hs = sorted(per)
    t1 = dict(admissions=0, medicines=[], starts=[], stops_before_discharge=[], pairs_after_start=0, pairs_stopped=0)
    t2 = dict(warfarin_admissions=0, with_interacting=0, both_active_hours=0, episodes=0, episodes_ending_by_stop=0,
              false_alarm_hours=0, episode_hours=[])
    for h in hs:
        _, admit, disch = adm[h]
        rows_ = per[h]
        grid = hour_grid(admit, disch)
        if h in t1_hs:
            by = collections.defaultdict(list)
            for d, s, e in rows_:
                by[d].append((s, e))
            t1["admissions"] += 1
            t1["medicines"].append(len(by))
            t1["starts"].append(len(rows_))
            t1["stops_before_discharge"].append(sum(e < disch for _, _, e in rows_))
            for iv in by.values():
                ev = ever_on(grid, iv)
                act = ev if MUTANT == "ever_is_active" else active_on(grid, iv)
                t1["pairs_after_start"] += int(ev.sum())
                t1["pairs_stopped"] += int((ev & ~act).sum())
        w = [(s, e) for d, s, e in rows_ if has(d, WARFARIN)]
        if not w:
            continue
        t2["warfarin_admissions"] += 1
        x = [(s, e) for d, s, e in rows_ if has(d, INTERACT)]
        if not x:
            continue
        t2["with_interacting"] += 1
        both = active_on(grid, w) & active_on(grid, x)
        if MUTANT == "ever_is_active":
            both = ever_on(grid, w) & ever_on(grid, x)
        ever_both = ever_on(grid, w) & ever_on(grid, x)
        n_ep, n_end = episodes(both)
        t2["both_active_hours"] += int(both.sum())
        t2["episodes"] += n_ep
        t2["episodes_ending_by_stop"] += n_end
        t2["false_alarm_hours"] += int((ever_both & ~both).sum())
        if n_ep:
            t2["episode_hours"].append(int(both.sum()) / n_ep)
    t1_out = {k: (q(v) if isinstance(v, list) else v) for k, v in t1.items()}
    t1_out["share_stopped"] = t1["pairs_stopped"] / t1["pairs_after_start"] if t1["pairs_after_start"] else None
    t2_out = {k: (q(v) if isinstance(v, list) else v) for k, v in t2.items()}
    return t1_out, t2_out

# ----------------------------------------------------------------------------- T3


def icu_census(mimic_dir, stays_ok):
    labels = {}
    for itemid, label in m1.rows(os.path.join(mimic_dir, ICU["d_items"]), ["itemid", "label"]):
        labels[int(itemid)] = label
    per = collections.defaultdict(list)
    item_rows, item_stays, item_unit = collections.Counter(), collections.defaultdict(set), collections.defaultdict(collections.Counter)
    cols = ["stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "linkorderid", "orderid"]
    for stay, s, e, itemid, rate, uom, link, order in m1.rows(os.path.join(mimic_dir, ICU["inputevents"]), cols):
        if not stay or not rate or int(stay) not in stays_ok:
            continue
        st, en = L._ts(s), L._ts(e)
        if st is None or en is None or en < st:
            continue
        i = int(itemid)
        per[int(stay)].append((st, en, i, link))
        item_rows[i] += 1
        item_stays[i].add(int(stay))
        item_unit[i][uom] += 1
    out = dict(stays=0, drip_rows=[], rate_changes=[], starts=[], stops=[], drugs=[], max_concurrent=[], hours=[],
               stays_viable=0)
    for stay, rs in per.items():
        rs.sort()
        by_link = collections.defaultdict(list)
        for st, en, i, link in rs:
            by_link[link].append((st, en))
        changes = sum(len(v) - 1 for v in by_link.values())
        if MUTANT == "changes_as_rows":
            changes = len(rs)
        ev = [(st, 1) for st, _, _, _ in rs] + [(en, -1) for _, en, _, _ in rs]
        ev.sort(key=lambda z: (z[0], z[1]))       # an end and a start at the same time do not overlap
        cur = best = 0
        for _, dlt in ev:
            cur += dlt
            best = max(best, cur)
        out["stays"] += 1
        out["drip_rows"].append(len(rs)); out["rate_changes"].append(changes); out["starts"].append(len(by_link))
        out["stops"].append(len(by_link)); out["drugs"].append(len({i for _, _, i, _ in rs})); out["max_concurrent"].append(best)
        out["hours"].append((max(en for _, en, _, _ in rs) - rs[0][0]) / H)
        out["stays_viable"] += int(best >= T3_CONC and changes >= T3_CHANGES)
    top = [{"drug": labels.get(i, str(i)), "rows": m1.sup(n), "stays": m1.sup(len(item_stays[i])),
            "rate_unit": item_unit[i].most_common(1)[0][0]} for i, n in item_rows.most_common(25)]
    res = {k: (q(v) if isinstance(v, list) else v) for k, v in out.items()}
    res["top_drugs"] = top
    return res


def viable(t1, t2, t3):
    v1 = t1["share_stopped"] is not None and t1["share_stopped"] >= T1_MIN
    v2 = t2["episodes_ending_by_stop"] >= T2_MIN
    v3 = t3 is not None and t3["stays_viable"] >= T3_MIN
    return {"T1": "VIABLE" if v1 else "NOT VIABLE", "T2": "VIABLE" if v2 else "NOT VIABLE",
            "T3": ("VIABLE" if v3 else "NOT VIABLE") if t3 is not None else "NOT RUN"}

# ----------------------------------------------------------------------------- run


def run(mimic_dir, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    t0 = time.time()
    for f in [L.FILES["admissions"], L.FILES["prescriptions"]] + list(ICU.values()):
        if not os.path.exists(os.path.join(mimic_dir, f)):
            raise SystemExit(f"not found under {mimic_dir}: {f}")
    adm = {}
    for subj, hadm, a, b in m1.rows(os.path.join(mimic_dir, L.FILES["admissions"]), ["subject_id", "hadm_id", "admittime", "dischtime"]):
        ta, tb = L._ts(a), L._ts(b)
        if hadm and ta and tb and tb > ta:
            adm[int(hadm)] = (subj, ta, tb)
    splits = mt.make_splits({v[0] for v in adm.values()})
    split_of = {h: ("train" if MUTANT == "test_included" else splits[adm[h][0]]) for h in adm}
    t1, t2 = med_census(mimic_dir, adm, split_of, random.Random(L.SEED))
    say(f"T1, T2 counted ({(time.time() - t0) / 60:.1f} min)", flush=True)
    stays_ok = set()
    for stay, hadm in m1.rows(os.path.join(mimic_dir, ICU["icustays"]), ["stay_id", "hadm_id"]):
        if hadm and int(hadm) in adm and split_of[int(hadm)] != "test":
            stays_ok.add(int(stay))
    t3 = icu_census(mimic_dir, stays_ok)
    say(f"T3 counted ({(time.time() - t0) / 60:.1f} min)", flush=True)
    for d in (t1, t2):
        for k, v in list(d.items()):
            if isinstance(v, int):
                d[k] = m1.sup(v)
    for k in ("stays", "stays_viable"):
        t3[k + "_shown"] = m1.sup(t3[k])
    res = {"T1": t1, "T2": t2, "T3": t3, "minutes": (time.time() - t0) / 60}
    raw = {"T1": {"share_stopped": t1["share_stopped"]},
           "T2": {"episodes_ending_by_stop": t2["episodes_ending_by_stop"] if isinstance(t2["episodes_ending_by_stop"], int) else 0},
           "T3": {"stays_viable": t3["stays_viable"]}}
    res["verdict"] = viable(raw["T1"], raw["T2"], raw["T3"])
    for k in ("stays", "stays_viable"):
        t3[k] = t3.pop(k + "_shown")
    return res


def summary(res):
    t1, t2, t3, v = res["T1"], res["T2"], res["T3"], res["verdict"]
    f = lambda x: "n/a" if x is None else x      # noqa: E731
    lines = ["State-tracking benchmark census (train and dev splits; quantiles are 10th / 50th / 90th / max)",
             f"T1 medicines ({t1['admissions']} sampled admissions): medicines per admission {f(t1['medicines'])}; order starts {f(t1['starts'])}; "
             f"stops before discharge {f(t1['stops_before_discharge'])}; share of (medicine, hour) pairs after first start that are stopped "
             f"{t1['share_stopped']:.3f}  -> {v['T1']}",
             f"T2 warfarin interaction: {t2['warfarin_admissions']} warfarin admissions, {t2['with_interacting']} with an interacting drug; "
             f"alert episodes {t2['episodes']}, ending by a stop before discharge {t2['episodes_ending_by_stop']}; hours both active "
             f"{t2['both_active_hours']}; false-alarm hours of a list that ignores stops {t2['false_alarm_hours']}; hours per episode "
             f"{f(t2['episode_hours'])}  -> {v['T2']}",
             f"T3 ICU drips ({t3['stays']} stays with a drip): drip rows {f(t3['drip_rows'])}; rate changes {f(t3['rate_changes'])}; "
             f"orders {f(t3['starts'])}; distinct drugs {f(t3['drugs'])}; most at once {f(t3['max_concurrent'])}; hours {f(t3['hours'])}; "
             f"stays with >= {T3_CONC} at once and >= {T3_CHANGES} rate changes {t3['stays_viable']}  -> {v['T3']}",
             "  most frequent drips: " + "; ".join(f"{d['drug']} ({d['rows']} rows, {d['stays']} stays, {d['rate_unit']})" for d in t3["top_drugs"][:15]),
             f"CENSUS: T1 {v['T1']}, T2 {v['T2']}, T3 {v['T3']}   ({res['minutes']:.0f} min)"]
    return "\n".join(lines)

# ----------------------------------------------------------------------------- self-test


def _write_tables(d, seed=5):
    rng = random.Random(seed)
    os.makedirs(os.path.join(d, "hosp"), exist_ok=True)
    os.makedirs(os.path.join(d, "icu"), exist_ok=True)
    T0 = datetime(2150, 1, 1)
    rx_cols = m1._fake_tables()["prescriptions"][0]
    adm, rx, stays, inp = [], [], [], []
    for p in range(300):
        subj, hadm, stay = str(10000000 + p), str(2000000 + p), str(30000000 + p)
        a0 = T0 + timedelta(days=rng.randint(0, 3000))
        a1 = a0 + timedelta(days=10)
        adm.append([subj, hadm, a0.isoformat(sep=" "), a1.isoformat(sep=" ")] + [""] * 12)

        def order(drug, s_h, e_h):
            r = [""] * len(rx_cols)
            r[0], r[1], r[6], r[7], r[8], r[9] = subj, hadm, (a0 + timedelta(hours=s_h)).isoformat(sep=" "), \
                (a0 + timedelta(hours=e_h)).isoformat(sep=" "), "MAIN", drug
            rx.append(r)
        order("Warfarin", 10, 200)            # active hours 10..199
        order("Fluconazole", 50, 100)          # both active 50..99: one episode, ends by a stop
        order("Acetaminophen", 5, 30)
        stays.append([subj, hadm, stay, "MICU", "MICU", a0.isoformat(sep=" "), a1.isoformat(sep=" "), "10"])
        link = "1"
        for k in range(25):                    # one drip, 25 segments of 1 h: 24 rate changes
            s = a0 + timedelta(hours=k)
            inp.append([subj, hadm, stay, s.isoformat(sep=" "), (s + timedelta(hours=1)).isoformat(sep=" "), "221906", f"{0.05 + 0.01 * k:.2f}",
                        "mcg/kg/min", link, str(100 + k)])
        inp.append([subj, hadm, stay, (a0 + timedelta(hours=3)).isoformat(sep=" "), (a0 + timedelta(hours=8)).isoformat(sep=" "), "222168", "20",
                    "mcg/kg/min", "2", "999"])
    tables = {L.FILES["admissions"]: (m1._fake_tables()["admissions"][0], adm), L.FILES["prescriptions"]: (rx_cols, rx),
              ICU["icustays"]: (["subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime", "los"], stays),
              ICU["inputevents"]: (["subject_id", "hadm_id", "stay_id", "starttime", "endtime", "itemid", "rate", "rateuom", "linkorderid", "orderid"], inp),
              ICU["d_items"]: (["itemid", "label"], [["221906", "Norepinephrine"], ["222168", "Propofol"]])}
    for path, (c, r) in tables.items():
        with gzip.open(os.path.join(d, path), "wt", newline="") as f:
            w = csv.writer(f); w.writerow(c); w.writerows(r)


def _checks():
    c = []
    on = np.array([0, 1, 1, 0, 1, 1], bool)
    c.append(("episodes: two runs, one ends before the last hour", episodes(on) == (2, 1)))
    with tempfile.TemporaryDirectory() as d:
        _write_tables(d)
        res = run(d, verbose=False)
    t1, t2, t3 = res["T1"], res["T2"], res["T3"]
    # per admission: warfarin 190 h (ever from 10 to 240: 230 h; stopped 40 h), fluconazole ever 50..240 = 190 h, stopped 140 h,
    # acetaminophen ever 5..240 = 235 h, stopped 210 h  -> stopped share (40+140+210)/(230+190+235)
    want = (40 + 140 + 210) / (230 + 190 + 235)
    c.append((f"T1: share of (medicine, hour) pairs after first start that are stopped {t1['share_stopped']:.4f} (expected {want:.4f})",
              abs(t1["share_stopped"] - want) < 1e-9))
    c.append((f"T2: one alert episode per warfarin admission, ending by a stop; 50 both-active hours and 140 false-alarm hours each "
              f"({t2['episodes']}, {t2['episodes_ending_by_stop']}, {t2['both_active_hours']}, {t2['false_alarm_hours']})",
              t2["episodes_ending_by_stop"] == t2["episodes"] and t2["both_active_hours"] == 50 * t2["episodes"]
              and t2["false_alarm_hours"] == 140 * t2["episodes"] and t2["episodes"] > 200))
    c.append((f"T3: per stay 24 rate changes, 2 drips at once at most, 2 drugs ({t3['rate_changes']}, {t3['max_concurrent']}, {t3['drugs']})",
              t3["rate_changes"][1] == 24 and t3["max_concurrent"][3] == 2 and t3["drugs"][1] == 2
              and [x["drug"] for x in t3["top_drugs"][:2]] == ["Norepinephrine", "Propofol"]))
    c.append(("the test split is not counted (about 10% of the 300 made-up patients are left out)",
              isinstance(t2["warfarin_admissions"], int) and 230 <= t2["warfarin_admissions"] <= 290))
    c.append(("the result holds no identifier or date", m1.LEAK_RE.search(json.dumps(res)) is None))
    c.append(("viability: 25% stopped, 600 episodes, 2 500 stays -> all VIABLE; 10%, 100, 50 -> none",
              viable({"share_stopped": 0.25}, {"episodes_ending_by_stop": 600}, {"stays_viable": 2500}) == {"T1": "VIABLE", "T2": "VIABLE", "T3": "VIABLE"}
              and set(viable({"share_stopped": 0.1}, {"episodes_ending_by_stop": 100}, {"stays_viable": 50}).values()) == {"NOT VIABLE"}))
    return c


MUTANTS = ["ever_is_active", "changes_as_rows", "test_included"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<18} ({len(failed)} fail: {failed[0][:70] if failed else '-'})", flush=True)
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nstate_bench_census self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mimic_dir", default=os.path.expanduser("~/mimic/3.1"))
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not m1.data_dir_ok(a.mimic_dir):
        sys.exit("the MIMIC folder is inside the repository: refusing (data use agreement)")
    if not selftest():
        sys.exit("self-test fails; refusing to run")
    res = run(os.path.expanduser(a.mimic_dir))
    if m1.LEAK_RE.search(json.dumps(res)):
        sys.exit("STOPPED: the result contains something shaped like an identifier or a date; nothing written")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    s = summary(res)
    print("\n" + s)
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
