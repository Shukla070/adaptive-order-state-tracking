"""Medication-tracking task from Synthea CSV exports (PLAN.md Part 7, "Medical application").

Boxes structure, with the patient as the box, medications as its contents and visits as the
operations:

    At the start the patient takes amlodipine and lisinopril.
    Visit 1 (wellness): renewed lisinopril.
    Visit 2 (ambulatory): stopped amlodipine, started metformin.
    ...
    Visit 8 (wellness): no medication changes.
    Medications now: <answer>        answer = "lisinopril and metformin ." | "none ."

State. A drug is active at time t if some medication row of that drug has START <= t < STOP
(STOP blank = still active). The state after a visit is the set of drugs active at the
visit's END (encounters.STOP). Each visit sentence is generated from the change of that set
(started = new in it, stopped = gone from it), so every answer follows from the text by
construction. A drug that starts and stops between two visit ends is never in any state and
never mentioned (counted as "transient" in the statistics).

Renewal: a medication row that starts during the visit (encounters.START <= row START <=
encounters.STOP) for a drug active both before and after it. It does not change the state;
it is written ("renewed X") as a cheap token for the gate.

Given: a drug with a row starting during the visit that is active neither before the visit nor
at its end -- given and finished within the visit (fluoride at a dental visit, an injection in
hospital). Not part of the medication list; written ("given X") as a no-change event
(decided 30 Oct: realistic, a harder distractor, and MIMIC's inpatient records look like this).

Drug identity: the ingredient(s), with strength, form and brand dropped, so a dose change of
the same ingredient is not a change of medication. Multi-ingredient products are their own
drug ("amoxicillin+clavulanate"). Each drug is one token (spaces -> "_").

numops of an example = number of start + stop events in its window (renewals and "given" not counted),
as Boxes' numops counts the operations that change the queried box. Train on numops <= 2,
test on more (the loader's job, as in Boxes); this script writes every window.

Splits by patient (sha256 of the patient id), 80 / 10 / 10: no patient is in two splits.
At most --max_windows windows per patient (default 20), chosen at random with a seed derived
from --seed and the patient id, so a few very long histories cannot dominate a split
(decided 30 Oct). Long medication lists are kept; n_start and n_final are recorded so
accuracy can be reported by list length.

Synthetic data only. MIMIC-IV must never be run through this in the session: the MIMIC
version will be a separate script that the user runs locally.

    python work/med_synthea.py --selftest
    python work/med_synthea.py --csv_dir <synthea csv dir> --out_dir <dir>
                               [--window 8 --stride 4 --max_windows 20 --seed 20261030]
"""

from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import os
import random
import re
import statistics
import sys
import tempfile

MUTANT = None  # set only by the self-test

# ----------------------------------------------------------------------------- drug names

_PREFIX = re.compile(r"^(NDA\d+|abuse-deterrent|\d+(\.\d+)?\s+(ML|HR|DAY|ACTUAT|MG))\s+", re.I)


def _component_ingredient(comp: str) -> str:
    comp = comp.strip()
    while True:
        m = _PREFIX.match(comp)
        if not m:
            break
        comp = comp[m.end():]
    words = []
    for t in comp.split():
        if re.match(r"^\d", t):
            break
        words.append(t.lower())
    return "_".join(words)


def drug_name(desc: str) -> str:
    """Ingredient-level identity of a Synthea medication DESCRIPTION, as one token."""
    s = re.sub(r"\[[^\]]*\]", "", desc).strip()
    if s.startswith("{"):                                    # packs: {7 (a 1 MG / b 2 MG Tablet) / 7 (...) } Pack
        comps = [c for grp in re.findall(r"\(([^()]*)\)", s) for c in grp.split(" / ")]
    else:
        comps = s.split(" / ")
    ings = []
    for c in comps:
        ing = _component_ingredient(c)
        if ing and ing != "inert_ingredients" and ing not in ings:
            ings.append(ing)
    if not ings:
        raise ValueError(f"no ingredient found in {desc!r}")
    return "+".join(ings)

# ----------------------------------------------------------------------------- per-patient timeline


def _active(rows, t):
    if MUTANT == "stop_inclusive":
        return frozenset(r["drug"] for r in rows if r["START"] <= t and (not r["STOP"] or r["STOP"] >= t))
    return frozenset(r["drug"] for r in rows if r["START"] <= t and (not r["STOP"] or r["STOP"] > t))


def timeline(encs, rows):
    """encs: this patient's encounters; rows: this patient's medication rows with a 'drug' key.
    Returns [(visit_class, state_before, started, stopped, renewed, state_after, given)] in time order."""
    encs = sorted(encs, key=lambda e: (e["STOP"], e["START"], e["Id"]))
    out, prev = [], frozenset()
    for e in encs:
        t = e["START"] if MUTANT == "state_at_start" else e["STOP"]
        s = _active(rows, t)
        started, stopped = sorted(s - prev), sorted(prev - s)
        in_visit = {r["drug"] for r in rows if e["START"] <= r["START"] <= e["STOP"]}
        renewed = sorted(in_visit & (prev & s))
        given = sorted(in_visit - prev - s)
        if MUTANT == "renewal_as_change":
            started = sorted(set(started) | set(renewed))
        if MUTANT == "given_as_start":
            started, given = sorted(set(started) | set(given)), []
        out.append((e["ENCOUNTERCLASS"], prev, started, stopped, renewed, s, given))
        prev = s
    return out


def transient_rows(encs, rows):
    """Medication rows active at no visit end (never part of any state)."""
    ends = sorted(e["STOP"] for e in encs)
    return sum(1 for r in rows
               if not any(r["START"] <= t and (not r["STOP"] or r["STOP"] > t) for t in ends))

# ----------------------------------------------------------------------------- text


def _list(drugs):
    drugs = sorted(drugs)
    return " and ".join(drugs) if drugs else "none"


def visit_sentence(i, cls, started, stopped, renewed, given=()):
    parts = [f"stopped {d}" for d in stopped] + [f"started {d}" for d in started] + \
            [f"renewed {d}" for d in renewed] + [f"given {d}" for d in given]
    body = ", ".join(parts) if parts else "no medication changes"
    return f"Visit {i} ({cls}): {body}."


def make_example(tl, i0, window):
    """Window of visits tl[i0 : i0+window]; description = state before the first of them."""
    vis = tl[i0:i0 + window]
    start = vis[0][1]
    desc = (f"At the start the patient takes {_list(start)}." if start
            else "At the start the patient takes no medications.")
    sents = [visit_sentence(k + 1, v[0], v[2], v[3], v[4], v[6]) for k, v in enumerate(vis)]
    final = vis[-1][5]
    numops = sum(len(v[2]) + len(v[3]) for v in vis)
    if MUTANT == "given_in_numops":
        numops += sum(len(v[6]) for v in vis)
    prompt = " ".join([desc] + sents) + " Medications now:"
    answer = _list(final) + " ."
    # Boxes layout: the closing "." sits in the prompt after the mask, the answer has none
    return dict(sentence_masked=prompt + " <extra_id_0> .", masked_content="<extra_id_0> " + _list(final),
                prompt=prompt, answer=answer, numops=numops,
                n_renewed=sum(len(v[4]) for v in vis), n_given=sum(len(v[6]) for v in vis),
                n_start=len(start), n_final=len(final))


def split_of(patient_id):
    h = int(hashlib.sha256(patient_id.encode()).hexdigest()[:8], 16) % 10
    if MUTANT == "split_by_window":
        return None   # signals the caller to split per window (leaks patients)
    return "train" if h < 8 else ("dev" if h == 8 else "test")

# ----------------------------------------------------------------------------- build


def _read_cols(path, cols):
    """Rows as small dicts holding only the columns used (full Synthea exports are large)."""
    with open(path, newline="") as f:
        r = csv.reader(f)
        head = next(r)
        idx = [head.index(c) for c in cols]
        return [{c: row[i] for c, i in zip(cols, idx)} for row in r]


def build(csv_dir, window=8, stride=4, max_windows=20, seed=20261030, verbose=False):
    meds = _read_cols(os.path.join(csv_dir, "medications.csv"), ("START", "STOP", "PATIENT", "DESCRIPTION"))
    encs = _read_cols(os.path.join(csv_dir, "encounters.csv"), ("Id", "START", "STOP", "PATIENT", "ENCOUNTERCLASS"))
    names = {}
    for m in meds:
        m["drug"] = names.setdefault(m["DESCRIPTION"], drug_name(m["DESCRIPTION"]))
    by_p_enc, by_p_med = collections.defaultdict(list), collections.defaultdict(list)
    for e in encs:
        by_p_enc[e["PATIENT"]].append(e)
    for m in meds:
        by_p_med[m["PATIENT"]].append(m)
    out = {"train": [], "dev": [], "test": []}
    stats = collections.Counter()
    k = 0
    pts = sorted(by_p_enc)
    if verbose:
        print(f"{len(meds)} medication rows, {len(encs)} encounters, {len(pts)} patients", flush=True)
    for n_p, p in enumerate(pts, 1):
        if verbose and n_p % 1000 == 0:
            print(f"  {n_p}/{len(pts)} patients", flush=True)
        tl = timeline(by_p_enc[p], by_p_med.get(p, []))
        stats["transient_rows"] += transient_rows(by_p_enc[p], by_p_med.get(p, []))
        stats["given_events"] += sum(len(v[6]) for v in tl)
        sp = split_of(p)
        exs = []
        for i0 in range(0, len(tl) - window + 1, stride):
            ex = make_example(tl, i0, window)
            if ex["n_start"] == 0 and ex["numops"] == 0 and ex["n_renewed"] == 0 and ex["n_given"] == 0:
                stats["dropped_empty"] += 1          # no medication content at all
                continue
            ex["window_start"] = i0
            exs.append(ex)
        if len(exs) > max_windows and MUTANT != "no_cap":
            stats["windows_capped"] += len(exs) - max_windows
            stats["patients_capped"] += 1
            keep = sorted(random.Random(f"{seed}:{p}").sample(range(len(exs)), max_windows))
            exs = [exs[i] for i in keep]
        for ex in exs:
            ex.update(patient=p)
            s = sp if sp is not None else ["train"] * 8 + ["dev", "test"]
            if isinstance(s, list):
                s = s[k % 10]
            k += 1
            out[s].append(ex)
    stats["med_rows"] = len(meds)
    return out, names, stats


def write(out, names, stats, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for s, rows in out.items():
        with open(os.path.join(out_dir, f"{s}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
    with open(os.path.join(out_dir, "drug_names.json"), "w") as f:
        json.dump(dict(sorted(names.items())), f, indent=1)
    summary = dict(stats)
    for s, rows in out.items():
        c = collections.Counter(min(r["numops"], 5) for r in rows)
        summary[s] = dict(n=len(rows), patients=len({r["patient"] for r in rows}),
                          numops={str(k): c[k] for k in sorted(c)},
                          prompt_words_max=max((len(r["prompt"].split()) for r in rows), default=0),
                          final_size_median=statistics.median([r["n_final"] for r in rows]) if rows else None,
                          final_size={str(k): v for k, v in sorted(collections.Counter(
                              min(r["n_final"], 10) for r in rows).items())})
    summary["distinct_drugs"] = len(set(names.values()))
    with open(os.path.join(out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    return summary

# ----------------------------------------------------------------------------- self-test


def _toy_dir():
    """A hand-built patient whose every answer is worked out in the comments."""
    d = tempfile.mkdtemp(prefix="medtoy_")
    E = ["Id", "START", "STOP", "PATIENT", "ENCOUNTERCLASS"]
    enc = [  # visits end at T01..T05
        ["e1", "2020-01-01T09", "2020-01-01T10", "P", "wellness"],
        ["e2", "2020-02-01T09", "2020-02-01T10", "P", "ambulatory"],
        ["e3", "2020-03-01T09", "2020-03-01T10", "P", "wellness"],
        ["e4", "2020-04-01T09", "2020-04-01T10", "P", "emergency"],
        ["e5", "2020-05-01T09", "2020-05-01T10", "P", "wellness"],
    ]
    M = ["START", "STOP", "PATIENT", "ENCOUNTER", "DESCRIPTION"]
    med = [
        # lisinopril from visit 1, renewed at visit 3 (row ends exactly when the next begins)
        ["2020-01-01T09", "2020-03-01T09", "P", "e1", "lisinopril 10 MG Oral Tablet"],
        ["2020-03-01T09", "", "P", "e3", "lisinopril 20 MG Oral Tablet"],
        # aspirin from visit 2, stops between visits 3 and 4 -> reported stopped at visit 4
        ["2020-02-01T09", "2020-03-15T00", "P", "e2", "aspirin 81 MG Oral Tablet"],
        # transient: starts and stops inside the gap between visits 4 and 5
        ["2020-04-10T00", "2020-04-20T00", "P", "e4", "Amoxicillin 500 MG Oral Tablet"],
        # given within visit 2 and finished before its end -> "given tropicamide", not on the list
        ["2020-02-01T09:30", "2020-02-01T09:40", "P", "e2", "tropicamide 5 MG/ML Ophthalmic Solution"],
        # stops exactly at visit 5's end -> not active at T5 (STOP is exclusive)
        ["2020-04-01T09", "2020-05-01T10", "P", "e4", "Ibuprofen 400 MG Oral Tablet [Ibu]"],
    ]
    with open(os.path.join(d, "encounters.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(E); w.writerows(enc)
    with open(os.path.join(d, "medications.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(M); w.writerows(med)
    return d


NAME_CASES = {
    "lisinopril 10 MG Oral Tablet": "lisinopril",
    "Acetaminophen 325 MG Oral Tablet [Tylenol]": "acetaminophen",
    "24 HR Metformin hydrochloride 500 MG Extended Release Oral Tablet": "metformin_hydrochloride",
    "Amoxicillin 250 MG / Clavulanate 125 MG Oral Tablet": "amoxicillin+clavulanate",
    "insulin isophane  human 70 UNT/ML / insulin  regular  human 30 UNT/ML Injectable Suspension [Humulin]":
        "insulin_isophane_human+insulin_regular_human",
    "NDA020503 200 ACTUAT Albuterol 0.09 MG/ACTUAT Metered Dose Inhaler": "albuterol",
    "0.4 ML Enoxaparin sodium 100 MG/ML Prefilled Syringe": "enoxaparin_sodium",
    "Abuse-Deterrent 12 HR Oxycodone Hydrochloride 15 MG Extended Release Oral Tablet": "oxycodone_hydrochloride",
    "{28 (norethindrone 0.35 MG Oral Tablet) } Pack [Jolivette 28 Day]": "norethindrone",
    "{7 (ethinyl estradiol 0.035 MG / norgestimate 0.18 MG Oral Tablet) / 7 (ethinyl estradiol 0.035 MG / "
    "norgestimate 0.215 MG Oral Tablet) / 7 (ethinyl estradiol 0.035 MG / norgestimate 0.25 MG Oral Tablet) / "
    "7 (inert ingredients 1 MG Oral Tablet) } Pack [Trinessa 28 Day]": "ethinyl_estradiol+norgestimate",
}


def _checks():
    c = []
    c.append(("drug names: 10 known descriptions", all(drug_name(k) == v for k, v in NAME_CASES.items())))
    d = _toy_dir()
    out, names, stats = build(d, window=5, stride=1)
    rows = out["train"] + out["dev"] + out["test"]
    ex = rows[0] if rows else {}
    want_prompt = ("At the start the patient takes no medications. "
                   "Visit 1 (wellness): started lisinopril. "
                   "Visit 2 (ambulatory): started aspirin, given tropicamide. "
                   "Visit 3 (wellness): renewed lisinopril. "
                   "Visit 4 (emergency): stopped aspirin, started ibuprofen. "
                   "Visit 5 (wellness): stopped ibuprofen. "
                   "Medications now:")
    c.append(("toy patient: the whole prompt, worked by hand", ex.get("prompt") == want_prompt))
    c.append(("toy patient: answer 'lisinopril .' (ibuprofen's STOP equals the visit end: exclusive)",
              ex.get("answer") == "lisinopril ."))
    c.append(("toy patient: numops 5 (renewal and given not counted), 1 renewal, 1 given",
              ex.get("numops") == 5 and ex.get("n_renewed") == 1 and ex.get("n_given") == 1))
    c.append(("toy patient: 2 transient rows (amoxicillin, never mentioned; tropicamide, 'given')",
              stats["transient_rows"] == 2 and stats["given_events"] == 1))
    # windows of 2 with stride 1: description carries the state before the window
    out2, _, _ = build(d, window=2, stride=1)
    r2 = sorted(out2["train"] + out2["dev"] + out2["test"], key=lambda r: r["window_start"])
    c.append(("windows: 4 windows of 2; the third starts 'takes aspirin and lisinopril' and ends 'ibuprofen and lisinopril .'",
              len(r2) == 4 and r2[2]["prompt"].startswith("At the start the patient takes aspirin and lisinopril.")
              and r2[2]["answer"] == "ibuprofen and lisinopril ."))
    # cap: at most max_windows per patient, the same choice on every build, and a different seed differs
    capped = [build(d, window=2, stride=1, max_windows=2, seed=sd)[0] for sd in (1, 1, 2, 3, 4, 5)]
    starts = [sorted(r["window_start"] for s_ in o.values() for r in s_) for o in capped]
    c.append(("cap: 4 windows capped to 2; same seed -> same windows; other seeds vary",
              all(len(x) == 2 for x in starts) and starts[0] == starts[1] and len({tuple(x) for x in starts}) > 1))
    # consistency: replaying the text reproduces every answer
    ok = True
    for r in rows + r2:
        ok &= replay(r["prompt"]) == r["answer"]
    c.append(("replay: applying the visit sentences to the description gives the answer", ok))
    # Boxes layout, as boxes_lib.BoxesTask.encode reads it
    c.append(("layout: sentence_masked = prompt + ' <extra_id_0> .', masked_content has no final '.'",
              ex.get("sentence_masked") == want_prompt + " <extra_id_0> ."
              and ex.get("masked_content") == "<extra_id_0> lisinopril"))
    # splits: a patient never appears in two splits
    many = {f"p{i}": split_of(f"p{i}") for i in range(2000)}
    frac = collections.Counter(many.values())
    c.append(("splits: by patient, about 80/10/10 (2000 ids)",
              all(v is not None for v in many.values())
              and abs(frac["train"] / 2000 - 0.8) < 0.03 and abs(frac["test"] / 2000 - 0.1) < 0.02))
    return c


def replay(prompt):
    """Independent reader: rebuild the final list from the text alone."""
    m = re.match(r"At the start the patient takes (.*?)\. ", prompt)
    first = m.group(1)
    state = set() if first == "no medications" else set(first.split(" and "))
    for body in re.findall(r"Visit \d+ \([^)]*\): (.*?)\.(?= Visit| Medications now:)", prompt):
        if body == "no medication changes":
            continue
        for part in body.split(", "):
            verb, drug = part.split(" ", 1)
            if verb == "started":
                state.add(drug)
            elif verb == "stopped":
                state.discard(drug)
            elif verb not in ("renewed", "given"):
                raise ValueError(f"unknown event {part!r}")
    return (" and ".join(sorted(state)) if state else "none") + " ."


MUTANTS = ["stop_inclusive", "state_at_start", "renewal_as_change", "split_by_window",
           "given_as_start", "given_in_numops", "no_cap"]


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
            failed = [f"crash: {e}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<20} ({len(failed)} checks fail: {failed[0] if failed else '-'})")
    good = all(ok for _, ok in base) and caught == len(MUTANTS)
    print(f"\n{len(base)} checks: {'ALL PASS' if all(ok for _, ok in base) else 'FAILURES'}; "
          f"mutants caught {caught}/{len(MUTANTS)}")
    return good


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--csv_dir")
    ap.add_argument("--out_dir")
    ap.add_argument("--window", type=int, default=8)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--max_windows", type=int, default=20)
    ap.add_argument("--seed", type=int, default=20261030)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not (a.csv_dir and a.out_dir):
        ap.print_help(); return
    if not selftest():
        sys.exit("self-test fails; refusing to write data")
    out, names, stats = build(a.csv_dir, a.window, a.stride, a.max_windows, a.seed, verbose=True)
    bad = [r for s in out.values() for r in s if replay(r["prompt"]) != r["answer"]]
    if bad:
        sys.exit(f"{len(bad)} examples fail the replay check; nothing written")
    summary = write(out, names, stats, a.out_dir)
    summary["settings"] = dict(window=a.window, stride=a.stride, max_windows=a.max_windows, seed=a.seed)
    with open(os.path.join(a.out_dir, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
