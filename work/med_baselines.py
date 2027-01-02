"""Answers that need no state tracking, for the medication task (and Boxes, for calibration).

Pure Python (no torch), so it runs anywhere and is imported by work/med_lib.py.

Shortcuts (each maps an example to an answer string, without tracking across visits):
  copy_start  the starting list, as written in the description
  last_visit  the drugs renewed or started at the last visit that has any event
              (renewals name drugs that are on the list)
  none        "none"
An example is shortcut-solved if any of the three gives its answer. The shortcut floor E_any is
the mean over the buckets ops=3, ops=4, ops>=5 of the fraction shortcut-solved: an upper bound
on what a model can score with these shortcuts alone (an oracle picks the right one).

Order-blind baselines (calibration, not shortcuts a model could use without reading events):
  medical  starting list + every drug started - every drug stopped, order ignored
  Boxes    initial contents + items put or moved in - items removed or moved out, order ignored
  Boxes    copy the queried box's initial contents

    python work/med_baselines.py --selftest
    python work/med_baselines.py --analyse med_data/v1 --boxes <boxes test-t5.jsonl> --out results/med_data_v1_analysis.json
The analysis never reads the test split of the medical data.
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import re
import sys

MUTANT = None
EXTRAP = (3, 4, 5)                      # numops buckets of E: 3, 4, >=5
_VISITS = re.compile(r"Visit \d+ \([^)]*\): (.*?)\.(?= Visit| Medications now:)")


def medtok(text):
    return re.findall(r"[A-Za-z0-9_+\-]+|[.,]", text)


def answer_text(row):
    return row["masked_content"].replace("<extra_id_0>", "").strip()


def start_text(row):
    s = re.match(r"At the start the patient takes (.*?)\. ", row["sentence_masked"]).group(1)
    return "none" if s == "no medications" else s


def visit_bodies(row):
    return _VISITS.findall(row["sentence_masked"])


def _events(body):
    if body == "no medication changes":
        return []
    return [tuple(p.split(" ", 1)) for p in body.split(", ")]


def sc_last_visit(row):
    keep = ("renewed",) if MUTANT == "last_visit_renewed_only" else ("renewed", "started")
    for body in reversed(visit_bodies(row)):
        if body != "no medication changes":
            ds = sorted({d for v, d in _events(body) if v in keep})
            return " and ".join(ds) if ds else "none"
    return start_text(row)


SHORTCUTS = {"copy_start": start_text, "last_visit": sc_last_visit, "none": lambda r: "none"}


def shortcut_solved(row):
    if MUTANT == "hard_includes_solved":
        return False
    a = answer_text(row)
    return any(f(row) == a for f in SHORTCUTS.values())


def order_ignored(row):
    s = set() if start_text(row) == "none" else set(start_text(row).split(" and "))
    started, stopped = set(), set()
    for body in visit_bodies(row):
        for v, d in _events(body):
            if v == "started":
                started.add(d)
            elif v == "stopped" and MUTANT != "order_ignored_no_stops":
                stopped.add(d)
    f = (s | started) - stopped
    return " and ".join(sorted(f)) if f else "none"


def _bucket(n):
    return min(n, 5)


def shortcut_report(rows):
    """Per bucket (numops 0..4, >=5): fraction answered by each shortcut and by any; E over 3, 4, >=5
    (buckets present). Returns a dict."""
    by = collections.defaultdict(list)
    for r in rows:
        by[_bucket(r["numops"])].append(r)
    names = list(SHORTCUTS) + ["any", "order_ignored"]
    frac = {}
    for b, rs in sorted(by.items()):
        sol = {n: sum(f(r) == answer_text(r) for r in rs) / len(rs) for n, f in SHORTCUTS.items()}
        sol["any"] = sum(shortcut_solved(r) for r in rs) / len(rs)
        sol["order_ignored"] = sum(order_ignored(r) == answer_text(r) for r in rs) / len(rs)
        frac[b] = sol
    present = [b for b in EXTRAP if b in frac]
    E = {n: (sum(frac[b][n] for b in present) / len(present) if present else None) for n in names}
    hard = sum(1 for r in rows if r["numops"] >= 3 and not shortcut_solved(r))
    return dict(by_bucket={str(b): v for b, v in frac.items()}, E=E, E_any=E["any"], buckets_in_E=present,
                n_hard=hard, n_extrap=sum(1 for r in rows if r["numops"] >= 3))

# ----------------------------------------------------------------------------- Boxes calibration


def _box_items(s):
    s = s.strip()
    if s == "is empty":
        return set()
    return {x.strip() for x in s.replace("contains", "", 1).split(" and ")}


def _split_items(s):
    return {s.strip()} if MUTANT == "boxes_no_multi_split" else {x.strip() for x in s.split(" and ")}


def boxes_baselines(row):
    """-> (copy_initial_correct, order_ignored_correct, bucket) for one Boxes row."""
    q = row["sentence_masked"]
    box = re.search(r"(Box \d+) <extra_id_0>", q).group(1)
    desc, rest = q.split(". ", 1)
    start = _box_items(re.search(re.escape(box) + r" (contains [^,]*?|is empty)(,|$)", desc).group(1))
    add, rem = set(), set()
    for verb, body in re.findall(r"(Put|Remove|Move) (.*?)\.(?= |$)", rest.split(box + " <extra_id_0>")[0]):
        if verb == "Put":
            it, b = re.match(r"(.*) into (Box \d+)", body).groups()
            add |= _split_items(it) if b == box else set()
        elif verb == "Remove":
            it, b = re.match(r"(.*) from (Box \d+)", body).groups()
            rem |= _split_items(it) if b == box else set()
        else:
            it, a, b = re.match(r"(.*) from (Box \d+) to (Box \d+)", body).groups()
            add |= _split_items(it) if b == box else set()
            rem |= _split_items(it) if a == box else set()
    ans = _box_items(row["masked_content"].replace("<extra_id_0>", ""))
    return start == ans, ((start | add) - rem) == ans, _bucket(row["numops"])

# ----------------------------------------------------------------------------- data analysis


def analyse(med_dir, boxes_test=None):
    rd = lambda s: [json.loads(l) for l in open(os.path.join(med_dir, f"{s}.jsonl"))]  # noqa: E731
    tr, dv = rd("train"), rd("dev")
    out = {}
    out["patients_train_dev_overlap"] = len({r["patient"] for r in tr} & {r["patient"] for r in dv})
    trn = [r for r in tr if r["numops"] <= 2]
    out["train_used"] = len(trn)
    vocab = set()
    for r in trn:
        vocab.update(medtok(r["sentence_masked"].replace("<extra_id_0>", "")))
        vocab.update(medtok(answer_text(r)))
    unseen = lambda r: any(w not in vocab for w in medtok(r["sentence_masked"].replace("<extra_id_0>", "")) + medtok(answer_text(r)))  # noqa: E731
    out["vocab_train"] = len(vocab)
    out["dev_unseen_token_examples"] = [sum(unseen(r) for r in dv), len(dv)]
    out["dev_unseen_token_examples_extrap"] = [sum(unseen(r) for r in dv if r["numops"] >= 3), sum(r["numops"] >= 3 for r in dv)]
    L = sorted(len(medtok(r["sentence_masked"].replace("<extra_id_0>", ""))) + len(medtok(answer_text(r))) for r in trn)
    out["train_tokens"] = dict(median=L[len(L) // 2], p90=L[int(.9 * len(L))], p99=L[int(.99 * len(L))], max=L[-1])
    ev = collections.Counter()
    for r in trn:
        p = r["sentence_masked"]
        ev.update(start=p.count("started "), stop=p.count("stopped "), renew=p.count("renewed "),
                  given=p.count("given "), nochange=p.count("no medication changes"))
    out["train_events_per_example"] = {k: round(v / len(trn), 3) for k, v in ev.items()}
    trp = {r["sentence_masked"] for r in tr}
    by = collections.defaultdict(list)
    for r in dv:
        by[_bucket(r["numops"])].append(r)
    out["dev_prompts_in_train_verbatim"] = {str(b): [sum(r["sentence_masked"] in trp for r in rs), len(rs)] for b, rs in sorted(by.items())}
    out["dev_shortcuts"] = shortcut_report(dv)
    if boxes_test:
        acc = collections.defaultdict(lambda: [0, 0, 0])
        for line in open(boxes_test):
            c, o, b = boxes_baselines(json.loads(line))
            acc[b][0] += c; acc[b][1] += o; acc[b][2] += 1
        frac = {b: (v[0] / v[2], v[1] / v[2]) for b, v in sorted(acc.items())}
        out["boxes_test"] = dict(by_bucket={str(b): dict(copy_initial=c, order_ignored=o) for b, (c, o) in frac.items()},
                                 E_copy_initial=sum(frac[b][0] for b in EXTRAP) / 3,
                                 E_order_ignored=sum(frac[b][1] for b in EXTRAP) / 3)
    return out

# ----------------------------------------------------------------------------- self-test


def _ex(start, visits, final, numops):
    s = "At the start the patient takes " + (" and ".join(start) if start else "no medications") + ". "
    s += " ".join(f"Visit {i + 1} (wellness): {v}." for i, v in enumerate(visits)) + " Medications now:"
    return dict(sentence_masked=s + " <extra_id_0> .", masked_content="<extra_id_0> " + (" and ".join(final) or "none"),
                numops=numops, n_start=len(start), n_final=len(final))


def _toy():
    return dict(
        A=_ex(["a"], ["stopped a, started b", "renewed b"], ["b"], 2),                      # last_visit solves
        B=_ex(["a"], ["started b", "stopped b", "started c"], ["a", "c"], 3),               # hard; order-ignored right
        C=_ex(["a"], ["stopped a", "started a"], ["a"], 2),                                 # copy solves; order-ignored WRONG
        D=_ex([], ["started x, given y"], ["x"], 1),                                        # last_visit solves (started)
        E=_ex([], ["started p", "started q, given z", "stopped p"], ["q"], 3),              # hard
        F=_ex(["a", "b"], ["no medication changes", "renewed a, renewed b"], ["a", "b"], 0),  # copy and last_visit
    )


def _checks():
    t = _toy()
    c = []
    c.append(("copy_start: 'a' / 'none' for an empty start", start_text(t["A"]) == "a" and start_text(t["D"]) == "none"))
    c.append(("last_visit: renewed and started at the last visit with events ('b', 'x', 'none' when it only stops)",
              sc_last_visit(t["A"]) == "b" and sc_last_visit(t["D"]) == "x" and sc_last_visit(t["E"]) == "none"))
    c.append(("shortcut_solved: A, C, D, F yes; B, E no",
              [shortcut_solved(t[k]) for k in "ABCDEF"] == [True, False, True, True, False, True]))
    c.append(("order_ignored: right on B, E (each drug once), WRONG on C (stop then restart)",
              order_ignored(t["B"]) == "a and c" and order_ignored(t["E"]) == "q" and order_ignored(t["C"]) == "none"))
    rep = shortcut_report(list(t.values()))
    c.append(("report: only bucket 3 present in E (B, E both hard) -> E_any 0, n_hard 2 of 2",
              rep["buckets_in_E"] == [3] and rep["E_any"] == 0.0 and rep["n_hard"] == 2 and rep["n_extrap"] == 2))
    c.append(("report: bucket 2 (A, C): any 1.0, order_ignored 0.5", rep["by_bucket"]["2"]["any"] == 1.0
              and rep["by_bucket"]["2"]["order_ignored"] == 0.5))
    put = dict(sentence_masked="Box 0 contains the coat, Box 5 contains the chemical. Put the bottle and the radio into Box 5. "
                               "Box 5 <extra_id_0> .", masked_content="<extra_id_0> contains the bottle and the chemical and the radio", numops=1)
    mv = dict(sentence_masked="Box 0 contains the coat, Box 6 is empty. Move the coat from Box 0 to Box 6. Box 0 <extra_id_0> .",
              masked_content="<extra_id_0> is empty", numops=1)
    c.append(("Boxes: multi-item put and a move out are applied; copy-initial wrong on both",
              boxes_baselines(put) == (False, True, 1) and boxes_baselines(mv) == (False, True, 1)))
    return c


MUTANTS = ["last_visit_renewed_only", "hard_includes_solved", "order_ignored_no_stops", "boxes_no_multi_split"]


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
        log(f"  {'caught' if failed else 'MISSED'}  {m:<24} ({len(failed)} fail: {failed[0] if failed else '-'})")
    good = all(ok for _, ok in base) and caught == len(MUTANTS)
    log(f"\nmed_baselines: {len(base)} checks: {'ALL PASS' if all(ok for _, ok in base) else 'FAILURES'}; "
        f"mutants caught {caught}/{len(MUTANTS)}")
    return good


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--analyse", metavar="MED_DIR")
    ap.add_argument("--boxes", metavar="BOXES_TEST_JSONL")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.analyse:
        if not selftest(log=lambda *_: None):
            sys.exit("self-test fails; refusing to analyse")
        out = analyse(a.analyse, a.boxes)
        print(json.dumps(out, indent=1))
        if a.out:
            with open(a.out, "w") as f:
                json.dump(out, f, indent=1)
        return
    ap.print_help()


if __name__ == "__main__":
    main()
