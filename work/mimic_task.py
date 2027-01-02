"""Build the MIMIC-IV medication-list task. RUN LOCALLY; the output is credentialed data.

Reads hosp/admissions and hosp/prescriptions from the MIMIC directory and writes train/dev/test
jsonl files to an output directory that must be outside the repository (default ~/mimic_task/v1).
Those files hold text built from real records: they stay on this machine, outside any synced
folder, and are never pasted into a chat or an online service. Only the aggregate summary this
script prints (and writes to results/mimic_task_v1_summary.json) may be shared.

Design (agreed 4 November; PLAN.md "MIMIC-IV medication task"):
  * every medicine is kept: prescriptions rows of drug_type MAIN and ADDITIVE; BASE rows (the
    carrier solution of an IV order) are left out; names by mimic_screen.norm_drug, written as one
    token ("metoprolol_tartrate");
  * an order is active from start to stop (stop excluded); a missing stop lasts to discharge;
    orders that stop before they start are set aside (counted); events before admission move to
    the admission time; events after discharge are ignored;
  * the list = medicines with at least one active order;
  * one UPDATE per order time, written as a visit sentence: "Visit 3 (day 2): started X, stopped Y,
    renewed Z." Words: started / stopped change the list; renewed (a new order of a medicine
    already on the list) and adjusted (one order of a medicine stops while another continues)
    change nothing. A time whose orders change nothing is still written, with those words;
  * an example = a window of W consecutive updates; the starting list is the list before the
    window, the answer the list after its last update, alphabetical, or "none";
  * train: W = 4, at most --train_per_adm windows per admission (random, fixed seed);
    dev and test: W = 4, 8 and 12, at most --eval_per_adm windows per admission and W;
  * split by patient (subject_id) 80 / 10 / 10 with a fixed seed;
  * every example is checked before anything is written: an independent replay of its text must
    give its answer, and its text must contain nothing shaped like an identifier or a date.

The rows use the same fields as the Synthea task (work/med_synthea.py), so work/med_lib.py reads
them: sentence_masked, masked_content, prompt, answer, numops, n_start, n_final; plus n_updates,
n_events, n_renewed, n_adjusted. No identifier is written into any row.

  python work/mimic_task.py --selftest
  python work/mimic_task.py --mimic_dir ~/mimic/3.1 --out_dir ~/mimic_task/v1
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
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimic_screen as m1    # noqa: E402
import mimic_screen2 as m2   # noqa: E402

REPO = m1.REPO
KEEP_TYPES = ("MAIN", "ADDITIVE")
TRAIN_W, EVAL_WS = 4, (4, 8, 12)
PARTS = 8                    # passes over prescriptions, by hadm_id % PARTS (memory)
SEED = 20261104
MUTANT = None


def token(name):
    """A normalised medicine name as one token: spaces -> '_', '/' -> '+'."""
    t = re.sub(r"\s+", "_", name.strip()).replace("/", "+")
    return t or "unnamed"


# ----------------------------------------------------------------------------- one admission

def admission_updates(admit, disch, rx):
    """rx: [(drug_type, name, start, stop)] -> (updates, lists, aside).
    updates[i] = dict(day, started, stopped, renewed, adjusted) (sorted name lists);
    lists[i] = the list (set) after update i."""
    events = collections.defaultdict(list)
    aside = collections.Counter()
    for typ, name, start, stop in rx:
        if typ not in KEEP_TYPES:
            aside["base_rows"] += 1
            continue
        if start is None:
            aside["no_start"] += 1
            continue
        if stop is not None and stop < start and MUTANT != "reversed_kept":
            aside["stop_before_start"] += 1
            continue
        if start >= disch:
            aside["after_discharge"] += 1
            continue
        nm = token(name)
        events[max(start, admit)].append((+1, nm))
        if stop is not None and stop < disch:
            events[max(stop, admit)].append((-1, nm))
    count = collections.Counter()
    ups, lists = [], []
    for t in sorted(events):
        before = {k for k, v in count.items() if v > 0}
        evs = events[t]
        for d, nm in sorted(evs, key=lambda e: e[0]):
            count[nm] += d
        after = {k for k, v in count.items() if v > 0}
        starts = {nm for d, nm in evs if d > 0}
        stops = {nm for d, nm in evs if d < 0}
        started, stopped = sorted(after - before), sorted(before - after)
        renewed = sorted((starts & before & after))
        adjusted = sorted((stops & after) - set(renewed))
        if MUTANT == "renewal_as_start":
            started, renewed = sorted(set(started) | set(renewed)), []
        day = int((t - admit).total_seconds() // 86400) + 1
        ups.append(dict(day=day, started=started, stopped=stopped, renewed=renewed, adjusted=adjusted))
        lists.append(after)
    return ups, lists, aside


def sentence(i, u):
    parts = [f"started {n}" for n in u["started"]] + [f"stopped {n}" for n in u["stopped"]] + \
            [f"renewed {n}" for n in u["renewed"]] + [f"adjusted {n}" for n in u["adjusted"]]
    body = ", ".join(parts) if parts else "no medication changes"
    return f"Visit {i} (day {u['day']}): {body}."


def listing(s):
    return " and ".join(sorted(s)) if s else "none"


def make_row(ups, lists, w, W):
    init = lists[w - 1] if w > 0 else set()
    final = lists[w + W - 1]
    if MUTANT == "answer_off_by_one":
        final = lists[w + W - 2] if W > 1 else final
    start = "At the start the patient takes " + (listing(init) if init else "no medications") + ". "
    body = " ".join(sentence(i + 1, u) for i, u in enumerate(ups[w:w + W]))
    if MUTANT == "leak_hadm":
        body += " Admission 2000001."
    prompt = start + body + " Medications now:"
    ans = listing(final)
    win = ups[w:w + W]
    return dict(sentence_masked=prompt + " <extra_id_0> .", masked_content="<extra_id_0> " + ans,
                prompt=prompt, answer=ans + " .",
                numops=sum(len(u["started"]) + len(u["stopped"]) for u in win),
                n_start=len(init), n_final=len(final), n_updates=W,
                n_events=sum(len(u["started"]) + len(u["stopped"]) + len(u["renewed"]) + len(u["adjusted"]) for u in win),
                n_renewed=sum(len(u["renewed"]) for u in win), n_adjusted=sum(len(u["adjusted"]) for u in win))


_VISIT = re.compile(r"Visit \d+ \(day \d+\): (.*?)\.(?= Visit| Medications now:)")


def replay(row):
    """Independent of the builder: read the text, apply started/stopped, return the answer."""
    s = row["sentence_masked"]
    m = re.match(r"At the start the patient takes (.*?)\. ", s)
    cur = set() if m.group(1) == "no medications" else set(m.group(1).split(" and "))
    for body in _VISIT.findall(s):
        if body == "no medication changes":
            continue
        for part in body.split(", "):
            verb, name = part.split(" ", 1)
            if verb == "started":
                cur.add(name)
            elif verb == "stopped":
                cur.discard(name)
            elif verb not in ("renewed", "adjusted"):
                raise ValueError(f"unknown event word {verb!r}")
    return listing(cur)


def row_ok(row):
    return replay(row) == row["masked_content"].replace("<extra_id_0>", "").strip() and \
        m1.LEAK_RE.search(row["sentence_masked"]) is None


def windows_of(n_updates, W, k, rng, stride=None):
    """Up to k window starts for W updates, chosen at random among those with stride W//2."""
    stride = stride or max(1, W // 2)
    starts = list(range(0, n_updates - W + 1, stride))
    if len(starts) > k:
        starts = sorted(rng.sample(starts, k))
    return starts


def split_of(subject, splits):
    return splits[subject]


def make_splits(subjects, seed=SEED):
    subs = sorted(subjects)
    rng = random.Random(seed)
    rng.shuffle(subs)
    n = len(subs)
    out = {}
    for i, s in enumerate(subs):
        out[s] = "train" if i < 0.8 * n else "dev" if i < 0.9 * n else "test"
    return out


# ----------------------------------------------------------------------------- the build

def build(mimic_dir, out_dir, train_per_adm=2, eval_per_adm=1, parts=PARTS, verbose=True):
    d = os.path.expanduser(mimic_dir)
    adm = {}
    for subj, hadm, a, b in m1.rows(os.path.join(d, m1.FILES["admissions"]), ["subject_id", "hadm_id", "admittime", "dischtime"]):
        ta, tb = m1.parse_t(a), m1.parse_t(b)
        if hadm and ta and tb and tb > ta:
            adm[int(hadm)] = (subj, ta, tb)
    splits = make_splits({v[0] for v in adm.values()})
    if MUTANT == "split_by_admission":
        hs = sorted(adm); random.Random(SEED).shuffle(hs)
        by_adm = {h: ("train" if i < 0.8 * len(hs) else "dev" if i < 0.9 * len(hs) else "test") for i, h in enumerate(hs)}
    os.makedirs(out_dir, exist_ok=True)
    files = {s: open(os.path.join(out_dir, f"{s}.jsonl"), "w") for s in ("train", "dev", "test")}
    stats = collections.Counter()
    aside = collections.Counter()
    by = collections.defaultdict(collections.Counter)
    subj_in = collections.defaultdict(set)
    rng = random.Random(SEED)
    try:
        for part in range(parts):
            rx = collections.defaultdict(list)
            for hadm, s, e, typ, drug in m1.rows(os.path.join(d, m1.FILES["prescriptions"]), m1.NEED["prescriptions"]):
                if hadm and int(hadm) % parts == part and int(hadm) in adm:
                    rx[int(hadm)].append((typ, m1.norm_drug(drug), m1.parse_t(s), m1.parse_t(e)))
            for hadm in sorted(rx):
                subj, ta, tb = adm[hadm]
                split = by_adm[hadm] if MUTANT == "split_by_admission" else split_of(subj, splits)
                ups, lists, asd = admission_updates(ta, tb, rx[hadm])
                aside.update(asd)
                if not ups:
                    continue
                stats["admissions_with_updates"] += 1
                Ws = (TRAIN_W,) if split == "train" else EVAL_WS
                for W in Ws:
                    k = train_per_adm if split == "train" else eval_per_adm
                    for w in windows_of(len(ups), W, k, rng):
                        row = make_row(ups, lists, w, W)
                        if not row_ok(row):
                            raise SystemExit("STOPPED: an example failed the replay or the identifier check; "
                                             "nothing more is written (delete the partial output)")
                        files[split].write(json.dumps(row) + "\n")
                        subj_in[split].add(subj)
                        stats[f"{split}_W{W}"] += 1
                        by[f"{split}_W{W}"][_bucket(row["numops"])] += 1
            if verbose:
                print(f"  part {part + 1}/{parts} done", flush=True)
    finally:
        for f in files.values():
            f.close()
    overlap = len(subj_in["train"] & subj_in["dev"]) + len(subj_in["train"] & subj_in["test"]) + len(subj_in["dev"] & subj_in["test"])
    summary = dict(source="MIMIC-IV 3.1 hosp (admissions, prescriptions)", seed=SEED,
                   train_per_adm=train_per_adm, eval_per_adm=eval_per_adm,
                   examples={k: v for k, v in sorted(stats.items()) if k != "admissions_with_updates"},
                   admissions_with_updates=stats["admissions_with_updates"],
                   patients_per_split={k: len(v) for k, v in subj_in.items()},
                   patients_in_two_splits=overlap,
                   changes_by_file={k: dict(sorted(v.items())) for k, v in sorted(by.items())},
                   rows_set_aside=dict(aside), all_examples_replayed=True)
    return summary


def _bucket(n):
    return "0-2" if n <= 2 else "3-4" if n <= 4 else "5-9" if n <= 9 else "10-19" if n <= 19 else "20+"


# ----------------------------------------------------------------------------- self-test

def _checks():
    c = []
    A, B = datetime.fromisoformat("2100-01-01 00:00:00"), datetime.fromisoformat("2100-01-05 00:00:00")
    rx = m2._fake_rx()
    ups, lists, aside = admission_updates(A, B, rx)
    _, lists2, _ = m2.updates(A, B, rx)
    c.append(("lists agree with screen 2's independent computation", lists == lists2))
    sents = [sentence(i + 1, u) for i, u in enumerate(ups)]
    want = ["Visit 1 (day 1): started a, started b.", "Visit 2 (day 2): renewed a.",
            "Visit 3 (day 2): renewed b.", "Visit 4 (day 2): adjusted b.",
            "Visit 5 (day 3): started c, stopped a.", "Visit 6 (day 4): stopped b."]
    c.append(("sentences: restart and second order written as renewed, a stop with another order "
              "active as adjusted; BASE and reversed rows left out", sents == want))
    row = make_row(ups, lists, 2, 4)
    c.append(("example: window of updates 3-6 starts from {a, b}, ends at {c}, 3 changes, 2 no-change events",
              row["prompt"].startswith("At the start the patient takes a and b. Visit 1 (day 2): renewed b.")
              and row["masked_content"] == "<extra_id_0> c" and row["numops"] == 3
              and row["n_renewed"] == 1 and row["n_adjusted"] == 1))
    c.append(("every example replays to its answer and has no identifier or date",
              all(row_ok(make_row(ups, lists, w, W)) for W in (1, 2, 4, 6) for w in range(0, len(ups) - W + 1))))
    bad = dict(row, masked_content="<extra_id_0> a and c")
    c.append(("the replay check fails on a wrong answer", not row_ok(bad)))
    c.append(("names become one token", token("metoprolol tartrate") == "metoprolol_tartrate" and token("a/b") == "a+b"))
    rng = random.Random(0)
    c.append(("at most k windows per admission", len(windows_of(40, 4, 5, rng)) == 5 and windows_of(5, 4, 5, rng) == [0]))
    sp = make_splits([f"s{i}" for i in range(100)])
    c.append(("split by patient 80 / 10 / 10", collections.Counter(sp.values()) == {"train": 80, "dev": 10, "test": 10}))
    with tempfile.TemporaryDirectory() as d:
        m1._write_fake(d)
        out = os.path.join(d, "task")
        s = build(d, out, train_per_adm=5, eval_per_adm=2, parts=2, verbose=False)
        rows = [json.loads(l) for sp_ in ("train", "dev", "test") for l in open(os.path.join(out, f"{sp_}.jsonl"))]
    c.append(("end to end on files with MIMIC's column names: writes examples, all replay, no patient in two splits",
              len(rows) > 0 and all(row_ok(r) for r in rows) and s["patients_in_two_splits"] == 0))
    c.append(("the output directory may not be inside the repository",
              not m1.data_dir_ok(os.path.join(REPO, "x")) and m1.data_dir_ok(tempfile.gettempdir())))
    return c


MUTANTS = ["renewal_as_start", "answer_off_by_one", "leak_hadm", "reversed_kept", "split_by_admission"]


def _split_mutant_check():
    """split_by_admission needs two admissions of one patient in different splits to show; build a
    case with many admissions of few patients and check the overlap count."""
    adm_rows = []
    with tempfile.TemporaryDirectory() as d:
        m1._write_fake(d)
        import gzip, csv
        T = m1._fake_tables()
        cols, _ = T["admissions"]
        rx_cols, rx_rows = T["prescriptions"]
        for i in range(60):
            h = str(2100000 + i)
            adm_rows.append([f"1000{i % 3:04d}", h, "2100-01-01 00:00:00", "2100-01-11 00:00:00"] + [""] * 12)
            rx_extra = []
            for r0 in rx_rows[:6]:                      # admission 2000001's rows: 8 updates
                r = list(r0); r[1] = h
                rx_extra.append(r)
            with gzip.open(os.path.join(d, m1.FILES["prescriptions"]), "at", newline="") as f:
                csv.writer(f).writerows(rx_extra)
        with gzip.open(os.path.join(d, m1.FILES["admissions"]), "wt", newline="") as f:
            w = csv.writer(f); w.writerow(cols); w.writerows(adm_rows)
        s = build(d, os.path.join(d, "task"), parts=1, verbose=False)
    return s["patients_in_two_splits"] == 0


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks() + [("three patients with 60 admissions: no patient in two splits", _split_mutant_check())]
    for n, ok in base:
        print(f"  {'ok  ' if ok else 'FAIL'} {n}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        try:
            res = _checks() + [("split", _split_mutant_check())]
            failed = [n for n, ok in res if not ok]
        except BaseException as e:  # noqa: BLE001  (SystemExit from the build's guard counts as caught)
            failed = [f"stopped: {type(e).__name__}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<20} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nmimic_task self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mimic_dir", default="~/mimic/3.1")
    ap.add_argument("--out_dir", default="~/mimic_task/v1")
    ap.add_argument("--train_per_adm", type=int, default=2)
    ap.add_argument("--eval_per_adm", type=int, default=1)
    ap.add_argument("--summary", default=os.path.join(REPO, "results", "mimic_task_v1_summary.json"))
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    print("self-test first:")
    if not selftest():
        sys.exit("self-test failed: not reading the data")
    out = os.path.expanduser(a.out_dir)
    for p in (a.mimic_dir, out):
        if not m1.data_dir_ok(p):
            sys.exit(f"{p} is inside the repository: use a folder outside it (data use agreement)")
    if out.startswith("/mnt/"):
        sys.exit("the output folder is on a Windows drive; use a folder in the WSL home (not synced)")
    if os.path.exists(os.path.join(out, "train.jsonl")):
        sys.exit(f"{out} already has data; remove it or choose a new version folder")
    print(f"\nbuilding into {out} (credentialed data: stays on this machine)")
    s = build(a.mimic_dir, out, a.train_per_adm, a.eval_per_adm)
    fin = m1.finalise(s)
    text = json.dumps(fin, indent=1, default=str)
    bad = m1.counts_suppressed(fin)
    if not m1.safe(text) or bad:
        sys.exit(f"STOPPED: the summary has something shaped like an identifier or date, or an unsuppressed small count ({bad[:3]})")
    with open(os.path.join(out, "summary.json"), "w") as f:
        f.write(text)
    with open(a.summary, "w") as f:
        f.write(text)
    print("\nsummary (aggregates only; this is what may be shared):\n" + text)
    print(f"\nwritten: {out}/{{train,dev,test}}.jsonl (do not share) and {a.summary} (aggregates)")


if __name__ == "__main__":
    main()
