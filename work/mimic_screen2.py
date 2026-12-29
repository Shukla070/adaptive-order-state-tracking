"""Second MIMIC-IV screen: the medication task with one update per order time. AGGREGATES ONLY.

Same rules as work/mimic_screen.py (it reuses its suppression, quantiles and leak check): no row,
identifier, timestamp or free text except medicine names and counts; counts below 10 shown as "<10";
quantiles only; the report is scanned for identifiers and dates before anything is printed or
written; refuses to run on data inside the repository.

The design measured (proposed 4 November, not yet pre-registered):
  - every medicine is kept: prescriptions rows of drug_type MAIN and ADDITIVE; BASE rows (the
    carrier solution of an IV order) are left out; names normalised by mimic_screen.norm_drug;
  - an order is active from its start to its stop (stop excluded); a missing stop lasts to
    discharge; orders that stop before they start are set aside and counted; events before
    admission are moved to the admission time, events after discharge are ignored;
  - the list at any time = medicines with at least one active order (two overlapping orders of one
    medicine are one entry);
  - an UPDATE is one order time: every start and stop entered at that moment, written as one
    sentence; its CHANGES are the medicines added to or removed from the list (a restart at the
    moment the previous order stops, a second order of an active medicine, or a stop while another
    order of it is active change nothing and would be written as no-change events);
  - an example is a window of W consecutive updates (W = 8, stride 4, as the Synthea task), with
    the list before the window as the starting list and the list after its last update as the
    answer; also W = 4 and W = 12 for comparison.

Usage:  python work/mimic_screen2.py --selftest
        python work/mimic_screen2.py --mimic_dir ~/mimic/3.1 --out results/mimic_screen2.json
Reads hosp/admissions and hosp/prescriptions only; a few minutes.
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import os
import sys
import tempfile
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import mimic_screen as m1   # noqa: E402

REPO = m1.REPO
WINDOWS = ((8, 4), (4, 2), (12, 6))
KEEP_TYPES = ("MAIN", "ADDITIVE")
MUTANT = None


def sup(n):
    return m1.sup(n)


# ----------------------------------------------------------------------------- one admission

def updates(admit, disch, rx):
    """rx: [(drug_type, name, start, stop)] -> (list of updates, set-aside counts).
    Each update: dict(n_events, added, removed) in time order; the list after each update is
    returned too. Order events at the same moment form one update."""
    events = collections.defaultdict(list)          # time -> [(+1/-1, name)]
    aside = collections.Counter()
    for typ, name, start, stop in rx:
        if typ not in KEEP_TYPES and MUTANT != "base_included":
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
        s = max(start, admit)
        aside["moved_to_admission"] += start < admit
        events[s].append((+1, name))
        if stop is not None and stop < disch:
            events[max(stop, admit)].append((-1, name))
    count = collections.Counter()
    out, lists = [], []
    for t in sorted(events):
        before = {k for k, v in count.items() if v > 0}
        evs = events[t]
        for d, name in sorted(evs, key=lambda e: e[0]):     # stops before starts at one moment
            count[name] += d
            if MUTANT == "overlap_bug" and d < 0:
                count[name] = 0
        after = {k for k, v in count.items() if v > 0}
        added, removed = after - before, before - after
        if MUTANT == "renewal_counts_as_change":
            added = added | {n for d, n in evs if d > 0}
        out.append(dict(n_events=len(evs), added=added, removed=removed))
        lists.append(after)
    return out, lists, aside


def windows(ups, lists, W, S):
    """-> [(initial list, final list, changes, events, tokens estimate)]."""
    res = []
    for w in range(0, len(ups) - W + 1, S):
        init = lists[w - 1] if w > 0 else set()
        final = lists[w + W - 1]
        chg = sum(len(u["added"]) + len(u["removed"]) for u in ups[w:w + W])
        ev = sum(u["n_events"] for u in ups[w:w + W])
        tokens = 6 + 2 * len(init) + sum(4 + 2 * u["n_events"] for u in ups[w:w + W]) + 2 * len(final)
        res.append((init, final, chg, ev, tokens))
    return res


def bucket(c):
    return f"ops={c}" if c < 5 else "ops>=5"


# ----------------------------------------------------------------------------- the scan

def scan(mimic_dir, mod=m1.SAMPLE_MOD, verbose=True):
    d = os.path.expanduser(mimic_dir)
    adm = {}
    for hadm, a, b in m1.rows(os.path.join(d, m1.FILES["admissions"]), m1.NEED["admissions"]):
        if hadm and m1.in_sample(int(hadm), mod):
            ta, tb = m1.parse_t(a), m1.parse_t(b)
            if ta and tb and tb > ta:
                adm[int(hadm)] = (ta, tb)
    names = collections.Counter()
    rx = collections.defaultdict(list)
    n = 0
    for hadm, s, e, typ, drug in m1.rows(os.path.join(d, m1.FILES["prescriptions"]), m1.NEED["prescriptions"]):
        n += 1
        name = m1.norm_drug(drug)
        if typ in KEEP_TYPES:
            names[name] += 1
        if hadm and m1.in_sample(int(hadm), mod) and int(hadm) in adm:
            rx[int(hadm)].append((typ, name, m1.parse_t(s), m1.parse_t(e)))
    if verbose:
        print(f"  read {len(adm):,} sampled admissions and {n:,} prescription rows", flush=True)
    return summarise(adm, rx, names, mod)


def summarise(adm, rx, names, mod):
    aside = collections.Counter()
    n_upd, chg_per_upd, ev_per_upd, zero_chg, gaps = [], [], [], 0, []
    win = {W: collections.Counter() for W, _ in WINDOWS}
    wl, wtok, short = {W: [] for W, _ in WINDOWS}, {W: [] for W, _ in WINDOWS}, {W: collections.defaultdict(collections.Counter) for W, _ in WINDOWS}
    answer_names = collections.Counter()
    adm_with_upd = 0
    for hadm, (a, b) in adm.items():
        ups, lists, asd = updates(a, b, rx.get(hadm, []))
        aside.update(asd)
        if not ups:
            continue
        adm_with_upd += 1
        n_upd.append(len(ups))
        for u in ups:
            c = len(u["added"]) + len(u["removed"])
            chg_per_upd.append(c)
            ev_per_upd.append(u["n_events"])
            zero_chg += c == 0
        for W, S in WINDOWS:
            for init, final, chg, ev, tok in windows(ups, lists, W, S):
                bk = bucket(chg)
                win[W][bk] += 1
                wl[W].append(len(final))
                wtok[W].append(tok)
                if W == 8:
                    answer_names.update(final)
                if chg >= 3:
                    short[W][bk]["n"] += 1
                    short[W][bk]["copy_start"] += final == init
                    short[W][bk]["none"] += not final
                    short[W][bk]["any"] += final == init or not final
    tot = sum(names.values())
    ranked = [v for _, v in names.most_common()]
    cum, cover = 0, {}
    for i, v in enumerate(ranked, 1):
        cum += v
        for q in (0.95, 0.99):
            if f"names_for_{int(q*100)}pct_of_rows" not in cover and cum >= q * tot:
                cover[f"names_for_{int(q*100)}pct_of_rows"] = i
    words = {w for nm in names for w in nm.split()}

    def E(d):
        out = {}
        for k in ("copy_start", "none", "any"):
            vals = [d[b][k] / d[b]["n"] for b in ("ops=3", "ops=4", "ops>=5") if d[b]["n"]]
            out[k] = round(sum(vals) / len(vals), 4) if len(vals) == 3 else None
        return out
    res = dict(sample_mod=mod, admissions_sampled=len(adm), admissions_with_updates=adm_with_upd,
               rows_set_aside=dict(aside),
               updates_per_admission=m1.quant(n_upd), changes_per_update=m1.quant(chg_per_upd),
               order_events_per_update=m1.quant(ev_per_upd),
               share_updates_no_change=m1.frac(zero_chg, len(chg_per_upd)),
               share_updates_1_change=m1.frac(sum(c == 1 for c in chg_per_upd), len(chg_per_upd)),
               share_updates_2plus_changes=m1.frac(sum(c >= 2 for c in chg_per_upd), len(chg_per_upd)),
               medicine_names=dict(distinct=len(names), **cover,
                                   share_rows_names_under_100_rows=m1.frac(sum(v for v in names.values() if v < 100), tot),
                                   distinct_words_in_names=len(words)),
               distinct_medicines_in_answers_W8=len(answer_names))
    for W, S in WINDOWS:
        res[f"windows_W{W}_stride{S}"] = dict(
            by_changes={k: win[W][k] for k in ("ops=0", "ops=1", "ops=2", "ops=3", "ops=4", "ops>=5")},
            list_length_at_end=m1.quant(wl[W]), tokens_estimate=m1.quant(wtok[W]),
            shortcut_E_on_3plus=E(short[W]))
    return res


def report(res):
    out = ["MIMIC-IV 3.1: screen 2, one update per order time (aggregates only; counts < 10 shown as <10)"]

    def walk(d, ind):
        for k, v in d.items():
            if isinstance(v, dict):
                out.append(f"{ind}{k}")
                walk(v, ind + "  ")
            elif isinstance(v, int) and not isinstance(v, bool) and not m1._exempt(k):
                out.append(f"{ind}{k}: {m1.fmt(v)}")
            else:
                out.append(f"{ind}{k}: {v}")
    walk(res, "  ")
    if MUTANT == "leak_example":
        out.append("  example admission 2000001")
    return "\n".join(out)


# ----------------------------------------------------------------------------- self-test

def _t(s):
    return datetime.fromisoformat(s)


def _fake_rx():
    T = _t
    return [("MAIN", "a", T("2100-01-01 08:00:00"), T("2100-01-02 08:00:00")),
            ("MAIN", "a", T("2100-01-02 08:00:00"), T("2100-01-03 08:00:00")),     # restart at the stop: no change
            ("MAIN", "b", T("2100-01-01 08:00:00"), T("2100-01-04 00:00:00")),
            ("MAIN", "b", T("2100-01-02 12:00:00"), T("2100-01-02 18:00:00")),     # a second order of b: no change
            ("MAIN", "c", T("2100-01-03 08:00:00"), None),                         # lasts to discharge
            ("BASE", "d", T("2100-01-01 08:00:00"), T("2100-01-04 00:00:00")),     # carrier solution: left out
            ("MAIN", "e", T("2100-01-03 10:00:00"), T("2100-01-03 09:00:00"))]     # reversed: set aside


def _checks():
    c = []
    A, B = _t("2100-01-01 00:00:00"), _t("2100-01-05 00:00:00")
    ups, lists, aside = updates(A, B, _fake_rx())
    want_lists = [{"a", "b"}, {"a", "b"}, {"a", "b"}, {"a", "b"}, {"b", "c"}, {"c"}]
    want_chg = [2, 0, 0, 0, 2, 1]
    c.append(("updates: 6 order times; restart and second order change nothing; BASE left out; "
              "reversed order set aside; missing stop lasts to discharge",
              lists == want_lists and [len(u["added"]) + len(u["removed"]) for u in ups] == want_chg
              and aside["base_rows"] == 1 and aside["stop_before_start"] == 1))
    ws = windows(ups, lists, 4, 2)
    c.append(("windows of 4 updates, stride 2: (empty -> {a, b}, 2 changes), ({a, b} -> {c}, 3 changes)",
              [(w[0], w[1], w[2]) for w in ws] == [(set(), {"a", "b"}, 2), ({"a", "b"}, {"c"}, 3)]))
    names = collections.Counter({"a": 3, "b": 2, "c": 1})
    res = summarise({2000001: (A, B)}, {2000001: _fake_rx()}, names, 1)
    fin = m1.finalise(res)
    text = report(fin)
    c.append(("summary: 1 admission, 6 updates, half the updates change nothing; names cover 95% of rows with 3",
              res["admissions_with_updates"] == 1 and res["share_updates_no_change"] == 0.5
              and res["medicine_names"]["names_for_95pct_of_rows"] == 3))
    c.append(("the report has no identifier or date, and every count below 10 is suppressed",
              m1.safe(text) and "2000001" not in text and not m1.counts_suppressed(fin)))
    with tempfile.TemporaryDirectory() as d:
        m1._write_fake(d)
        r = scan(d, mod=1, verbose=False)
    c.append(("end to end on files with MIMIC's column names: 2 admissions read, BASE row left out",
              r["admissions_sampled"] == 2 and r["rows_set_aside"].get("base_rows") == 1))
    return c


MUTANTS = ["base_included", "reversed_kept", "renewal_counts_as_change", "overlap_bug", "leak_example"]


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks()
    for nme, ok in base:
        print(f"  {'ok  ' if ok else 'FAIL'} {nme}")
    caught = 0
    for mt in MUTANTS:
        MUTANT = mt
        try:
            failed = [nme for nme, ok in _checks() if not ok]
        except Exception as ex:  # noqa: BLE001
            failed = [f"crash: {type(ex).__name__}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {mt:<26} ({len(failed)} fail: {failed[0][:60] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nmimic_screen2 self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mimic_dir", default="~/mimic/3.1")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "mimic_screen2.json"))
    ap.add_argument("--sample_mod", type=int, default=m1.SAMPLE_MOD)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    print("self-test first:")
    if not selftest():
        sys.exit("self-test failed: not reading the data")
    if not m1.data_dir_ok(a.mimic_dir):
        sys.exit("the MIMIC directory is inside the repository: move it out first (data use agreement)")
    for k in ("admissions", "prescriptions"):
        if not os.path.exists(os.path.join(os.path.expanduser(a.mimic_dir), m1.FILES[k])):
            sys.exit(f"missing {m1.FILES[k]} under {a.mimic_dir}")
    print("\nreading (aggregates only):")
    res = m1.finalise(scan(a.mimic_dir, a.sample_mod))
    text = report(res)
    bad = m1.counts_suppressed(res)
    if not m1.safe(text) or bad:
        sys.exit(f"STOPPED: the report contains something shaped like an identifier or date, or an unsuppressed small count ({bad[:3]}); nothing was printed or written")
    print("\n" + text)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"\nwritten: {a.out}  (aggregates only)")


if __name__ == "__main__":
    main()
