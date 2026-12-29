"""Screen of MIMIC-IV 3.1 (hosp module) for the medication-list task. AGGREGATES ONLY.

MIMIC-IV is credentialed data under the PhysioNet data use agreement. This script is run by a
credentialed user on their own machine. It reads the downloaded files and prints, and writes to
results/mimic_screen.json, only aggregate numbers:
  - no row, no subject_id or hadm_id, no timestamp, no free text except medicine names and the
    category values of a few coded columns, each with its count;
  - every count below 10 is shown as "<10";
  - distributions are given as quantiles (p10 / p50 / p90 / p99), never maxima;
  - before anything is printed or written, the report is checked for anything shaped like an
    identifier or a date, and the script stops if it finds one.
Do not paste anything else from the data into a chat or an online service.

What it measures, to decide how a MIMIC version of the medication-list task can be built
(PLAN.md, medical application). The unit is a hospital admission; the "visits" of the Synthea
task become the days of an admission:
  A. admissions   length of stay in days; share long enough for an 8-day window
  B. prescriptions  rows per admission; drug_type mix; missing or reversed start/stop times;
                  distinct medicine strings, raw and normalised; the most common medicines;
                  prescribed duration; renewals (same medicine restarted within 1 h of its stop)
                  and overlapping rows (same medicine twice at once)
  C. day timeline  on a fixed sample of admissions (hadm_id % SAMPLE_MOD == 0): the list of
                  MAIN medicines active at the end of each full day (start <= t < stop; a missing
                  stop counts as active until discharge), changes per day (starts + stops),
                  8-day windows with stride 4 (as the Synthea task), changes per window, list
                  length, and the score of the no-tracking shortcuts (copy the starting list,
                  answer none) on windows with 3 or more changes
  D. pharmacy     status and order-type mix; missing stop times
  E. emar         administration event types; administrations per admission

Usage (from the repository root, the data outside it):
  python work/mimic_screen.py --selftest
  python work/mimic_screen.py --mimic_dir ~/mimic/3.1 --out results/mimic_screen.json
Needs only the Python standard library. Reads hosp/admissions, prescriptions, pharmacy and emar
(.csv.gz). Takes several minutes (emar has tens of millions of rows).
"""
from __future__ import annotations

import argparse
import collections
import csv
import functools
import gzip
import json
import math
import os
import re
import sys
import tempfile
from datetime import datetime, timedelta

SUPPRESS = 10            # counts below this are shown as "<10"
SAMPLE_MOD = 20          # day-timeline sample: hadm_id % SAMPLE_MOD == 0 (about 5% of admissions)
WINDOW, STRIDE = 8, 4    # as the Synthea task (med_synthea.py --window 8 --stride 4)
RENEW_TOL = timedelta(hours=1)
DAY = timedelta(days=1)
TOP_DRUGS = 30
MUTANT = None            # set only by the self-test

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FILES = {"admissions": "hosp/admissions.csv.gz", "prescriptions": "hosp/prescriptions.csv.gz",
         "pharmacy": "hosp/pharmacy.csv.gz", "emar": "hosp/emar.csv.gz"}
NEED = {"admissions": ["hadm_id", "admittime", "dischtime"],
        "prescriptions": ["hadm_id", "starttime", "stoptime", "drug_type", "drug"],
        "pharmacy": ["status", "proc_type", "stoptime"],
        "emar": ["hadm_id", "event_txt"]}
# anything shaped like a subject_id (8 digits from 1), an hadm_id (7 digits from 2) or a date
LEAK_RE = re.compile(r"(?<![\d,.])(1\d{7}|2\d{6})(?![\d,.])|\d{4}-\d{2}-\d{2}")


# ----------------------------------------------------------------------------- small pieces

def sup(n):
    """A count as it may be shown: '<10' below SUPPRESS."""
    if MUTANT == "no_suppress":
        return n
    return "<10" if n < SUPPRESS else n


def fmt(n):
    s = sup(n)
    return s if isinstance(s, str) else f"{s:,}"


def quant(xs, qs=(0.10, 0.50, 0.90, 0.99)):
    """Nearest-rank quantiles; None when fewer than SUPPRESS values (too few to report)."""
    xs = sorted(xs)
    if len(xs) < SUPPRESS:
        return None
    return {f"p{int(q * 100)}": round(xs[min(len(xs) - 1, max(0, math.ceil(q * len(xs)) - 1))], 2) for q in qs}


def frac(a, b):
    return None if b == 0 else round(a / b, 4)


@functools.lru_cache(maxsize=None)
def norm_drug(s):
    """Medicine name without strength or form: lower case, parentheses removed, cut at the first
    digit, punctuation and spaces tidied. 'Acetaminophen 325mg Tab' -> 'acetaminophen'."""
    s = re.sub(r"\(.*?\)", " ", s.lower())
    s = re.split(r"\d", s, maxsplit=1)[0]
    s = re.sub(r"[^a-z/+\- ]", " ", s)
    s = re.sub(r"\s+", " ", s).strip(" -/+")
    return s or "(unnamed)"


def parse_t(s):
    return datetime.fromisoformat(s) if s else None


def in_sample(hadm, mod):
    return hadm % mod == 0


def rows(path, cols):
    """Yield the named columns of a .csv.gz as tuples of strings."""
    with gzip.open(path, "rt", newline="") as f:
        r = csv.reader(f)
        head = next(r)
        missing = [c for c in cols if c not in head]
        if missing:
            raise SystemExit(f"{os.path.basename(path)}: missing columns {missing} (found {head})")
        idx = [head.index(c) for c in cols]
        for row in r:
            yield tuple(row[i] for i in idx)


def data_dir_ok(mimic_dir, repo=REPO):
    """The data must not be inside the repository."""
    d, rp = os.path.realpath(os.path.expanduser(mimic_dir)), os.path.realpath(repo)
    return not (d == rp or d.startswith(rp + os.sep))


# ----------------------------------------------------------------------------- the day timeline

def day_ends(admit, disch):
    """End of each full day of the admission that falls before discharge."""
    out, d = [], 0
    origin = admit
    while origin + (d + 1) * DAY < disch:
        out.append(origin + (d + 1) * DAY)
        d += 1
    return out


def day_sets(admit, disch, rx):
    """rx: [(drug_type, name, start, stop)] of one admission -> list of sets of MAIN medicines active
    at the end of each full day (start <= t < stop; stop None = active until discharge)."""
    if MUTANT == "day_from_first_rx" and rx:
        first = min(r[2] for r in rx if r[2] is not None)
        admit, disch = first, disch + (first - admit)
    ends = day_ends(admit, disch)
    out = []
    for t in ends:
        s = set()
        for typ, name, start, stop in rx:
            if typ != "MAIN" and MUTANT != "base_included":
                continue
            if start is None or start > t:
                continue
            if stop is None:
                s.add(name)
            elif t < stop or (MUTANT == "stop_inclusive" and t == stop):
                s.add(name)
        out.append(s)
    return out


def windows(sets, length=WINDOW, stride=STRIDE):
    """-> [(initial, final, changes)] as the Synthea task: the list before the window, after its
    last day, and the starts + stops inside it."""
    changes = [len(sets[0])] + [len(sets[i] ^ sets[i - 1]) for i in range(1, len(sets))] if sets else []
    out = []
    for w in range(0, len(sets) - length + 1, stride):
        init = sets[w - 1] if w > 0 else set()
        out.append((init, sets[w + length - 1], sum(changes[w:w + length])))
    return out, changes


def renewals(rx_by_adm):
    """Among MAIN rows: renewed = the same medicine in the same admission starting within RENEW_TOL of
    the previous row's stop; overlap = starting more than RENEW_TOL before the previous row stops."""
    groups = collections.defaultdict(list)
    for hadm, rx in rx_by_adm.items():
        for typ, name, start, stop in rx:
            if typ == "MAIN" and start is not None:
                key = name if MUTANT == "renewal_cross_admission" else (hadm, name)
                groups[key].append((start, stop))
    n = renew = overlap = with_prev = 0
    for g in groups.values():
        g.sort(key=lambda x: x[0])
        n += len(g)
        for (s0, e0), (s1, _) in zip(g, g[1:]):
            with_prev += 1
            if e0 is None:
                overlap += 1
            elif abs(s1 - e0) <= RENEW_TOL:
                renew += 1
            elif s1 < e0 - RENEW_TOL:
                overlap += 1
    return dict(rows=n, rows_with_earlier_row=with_prev, renewed=renew, overlapping=overlap)


def timeline_stats(adm, rx_by_adm):
    los_days, n_days, chg_per_day, start_groups = [], 0, [], []
    days_no_change = days_start_and_stop = 0
    win = collections.Counter()
    list_len_end, shortcut = [], collections.defaultdict(lambda: collections.Counter())
    names = collections.Counter()
    for hadm, (admit, disch) in adm.items():
        rx = rx_by_adm.get(hadm, [])
        sets = day_sets(admit, disch, rx)
        ws, changes = windows(sets)
        n_days += len(sets)
        for i, c in enumerate(changes):
            chg_per_day.append(c)
            days_no_change += c == 0
            prev = sets[i - 1] if i else set()
            st, sp = len(sets[i] - prev), len(prev - sets[i])
            days_start_and_stop += st > 0 and sp > 0
            if st:
                start_groups.append(st)
        for init, final, ops in ws:
            b = "ops=0" if ops == 0 else "ops=1" if ops == 1 else "ops=2" if ops == 2 else \
                "ops=3" if ops == 3 else "ops=4" if ops == 4 else "ops>=5"
            win[b] += 1
            list_len_end.append(len(final))
            names.update(final)
            if ops >= 3:
                shortcut[b]["n"] += 1
                shortcut[b]["copy_start"] += final == init
                shortcut[b]["none"] += not final
                shortcut[b]["any"] += final == init or not final
    E = {}
    for k in ("copy_start", "none", "any"):
        vals = [shortcut[b][k] / shortcut[b]["n"] for b in ("ops=3", "ops=4", "ops>=5") if shortcut[b]["n"]]
        E[k] = round(sum(vals) / len(vals), 4) if len(vals) == 3 else None
    return dict(admissions=len(adm), full_days=n_days,
                changes_per_day=quant(chg_per_day), share_days_no_change=frac(days_no_change, n_days),
                share_change_days_with_start_and_stop=frac(days_start_and_stop, sum(c > 0 for c in chg_per_day)),
                starts_per_start_day=quant(start_groups),
                share_start_days_with_2plus_starts=frac(sum(g >= 2 for g in start_groups), len(start_groups)),
                windows={k: win[k] for k in ("ops=0", "ops=1", "ops=2", "ops=3", "ops=4", "ops>=5")},
                list_length_at_window_end=quant(list_len_end),
                distinct_medicines_in_window_answers=len(names),
                shortcut_E_on_3plus=E)


# ----------------------------------------------------------------------------- the scans

def scan(mimic_dir, mod=SAMPLE_MOD, verbose=True):
    p = {k: os.path.join(os.path.expanduser(mimic_dir), v) for k, v in FILES.items()}
    res = {"sample_mod": mod}

    # A. admissions
    los, adm, n_adm = [], {}, 0
    for hadm, a, d in rows(p["admissions"], NEED["admissions"]):
        n_adm += 1
        ta, td = parse_t(a), parse_t(d)
        if ta is None or td is None:
            continue
        los.append((td - ta) / DAY)
        if in_sample(int(hadm), mod):
            adm[int(hadm)] = (ta, td)
    res["A_admissions"] = dict(rows=n_adm, length_of_stay_days=quant(los),
                               share_8plus_full_days=frac(sum(x > WINDOW for x in los), len(los)),
                               sampled=len(adm))
    if verbose:
        print(f"  admissions read ({n_adm:,} rows)", flush=True)

    # B. prescriptions
    typ_c, raw_names, main_names = collections.Counter(), set(), collections.Counter()
    per_adm = collections.Counter()
    no_start = no_stop = reversed_ = n_rx = 0
    rx_by_adm, durations = collections.defaultdict(list), []
    for hadm, s, e, typ, drug in rows(p["prescriptions"], NEED["prescriptions"]):
        n_rx += 1
        typ_c[typ] += 1
        per_adm[hadm] += 1
        raw_names.add(drug)
        name = norm_drug(drug)
        if typ == "MAIN":
            main_names[name] += 1
        no_start += not s
        no_stop += not e
        reversed_ += bool(s and e and e < s)        # ISO timestamps compare correctly as strings
        if hadm and in_sample(int(hadm), mod) and int(hadm) in adm:
            ts, te = parse_t(s), parse_t(e)
            rx_by_adm[int(hadm)].append((typ, name, ts, te))
            if ts and te and te >= ts:
                durations.append((te - ts).total_seconds() / 3600)
    res["B_prescriptions"] = dict(
        rows=n_rx, admissions_with_rows=len(per_adm), rows_per_admission=quant(list(per_adm.values())),
        drug_type={k: sup(v) for k, v in typ_c.most_common()},
        share_missing_start=frac(no_start, n_rx), share_missing_stop=frac(no_stop, n_rx),
        share_stop_before_start=frac(reversed_, n_rx),
        distinct_drug_strings=len(raw_names), distinct_main_medicines_normalised=len(main_names),
        top_main_medicines={k: sup(v) for k, v in main_names.most_common(TOP_DRUGS)},
        prescribed_hours_sample=quant(durations),
        renewals_sample=renewals(rx_by_adm))
    if verbose:
        print(f"  prescriptions read ({n_rx:,} rows)", flush=True)

    # C. day timeline on the sample
    res["C_timeline_sample"] = timeline_stats(adm, rx_by_adm)

    # D. pharmacy
    st, pt, n_ph, ph_no_stop = collections.Counter(), collections.Counter(), 0, 0
    for status, proc, stop in rows(p["pharmacy"], NEED["pharmacy"]):
        n_ph += 1
        st[status or "(blank)"] += 1
        pt[proc or "(blank)"] += 1
        ph_no_stop += not stop
    res["D_pharmacy"] = dict(rows=n_ph, status={k: sup(v) for k, v in st.most_common(10)},
                             proc_type={k: sup(v) for k, v in pt.most_common(10)},
                             share_missing_stop=frac(ph_no_stop, n_ph))
    if verbose:
        print(f"  pharmacy read ({n_ph:,} rows)", flush=True)

    # E. emar
    ev, per_adm_e, n_e, no_hadm = collections.Counter(), collections.Counter(), 0, 0
    for hadm, txt in rows(p["emar"], NEED["emar"]):
        n_e += 1
        ev[txt or "(blank)"] += 1
        if hadm:
            per_adm_e[hadm] += 1
        else:
            no_hadm += 1
    res["E_emar"] = dict(rows=n_e, share_without_admission=frac(no_hadm, n_e),
                         event_txt={k: sup(v) for k, v in ev.most_common(15)},
                         administrations_per_admission=quant(list(per_adm_e.values())))
    if verbose:
        print(f"  emar read ({n_e:,} rows)", flush=True)
    return res


# ----------------------------------------------------------------------------- the report

def report(res):
    out = []

    def line(s=""):
        out.append(s)

    def num(k, v):
        if isinstance(v, int) and not isinstance(v, bool):
            return str(v) if _exempt(k) else fmt(v)
        return str(v)

    def block(title, d, ind="  "):
        line(f"{ind}{title}")
        for k, v in d.items():
            if isinstance(v, dict):
                block(k, v, ind + "  ")
            else:
                line(f"{ind}  {k}: {num(k, v)}")

    line("MIMIC-IV 3.1 hosp: screen for the medication-list task (aggregates only; counts < 10 shown as <10)")
    for key in ("A_admissions", "B_prescriptions", "C_timeline_sample", "D_pharmacy", "E_emar"):
        block(key, res[key])
    line(f"  day-timeline sample: admissions with hadm_id % {res['sample_mod']} == 0")
    if MUTANT == "leak_example":
        line(f"  example admission: {next(iter(_SELFTEST_ADMS))}")
    return "\n".join(out)


def safe(text):
    return LEAK_RE.search(text) is None


def _exempt(key):
    """Keys whose integer values are settings or quantiles, not counts."""
    return key in ("sample_mod", "train_per_adm", "eval_per_adm", "seed") or re.fullmatch(r"p\d+", key) is not None


def counts_suppressed(obj):
    """Every int below SUPPRESS anywhere in the result, except the known non-count settings, is a leak."""
    bad = []

    def walk(o, path):
        if isinstance(o, dict):
            for k, v in o.items():
                walk(v, path + [str(k)])
        elif isinstance(o, bool):
            pass
        elif isinstance(o, int) and o < SUPPRESS and not _exempt(path[-1]) and o != 0:
            bad.append("/".join(path))
    walk(obj, [])
    return bad


def finalise(res):
    """Apply suppression to every plain count left in the result (window buckets, row counts)."""
    def walk(o, path):
        if isinstance(o, dict):
            return {k: walk(v, path + [k]) for k, v in o.items()}
        if isinstance(o, bool) or not isinstance(o, int) or _exempt(path[-1]):
            return o
        return sup(o) if o else o
    return walk(res, [])


# ----------------------------------------------------------------------------- self-test

_SELFTEST_ADMS = {2000001: None, 2000002: None}


def _t(s):
    return datetime.fromisoformat(s)


def _fake_tables():
    """Stand-in tables with MIMIC's real column names and made-up values with known answers."""
    adm_cols = ["subject_id", "hadm_id", "admittime", "dischtime", "deathtime", "admission_type",
                "admit_provider_id", "admission_location", "discharge_location", "insurance", "language",
                "marital_status", "race", "edregtime", "edouttime", "hospital_expire_flag"]
    adm = [["10000001", "2000001", "2100-01-01 00:00:00", "2100-01-11 00:00:00"] + [""] * 12,
           ["10000001", "2000002", "2100-02-01 00:00:00", "2100-02-03 12:00:00"] + [""] * 12]
    rx_cols = ["subject_id", "hadm_id", "pharmacy_id", "poe_id", "poe_seq", "order_provider_id", "starttime",
               "stoptime", "drug_type", "drug", "formulary_drug_cd", "gsn", "ndc", "prod_strength", "form_rx",
               "dose_val_rx", "dose_unit_rx", "form_val_disp", "form_unit_disp", "doses_per_24_hrs", "route"]

    def rx(h, s, e, typ, drug):
        r = [""] * len(rx_cols)
        r[0], r[1], r[6], r[7], r[8], r[9] = "10000001", h, s, e, typ, drug
        return r
    rxs = [rx("2000001", "2100-01-01 12:00:00", "2100-01-04 12:00:00", "MAIN", "Acetaminophen 325mg Tab"),
           rx("2000001", "2100-01-04 12:00:00", "2100-01-06 12:00:00", "MAIN", "acetaminophen"),
           rx("2000001", "2100-01-02 06:00:00", "2100-01-02 18:00:00", "MAIN", "Lisinopril"),
           rx("2000001", "2100-01-07 01:00:00", "", "MAIN", "Heparin"),
           rx("2000001", "2100-01-03 00:00:00", "2100-01-05 00:00:00", "BASE", "Sodium Chloride 0.9%"),
           rx("2000001", "2100-01-08 00:00:00", "2100-01-09 00:00:00", "MAIN", "Insulin"),
           rx("2000002", "2100-01-06 12:00:00", "2100-02-02 12:00:00", "MAIN", "Acetaminophen")]
    ph_cols = ["subject_id", "hadm_id", "pharmacy_id", "poe_id", "starttime", "stoptime", "medication",
               "proc_type", "status", "entertime", "verifiedtime", "route", "frequency", "disp_sched",
               "infusion_type", "sliding_scale", "lockout_interval", "basal_rate", "one_hr_max",
               "doses_per_24_hrs", "duration", "duration_interval", "expiration_value", "expiration_unit",
               "expirationdate", "dispensation", "fill_quantity"]
    ph = []
    for i in range(12):
        r = [""] * len(ph_cols)
        r[7], r[8], r[5] = "Unit Dose", "Discontinued" if i < 11 else "Active", "" if i == 0 else "2100-01-02 00:00:00"
        ph.append(r)
    em_cols = ["subject_id", "hadm_id", "emar_id", "emar_seq", "poe_id", "pharmacy_id", "enter_provider_id",
               "charttime", "medication", "event_txt", "scheduletime", "storetime"]
    em = []
    for i in range(15):
        r = [""] * len(em_cols)
        r[1], r[9] = ("2000001" if i < 14 else ""), ("Administered" if i < 12 else "Not Given")
        em.append(r)
    return {"admissions": (adm_cols, adm), "prescriptions": (rx_cols, rxs), "pharmacy": (ph_cols, ph),
            "emar": (em_cols, em)}


def _write_fake(d):
    os.makedirs(os.path.join(d, "hosp"), exist_ok=True)
    for k, (cols, rs) in _fake_tables().items():
        with gzip.open(os.path.join(d, FILES[k]), "wt", newline="") as f:
            w = csv.writer(f)
            w.writerow(cols)
            w.writerows(rs)


def _checks():
    c = []
    c.append(("counts below 10 are shown as <10; 10 is shown", sup(9) == "<10" and sup(10) == 10 and fmt(12345) == "12,345"))
    c.append(("medicine names: strength and form removed", norm_drug("Acetaminophen 325mg Tab") == "acetaminophen"
              and norm_drug("Sodium Chloride 0.9%") == "sodium chloride" and norm_drug("Heparin (Porcine)") == "heparin"))
    a = "acetaminophen"
    rx1 = [("MAIN", a, _t("2100-01-01 12:00:00"), _t("2100-01-04 12:00:00")),
           ("MAIN", a, _t("2100-01-04 12:00:00"), _t("2100-01-06 12:00:00")),
           ("MAIN", "lisinopril", _t("2100-01-02 06:00:00"), _t("2100-01-02 18:00:00")),
           ("MAIN", "heparin", _t("2100-01-07 01:00:00"), None),
           ("BASE", "sodium chloride", _t("2100-01-03 00:00:00"), _t("2100-01-05 00:00:00")),
           ("MAIN", "insulin", _t("2100-01-08 00:00:00"), _t("2100-01-09 00:00:00"))]
    sets = day_sets(_t("2100-01-01 00:00:00"), _t("2100-01-11 00:00:00"), rx1)
    want = [{a}, {a}, {a}, {a}, {a}, set(), {"heparin", "insulin"}, {"heparin"}, {"heparin"}]
    c.append(("day lists: 9 full days; renewal continues the list; short course and BASE row never listed; "
              "a stop exactly at a day end is not active; a missing stop lasts to discharge", sets == want))
    ws, changes = windows(sets)
    c.append(("windows: one 8-day window, starting empty, ending {heparin}, 5 changes; changes per day 1 0 0 0 0 1 2 1 0",
              ws == [(set(), {"heparin"}, 5)] and changes == [1, 0, 0, 0, 0, 1, 2, 1, 0]))
    rx2 = {2000001: rx1, 2000002: [("MAIN", a, _t("2100-01-06 12:00:00"), _t("2100-02-02 12:00:00"))]}
    rn = renewals(rx2)
    c.append(("renewals: 1 of 6 MAIN rows; the same medicine in another admission is not a renewal",
              rn == dict(rows=6, rows_with_earlier_row=1, renewed=1, overlapping=0)))
    c.append(("the data directory may not be inside the repository",
              not data_dir_ok(os.path.join(REPO, "mimic")) and data_dir_ok(tempfile.gettempdir())))
    with tempfile.TemporaryDirectory() as d:
        _write_fake(d)
        res = scan(d, mod=1, verbose=False)
    tl = res["C_timeline_sample"]
    c.append(("end to end on files with MIMIC's column names: 2 admissions, 7 prescription rows, 1 window "
              "with 5+ changes, emar 12 Administered / 3 Not Given, pharmacy 1 missing stop of 12",
              res["A_admissions"]["rows"] == 2 and res["B_prescriptions"]["rows"] == 7
              and tl["windows"]["ops>=5"] == 1 and sum(tl["windows"].values()) == 1
              and res["E_emar"]["event_txt"] == {"Administered": sup(12), "Not Given": sup(3)}
              and res["D_pharmacy"]["share_missing_stop"] == round(1 / 12, 4)
              and res["B_prescriptions"]["renewals_sample"]["renewed"] == 1))
    fin = finalise(res)
    text = report(fin)
    c.append(("the report has no identifier or date in it, and every count below 10 is suppressed",
              safe(text) and "2000001" not in text and "10000001" not in text and not counts_suppressed(fin)))
    c.append(("the leak check catches an identifier and a date",
              not safe("example 2000001") and not safe("on 2100-01-02") and safe("rows: 12,345")))
    return c


MUTANTS = ["no_suppress", "stop_inclusive", "base_included", "day_from_first_rx",
           "renewal_cross_admission", "leak_example"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<24} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nmimic_screen self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mimic_dir", default="~/mimic/3.1")
    ap.add_argument("--out", default=os.path.join(REPO, "results", "mimic_screen.json"))
    ap.add_argument("--sample_mod", type=int, default=SAMPLE_MOD)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    print("self-test first:")
    if not selftest():
        sys.exit("self-test failed: not reading the data")
    if not data_dir_ok(a.mimic_dir):
        sys.exit("the MIMIC directory is inside the repository: move it out first (data use agreement)")
    if os.path.expanduser(a.mimic_dir).startswith("/mnt/"):
        print("  note: the data is on a Windows drive; make sure that folder is not synced to a cloud service")
    for k, v in FILES.items():
        if not os.path.exists(os.path.join(os.path.expanduser(a.mimic_dir), v)):
            sys.exit(f"missing {v} under {a.mimic_dir}")
    print("\nreading (aggregates only):")
    res = finalise(scan(a.mimic_dir, a.sample_mod))
    text = report(res)
    bad = counts_suppressed(res)
    if not safe(text) or bad:
        sys.exit("STOPPED: the report contains something shaped like an identifier or date, or an unsuppressed "
                 f"small count ({bad[:3]}); nothing was printed or written")
    print("\n" + text)
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1, default=str)
    print(f"\nwritten: {a.out}  (aggregates only; this file and the text above are what may be shared)")


if __name__ == "__main__":
    main()
