"""Anticoagulation screen: in patients on warfarin, does the medication history predict a dangerously
high next INR beyond what the current labs show? No neural model. RUN LOCALLY: it reads credentialed data;
only the aggregate numbers it prints may be shared.

Why (PLAN.md, 18 November). The first lab screen found NO SIGNAL for potassium, glucose, sodium, platelets
and creatinine: for those labs the current value already carries the drugs' effects. Warfarin is the
standard case where it should not: its peak effect on the INR comes 72-96 h after a dose and a single dose
acts for 2-5 days (Coumadin label), and several common drugs raise the INR when given with it
(trimethoprim-sulfamethoxazole, metronidazole, ciprofloxacin, fluconazole, amiodarone). In hospital, 7.4% of
warfarin patients had a warfarin-associated adverse event, with INR >= 4 as a trigger (Metersky et al., J Hosp
Med 2016), and that study could not capture interacting drugs. This is a second, separately registered
hypothesis after a failed screen; it is reported together with the first.

Population: admissions with at least one warfarin order (prescriptions rows of type MAIN/ADDITIVE whose name
contains warfarin, coumadin or jantoven). Prediction points: each INR measurement (itemid 51237) at or after
the first warfarin order of the admission, with the current INR below 4.0 and the next INR within 72 h.
Label: the next INR is 4.0 or more. Secondary (reported, not read): 5.0 or more.
Feature sets (everything at or before the prediction time):
  F1  INR now, its change from the previous one, hours since it, number so far; hours since admission; age,
      sex; latest PT, PTT, platelets, creatinine, urea nitrogen, bilirubin, albumin, and hours since each
  F2  F1 + the 200 most frequent medicines (training split) ACTIVE NOW
  F3  F1 + the same 200 EVER STARTED in this admission
  F4  F2 + MEDICATION HISTORY: warfarin orders started in the last 24 / 48 / 96 h and the milligrams ordered in
      the last 96 h; hours since the last and the first warfarin order; INR-raising drugs active now (count) and
      hours since the earliest of them started; vitamin K orders in the last 48 h; enzyme inducers active now
Split, sampling, models and scores as the first screen (work/lab_signal_screen.py, imported): patient split
with the task's seed, test split not read past the assignment; up to --train_adm / --dev_adm warfarin
admissions, at most --per_adm points each; gradient-boosted trees decide, logistic regression reported;
dev AUROC with a 95% interval from 1 000 bootstrap resamples of dev patients.

Readings, registered in PLAN.md before running (coded in read_inr), trees, INR >= 4.0:
  SIGNAL         AUROC(F4) - AUROC(F1) >= 0.02 and the interval's lower end > 0  (stricter than the first
                 screen's 0.01: this is a second hypothesis)
  HISTORY        AUROC(F4) - AUROC(F2) >= 0.005 and lower end > 0   (dose history beyond the active list)
  STATE MATTERS  AUROC(F2) - AUROC(F3) >= 0.005 and lower end > 0   (as in the first screen)
  verdict  GO, HISTORY        SIGNAL and HISTORY
           GO, STATE ONLY     SIGNAL, not HISTORY
           NO SIGNAL          otherwise

    python work/lab_inr_screen.py --selftest
    python work/lab_inr_screen.py --mimic_dir ~/mimic/3.1 --limit_adm 1500 --out results/lab_inr_smoke.json   # smoke
    nohup python -u work/lab_inr_screen.py --mimic_dir ~/mimic/3.1 > results/lab_inr.log 2>&1 &
"""
from __future__ import annotations

import argparse
import collections
import csv
import gzip
import json
import os
import random
import re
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
INR = 51237
PANEL = {"inr": 51237, "pt": 51274, "ptt": 51275, "platelets": 51265, "creatinine": 50912, "urea_nitrogen": 51006,
         "bilirubin": 50885, "albumin": 50862}
EXPECT = {51237: "inr", 51274: "pt", 51275: "ptt", 51265: "platelet", 50912: "creatinine", 51006: "urea nitrogen",
          50885: "bilirubin", 50862: "albumin"}
HIGH, HIGH2, NEXT_WITHIN_H = 4.0, 5.0, 72.0
WARFARIN = ("warfarin", "coumadin", "jantoven")
RAISERS = ("sulfameth", "trimethoprim", "metronidazole", "ciprofloxacin", "levofloxacin", "fluconazole", "voriconazole",
           "amiodarone", "erythromycin", "clarithromycin")
VIT_K = ("phytonadione", "vitamin_k")
INDUCERS = ("rifampin", "phenytoin", "carbamazepine")
SIGNAL_MIN, HISTORY_MIN, STATE_MIN = 0.02, 0.005, 0.005
OUT = os.path.join(REPO, "results", "lab_inr.json")


def has(name, words):
    n = name.lower()
    return any(w in n for w in words)


def configure_base():
    """Point the first screen's reading and feature code at this screen's labs."""
    L.PANEL = dict(PANEL)
    L.PANEL_ORDER = list(PANEL)
    L.TARGETS = {"inr": INR}
    L.EXPECT = dict(EXPECT)


def candidates(times, values, warf_first, rng, per_adm):
    """Onset points for INR >= 4: at or after the first warfarin order, current < 4, next within 72 h."""
    pts = []
    for i in range(len(times) - 1):
        if warf_first is None or (times[i] < warf_first and MUTANT != "no_population_filter"):
            continue
        if times[i + 1] - times[i] > NEXT_WITHIN_H * 3600 or values[i] >= HIGH:
            continue
        nxt = values[i] if MUTANT == "label_current" else values[i + 1]
        pts.append((i, int(nxt >= HIGH), int(nxt >= HIGH2)))
    if len(pts) > per_adm:
        pts = sorted(rng.sample(pts, per_adm))
    return pts


def history(t, rx, warf):
    """The F4 block at time t. rx: (starts, stops, names) of the admission; warf: (starts, mg) of its warfarin orders."""
    H = 3600.0
    ws, mg = warf
    if MUTANT == "history_future":
        past = ws <= t + 24 * H
    else:
        past = ws <= t
    out = [np.sum(past & (ws > t - 24 * H)), np.sum(past & (ws > t - 48 * H)), np.sum(past & (ws > t - 96 * H)),
           float(np.nansum(mg[past & (ws > t - 96 * H)])),
           (t - ws[past].max()) / H if past.any() else np.nan, (t - ws[past].min()) / H if past.any() else np.nan]
    raise_n, raise_first, vitk, induce = 0, np.nan, 0, 0
    if rx is not None:
        starts, stops, names = rx
        act = (starts <= t) & (t < stops)
        for j in np.flatnonzero(starts <= t):
            nm = names[j]
            if act[j] and has(nm, RAISERS):
                raise_n += 1
                h = (t - starts[j]) / H
                raise_first = h if np.isnan(raise_first) else max(raise_first, h)
            if has(nm, VIT_K) and starts[j] > t - 48 * H:
                vitk += 1
            if act[j] and has(nm, INDUCERS):
                induce += 1
    return np.array(out + [raise_n, raise_first, vitk, induce], float)


def read_warfarin(mimic_dir, adm, splits):
    """-> {hadm: (starts, mg)} for warfarin orders in train and dev admissions (the test split is skipped)."""
    acc = collections.defaultdict(list)
    for hadm, s, typ, drug, dose in m1.rows(os.path.join(mimic_dir, L.FILES["prescriptions"]),
                                             ["hadm_id", "starttime", "drug_type", "drug", "dose_val_rx"]):
        if not hadm or not s or typ not in mt.KEEP_TYPES or not has(drug, WARFARIN):
            continue
        h = int(hadm)
        if h not in adm or splits[adm[h][0]] == "test":
            continue
        m = re.match(r"\s*([0-9]*\.?[0-9]+)", dose or "")
        acc[h].append((L._ts(s), float(m.group(1)) if m else np.nan))
    return {h: (np.array([r[0] for r in v]), np.array([r[1] for r in v])) for h, v in acc.items()}


def read_inr(d4, ci4, d42, ci42, d23, ci23):
    sig = d4 >= SIGNAL_MIN and ci4[0] > 0
    hist = d42 >= HISTORY_MIN and ci42[0] > 0
    state = d23 >= STATE_MIN and ci23[0] > 0
    verdict = ("GO, HISTORY" if hist else "GO, STATE ONLY") if sig else "NO SIGNAL"
    if MUTANT == "verdict_ignores_signal":
        verdict = "GO, HISTORY" if hist else verdict
    return sig, hist, state, verdict


def run(mimic_dir, train_adm, dev_adm, per_adm, limit_adm=0, verbose=True, n_boot=L.N_BOOT):
    configure_base()
    t0 = time.time()
    say = print if verbose else (lambda *a, **k: None)
    need = ("admissions", "prescriptions", "labevents", "d_labitems", "patients")
    missing = [L.FILES[k] for k in need if not os.path.exists(os.path.join(mimic_dir, L.FILES[k]))]
    if missing:
        raise SystemExit(f"not found under {mimic_dir}: {missing}")
    bad, got = L.check_items(mimic_dir)
    if bad:
        raise SystemExit(f"item ids do not match d_labitems: {[(i, got.get(i)) for i in bad]}")
    adm = {}
    for subj, hadm, a, b in m1.rows(os.path.join(mimic_dir, L.FILES["admissions"]), ["subject_id", "hadm_id", "admittime", "dischtime"]):
        ta, tb = L._ts(a), L._ts(b)
        if hadm and ta and tb and tb > ta:
            adm[int(hadm)] = (subj, ta, tb)
    demo = {}
    for subj, gender, age in m1.rows(os.path.join(mimic_dir, L.FILES["patients"]), ["subject_id", "gender", "anchor_age"]):
        demo[subj] = (float(age) if age else np.nan, 1.0 if gender == "F" else 0.0)
    splits = mt.make_splits({v[0] for v in adm.values()})
    warf = read_warfarin(mimic_dir, adm, splits)
    say(f"admissions: {m1.fmt(len(adm))}; with a warfarin order (train and dev only): {m1.fmt(len(warf))} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    rng = random.Random(L.SEED)
    chosen = {}
    for sp, k in (("train", train_adm), ("dev", dev_adm)):
        want = "test" if (MUTANT == "test_used" and sp == "dev") else sp
        pool = warf if MUTANT != "test_used" else {**warf, **{h: None for h in adm if splits[adm[h][0]] == "test"}}
        hs = sorted(h for h in pool if splits[adm[h][0]] == want)
        k = min(k, limit_adm or k, len(hs))
        for h in rng.sample(hs, k):
            chosen[h] = sp
    say(f"sampled {m1.fmt(sum(v == 'train' for v in chosen.values()))} train, {m1.fmt(sum(v == 'dev' for v in chosen.values()))} dev warfarin admissions", flush=True)
    labs, lab_info = L.read_labs(mimic_dir, set(chosen), verbose)
    rx, aside = L.read_rx(mimic_dir, adm, set(chosen))
    say(f"labs and prescriptions read ({(time.time() - t0) / 60:.1f} min)", flush=True)
    freq = collections.Counter()
    for h, (_, _, names) in rx.items():
        if chosen[h] == "train":
            freq.update(set(names))
    vocab = [d for d, _ in freq.most_common(L.TOP_DRUGS)]
    drug_index = {d: j for j, d in enumerate(vocab)}
    X = {s: collections.defaultdict(list) for s in ("train", "dev")}
    Y = {s: [] for s in ("train", "dev")}
    Y2 = {s: [] for s in ("train", "dev")}
    G = {s: [] for s in ("train", "dev")}
    prng = random.Random(L.SEED + 2)
    empty = (np.array([]), np.array([]))
    for h in sorted(chosen):
        Lh = labs.get(h, {})
        if INR not in Lh:
            continue
        subj, ta, _ = adm[h]
        tt, vv = Lh[INR]
        w = warf.get(h) or empty
        first = float(w[0].min()) if len(w[0]) else None
        for i, y, y2 in candidates(tt, vv, first, prng, per_adm):
            f = L.features("inr", Lh, rx.get(h), i, ta, demo.get(subj, (np.nan, np.nan)), drug_index)
            f["F4"] = np.concatenate([f["F2"], history(tt[i], rx.get(h), w)])
            sp = chosen[h]
            for k in ("F1", "F2", "F3", "F4"):
                X[sp][k].append(f[k])
            Y[sp].append(y); Y2[sp].append(y2); G[sp].append(subj)
    ytr, ydv, y2dv = np.array(Y["train"]), np.array(Y["dev"]), np.array(Y2["dev"])
    res = {"meta": dict(train_adm=train_adm, dev_adm=dev_adm, per_adm=per_adm, limit_adm=limit_adm, seed=L.SEED, top_drugs=len(vocab),
                        warfarin_admissions=m1.fmt(len(warf)), labevents={k: m1.fmt(v) for k, v in lab_info.items()},
                        patients_in_two_splits=L._overlap(chosen, adm), test_admissions_used=sum(splits[adm[h][0]] == "test" for h in chosen)),
           "n_train": len(ytr), "n_dev": len(ydv), "positives_dev": m1.sup(int(ydv.sum())), "positives_dev_5": m1.sup(int(y2dv.sum())),
           "prevalence_dev": float(ydv.mean()) if len(ydv) else None, "trees": {}, "logistic": {}, "trees_inr5": {}}
    if len(ytr) < 50 or ytr.sum() < 10 or ydv.sum() < 10:
        res["verdict"] = "TOO FEW POINTS"
        res["minutes"] = (time.time() - t0) / 60
        return res
    preds = {}
    for kind in ("trees", "logistic"):
        for fs in ("F1", "F2", "F3", "F4"):
            p, _ = L.fit_score(np.vstack(X["train"][fs]), ytr, np.vstack(X["dev"][fs]), kind)
            preds[(kind, fs)] = p
            res[kind][fs] = {"auroc": L.auroc(ydv, p), "auprc": L.auprc(ydv, p)}
    for fs in ("F1", "F4"):
        res["trees_inr5"][fs] = L.auroc(y2dv, preds[("trees", fs)]) if y2dv.sum() >= 10 else None
    g = np.array(G["dev"])
    t = res["trees"]
    d4, d42, d23 = t["F4"]["auroc"] - t["F1"]["auroc"], t["F4"]["auroc"] - t["F2"]["auroc"], t["F2"]["auroc"] - t["F3"]["auroc"]
    ci4 = L.boot_diff(ydv, preds[("trees", "F4")], preds[("trees", "F1")], g, n=n_boot)
    ci42 = L.boot_diff(ydv, preds[("trees", "F4")], preds[("trees", "F2")], g, n=n_boot)
    ci23 = L.boot_diff(ydv, preds[("trees", "F2")], preds[("trees", "F3")], g, n=n_boot)
    sig, hist, state, verdict = read_inr(d4, ci4, d42, ci42, d23, ci23)
    res.update(d_signal=d4, ci_signal=ci4, d_history=d42, ci_history=ci42, d_state=d23, ci_state=ci23, SIGNAL=sig, HISTORY=hist,
               STATE_MATTERS=state, verdict=verdict, minutes=(time.time() - t0) / 60)
    return res


def summary(res):
    m = res["meta"]
    lines = [f"Anticoagulation (INR) screen: {m['warfarin_admissions']} train/dev admissions with warfarin; sampled up to {m['train_adm']:,} train / "
             f"{m['dev_adm']:,} dev (limit {m['limit_adm'] or 'none'}); patients in two splits {m['patients_in_two_splits']}; "
             f"test admissions used {m['test_admissions_used']}"]
    if res.get("verdict") == "TOO FEW POINTS":
        return "\n".join(lines + ["INR SCREEN: TOO FEW POINTS"])
    tr, lg = res["trees"], res["logistic"]
    lines.append(f"  next INR >= 4.0 from a current INR below 4: dev {res['n_dev']:,} points, positives {res['positives_dev']}, prevalence {res['prevalence_dev']:.3f}")
    lines.append("  AUROC (trees / logistic): " + "  ".join(f"{fs} {tr[fs]['auroc']:.3f}/{lg[fs]['auroc']:.3f}" for fs in ("F1", "F2", "F3", "F4"))
                 + "   (F1 labs, F2 + active now, F3 + ever started, F4 + medication history)")
    lines.append(f"  F4-F1 {res['d_signal']:+.4f} [{res['ci_signal'][0]:+.4f}, {res['ci_signal'][1]:+.4f}] -> {'SIGNAL' if res['SIGNAL'] else 'no signal'};  "
                 f"F4-F2 {res['d_history']:+.4f} [{res['ci_history'][0]:+.4f}, {res['ci_history'][1]:+.4f}] -> {'HISTORY' if res['HISTORY'] else 'history not shown'};  "
                 f"F2-F3 {res['d_state']:+.4f} [{res['ci_state'][0]:+.4f}, {res['ci_state'][1]:+.4f}] -> {'STATE MATTERS' if res['STATE_MATTERS'] else 'state not shown'}")
    i5 = res["trees_inr5"]
    if i5.get("F1") is not None:
        lines.append(f"  report only, next INR >= 5.0 (positives {res['positives_dev_5']}): trees AUROC F1 {i5['F1']:.3f}  F4 {i5['F4']:.3f}")
    lines.append(f"INR SCREEN: {res['verdict']}   ({res['minutes']:.0f} min)")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- self-test


def _write_tables(d, n_pat=900, seed=3):
    """Made-up tables with MIMIC's column names. Every admission gets daily warfarin orders; the INR follows the
    doses of 2-4 days earlier (so the current INR lags them) and rises further while 'bactrim' is active."""
    rng = random.Random(seed)
    os.makedirs(os.path.join(d, "hosp"), exist_ok=True)
    T0 = datetime(2150, 1, 1)
    rx_cols = m1._fake_tables()["prescriptions"][0]
    adm, rx, lab, pat = [], [], [], []
    li = 0
    for p in range(n_pat):
        subj = str(10000000 + p)
        pat.append([subj, rng.choice("MF"), str(rng.randint(30, 90)), "2150", "2008 - 2010", ""])
        hadm = str(2000000 + p)
        start = T0 + timedelta(days=rng.randint(0, 3000))
        los = rng.randint(6, 12)
        end = start + timedelta(days=los)
        adm.append([subj, hadm, start.isoformat(sep=" "), end.isoformat(sep=" ")] + [""] * 12)
        doses = {}
        for day in range(los):
            mg = rng.choice([0, 2.5, 5, 7.5, 10, 10])
            if mg:
                s = start + timedelta(days=day, hours=17)
                r = [""] * len(rx_cols)
                r[0], r[1], r[6], r[7], r[8], r[9] = subj, hadm, s.isoformat(sep=" "), (s + timedelta(hours=1)).isoformat(sep=" "), "MAIN", "Warfarin"
                rx_cols_i = rx_cols.index("dose_val_rx")
                r[rx_cols_i] = str(mg)
                rx.append(r)
                doses[day] = mg
        bact = None
        if rng.random() < 0.4:
            b0 = start + timedelta(days=rng.randint(0, 3), hours=9)
            b1 = b0 + timedelta(days=rng.randint(1, 5))
            bact = (b0, b1)
            r = [""] * len(rx_cols)
            r[0], r[1], r[6], r[7], r[8], r[9] = subj, hadm, b0.isoformat(sep=" "), b1.isoformat(sep=" "), "MAIN", "Bactrim DS"
            rx.append(r)
        for day in range(los):
            t = start + timedelta(days=day, hours=6)
            lagged = sum(doses.get(day - k, 0) for k in (2, 3, 4)) / 3
            on = bact is not None and bact[0] <= t < bact[1]
            inr = 1.0 + 0.32 * lagged + (1.0 if on else 0.0) + rng.gauss(0, 0.25)
            for itemid, v in ((51237, inr), (51274, 12 * inr), (51265, 220 + rng.gauss(0, 30)), (50912, 1.0 + rng.gauss(0, 0.1))):
                li += 1
                lab.append([str(li), subj, hadm, "", "", str(itemid), t.isoformat(sep=" "), "", "", f"{v:.2f}", "", "", "", "", "", ""])
    lab_cols = ["labevent_id", "subject_id", "hadm_id", "specimen_id", "order_provider_id", "itemid", "charttime", "storetime",
                "value", "valuenum", "valueuom", "ref_range_lower", "ref_range_upper", "flag", "priority", "comments"]
    labels = {51237: "INR(PT)", 51274: "PT", 51275: "PTT", 51265: "Platelet Count", 50912: "Creatinine", 51006: "Urea Nitrogen",
              50885: "Bilirubin, Total", 50862: "Albumin"}
    tables = {"admissions": (m1._fake_tables()["admissions"][0], adm), "prescriptions": (rx_cols, rx), "labevents": (lab_cols, lab),
              "patients": (["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"], pat),
              "d_labitems": (["itemid", "label", "fluid", "category"], [[str(i), n, "Blood", "Chemistry"] for i, n in labels.items()])}
    for k, (c, r) in tables.items():
        with gzip.open(os.path.join(d, L.FILES[k]), "wt", newline="") as f:
            w = csv.writer(f); w.writerow(c); w.writerows(r)


def _checks():
    c = []
    H = 3600.0
    tt, vv = np.array([0, 24, 48, 72, 200], float) * H, np.array([2.0, 3.5, 4.4, 3.0, 4.5])
    pts = candidates(tt, vv, 20 * H, random.Random(0), 10)
    c.append(("points: only from the first warfarin order on; current INR below 4; the next INR is the label; nothing whose next "
              f"INR is more than 72 h away ({pts})", pts == [(1, 1, 0)]))
    ws, mg = np.array([0, 24, 48, 70]) * H, np.array([5.0, 5.0, 2.5, 10.0])
    rx = (np.array([10 * H, 30 * H, 60 * H]), np.array([200 * H, 40 * H, 70 * H]), ["sulfameth+trimethoprim_ds", "phytonadione", "rifampin"])
    hv = history(60 * H, rx, (ws, mg))
    c.append((f"history at 60 h: warfarin 1 / 2 / 3 orders in 24 / 48 / 96 h, 12.5 mg in 96 h, last 12 h and first 60 h ago; one "
              f"INR-raising drug active for 50 h; vitamin K in the last 48 h; the inducer started at 60 h is active ({hv.tolist()})",
              hv.tolist() == [1, 2, 3, 12.5, 12.0, 60.0, 1, 50.0, 1, 1]))
    c.append(("names: warfarin and its brand names, INR-raising drugs, vitamin K", has("Coumadin", WARFARIN) and has("sulfameth+trimethoprim_ss", RAISERS)
              and has("phytonadione", VIT_K) and not has("heparin", WARFARIN)))
    c.append(("readings: +0.03 with history +0.01 -> GO, HISTORY; +0.03 alone -> GO, STATE ONLY; +0.015 -> NO SIGNAL even with history",
              read_inr(0.03, (0.01, 0.05), 0.01, (0.002, 0.02), 0, (-1, 1))[3] == "GO, HISTORY"
              and read_inr(0.03, (0.01, 0.05), 0.001, (-0.01, 0.01), 0, (-1, 1))[3] == "GO, STATE ONLY"
              and read_inr(0.015, (0.005, 0.03), 0.01, (0.002, 0.02), 0, (-1, 1))[3] == "NO SIGNAL"))
    with tempfile.TemporaryDirectory() as d:
        _write_tables(d)
        res = run(d, train_adm=600, dev_adm=200, per_adm=8, verbose=False, n_boot=200)
    ok = res.get("verdict") == "GO, HISTORY"
    c.append((f"planted lagged warfarin effect found: verdict {res.get('verdict')} (F4-F1 {res.get('d_signal', float('nan')):+.3f}, "
              f"F4-F2 {res.get('d_history', float('nan')):+.3f})", ok))
    c.append(("no patient in two splits; no test admission used; the result holds no identifier or date",
              res["meta"]["patients_in_two_splits"] == 0 and res["meta"]["test_admissions_used"] == 0 and m1.LEAK_RE.search(json.dumps(res)) is None))
    return c


MUTANTS = ["label_current", "no_population_filter", "history_future", "verdict_ignores_signal", "test_used"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<24} ({len(failed)} fail: {failed[0][:70] if failed else '-'})", flush=True)
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nlab_inr_screen self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mimic_dir", default=os.path.expanduser("~/mimic/3.1"))
    ap.add_argument("--train_adm", type=int, default=40000)
    ap.add_argument("--dev_adm", type=int, default=10000)
    ap.add_argument("--per_adm", type=int, default=6)
    ap.add_argument("--limit_adm", type=int, default=0)
    ap.add_argument("--out", default=OUT)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not m1.data_dir_ok(a.mimic_dir):
        sys.exit("the MIMIC folder is inside the repository: refusing (data use agreement)")
    if not selftest():
        sys.exit("self-test fails; refusing to run")
    res = run(os.path.expanduser(a.mimic_dir), a.train_adm, a.dev_adm, a.per_adm, a.limit_adm)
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
