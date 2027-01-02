"""Does the CURRENT medication state help predict the next lab value? A screen on MIMIC-IV, no neural
model. RUN LOCALLY: it reads credentialed data; only the aggregate numbers it prints may be shared.

Why (claude/MEDICAL_APPLICATIONS.md, 17 November). The proposed application is predicting drug-driven
lab values (potassium, glucose, sodium, creatinine, platelets) from the hospital event stream, with
state tracking as the step in between. Before building sequence models, two questions decide whether
that application is worth it and whether it needs state tracking at all:
  Q1 SIGNAL       does the medication list add anything over the recent labs?
  Q2 STATE        does knowing which drugs are ACTIVE NOW (which needs their stops tracked) add anything
                  over knowing which drugs were EVER STARTED in the admission so far?
If Q2 is no, predicting labs needs exposure history, not state tracking, and the application loses its
link to our model.

Prediction points. For each target lab, at each measurement of it in an admission whose NEXT
measurement of the same lab follows within 72 h: predict whether the next value is abnormal. Only
ONSET points are used: the current value is not abnormal (otherwise "same as now" decides it).
  potassium  (itemid 50971)  next >= 5.5 mmol/L
  glucose    (50931)         next < 70 mg/dL
  sodium     (50983)         next < 130 mmol/L
  platelets  (51265)         next < 100 K/uL
  creatinine (50912)         next >= (lowest creatinine in the 48 h up to now) + 0.3 mg/dL; onset: the
                             current value is itself below that bar
Feature sets (everything at or before the prediction time; nothing after it):
  F0  the target lab: current value, change from the previous one, hours since it, number so far;
      hours since admission; age and sex
  F1  F0 + the latest value of 8 common labs (the 5 targets, urea nitrogen 51006, bicarbonate 50882,
      hemoglobin 51222) and hours since each
  F2  F1 + ACTIVE NOW: which of the 200 most frequent medicines (training split) have an order with
      start <= t < stop, and how many medicines are active          <- the exact replayed state
  F3  F1 + EVER STARTED: which of the same 200 had any order start <= t in this admission, and how many
Medication rules are those of the MIMIC medication task (work/mimic_task.py): prescriptions rows of type
MAIN and ADDITIVE, names normalised, a missing stop lasts to discharge, reversed rows set aside.
Split: by patient with the task's seed (80/10/10); the model is fit on train and scored on dev. THE
TEST SPLIT IS NEVER READ PAST THE SPLIT ASSIGNMENT. Sampling: up to --train_adm / --dev_adm admissions
per split, at most --per_adm points per admission and lab (fixed seeds).
Models: gradient-boosted trees (decides) and logistic regression (reported). Score: AUROC on dev; the
differences F2 - F1 and F2 - F3 with a 95% interval from 1 000 bootstrap resamples of dev PATIENTS.

Readings, registered in PLAN.md before running (coded in read_lab, read_overall), trees only:
  per lab   SIGNAL         AUROC(F2) - AUROC(F1) >= 0.01 and the interval's lower end > 0
            STATE MATTERS  AUROC(F2) - AUROC(F3) >= 0.005 and the interval's lower end > 0
  overall   GO                    SIGNAL in at least 2 of 5 labs and STATE MATTERS in at least 1 of them
            SIGNAL, NOT STATE     SIGNAL in at least 2 labs, STATE MATTERS in none of them
            NO SIGNAL             SIGNAL in fewer than 2 labs

Data use: the MIMIC folder and the cache folder must be outside the repository. Written to the
repository: counts, prevalences, AUROC/AUPRC, intervals, and for each lab the 10 medicine names with
the largest logistic-regression weights (vocabulary, not patient data). Counts below 10 print as <10.

    python work/lab_signal_screen.py --selftest
    python work/lab_signal_screen.py --mimic_dir ~/mimic/3.1 --limit_adm 2000 --out results/lab_signal_smoke.json   # smoke
    nohup python -u work/lab_signal_screen.py --mimic_dir ~/mimic/3.1 > results/lab_signal.log 2>&1 &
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
import mimic_screen as m1          # noqa: E402
import mimic_task as mt            # noqa: E402

MUTANT = None                      # set only by the self-test
TARGETS = {"potassium": 50971, "glucose": 50931, "sodium": 50983, "platelets": 51265, "creatinine": 50912}
PANEL = {**TARGETS, "urea_nitrogen": 51006, "bicarbonate": 50882, "hemoglobin": 51222}
EXPECT = {50971: "potassium", 50931: "glucose", 50983: "sodium", 51265: "platelet", 50912: "creatinine",
          51006: "urea nitrogen", 50882: "bicarbonate", 51222: "hemoglobin"}
NEXT_WITHIN_H, CREAT_WINDOW_H = 72.0, 48.0
TOP_DRUGS = 200
SIGNAL_MIN, STATE_MIN, N_BOOT = 0.01, 0.005, 1000
SEED = 20261117
FILES = {**m1.FILES, "labevents": "hosp/labevents.csv.gz", "d_labitems": "hosp/d_labitems.csv.gz",
         "patients": "hosp/patients.csv.gz"}
OUT = os.path.join(REPO, "results", "lab_signal.json")


def abnormal(lab, value, ref=None):
    """ref: for creatinine, the lowest value in the 48 h up to the prediction time."""
    if lab == "potassium":
        return value >= 5.5
    if lab == "glucose":
        return value < 70
    if lab == "sodium":
        return value < 130
    if lab == "platelets":
        return value < 100
    if lab == "creatinine":
        return value >= ref + 0.3
    raise KeyError(lab)

# ----------------------------------------------------------------------------- reading the tables


_EPOCH = datetime(1970, 1, 1)


def _ts(s):
    """Seconds since 1970 for a naive time, as pyarrow reads it (no time zone applied)."""
    return (datetime.fromisoformat(s) - _EPOCH).total_seconds() if s else None


def check_items(mimic_dir):
    """Each item id must be the lab its name says, by d_labitems."""
    want = dict(EXPECT)
    got = {}
    for itemid, label, fluid in m1.rows(os.path.join(mimic_dir, FILES["d_labitems"]), ["itemid", "label", "fluid"]):
        if int(itemid) in want:
            got[int(itemid)] = (label, fluid)
    bad = [i for i, w in want.items() if i not in got or w not in got[i][0].lower() or "blood" not in got[i][1].lower()]
    return bad, got


def read_labs(mimic_dir, hadms, verbose=True):
    """-> {hadm: {itemid: (times, values)}} for the panel items, rows with an admission and a number."""
    keep = set(PANEL.values())
    acc = collections.defaultdict(lambda: collections.defaultdict(list))
    path = os.path.join(mimic_dir, FILES["labevents"])
    n = kept = 0
    try:
        import pyarrow as pa
        import pyarrow.csv as pacsv
        import pyarrow.compute as pc
        conv = pacsv.ConvertOptions(include_columns=["hadm_id", "itemid", "charttime", "valuenum"],
                                    column_types={"hadm_id": pa.int64(), "itemid": pa.int64(), "charttime": pa.timestamp("s"),
                                                  "valuenum": pa.float64()})
        with pa.input_stream(path, compression="gzip") as f:
            reader = pacsv.open_csv(f, read_options=pacsv.ReadOptions(block_size=1 << 26), convert_options=conv)
            items = pa.array(sorted(keep), pa.int64())
            for batch in reader:
                n += batch.num_rows
                m = pc.and_(pc.is_in(batch.column("itemid"), value_set=items),
                            pc.and_(pc.is_valid(batch.column("hadm_id")), pc.is_valid(batch.column("valuenum"))))
                b = batch.filter(m)
                h = b.column("hadm_id").to_numpy(zero_copy_only=False)
                it = b.column("itemid").to_numpy(zero_copy_only=False)
                t = b.column("charttime").cast(pa.int64()).to_numpy(zero_copy_only=False)
                v = b.column("valuenum").to_numpy(zero_copy_only=False)
                for hh, ii, tt, vv in zip(h.tolist(), it.tolist(), t.tolist(), v.tolist()):
                    if hh in hadms:
                        a = acc[hh][ii]
                        a.append((float(tt), vv))
                        kept += 1
                if verbose and n % (20 * (1 << 20)) < batch.num_rows:
                    print(f"    labevents: {n / 1e6:.0f} M rows read, {kept / 1e6:.1f} M kept", flush=True)
    except ImportError:
        for hadm, itemid, ct, val in m1.rows(path, ["hadm_id", "itemid", "charttime", "valuenum"]):
            n += 1
            if hadm and val and int(itemid) in keep and int(hadm) in hadms:
                acc[int(hadm)][int(itemid)].append((_ts(ct), float(val)))
                kept += 1
    out = {}
    for h, d in acc.items():
        out[h] = {}
        for i, rows_ in d.items():
            rows_.sort()
            out[h][i] = (np.array([r[0] for r in rows_]), np.array([r[1] for r in rows_]))
    return out, dict(rows_read=n, rows_kept=kept)


def read_rx(mimic_dir, adm, hadms):
    """-> {hadm: (starts, stops, drug names)} with the medication task's rules."""
    acc = collections.defaultdict(list)
    aside = collections.Counter()
    cache = {}
    for hadm, s, e, typ, drug in m1.rows(os.path.join(mimic_dir, FILES["prescriptions"]), m1.NEED["prescriptions"]):
        if not hadm or int(hadm) not in hadms:
            continue
        h = int(hadm)
        _, admit, disch = adm[h]
        if typ not in mt.KEEP_TYPES:
            aside["base_rows"] += 1; continue
        st, en = _ts(s), _ts(e)
        if st is None:
            aside["no_start"] += 1; continue
        if en is not None and en < st:
            aside["stop_before_start"] += 1; continue
        if st >= disch:
            aside["after_discharge"] += 1; continue
        if drug not in cache:
            cache[drug] = mt.token(m1.norm_drug(drug))
        acc[h].append((max(st, admit), disch if en is None or en > disch else en, cache[drug]))
    out = {}
    for h, rs in acc.items():
        out[h] = (np.array([r[0] for r in rs]), np.array([r[1] for r in rs]), [r[2] for r in rs])
    return out, dict(aside)

# ----------------------------------------------------------------------------- points and features


def candidates(lab, times, values, rng, per_adm):
    """Indices i of onset points with a next measurement within 72 h, at most per_adm, and their labels."""
    pts = []
    for i in range(len(times) - 1):
        if times[i + 1] - times[i] > NEXT_WITHIN_H * 3600:
            continue
        ref = None
        if lab == "creatinine":
            w = (times >= times[i] - CREAT_WINDOW_H * 3600) & (times <= times[i])
            ref = float(values[w].min())
        if abnormal(lab, values[i], ref) and MUTANT != "no_onset_filter":
            continue
        nxt = values[i] if MUTANT == "label_current" else values[i + 1]
        pts.append((i, int(abnormal(lab, nxt, ref))))
    if len(pts) > per_adm:
        pts = sorted(rng.sample(pts, per_adm))
    return pts


def drug_sets(rx, t):
    """(active now, ever started) names at time t."""
    if rx is None:
        return set(), set()
    starts, stops, names = rx
    if MUTANT == "future_drug":
        ever = starts <= t + 24 * 3600
    else:
        ever = starts <= t
    act = ever if MUTANT == "active_is_ever" else ever & (t < stops)
    return {names[j] for j in np.flatnonzero(act)}, {names[j] for j in np.flatnonzero(ever)}


PANEL_ORDER = list(PANEL)


def features(lab, labs, rx, i, t_adm, demo, drug_index):
    """-> dict of feature-set name -> 1-D array, for the point at measurement i of `lab`."""
    tt, vv = labs[TARGETS[lab]]
    t = tt[i]
    f0 = [vv[i], (vv[i] - vv[i - 1]) if i > 0 else np.nan, (t - tt[i - 1]) / 3600 if i > 0 else np.nan, i + 1,
          (t - t_adm) / 3600, demo[0], demo[1]]
    pan = []
    for name in PANEL_ORDER:
        if PANEL[name] in labs:
            ts, vs = labs[PANEL[name]]
            j = np.searchsorted(ts, t, side="right") - 1
            pan += [vs[j], (t - ts[j]) / 3600] if j >= 0 else [np.nan, np.nan]
        else:
            pan += [np.nan, np.nan]
    act, ever = drug_sets(rx, t)
    va, ve = np.zeros(len(drug_index)), np.zeros(len(drug_index))
    for d in act:
        if d in drug_index:
            va[drug_index[d]] = 1
    for d in ever:
        if d in drug_index:
            ve[drug_index[d]] = 1
    f0, pan = np.array(f0, float), np.array(pan, float)
    return {"F0": f0, "F1": np.concatenate([f0, pan]), "F2": np.concatenate([f0, pan, va, [len(act)]]),
            "F3": np.concatenate([f0, pan, ve, [len(ever)]])}

# ----------------------------------------------------------------------------- models and scores


def fit_score(Xtr, ytr, Xdv, kind, seed=SEED):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    if kind == "trees":
        # an all-missing column breaks the binning in some scikit-learn versions; it carries nothing
        keep = ~np.all(np.isnan(Xtr), axis=0)
        Xtr, Xdv = Xtr[:, keep], Xdv[:, keep]
        m = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, early_stopping=True, validation_fraction=0.1,
                                           random_state=seed)
    else:
        m = make_pipeline(SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True), StandardScaler(),
                          LogisticRegression(C=0.1, max_iter=2000))
    m.fit(Xtr, ytr)
    return m.predict_proba(Xdv)[:, 1], m


def auroc(y, p):
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, p)) if 0 < y.sum() < len(y) else float("nan")


def auprc(y, p):
    from sklearn.metrics import average_precision_score
    return float(average_precision_score(y, p)) if y.sum() > 0 else float("nan")


def boot_diff(y, pa, pb, groups, n=N_BOOT, seed=SEED):
    """95% interval of AUROC(pa) - AUROC(pb), resampling patients."""
    rng = np.random.default_rng(seed)
    ug, inv = np.unique(groups, return_inverse=True)
    rows_of = [np.flatnonzero(inv == g) for g in range(len(ug))]
    ds = []
    for _ in range(n):
        pick = rng.integers(0, len(ug), len(ug))
        idx = np.concatenate([rows_of[g] for g in pick])
        a, b = auroc(y[idx], pa[idx]), auroc(y[idx], pb[idx])
        if not (np.isnan(a) or np.isnan(b)):
            ds.append(a - b)
    return (float(np.percentile(ds, 2.5)), float(np.percentile(ds, 97.5))) if ds else (float("nan"), float("nan"))


def read_lab(d_sig, ci_sig, d_state, ci_state):
    sig = d_sig >= (0.0 if MUTANT == "no_size_check" else SIGNAL_MIN) and ci_sig[0] > 0
    state = d_state >= STATE_MIN and ci_state[0] > 0
    return sig, state


def read_overall(per_lab):
    """per_lab: {lab: (signal, state)}."""
    sig = [l for l, (s, _) in per_lab.items() if s]
    both = [l for l in sig if per_lab[l][1]]
    if len(sig) < 2:
        return "NO SIGNAL"
    return "GO" if both else "SIGNAL, NOT STATE"

# ----------------------------------------------------------------------------- the screen


def run(mimic_dir, train_adm, dev_adm, per_adm, limit_adm=0, verbose=True, n_boot=N_BOOT):
    t0 = time.time()
    say = print if verbose else (lambda *a, **k: None)
    missing = [f for k, f in FILES.items() if k in ("admissions", "prescriptions", "labevents", "d_labitems", "patients")
               and not os.path.exists(os.path.join(mimic_dir, f))]
    if missing:
        raise SystemExit(f"not found under {mimic_dir}: {missing} (give --mimic_dir, the folder that holds hosp/)")
    bad, got = check_items(mimic_dir)
    if bad:
        raise SystemExit(f"item ids do not match d_labitems: {[(i, got.get(i)) for i in bad]}")
    adm, subj_of = {}, {}
    for subj, hadm, a, b in m1.rows(os.path.join(mimic_dir, FILES["admissions"]), ["subject_id", "hadm_id", "admittime", "dischtime"]):
        ta, tb = _ts(a), _ts(b)
        if hadm and ta and tb and tb > ta:
            adm[int(hadm)] = (subj, ta, tb)
    demo = {}
    for subj, gender, age in m1.rows(os.path.join(mimic_dir, FILES["patients"]), ["subject_id", "gender", "anchor_age"]):
        demo[subj] = (float(age) if age else np.nan, 1.0 if gender == "F" else 0.0)
    splits = mt.make_splits({v[0] for v in adm.values()})
    if MUTANT == "split_by_admission":
        hs = sorted(adm); random.Random(SEED).shuffle(hs)
        split_of = {h: ("train" if i < 0.8 * len(hs) else "dev" if i < 0.9 * len(hs) else "test") for i, h in enumerate(hs)}
    else:
        split_of = {h: splits[adm[h][0]] for h in adm}
    rng = random.Random(SEED)
    chosen = {}
    for sp, k in (("train", train_adm), ("dev", dev_adm)):
        want = "test" if (MUTANT == "test_used" and sp == "dev") else sp
        hs = sorted(h for h in adm if split_of[h] == want)
        k = min(k, limit_adm or k, len(hs))
        for h in rng.sample(hs, k):
            chosen[h] = sp
    say(f"admissions: {m1.fmt(len(adm))} in all; sampled {m1.fmt(sum(v == 'train' for v in chosen.values()))} train, "
        f"{m1.fmt(sum(v == 'dev' for v in chosen.values()))} dev; the test split is not read", flush=True)
    labs, lab_info = read_labs(mimic_dir, set(chosen), verbose)
    say(f"labevents: {m1.fmt(lab_info['rows_read'])} rows read, {m1.fmt(lab_info['rows_kept'])} kept ({(time.time() - t0) / 60:.1f} min)", flush=True)
    rx, aside = read_rx(mimic_dir, adm, set(chosen))
    say(f"prescriptions read for {m1.fmt(len(rx))} sampled admissions ({(time.time() - t0) / 60:.1f} min)", flush=True)
    freq = collections.Counter()
    for h, (_, _, names) in rx.items():
        if chosen[h] == "train":
            freq.update(set(names))
    vocab = [d for d, _ in freq.most_common(TOP_DRUGS)]
    drug_index = {d: j for j, d in enumerate(vocab)}
    res = {"meta": dict(train_adm=train_adm, dev_adm=dev_adm, per_adm=per_adm, limit_adm=limit_adm, seed=SEED, top_drugs=len(vocab),
                        labevents={k: m1.fmt(v) for k, v in lab_info.items()},
                        rx_rows_set_aside={k: m1.fmt(v) for k, v in aside.items()},
                        patients_in_two_splits=_overlap(chosen, adm),
                        test_admissions_used=sum(split_of[h] == "test" for h in chosen)),
           "labs": {}}
    prng = random.Random(SEED + 1)
    for lab in TARGETS:
        X = {s: collections.defaultdict(list) for s in ("train", "dev")}
        Y = {s: [] for s in ("train", "dev")}
        G = {s: [] for s in ("train", "dev")}
        for h in sorted(chosen):
            L = labs.get(h, {})
            if TARGETS[lab] not in L:
                continue
            subj, ta, _ = adm[h]
            tt, vv = L[TARGETS[lab]]
            for i, y in candidates(lab, tt, vv, prng, per_adm):
                f = features(lab, L, rx.get(h), i, ta, demo.get(subj, (np.nan, np.nan)), drug_index)
                sp = chosen[h]
                for k, v in f.items():
                    X[sp][k].append(v)
                Y[sp].append(y); G[sp].append(subj)
        ytr, ydv = np.array(Y["train"]), np.array(Y["dev"])
        entry = {"n_train": len(ytr), "n_dev": len(ydv), "prevalence_train": float(ytr.mean()) if len(ytr) else None,
                 "prevalence_dev": float(ydv.mean()) if len(ydv) else None,
                 "positives_dev": m1.sup(int(ydv.sum())) if len(ydv) else 0, "trees": {}, "logistic": {}}
        if len(ytr) < 50 or ytr.sum() < 10 or ydv.sum() < 10:
            entry["skipped"] = "too few points or positives"
            res["labs"][lab] = entry
            say(f"  {lab}: skipped ({entry['skipped']})", flush=True)
            continue
        preds = {}
        for kind in ("trees", "logistic"):
            for fs in ("F0", "F1", "F2", "F3"):
                p, model = fit_score(np.vstack(X["train"][fs]), ytr, np.vstack(X["dev"][fs]), kind)
                preds[(kind, fs)] = p
                entry[kind][fs] = {"auroc": auroc(ydv, p), "auprc": auprc(ydv, p)}
                if kind == "logistic" and fs == "F2":
                    w = model[-1].coef_[0]
                    nf = len(X["train"]["F1"][0])
                    # coefficients after the imputer: the drug columns follow the F1 columns, before any indicators
                    dw = w[nf:nf + len(vocab)]
                    order = np.argsort(-dw)[:10]
                    entry["top_drugs_logistic_F2"] = [(vocab[j], round(float(dw[j]), 3)) for j in order]
        g = np.array(G["dev"])
        d_sig = entry["trees"]["F2"]["auroc"] - entry["trees"]["F1"]["auroc"]
        d_state = entry["trees"]["F2"]["auroc"] - entry["trees"]["F3"]["auroc"]
        ci_sig = boot_diff(ydv, preds[("trees", "F2")], preds[("trees", "F1")], g, n=n_boot)
        ci_state = boot_diff(ydv, preds[("trees", "F2")], preds[("trees", "F3")], g, n=n_boot)
        sig, state = read_lab(d_sig, ci_sig, d_state, ci_state)
        entry.update(d_signal=d_sig, ci_signal=ci_sig, d_state=d_state, ci_state=ci_state, SIGNAL=sig, STATE_MATTERS=state)
        res["labs"][lab] = entry
        say(f"  {lab}: dev {m1.fmt(len(ydv))} points, prevalence {ydv.mean():.3f}; trees AUROC F1 {entry['trees']['F1']['auroc']:.3f} "
            f"F2 {entry['trees']['F2']['auroc']:.3f} F3 {entry['trees']['F3']['auroc']:.3f} ({(time.time() - t0) / 60:.1f} min)", flush=True)
    per = {l: (e["SIGNAL"], e["STATE_MATTERS"]) for l, e in res["labs"].items() if "SIGNAL" in e}
    res["verdict"] = read_overall(per)
    res["minutes"] = (time.time() - t0) / 60
    return res


def _overlap(chosen, adm):
    by = collections.defaultdict(set)
    for h, sp in chosen.items():
        by[adm[h][0]].add(sp)
    return sum(len(v) > 1 for v in by.values())


def summary(res):
    m = res["meta"]
    lines = [f"Lab signal screen: {m['train_adm']:,} train / {m['dev_adm']:,} dev admissions sampled (limit {m['limit_adm'] or 'none'}); "
             f"{m['top_drugs']} medicines; patients in two splits {m['patients_in_two_splits']}; test admissions used {m['test_admissions_used']}",
             "  AUROC on dev (trees / logistic); F1 labs, F2 + active now, F3 + ever started; differences are trees, 95% patient bootstrap"]
    for lab, e in res["labs"].items():
        if "skipped" in e:
            lines.append(f"  {lab:<11} skipped: {e['skipped']}")
            continue
        tr, lg = e["trees"], e["logistic"]
        lines.append(f"  {lab:<11} dev {e['n_dev']:,} points, positives {e['positives_dev']}, prevalence {e['prevalence_dev']:.3f} | "
                     + "  ".join(f"{fs} {tr[fs]['auroc']:.3f}/{lg[fs]['auroc']:.3f}" for fs in ("F0", "F1", "F2", "F3")))
        lines.append(f"  {'':<11} F2-F1 {e['d_signal']:+.4f} [{e['ci_signal'][0]:+.4f}, {e['ci_signal'][1]:+.4f}] -> {'SIGNAL' if e['SIGNAL'] else 'no signal'};  "
                     f"F2-F3 {e['d_state']:+.4f} [{e['ci_state'][0]:+.4f}, {e['ci_state'][1]:+.4f}] -> {'STATE MATTERS' if e['STATE_MATTERS'] else 'state not shown'}")
        if e.get("top_drugs_logistic_F2"):
            lines.append(f"  {'':<11} largest logistic weights (F2): " + ", ".join(f"{d} {w:+.2f}" for d, w in e["top_drugs_logistic_F2"]))
    lines.append(f"LAB SIGNAL SCREEN: {res['verdict']}   ({res['minutes']:.0f} min)")
    return "\n".join(lines)

# ----------------------------------------------------------------------------- self-test


def _write_tables(d, n_pat=300, seed=1):
    """Made-up tables with MIMIC's column names and a planted, delayed effect: potassium rises 12 h after
    'spiro' starts if it is still active then, and is normal again once it stops; half the courses are
    stopped before 12 h and do nothing. Glucose falls the same way with 'insulin' (8 h). 'oldrug' does
    nothing. Before the rise the current value shows nothing, so only the drug list can tell, and only
    ACTIVE NOW separates a course that will act from one already stopped."""
    rng = random.Random(seed)
    os.makedirs(os.path.join(d, "hosp"), exist_ok=True)
    T0 = datetime(2150, 1, 1)
    adm, rx, lab, pat = [], [], [], []
    li = 0
    for p in range(n_pat):
        subj = str(10000000 + p)
        pat.append([subj, rng.choice("MF"), str(rng.randint(20, 90)), "2150", "2008 - 2010", ""])
        for a in range(2):
            hadm = str(2000000 + p * 2 + a)
            start = T0 + timedelta(days=rng.randint(0, 3000))
            los = rng.randint(4, 9)
            end = start + timedelta(days=los)
            adm.append([subj, hadm, start.isoformat(sep=" "), end.isoformat(sep=" ")] + [""] * 12)
            spiro = None
            if rng.random() < 0.6:
                s0 = start + timedelta(hours=rng.randint(2, 30))
                s1 = s0 + timedelta(hours=rng.randint(3, 11) if rng.random() < 0.5 else rng.randint(24, 60))
                spiro = (s0.timestamp(), s1.timestamp())
                rx.append(_rx(subj, hadm, s0, s1, "Spiro 25mg"))
            ins = None
            if rng.random() < 0.5:
                s0 = start + timedelta(hours=rng.randint(2, 40))
                s1 = s0 + timedelta(hours=rng.randint(2, 7) if rng.random() < 0.5 else rng.randint(20, 60))
                ins = (s0.timestamp(), s1.timestamp())
                rx.append(_rx(subj, hadm, s0, s1, "Insulin"))
            if rng.random() < 0.5:
                s0 = start + timedelta(hours=rng.randint(1, 20))
                rx.append(_rx(subj, hadm, s0, s0 + timedelta(hours=12), "Oldrug"))
            rx.append(_rx(subj, hadm, start + timedelta(hours=1), end, "Acetaminophen", typ="BASE" if a else "MAIN"))
            t = start + timedelta(hours=1)
            while t < end:
                ts = t.timestamp()
                on = bool(spiro and spiro[0] + 12 * 3600 <= ts < spiro[1])
                k = 4.3 + 1.5 * on + rng.gauss(0, 0.3)
                gon = bool(ins and ins[0] + 8 * 3600 <= ts < ins[1])
                g = 110 - 55 * gon + rng.gauss(0, 12)
                for itemid, v in ((50971, k), (50931, g), (50983, 139 + rng.gauss(0, 3)), (51265, 220 + rng.gauss(0, 40)),
                                  (50912, 1.0 + rng.gauss(0, 0.1)), (51006, 15 + rng.gauss(0, 3))):
                    li += 1
                    lab.append([str(li), subj, hadm, "", "", str(itemid), t.isoformat(sep=" "), "", "", f"{v:.2f}", "", "", "", "", "", ""])
                t += timedelta(hours=rng.choice([4, 6, 8]))
    cols = {"admissions": m1._fake_tables()["admissions"][0], "prescriptions": m1._fake_tables()["prescriptions"][0]}
    lab_cols = ["labevent_id", "subject_id", "hadm_id", "specimen_id", "order_provider_id", "itemid", "charttime", "storetime",
                "value", "valuenum", "valueuom", "ref_range_lower", "ref_range_upper", "flag", "priority", "comments"]
    tables = {"admissions": (cols["admissions"], adm), "prescriptions": (cols["prescriptions"], rx), "labevents": (lab_cols, lab),
              "patients": (["subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"], pat),
              "d_labitems": (["itemid", "label", "fluid", "category"],
                             [[str(i), n.title(), "Blood", "Chemistry"] for i, n in EXPECT.items()])}
    for k, (c, r) in tables.items():
        with gzip.open(os.path.join(d, FILES[k]), "wt", newline="") as f:
            w = csv.writer(f); w.writerow(c); w.writerows(r)


def _rx(subj, hadm, s, e, drug, typ="MAIN"):
    r = [""] * len(m1._fake_tables()["prescriptions"][0])
    r[0], r[1], r[6], r[7], r[8], r[9] = subj, hadm, s.isoformat(sep=" "), e.isoformat(sep=" "), typ, drug
    return r


def _checks():
    c = []
    tt, vv = np.array([0, 3600 * 10, 3600 * 20, 3600 * 200, 3600 * 205], float), np.array([4.0, 5.6, 4.2, 4.1, 5.8])
    pts = candidates("potassium", tt, vv, random.Random(0), 10)
    c.append(("points: the next value is the label; a currently abnormal value is not an onset point; no point whose "
              f"next measurement is more than 72 h away ({pts})", pts == [(0, 1), (3, 1)]))
    ct, cv = np.array([0, 3600 * 20, 3600 * 40, 3600 * 60], float), np.array([1.0, 1.1, 1.35, 1.2])
    cp = candidates("creatinine", ct, cv, random.Random(0), 10)
    c.append((f"creatinine: rise of 0.3 over the lowest value in the 48 h up to now ({cp})", cp == [(0, 0), (1, 1)]))
    rx = (np.array([0.0, 100.0, 500.0]), np.array([50.0, 1000.0, 600.0]), ["a", "b", "c"])
    act, ever = drug_sets(rx, 200.0)
    c.append(("medication state at t: active = started and not yet stopped; ever = started; nothing after t",
              act == {"b"} and ever == {"a", "b"}))
    c.append(("readings: +0.02 [+0.01, +0.03] -> SIGNAL; +0.004 -> no; state +0.006 [+0.001, ..] -> STATE MATTERS; "
              "overall GO / SIGNAL, NOT STATE / NO SIGNAL",
              read_lab(0.02, (0.01, 0.03), 0.006, (0.001, 0.01)) == (True, True) and read_lab(0.004, (0.001, 0.008), 0, (-1, 1))[0] is False
              and read_lab(0.02, (-0.001, 0.04), 0, (-1, 1))[0] is False
              and read_overall({"a": (True, True), "b": (True, False), "c": (False, False)}) == "GO"
              and read_overall({"a": (True, False), "b": (True, False)}) == "SIGNAL, NOT STATE"
              and read_overall({"a": (True, True), "b": (False, False)}) == "NO SIGNAL"))
    with tempfile.TemporaryDirectory() as d:
        _write_tables(d, n_pat=1600)
        res = run(d, train_adm=900, dev_adm=300, per_adm=6, verbose=False, n_boot=200)
    k, g = res["labs"]["potassium"], res["labs"]["glucose"]
    c.append((f"planted effect found: potassium SIGNAL and STATE MATTERS (F2-F1 {k.get('d_signal', float('nan')):+.3f}, "
              f"F2-F3 {k.get('d_state', float('nan')):+.3f}); glucose SIGNAL; verdict {res['verdict']}",
              k.get("SIGNAL") and k.get("STATE_MATTERS") and g.get("SIGNAL") and res["verdict"] == "GO"))
    top = [d_ for d_, _ in k.get("top_drugs_logistic_F2", [])[:1]]
    c.append((f"the drug with the largest weight for potassium is the planted one ({top})", top == ["spiro"]))
    c.append(("no patient in two splits; no test admission used; the result holds no identifier or date",
              res["meta"]["patients_in_two_splits"] == 0 and res["meta"]["test_admissions_used"] == 0
              and m1.LEAK_RE.search(json.dumps(res)) is None))
    c.append(("the data and cache folders may not be inside the repository", not m1.data_dir_ok(os.path.join(REPO, "mimic"))))
    return c


MUTANTS = ["label_current", "no_onset_filter", "active_is_ever", "future_drug", "split_by_admission", "test_used", "no_size_check"]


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
    print(f"\nlab_signal_screen self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--mimic_dir", default=os.path.expanduser("~/mimic/3.1"))
    ap.add_argument("--train_adm", type=int, default=50000)
    ap.add_argument("--dev_adm", type=int, default=25000)
    ap.add_argument("--per_adm", type=int, default=4)
    ap.add_argument("--limit_adm", type=int, default=0, help="at most this many admissions per split (a smoke run)")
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
