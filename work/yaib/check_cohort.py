"""Compare a YAIB cohort built from MIMIC-IV with the public MIMIC-III demo cohort, one line per measurement.

Finds a measurement that came out empty, rare or in the wrong unit. Prints shares and medians over all stays only.
Usage (YAIB folder): uv run python <repo>/work/yaib/check_cohort.py <cohort folder> <public demo folder of the same task>
"""
import os
import sys

import pandas as pd


def load(d):
    return [pd.read_parquet(os.path.join(d, f + ".parquet")) for f in ("dyn", "sta", "outc")]


def describe(dyn):
    cols = [c for c in dyn.columns if c not in ("stay_id", "time")]
    share = 100 * dyn[cols].notna().groupby(dyn["stay_id"]).any().mean()
    return pd.DataFrame({"share": share, "median": dyn[cols].median()})


def compare(cohort, demo):
    """Lists of problems (certainly wrong) and notes (look at these)."""
    (dyn, sta, outc), (ddyn, dsta, _) = cohort, demo
    problems, notes = [], []
    missing = set(ddyn.columns) ^ set(dyn.columns) | set(dsta.columns) ^ set(sta.columns)
    if missing:
        problems.append(f"columns differ: {sorted(missing)}")
    if dyn.duplicated(["stay_id", "time"]).any():
        problems.append("an hour appears twice in a stay")
    if set(dyn["stay_id"]) != set(sta["stay_id"]) or set(dyn["stay_id"]) != set(outc["stay_id"]):
        problems.append("the three files do not hold the same stays")
    if not set(outc["label"].dropna().unique()) <= {0, 1}:
        problems.append("labels other than 0 and 1")
    a, b = describe(dyn), describe(ddyn)
    print(f"{'':10}{'stays with a value':>22}{'median':>20}")
    print(f"{'':10}{'ours':>11}{'demo':>11}{'ours':>10}{'demo':>10}")
    for c in [c for c in b.index if c in a.index]:
        s, t, m, n = a.share[c], b.share[c], a["median"][c], b["median"][c]
        flag = ""
        if s < 0.1 and t >= 1:
            flag = "EMPTY"
            problems.append(f"{c} is empty")
        elif abs(s - t) > 30:
            flag = "share differs"
        elif t >= 20 and abs(n) > 1 and not 0.67 < m / n < 1.5:
            flag = "median differs"
        if flag and flag != "EMPTY":
            notes.append(f"{c}: {flag}")
        print(f"{c:10}{s:10.1f}%{t:10.1f}%{m:10.2f}{n:10.2f}  {flag}")
    for c in ("age", "height", "weight"):
        s, m = 100 * sta[c].notna().mean(), sta[c].median()
        if s < 0.1:
            problems.append(f"{c} is empty")
        print(f"{c:10}{s:10.1f}%{100 * dsta[c].notna().mean():10.1f}%{m:10.2f}{dsta[c].median():10.2f}")
    print("sex:", {k: f"{100 * v:.0f}%" for k, v in sta["sex"].value_counts(normalize=True, dropna=False).items()})
    h = dyn.groupby("stay_id").size()
    print(f"stays {dyn['stay_id'].nunique():,}; hours per stay: median {h.median():.0f}, longest {h.max()}")
    return problems, notes


if __name__ == "__main__":
    problems, notes = compare(load(sys.argv[1]), load(sys.argv[2]))
    print("look at:", "; ".join(notes) or "nothing")
    print("COHORT CHECK:", "PASS" if not problems else "FAILED: " + "; ".join(problems))
    sys.exit(bool(problems))
