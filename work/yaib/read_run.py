"""Summarise one YAIB run from its log folder. Prints scores and epoch counts only, no patient data.

Usage (from the YAIB folder): uv run python <repo>/work/yaib/read_run.py ../yaib_logs/miiv/Mortality24/GRU [--all]
Reads the newest run in that folder, or every run with --all. Given a folder made by run_cv.sh
(<logs>/<task>-<model>), it joins the finished repetitions.
All folds of one repetition are tested on the same patients, so repetitions, not folds, are the independent unit.
"""
import glob
import json
import os
import statistics as st
import sys


def epochs(fold):
    """(epochs run, epoch with the lowest validation loss, validation AUPRC there, validation AUPRC at the end)"""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

    for f in sorted(glob.glob(os.path.join(fold, "lightning_logs", "version_*", "events*"))):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        if "val/loss" not in ea.Tags()["scalars"]:
            continue
        loss = [x.value for x in ea.Scalars("val/loss")]
        pr = [100 * x.value for x in ea.Scalars("val/PR")]
        best = min(range(len(loss)), key=loss.__getitem__)
        return len(loss), best + 1, pr[best], pr[-1]
    return None


def newest_per_repetition(folder):
    """Runs made by run_cv.sh: rep_0 .. rep_4, each with one or more YAIB runs (an interrupted one leaves an older run)."""
    out = []
    for d in sorted(glob.glob(os.path.join(folder, "rep_*"))):
        if not d.endswith(".log") and os.path.exists(d + ".done"):
            out.append(sorted(glob.glob(os.path.join(d, "*", "*", "*", "20*", "repetition_*")), key=lambda p: p.split(os.sep)[-2])[-1])
    return out


def read(name, repetitions):
    print(f"run {name}")
    reps, n = [], 0
    for rep in repetitions:
        rows = []
        for fold in sorted(glob.glob(os.path.join(rep, "fold_*"))):
            path = os.path.join(fold, "test_metrics.json")
            if not os.path.exists(path):
                continue
            with open(path) as fh:
                m = json.load(fh)
            e = epochs(fold)
            rows.append((100 * m["AUC"], 100 * m["PR"]))
            extra = f"   epochs {e[0]}, best {e[1]}; validation AUPRC {e[2]:.1f} at best, {e[3]:.1f} at end" if e else ""
            print(f"  {os.path.basename(rep)[11:]}/{os.path.basename(fold)[5:]}  AUROC {rows[-1][0]:.2f}  AUPRC {rows[-1][1]:.2f}{extra}")
        if rows:
            n += len(rows)
            reps.append((st.mean(r[0] for r in rows), st.mean(r[1] for r in rows)))
            print(f"  repetition {os.path.basename(rep)[11:]} mean: AUROC {reps[-1][0]:.2f}  AUPRC {reps[-1][1]:.2f}  ({len(rows)} folds)")
    if not reps:
        print("  no finished folds")
        return None
    for i, name in ((0, "AUROC"), (1, "AUPRC")):
        v = [r[i] for r in reps]
        sd = f", sd between repetitions {st.stdev(v):.2f}" if len(v) > 1 else ""
        print(f"  {name}: mean {st.mean(v):.2f}{sd}; repetitions sorted {[round(x, 2) for x in sorted(v)]}")
    print(f"  {n} folds in {len(reps)} repetition(s)")
    return reps


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--all"]
    if glob.glob(os.path.join(args[0], "rep_*")):
        read(args[0], newest_per_repetition(args[0]))
        sys.exit()
    runs = sorted(d for d in glob.glob(os.path.join(args[0], "20*")) if os.path.isdir(d))
    if not runs:
        sys.exit(f"no runs in {args[0]}")
    for run in runs if "--all" in sys.argv else runs[-1:]:
        read(os.path.basename(run), sorted(glob.glob(os.path.join(run, "repetition_*"))))
