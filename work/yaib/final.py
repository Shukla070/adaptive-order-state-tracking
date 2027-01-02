"""Final runs of step 2 with the settings chosen by tune.py, and the registered comparison (PLAN, "YAIB step 2").

Every repetition (5 folds, scored on the test patients) is a separate step: after an interruption the same command continues.
From the YAIB folder:
  uv run python <repo>/work/yaib/final.py <mortality|aki> <cohort folder> <dataset name> <log folder> --trials 4 --models 1-1,2-2
  ... --score     prints the scores by repetition and the answers to questions A, B and C
Give the same log folder as for run_cv.sh and tune.py. If tuning chose the paper's setting for GRU, its run_cv.sh runs are used.
"""
import argparse
import glob
import json
import os
import statistics as st
import sys
import time

import tune

REPS, FOLDS = 5, 5


def folder(a, model, chosen):
    """Where the runs of a model are. GRU with the paper's setting was already run by run_cv.sh."""
    if model == "GRU" and chosen["GRU"] == tune.settings(a.task)["GRU"][0]:
        return os.path.join(a.logs, f"{a.task}-GRU")
    return os.path.join(a.logs, f"{a.task}-final", model)


def scores(base):
    """{repetition: (AUROC, AUPRC)}, means over the 5 folds; finished repetitions only."""
    out = {}
    for r in range(REPS):
        rep = os.path.join(base, f"rep_{r}")
        runs = sorted(glob.glob(os.path.join(rep, "*", "*", "*", "20*", f"repetition_{r}")), key=lambda p: p.split(os.sep)[-2])
        if not os.path.exists(rep + ".done") or not runs:
            continue
        m = [json.load(open(f)) for f in sorted(glob.glob(os.path.join(runs[-1], "fold_*", "test_metrics.json")))]
        if len(m) != FOLDS:
            sys.exit(f"STOPPED: {rep} has {len(m)} scored folds")
        out[r] = (100 * st.mean(x["AUC"] for x in m), 100 * st.mean(x["PR"] for x in m))
    return out


def differences(x, y):
    """AUPRC of x minus y within each repetition, or None unless both have all repetitions."""
    return [x[r][1] - y[r][1] for r in range(REPS)] if len(x) == len(y) == REPS else None


def better(d):
    return st.mean(d) >= 0.5 and min(d) > 0


def answers(s, best_ours):
    """The registered questions. s: {model: {repetition: (AUROC, AUPRC)}}; best_ours: our shape with the lowest validation loss."""
    show = lambda d: f"{st.mean(d):+.2f} on average, by repetition {[round(x, 2) for x in d]}"
    lines, get = [], lambda m: s.get(m, {})
    a = differences(get("2-2"), get("1-1"))
    lines.append("A. second factor, [2,2] - [1,1]: " + ("runs missing" if a is None else f"{show(a)}: {'YES' if better(a) else 'NOT SHOWN'}"))
    if a is not None and better(a):
        b = differences(get("2-1"), get("2-2"))
        lines.append("B. [2,1] - [2,2]: " + ("runs missing" if b is None else f"{show(b)}: {'KEEPS' if st.mean(b) >= -0.5 else 'LOSES'}"))
    elif a is not None:
        lines.append("B. not read, because A is not YES")
    c = differences(get(best_ours), get("GRU"))
    verdict = c and ("BETTER" if better(c) else "COMPARABLE" if st.mean(c) >= -1.0 else "WORSE")
    lines.append(f"C. against GRU, our shape {best_ours} (lowest validation loss): " + ("runs missing" if c is None else f"{show(c)}: {verdict}"))
    return lines


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=tune.TASKS)
    p.add_argument("data")
    p.add_argument("name")
    p.add_argument("logs")
    p.add_argument("--trials", type=int, required=True)
    p.add_argument("--models", default="1-1,2-2")
    p.add_argument("--score", action="store_true")
    p.add_argument("--epochs", type=int, default=1000, help="for tests only")
    p.add_argument("--results", default=os.path.join(tune.HERE, "..", "..", "results"), help="for tests only")
    p.add_argument("--extra", nargs="*", default=[], help="for tests only: more YAIB arguments")
    a = p.parse_args()
    if tune.TASKS[a.task][1] not in os.path.abspath(a.data):
        sys.exit(f"the cohort folder does not look like {a.task}: {a.data}")
    a.data, a.logs = os.path.abspath(a.data), os.path.abspath(a.logs)
    tuned, plan = os.path.join(a.logs, f"{a.task}-tune"), tune.settings(a.task)
    path = os.path.join(tuned, f"chosen_{a.trials}.json")
    if not os.path.exists(path):
        sys.exit(f"tuning with {a.trials} trials is not finished: no {path}")
    with open(path) as fh:
        chosen = json.load(fh)
    if not a.score:
        for r in range(REPS):
            for m in a.models.split(","):
                base = folder(a, m, chosen)
                out = os.path.join(base, f"rep_{r}")
                if os.path.exists(out + ".done"):
                    print(f"== {a.task} {m} repetition {r} already finished")
                    continue
                os.makedirs(base, exist_ok=True)
                print(f"== {a.task} {m} repetition {r} started {time.strftime('%H:%M')}", flush=True)
                name, cmd = tune.yaib(a, m, chosen[m], r, out, [f"train_common.epochs={a.epochs}", "execute_repeated_cv.test_on='test'"])
                code = tune.call(cmd, out + ".log")
                if code:
                    sys.exit(f"STOPPED: code {code}; the log is {out}.log (it may hold patient rows: do not paste it)")
                run = sorted(glob.glob(os.path.join(out, a.name, tune.TASKS[a.task][0], name, "20*")))[-1]
                wrong = tune.check_used(run, chosen[m], FOLDS, "test", r)
                if wrong:
                    sys.exit(f"STOPPED: {m} repetition {r}: {wrong}")
                open(out + ".done", "w").close()
                print(f"   settings confirmed in {FOLDS} folds, finished {time.strftime('%H:%M')}", flush=True)
    s = {m: scores(folder(a, m, chosen)) for m in ("GRU",) + tune.SHAPES}
    for m, v in s.items():
        if v:
            print(f"{m:<4} {len(v)} repetitions  AUROC {st.mean(x[0] for x in v.values()):.2f}  AUPRC {st.mean(x[1] for x in v.values()):.2f}"
                  f"  AUPRC by repetition {[round(v[r][1], 2) for r in sorted(v)]}")
    with open(os.path.join(a.results, f"yaib_final_{a.task}.json"), "w") as fh:
        json.dump({"settings": chosen, "AUROC_AUPRC_by_repetition": s}, fh, indent=1)
    loss = {}
    for m in tune.SHAPES:
        k = plan[m].index(chosen[m])
        with open(os.path.join(tuned, tune.place(m), f"trial_{k}.json")) as fh:
            loss[m] = st.mean(json.load(fh)["loss"])
    print("chosen validation loss: " + ", ".join(f"{m} {x:.4f}" for m, x in loss.items()))
    print("\n".join(answers(s, min(loss, key=loss.get))))


if __name__ == "__main__":
    main()
