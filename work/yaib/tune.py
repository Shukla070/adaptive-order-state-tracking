"""Choose width, learning rate and (our layer only) dropout for YAIB models, with the same number of trials for each
(PLAN, "YAIB step 2", amended 27 December: until then our layer was tuned without dropout).

Each trial trains folds 0 and 1 of repetition 0 with YAIB's own code. The setting with the lowest mean validation loss wins.
The test patients are never scored: YAIB's final evaluation is pointed at the validation split.
After an interruption, the same command continues from the last complete epoch; a finished trial is never run twice.
Each finished trial (settings, losses, epochs, minutes; no patient data) is also copied to results/yaib_tune_<task>/ in this repository.

From the YAIB folder:
  uv run python <repo>/work/yaib/tune.py <mortality|aki> <cohort folder> <dataset name> <log folder> [--trials 8]
      [--models GRU,1-1,2-1,2-2] [--smoke] [--list] [--read]
--list prints the settings and stops; --read prints the table so far; --smoke runs one fold for 2 epochs of the largest model.
"""
import argparse
import glob
import json
import math
import os
import random
import shutil
import statistics as st
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
TASKS = {"mortality": ("Mortality24", "mortality24"), "aki": ("AKI", "aki")}
PAPER_GRU = {"mortality": (77, 2, 1.43e-4), "aki": (139, 3, 2.82e-4)}   # paper, Tables 24 and 25
MAX_TRIALS = 8
SHAPES = ("1-1", "2-1", "2-2")


def settings(task):
    """All trials, fixed by constants, so that asking for 4 gives the first 4 of the 8.

    The three shapes of our layer share one list: a difference between them is then not a difference in luck of the draw."""
    r = random.Random(20261225)
    lr = lambda: float(f"{r.uniform(1e-5, 3e-4):.3g}")
    w, n, rate = PAPER_GRU[task]
    gru = [{"GRUNet.hidden_dim": w, "GRUNet.layer_dim": n, "Adam.lr": rate}]
    while len(gru) < MAX_TRIALS:
        gru.append({"GRUNet.hidden_dim": round(math.exp(r.uniform(math.log(32), math.log(128)))),
                    "GRUNet.layer_dim": r.randint(1, 3), "Adam.lr": lr()})
    widths = [32, 64, 96, 128] * (MAX_TRIALS // 4)     # every width equally often, also within the first four
    a, b = widths[:4], widths[4:]
    r.shuffle(a)
    r.shuffle(b)
    ours = [{"DeltaProductNet.hidden": h, "DeltaProductNet.heads": 4, "DeltaProductNet.ff_mult": 2,
             "DeltaProductNet.dropout": 0.0, "Adam.lr": lr()} for h in a + b]
    # 27 Dec: widths and learning rates stay as drawn above; dropout is added. The first trial is the pilot's setting.
    c, d = [0.1, 0.2, 0.4], [0.1, 0.2, 0.3, 0.4]
    r.shuffle(c)
    r.shuffle(d)
    for t, x in zip(ours, [0.3] + c + d):
        t["DeltaProductNet.dropout"] = x
    return {"GRU": gru, **{s: [{"DeltaProductNet.orders": s, **t} for t in ours] for s in SHAPES}}


def place(model):
    """Folder of a model's trials. Our layer's trials without dropout (26 and 27 December) stay in the folders without the suffix."""
    return model if model == "GRU" else model + "-dropout"


def same(used, want):
    used = used.strip()
    return used.strip("'\"") == want if isinstance(want, str) else abs(float(used) - want) < 1e-12


def check_used(run, want, folds, test_on="val", rep=0):
    """YAIB ignores a misspelt setting without a word, so compare what it saved with what was asked, in every fold."""
    files = sorted(glob.glob(os.path.join(run, "repetition_*", "fold_*", "train_config.gin")))
    names = [f.split(os.sep)[-3:-1] for f in files]
    if names != [[f"repetition_{rep}", f"fold_{i}"] for i in range(folds)]:
        return f"expected folds 0..{folds - 1} of repetition {rep}, found {names}"
    for f in files:
        with open(f) as fh:
            used = dict(line.split(" = ", 1) for line in fh if " = " in line)
        for k, v in want.items():
            if k not in used or not same(used[k], v):
                return f"{k}: wanted {v}, used {used.get(k, 'nothing').strip()}"
        model = {k.split(".")[0] for k in want} - {"Adam"}
        extra = [k for k in used if k.split(".")[0] in model and k not in want and not k.endswith(".num_classes")]
        if extra:
            return f"set by YAIB, not by us: {', '.join(extra)}"
        if used.get("execute_repeated_cv.test_on", "").strip().strip("'\"") != test_on:
            return f"the final evaluation was not on the {test_on} split"
    return None


def read_fold(fold):
    """(lowest validation loss, epoch, epochs run). A loss that is not a number counts as infinitely bad.

    A fold that was interrupted has one events file per attempt; an epoch run twice counts once, with its later value."""
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    loss = {}
    for f in sorted(glob.glob(os.path.join(fold, "lightning_logs", "version_*", "events*")), key=attempt):
        ea = EventAccumulator(f, size_guidance={"scalars": 0})
        ea.Reload()
        if "val/loss" in ea.Tags()["scalars"]:
            loss.update({x.step: x.value if math.isfinite(x.value) else math.inf for x in ea.Scalars("val/loss")})
    if not loss:
        return None
    v = [loss[s] for s in sorted(loss)]
    i = min(range(len(v)), key=v.__getitem__)
    return v[i], i + 1, len(v)


def attempt(path):
    return int(path.split(os.sep)[-2].split("_")[1]), path


def call(cmd, log, tries=20, wait=60):
    """Run YAIB. "CUDA error: unknown error" is a fault of WSL that goes away by itself: try again. Any other error is final.

    The next attempt continues from the last complete epoch (continue_repetition.py)."""
    for i in range(tries):
        with open(log, "w") as fh:
            code = subprocess.run(cmd, stdout=fh, stderr=subprocess.STDOUT).returncode
        if code == 0:
            return 0
        with open(log, errors="replace") as fh:
            if "CUDA error: unknown error" not in fh.read():
                return code
        print(f"   CUDA fault of WSL, attempt {i + 1} of {tries}", flush=True)
        if i + 1 < tries:
            time.sleep(wait)
    return code


def yaib(a, model, want, rep, out, extra):
    """The YAIB command for one repetition of one model with the given settings."""
    name = "GRU" if model == "GRU" else "DeltaProduct"
    hp = [f"{p}='{v}'" if isinstance(v, str) else f"{p}={v}" for p, v in want.items()] + extra
    return name, [sys.executable, os.path.join(HERE, "continue_repetition.py"), str(rep), "train", "-d", a.data, "-n", a.name,
                  "-t", "BinaryClassification", "-tn", TASKS[a.task][0], "-m", name, "--seed", "1111", "-l", out + "/", "-hp", *hp, *a.extra]


def run_trial(a, model, k, want, folds, epochs):
    """Train one trial and return its record; stops the program on any error."""
    tn, _ = TASKS[a.task]
    out = os.path.join(a.logs, place(model), f"trial_{k}")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    name, cmd = yaib(a, model, want, 0, out, [f"train_common.epochs={epochs}", f"execute_repeated_cv.cv_folds_to_train={folds}",
                                              "execute_repeated_cv.test_on='val'"])
    t0 = time.time()
    code = call(cmd, out + ".log")
    if code:
        sys.exit(f"STOPPED: {model} trial {k} ended with code {code}; its log is {out}.log (it may hold patient rows: do not paste it)")
    run = sorted(glob.glob(os.path.join(out, a.name, tn, name, "20*")))[-1]
    wrong = check_used(run, want, folds)
    if wrong:
        sys.exit(f"STOPPED: {model} trial {k}: {wrong}")
    scores = [read_fold(os.path.join(run, "repetition_0", f"fold_{i}")) for i in range(folds)]
    if None in scores:
        sys.exit(f"STOPPED: {model} trial {k}: a fold has no validation loss")
    return {"model": model, "trial": k, "settings": want, "loss": [s[0] for s in scores], "best_epoch": [s[1] for s in scores],
            "epochs": [s[2] for s in scores], "limit": epochs, "minutes": round((time.time() - t0) / 60, 1)}


def load(a, model, k, want):
    """A finished trial, or None. A file made with other settings, or by a short test, is refused."""
    path = os.path.join(a.logs, place(model), f"trial_{k}.json")
    if not os.path.exists(path):
        return None
    with open(path) as fh:
        rec = json.load(fh)
    if rec["settings"] != want or rec["limit"] != a.epochs:
        sys.exit(f"STOPPED: {path} was made with other settings or another limit on epochs")
    return rec


def winner(records):
    """Lowest mean validation loss; a tie goes to the earlier trial."""
    good = [r for r in records if math.isfinite(st.mean(r["loss"]))]
    return min(good, key=lambda r: (st.mean(r["loss"]), r["trial"])) if good else None


def table(a, plan, models):
    done = {m: [r for k in range(a.trials) if (r := load(a, m, k, plan[m][k]))] for m in models}
    for m in models:
        print(f"\n{m}: {len(done[m])} of {a.trials} trials finished")
        best = winner(done[m])
        for r in done[m]:
            s = ", ".join(f"{p.split('.')[1]} {v}" for p, v in r["settings"].items() if p.split(".")[1] not in ("orders", "heads", "ff_mult"))
            print(f"  trial {r['trial']}  {s:<40} validation loss {st.mean(r['loss']):.4f} ({' '.join(f'{x:.4f}' for x in r['loss'])})"
                  f"  best epoch {r['best_epoch']} of {r['epochs']}  {r['minutes']} min{'   <- lowest' if r is best else ''}")
    print(f"\ntraining time so far: {sum(r['minutes'] for d in done.values() for r in d) / 60:.1f} h")
    if all(len(d) == a.trials for d in done.values()):
        choice = {m: winner(d) for m, d in done.items()}
        with open(os.path.join(a.logs, f"chosen_{a.trials}.json"), "w") as fh:
            json.dump({m: c and c["settings"] for m, c in choice.items()}, fh, indent=1)
        print("ALL TRIALS FINISHED. Chosen:")
        for m, c in choice.items():
            print(f"  {m}: " + ("no trial gave a usable loss" if c is None else f"trial {c['trial']}  {c['settings']}"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=TASKS)
    p.add_argument("data")
    p.add_argument("name")
    p.add_argument("logs")
    p.add_argument("--trials", type=int, default=8, choices=range(1, MAX_TRIALS + 1))
    p.add_argument("--models", default="GRU,1-1,2-1,2-2")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--read", action="store_true")
    p.add_argument("--epochs", type=int, default=1000, help="for tests only")
    p.add_argument("--results", default=os.path.join(HERE, "..", "..", "results"), help="for tests only")
    p.add_argument("--extra", nargs="*", default=[], help="for tests only: more YAIB arguments")
    a = p.parse_args()
    if TASKS[a.task][1] not in os.path.abspath(a.data):
        sys.exit(f"the cohort folder does not look like {a.task}: {a.data}")
    a.data = os.path.abspath(a.data)
    a.logs = os.path.join(os.path.abspath(a.logs), f"{a.task}-tune")
    plan, models = settings(a.task), a.models.split(",")
    if set(models) - set(plan):
        sys.exit(f"unknown model in {models}")
    if a.list:
        for m in models:
            print(m, *(f"\n  trial {k}  {plan[m][k]}" for k in range(a.trials)))
        return
    if a.smoke:
        a.logs += "_smoke"
        for m in models:
            k = max(range(MAX_TRIALS), key=lambda i: plan[m][i].get("DeltaProductNet.hidden") or
                    plan[m][i].get("GRUNet.hidden_dim") * plan[m][i].get("GRUNet.layer_dim"))
            r = run_trial(a, m, k, plan[m][k], 1, 2)
            print(f"{m}: largest setting (trial {k}) runs; one fold, 2 epochs, {r['minutes']} min", flush=True)
        return
    if not a.read:
        copies = os.path.join(a.results, f"yaib_tune_{a.task}")
        os.makedirs(copies, exist_ok=True)
        # trial by trial over all models, so that a stop leaves every model with a similar number of trials
        for k in range(a.trials):
            for m in models:
                if load(a, m, k, plan[m][k]):
                    continue
                print(f"== {a.task} {m} trial {k} started {time.strftime('%H:%M')}", flush=True)
                rec = run_trial(a, m, k, plan[m][k], 2, a.epochs)
                path = os.path.join(a.logs, place(m), f"trial_{k}.json")
                with open(path + ".part", "w") as fh:
                    json.dump(rec, fh)
                os.replace(path + ".part", path)
                shutil.copyfile(path, os.path.join(copies, f"{place(m)}_trial_{k}.json"))
                print(f"   validation loss {st.mean(rec['loss']):.4f}, {rec['minutes']} min", flush=True)
    table(a, plan, models)


if __name__ == "__main__":
    main()
