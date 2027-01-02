"""Pilot: does dropout help our layer on kidney injury? (PLAN, 27 December.) One fold, the first tuning setting, only dropout changed.
From the YAIB folder: uv run python <repo>/work/yaib/pilot_dropout.py aki <cohort folder> <dataset name> <log folder>
Validation loss only; the result (settings, loss, epochs, minutes) is also written to <repo>/results/yaib_pilot_dropout.json."""
import argparse, json, os, sys
import tune

p = argparse.ArgumentParser()
for x in ("task", "data", "name", "logs"):
    p.add_argument(x)
p.add_argument("--epochs", type=int, default=1000, help="for tests only")
p.add_argument("--out", default=os.path.join(tune.HERE, "..", "..", "results", "yaib_pilot_dropout.json"))
a = p.parse_args()
if tune.TASKS[a.task][1] not in os.path.abspath(a.data):
    sys.exit("the cohort folder does not match the task")
a.data, a.logs, a.extra = os.path.abspath(a.data), os.path.join(os.path.abspath(a.logs), f"{a.task}-pilot-dropout"), []
done = json.load(open(a.out)) if os.path.exists(a.out) else []
want = {**tune.settings(a.task)["1-1"][0], "DeltaProductNet.dropout": 0.3}
if not any(r["settings"] == want for r in done):
    print("pilot started; one fold, expect 30 to 90 minutes", flush=True)
    done.append(tune.run_trial(a, "1-1", 0, want, 1, a.epochs))
    json.dump(done, open(a.out, "w"), indent=1)
for r in done:
    print(f"[1,1] dropout {r['settings']['DeltaProductNet.dropout']}: validation loss {r['loss'][0]:.4f}, best epoch {r['best_epoch'][0]} of {r['epochs'][0]}, {r['minutes']} min")
