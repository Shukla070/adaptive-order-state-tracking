"""Controlled timing on the MIMIC-IV medication task: the [2,1] model (two factors in layer 1,
one in layer 2) against the fixed-2 model [2,2], with [1,2] and fixed 1 beside them. No training.

Why (PLAN.md, 16 November). [2,1] kept fixed-2's accuracy on MIMIC (median E 0.8655 against
0.8793, 5 runs each, inside the registered 0.03 margin). Its training runs took 55 min against
104 min for fixed 2, but those were whole runs on different nights; this measures the models
alone, on the same GPU, in the same process, on the same batches.

Models, all at the same parameter budget, seed 0 of each, loaded from <data_dir>/models:
  22  fixed_nh2_seed0.pt   [2,2]  MLP width 455
  21  shape21_seed0.pt     [2,1]  MLP width 522
  12  shape12_seed0.pt     [1,2]  MLP width 522   (reference: same compute as [2,1])
  11  fixed_nh1_seed0.pt   [1,1]  MLP width 589   (reference: the floor)
Workloads (real task data; the SAME batches for every model):
  infer32   inference, batch 32 (the batch the scoring used; 64 does not fit beside the
            5 043-word output on 6 GB): 4 batches from each history length (4, 8, 12 updates)
  infer1    single-example latency: 8 examples from each history length
  train64   one training step, batch 64, as trained (forward, loss, backward, clipping, AdamW):
            8 training batches
Protocol and decision are those of work/time_boxes_orders.py, imported unchanged: warm-up
passes, then 30 rounds with the models in a seeded random order; per round
ratio = time([2,1]) / time([2,2]); median ratio and a bootstrap 95% interval.
  MEASURED SAVING   the whole interval lies below 0.95
  NO CLAIM          otherwise
Scope: the pure-PyTorch recurrence used in every MIMIC run, float32, on this GPU; one model
per shape (speed depends on the shape, not on the weights).

Data use: reads the task files and saved models on this machine only; prints and stores times,
parameter counts and one accuracy fraction per model. No example text, no token ids, no hashes
of them. Refuses a data folder inside the repository.

    python work/time_mimic_shapes.py --selftest
    python -u work/time_mimic_shapes.py --data_dir ~/mimic_task/v1 > results/mimic_timing.log 2>&1
    (the GPU must be idle: the script refuses to start while a training script is running)
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl             # noqa: E402
import exp_mimic_order as emo      # noqa: E402
import exp_mimic_swap as sw        # noqa: E402
import mimic_lib as mlb            # noqa: E402
import mimic_screen as m1          # noqa: E402
import time_boxes_orders as tb     # noqa: E402

import torch                       # noqa: E402

MUTANT = None                      # set only by the self-test
MODELS = {"22": ("fixed_nh2_seed0.pt", (2, 2)), "21": ("shape21_seed0.pt", (2, 1)),
          "12": ("shape12_seed0.pt", (1, 2)), "11": ("fixed_nh1_seed0.pt", (1, 1))}
INFER_BS, INFER_PER_W, LAT_PER_W, TRAIN_BS, TRAIN_BATCHES = 32, 4, 8, 64, 8
WORKLOADS = ("infer32", "infer1", "train64")
OUT = os.path.join(REPO, "results", "mimic_timing.json")


def load(name, task, models_dir, device):
    """-> (model, info). The saved model must have the layer orders its name says."""
    fname, orders = MODELS[name]
    path = os.path.join(models_dir, fname)
    ck = torch.load(path, map_location="cpu")
    if ck.get("kind") == "shape":
        model, ck = sw.load_shape(path, task, device)
    else:
        model, ck = emo.load_fixed(path, task, device)
    got = tuple(sw.layer_orders(model))
    if got != tuple(orders) and MUTANT != "no_shape_check":
        raise SystemExit(f"{fname}: layer orders {list(got)}, expected {list(orders)}")
    return model, {"file": fname, "orders": list(got), "d_ff": ck["d_ff"], "params": bl.n_params(model), "seed": ck["seed"]}


def make_workloads(task, seed=tb.SEED):
    """The same batches for every model: evaluation examples by history length, training batches
    from the generator the training runs used."""
    infer, singles = [], []
    groups = [g for g in mlb.W_GROUPS if g in task.group_names]
    if MUTANT == "one_group":
        groups = groups[:1] * len(groups)
    for g in groups:
        gi = task.group_names.index(g)
        exs = task.eval_sets[gi]
        for j in range(INFER_PER_W):
            chunk = exs[j * INFER_BS:(j + 1) * INFER_BS]
            if chunk:
                infer.append(task._collate(chunk, lambda _b, gi=gi: gi))
        for ex in exs[:LAT_PER_W]:
            singles.append(task._collate([ex], lambda _b, gi=gi: gi))
    gen = torch.Generator().manual_seed(seed)
    train = [task.train_batch(TRAIN_BS, gen) for _ in range(TRAIN_BATCHES)]
    return {"infer32": infer, "infer1": singles, "train64": train}


def ratio_21(times):
    """Per-round time([2,1]) / time([2,2])."""
    return tb.ratios(times, "22", "21") if MUTANT == "ratio_inverted" else tb.ratios(times, "21", "22")


def timing(models, wl, base, device, rounds, warmup):
    res = {}
    for w in WORKLOADS:
        if w == "train64":       # copies, so that training does not touch the weights timed for inference
            passes = {}
            for n, m in models.items():
                mc = copy.deepcopy(m)
                passes[n] = tb.train_pass(mc, torch.optim.AdamW(mc.parameters(), lr=base.lr, betas=(0.9, 0.95), weight_decay=base.wd), wl[w])
        else:
            passes = {n: tb.infer_pass(m, wl[w]) for n, m in models.items()}
        times, orders = tb.run_rounds(passes, rounds=rounds, warmup=warmup, device=device)
        r = ratio_21(times)
        ci = tb.boot_ci(r)
        entry = {"times": times, "round_orders": orders, "n_items": len(wl[w]),
                 "median_s": {n: statistics.median(v) for n, v in times.items()},
                 "ratio_21_over_22": {"median": statistics.median(r), "ci95": list(ci), "decision": tb.decide(ci)}}
        for other in ("12", "11"):
            if other in times:
                ro = tb.ratios(times, other, "22")
                entry[f"ratio_{other}_over_22"] = {"median": statistics.median(ro), "ci95": list(tb.boot_ci(ro))}
        res[w] = entry
        if w == "train64":
            del passes
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    return res


def lines_of(res):
    out = []
    for n, inf in res["models"].items():
        out.append(f"  {n}: layers {inf['orders']}, d_ff {inf['d_ff']}, {inf['params']:,} parameters, seed {inf['seed']}, "
                   f"exact match on the timed batches {inf['acc_on_infer32']:.3f}")
    for w, e in res["workloads"].items():
        unit = "example" if w == "infer1" else "batch"
        r = e["ratio_21_over_22"]
        ref = "  ".join(f"[{k[0]},{k[1]}]/[2,2] {e[f'ratio_{k}_over_22']['median']:.3f}" for k in ("12", "11") if f"ratio_{k}_over_22" in e)
        out.append(f"MIMIC TIMING {w}: ms per {unit} " + "  ".join(f"[{n[0]},{n[1]}] {1000 * s / e['n_items']:.2f}" for n, s in e["median_s"].items())
                   + f";  [2,1]/[2,2] median {r['median']:.3f} (95% {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}) -> {r['decision']};  {ref}")
    return out


def gpu_busy():
    try:
        out = subprocess.run(["pgrep", "-f", "exp_gate_train.py|exp_boxes_|exp_mimic_|exp_med_"], capture_output=True, text=True)
        return bool(out.stdout.strip())
    except FileNotFoundError:
        return False

# ----------------------------------------------------------------------------- self-test


def _toy_models(task, d):
    """Untrained small models saved in the two checkpoint formats, under the names main() expects."""
    a = bl.make_args(models="delta", d=32, heads=2, head_dim=16)
    for name, (fname, orders) in MODELS.items():
        torch.manual_seed(1)
        if orders[0] == orders[1]:
            an = argparse.Namespace(**{**vars(a), "n_h": orders[0]})
            emo.save_model(os.path.join(d, fname), bl.build(task.vocab_size, an, "delta", None, 40), an, task, orders[0], 0, 40)
        else:
            sw.save_model(os.path.join(d, fname), sw.build_shape(task.vocab_size, a, orders, 40), a, task, orders, 0, 40)
    return a


def _checks():
    c = []
    import rescore_mimic_full as R
    task = mlb.MimicTask(R._toy(n=600)[0], eval_per_group=80)
    wl, wl2 = make_workloads(task), make_workloads(task)
    ws = [g for g in mlb.W_GROUPS if g in task.group_names]
    seen = sorted({int(b.group.max()) for b in wl["infer32"]})
    c.append((f"workloads: inference batches from every history length ({len(ws)} lengths, {len(wl['infer32'])} batches of up to {INFER_BS}), "
              f"{len(wl['infer1'])} single examples, {len(wl['train64'])} training batches of {TRAIN_BS}; the same on every call",
              seen == sorted(task.group_names.index(g) for g in ws) and len(wl["infer1"]) == LAT_PER_W * len(ws) and len(wl["infer32"]) >= 2 * len(ws)
              and all(b.x.shape[0] == 1 for b in wl["infer1"]) and len(wl["train64"]) == TRAIN_BATCHES
              and all(b.x.shape[0] == TRAIN_BS for b in wl["train64"]) and max(b.x.shape[0] for b in wl["infer32"]) <= INFER_BS
              and all(torch.equal(x.x, y.x) for k in wl for x, y in zip(wl[k], wl2[k]))))
    t = {"21": [1.0, 2.0], "22": [2.0, 8.0]}
    c.append(("the ratio is time([2,1]) / time([2,2])", ratio_21(t) == [0.5, 0.25]))
    with tempfile.TemporaryDirectory() as d:
        base = _toy_models(task, d)
        models, info = {}, {}
        for n in MODELS:
            models[n], info[n] = load(n, task, d, "cpu")
        c.append((f"each saved model loads with the layers its name says ({ {n: i['orders'] for n, i in info.items()} })",
                  all(info[n]["orders"] == list(MODELS[n][1]) for n in MODELS)
                  and info["11"]["params"] < info["21"]["params"] == info["12"]["params"] < info["22"]["params"]))
        os.replace(os.path.join(d, MODELS["12"][0]), os.path.join(d, MODELS["21"][0]))     # a [1,2] model under the [2,1] name
        try:
            load("21", task, d, "cpu"); refused = False
        except SystemExit:
            refused = True
        c.append(("a model whose layers differ from its name is refused", refused))
        res = timing(models, {k: tb.to_dev(v, "cpu") for k, v in wl.items()}, base, "cpu", rounds=3, warmup=1)
        r = res["infer32"]["ratio_21_over_22"]
        c.append(("the timing runs end to end on made-up records: three workloads, four models, 3 rounds each, a ratio and an interval",
                  set(res) == set(WORKLOADS) and all(len(v) == 3 for e in res.values() for v in e["times"].values())
                  and all(set(e["times"]) == set(MODELS) for e in res.values()) and 0 < r["ci95"][0] <= r["median"] <= r["ci95"][1]
                  and r["decision"] in ("MEASURED SAVING", "NO CLAIM")))
        text = json.dumps(res)
        c.append(("the result holds times only: no example text", "patient" not in text and "Visit" not in text))
    c.append(("a saving is claimed only if the whole interval is below 0.95", tb.decide((0.80, 0.94)) == "MEASURED SAVING"
              and tb.decide((0.80, 0.96)) == "NO CLAIM"))
    c.append(("the data folder may not be inside the repository", not m1.data_dir_ok(os.path.join(REPO, "data"))))
    return c


MUTANTS = ["one_group", "ratio_inverted", "no_shape_check"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<16} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\ntime_mimic_shapes self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--data_dir", default=emo.DEFAULT_DATA)
    ap.add_argument("--models_dir", help="default <data_dir>/models")
    ap.add_argument("--rounds", type=int, default=tb.ROUNDS)
    ap.add_argument("--warmup", type=int, default=tb.WARMUP)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--force", action="store_true", help="run even if a training script is running (timings unreliable)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not selftest():
        sys.exit("self-test fails; refusing to run")
    if gpu_busy() and not a.force:
        sys.exit("a training script is running: timings would be unreliable. Wait for it to finish.")
    if not m1.data_dir_ok(a.data_dir):
        sys.exit("the MIMIC data folder is inside the repository: refusing (data use agreement)")
    dev = a.device
    torch.backends.cudnn.benchmark = False
    base = bl.make_args(models="delta", device=dev)
    task = mlb.MimicTask(a.data_dir, "dev")
    wl = {k: tb.to_dev(v, dev) for k, v in make_workloads(task).items()}
    print(f"workloads: infer32 {len(wl['infer32'])} batches, infer1 {len(wl['infer1'])} examples, train64 {len(wl['train64'])} batches", flush=True)
    models, info = {}, {}
    G = len(task.group_names)
    for n in MODELS:
        models[n], info[n] = load(n, task, a.models_dir or os.path.join(a.data_dir, "models"), dev)
        info[n]["acc_on_infer32"] = tb.accuracy(models[n], wl["infer32"], G)
    res = {"device": torch.cuda.get_device_name(0) if str(dev).startswith("cuda") else "cpu", "torch": torch.__version__,
           "rounds": a.rounds, "warmup": a.warmup, "models": info}
    for ln in lines_of({"models": info, "workloads": {}}):
        print(ln, flush=True)
    res["workloads"] = timing(models, wl, base, dev, a.rounds, a.warmup)
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    s = "\n".join(lines_of(res))
    print("\n" + s)
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
