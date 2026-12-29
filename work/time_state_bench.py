"""Controlled timing on the clinical state-tracking benchmark: the [2,1] model (two factors in layer 1, one in
layer 2) against [2,2], with [1,1] (DeltaNet) as reference. No training. Registered 28 November (PLAN.md,
"Timing on the clinical state-tracking benchmark").

Why. On this benchmark [2,1] keeps [2,2]'s accuracy on all three tasks (sweep, 24 November). Its whole training
runs took 0.63-0.66 of [2,2]'s, but those runs included evaluation and ran on different nights. This measures the
models alone, on the same GPU, in the same process, on the same batches.

Models: the sweep's saved models, run 0 of each (speed depends on the shape, not on the weights), for each of the
two settings (med: medication status + warfarin alert; icu: infusion levels), loaded from <streams>/models:
  dp22      [2,2]   registered comparison (denominator)
  dp21      [2,1]   registered comparison (numerator)
  deltanet  [1,1]   reference
  transformer, lstm, decay   report only: their kernels differ (attention uses PyTorch's fused memory-efficient
            kernel, the LSTM cuDNN, DeltaProduct and the decay model pure-PyTorch chunked recurrences), so no
            speed comparison between architectures is claimed.
Workloads per setting (dev streams; the SAME batches for every model):
  batch     inference on 12 batches made by the sweep's own token budget (16,384 tokens), evenly spaced by length
  stream1   inference on one whole stream at a time: 12 streams at evenly spaced lengths (one patient's record)
  train     one training step at the sweep's budget, as trained (forward, loss, backward, clipping, AdamW):
            8 training batches
Protocol and decision are those of work/time_boxes_orders.py, imported unchanged: 3 warm-up passes, then 30
rounds with the models in a seeded random order; per round ratio = time([2,1]) / time([2,2]); median ratio and a
bootstrap 95% interval.
  MEASURED SAVING   the whole interval lies below 0.95
  NO CLAIM          otherwise
Scope: float32, the pure-PyTorch recurrence used in every run, this GPU.

Data use: reads the streams and saved models on this machine only; prints and stores times, counts, parameter
counts and one accuracy fraction per model. No tokens, no stream text. Refuses a streams folder inside the
repository.

    python work/time_state_bench.py --selftest
    python -u work/time_state_bench.py > results/state_bench_timing.log 2>&1
    (the GPU must be idle: the script refuses to start while a training script is running)
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import statistics
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl             # noqa: E402
import mimic_screen as m1          # noqa: E402
import state_bench_train as ST     # noqa: E402
import time_boxes_orders as tb     # noqa: E402

import torch                       # noqa: E402
import torch.nn as nn              # noqa: E402

MUTANT = None                      # set only by the self-test
TIMED = ("dp22", "dp21", "deltanet")
REPORT_ONLY = ("transformer", "lstm", "decay")
EXPECT_ORDERS = {"dp22": [2, 2], "dp21": [2, 1], "deltanet": [1, 1]}
SHAPE = {"dp22": "[2,2]", "dp21": "[2,1]", "deltanet": "[1,1]", "transformer": "transformer", "lstm": "lstm", "decay": "decay"}
SETTINGS = ("med", "icu")
N_BATCH, N_STREAM, N_TRAIN = 12, 12, 8
WORKLOADS = ("batch", "stream1", "train")
MIN_ACC = 0.6                      # below this on the timed batches, the trained weights were not loaded
OUT = os.path.join(REPO, "results", "state_bench_timing.json")


def model_path(models_dir, setting, name, run=0):
    return os.path.join(models_dir, f"{setting}_{name}_run{run}.pt")


def load(path, name, device):
    """-> (model, info, vocab). The checkpoint must be the model its name says, with the layer orders that name has."""
    ck = torch.load(path, map_location="cpu")
    if ck.get("name") != name:
        raise SystemExit(f"{os.path.basename(path)}: holds model {ck.get('name')!r}, expected {name!r}")
    want = EXPECT_ORDERS.get(name)
    if want is not None and list(ck.get("layer_orders") or []) != want and MUTANT != "no_shape_check":
        raise SystemExit(f"{os.path.basename(path)}: layer orders {ck.get('layer_orders')}, expected {want}")
    m = ST.build_model(name, len(ck["vocab"]), ck["d_ff"], ck.get("dims"))
    m.load_state_dict(ck["state_dict"])
    info = {"file": os.path.basename(path), "orders": ST.layer_orders(m), "d_ff": ck["d_ff"], "params": bl.n_params(m)}
    return m.to(device), info, ck["vocab"]


def pick_even(items, n):
    """n items at evenly spaced positions of an ordered list (all of them if there are fewer)."""
    if len(items) <= n:
        return list(items)
    return [items[round(i * (len(items) - 1) / (n - 1))] for i in range(n)]


def make_workloads(dev, train, device, budget=ST.BUDGET, seed=tb.SEED):
    """The same batches for every model. dev, train: ST.Split."""
    lens = dev.lengths
    keep = [i for i in range(len(lens)) if len(dev.labels[i])]
    groups = [[keep[j] for j in b] for b in ST.batches_by_budget([lens[i] for i in keep], budget)]
    groups.sort(key=lambda b: (max(lens[i] for i in b), b[0]))
    batch = [ST.collate(dev, b, device) for b in pick_even(groups, N_BATCH)]
    order = sorted(keep, key=lambda i: (lens[i], i))
    if MUTANT == "one_length":
        order = [order[len(order) // 2]] * len(order)
    singles = [ST.collate(dev, [i], device) for i in pick_even(order, N_STREAM)]
    rng = random.Random(seed)
    tgroups = ST.batches_by_budget(train.lengths, budget, rng)[:N_TRAIN]
    tr = [ST.collate(train, b, device) for b in tgroups]
    return {"batch": batch, "stream1": singles, "train": tr}


def n_tokens(batches):
    return int(sum(b[0].numel() for b in batches))


def infer_pass(model, batches, aid):
    def f():
        model.eval()
        with torch.no_grad():
            for b in batches:
                ST.loss_and_preds(model, b, aid)
    return f


def train_pass(model, opt, batches, aid):
    def f():
        model.train()
        for b in batches:
            loss, _ = ST.loss_and_preds(model, b, aid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), ST.CLIP)
            if MUTANT != "train_no_step":
                opt.step()
    return f


def accuracy(model, batches, aid):
    """Fraction of queries answered correctly on the timed batches: a check that trained weights were loaded."""
    model.eval()
    right, tot = 0, 0
    with torch.no_grad():
        for b in batches:
            _, p = ST.loss_and_preds(model, b, aid)
            right += int((p == b[4]).sum())
            tot += p.numel()
    return right / tot if tot else float("nan")


def ratio(times, a="dp21", b="dp22"):
    """Per-round time(a) / time(b)."""
    return tb.ratios(times, b, a) if MUTANT == "ratio_inverted" else tb.ratios(times, a, b)


def timing(models, wl, aid, device, rounds, warmup):
    res = {}
    for w in WORKLOADS:
        if w == "train":          # copies, so that training does not touch the weights timed for inference
            passes = {}
            for n, m in models.items():
                mc = copy.deepcopy(m)
                passes[n] = train_pass(mc, torch.optim.AdamW(mc.parameters(), lr=ST.LR, betas=ST.BETAS, weight_decay=ST.WD), wl[w], aid)
        else:
            passes = {n: infer_pass(m, wl[w], aid) for n, m in models.items()}
        times, orders = tb.run_rounds(passes, rounds=rounds, warmup=warmup, device=device)
        r = ratio(times)
        ci = tb.boot_ci(r)
        entry = {"times": times, "round_orders": orders, "n_items": len(wl[w]), "n_tokens": n_tokens(wl[w]),
                 "median_s": {n: statistics.median(v) for n, v in times.items()},
                 "ratio_dp21_over_dp22": {"median": statistics.median(r), "ci95": list(ci), "decision": tb.decide(ci)}}
        for other in models:
            if other not in ("dp21", "dp22"):
                ro = tb.ratios(times, other, "dp22")
                entry[f"ratio_{other}_over_dp22"] = {"median": statistics.median(ro), "ci95": list(tb.boot_ci(ro))}
        res[w] = entry
        if w == "train":
            del passes
            if str(device).startswith("cuda"):
                torch.cuda.empty_cache()
    return res


def lines_of(res):
    out = []
    for setting, s in res.get("settings", {}).items():
        for n, inf in s["models"].items():
            out.append(f"  {setting} {SHAPE[n]:<11} layers {inf['orders']}, d_ff {inf['d_ff']}, {inf['params']:,} parameters, "
                       f"correct on the timed batches {inf['acc_on_batch']:.3f}")
        for w, e in s.get("workloads", {}).items():
            unit = "stream" if w == "stream1" else "batch"
            r = e["ratio_dp21_over_dp22"]
            ms = "  ".join(f"{SHAPE[n]} {1000 * t / e['n_items']:.1f}" for n, t in e["median_s"].items())
            ref = f"[1,1]/[2,2] {e['ratio_deltanet_over_dp22']['median']:.3f}" if "ratio_deltanet_over_dp22" in e else ""
            rep = "  ".join(f"{n}/[2,2] {e[f'ratio_{n}_over_dp22']['median']:.3f}" for n in REPORT_ONLY if f"ratio_{n}_over_dp22" in e)
            out.append(f"STATE BENCH TIMING {setting} {w}: ms per {unit}  {ms}")
            out.append(f"    [2,1]/[2,2] median {r['median']:.3f} (95% {r['ci95'][0]:.3f}-{r['ci95'][1]:.3f}) -> {r['decision']};  {ref}"
                       + (f";  report only: {rep}" if rep else ""))
    return out


def gpu_busy():
    """True if a training script of this project is running (the GPU must be idle)."""
    try:
        out = subprocess.run(["pgrep", "-f", "state_bench_train.py|exp_gate_train.py|exp_boxes_|exp_mimic_|exp_med_"],
                             capture_output=True, text=True)
        return bool(out.stdout.strip())
    except FileNotFoundError:
        return False

# ----------------------------------------------------------------------------- self-test (made-up streams only)


def _toy_models(d, vocab):
    """Untrained small models for both settings, saved in the sweep's checkpoint format under the sweep's names."""
    ws, _ = ST.widths(len(vocab), ST.TOY)
    for setting in SETTINGS:
        for name in TIMED + REPORT_ONLY:
            torch.manual_seed(1)
            m = ST.build_model(name, len(vocab), ws[name], ST.TOY)
            torch.save({"state_dict": m.state_dict(), "name": name, "setting": setting, "d_ff": ws[name], "dims": ST.TOY,
                        "vocab": vocab, "layer_orders": ST.layer_orders(m)}, model_path(d, setting, name))


def _checks():
    c = []
    with tempfile.TemporaryDirectory() as d:
        ST._toy_dir(d)
        vocab = ST.make_vocab(d)
        aid = ST.answer_ids(vocab)
        dev = ST.Split(os.path.join(d, "med_dev.jsonl"), vocab)
        train = ST.Split(os.path.join(d, "med_train.jsonl"), vocab)
        budget = 2048
        wl, wl2 = make_workloads(dev, train, "cpu", budget), make_workloads(dev, train, "cpu", budget)
        keep = [i for i in range(len(dev.lengths)) if len(dev.labels[i])]
        n_groups = len(ST.batches_by_budget([dev.lengths[i] for i in keep], budget))
        bmax = [int(b[0].shape[1]) for b in wl["batch"]]
        slen = [int(b[0].shape[1]) for b in wl["stream1"]]
        distinct = len({dev.lengths[i] for i in keep})
        c.append((f"workloads: {len(wl['batch'])} batches within the token budget, longest last ({bmax[0]}-{bmax[-1]} tokens); "
                  f"{len(wl['stream1'])} single streams of {len(set(slen))} different lengths; {len(wl['train'])} training batches; "
                  f"the same on every call",
                  len(wl["batch"]) == min(N_BATCH, n_groups) and bmax == sorted(bmax)
                  and all(b[0].shape[0] == 1 or b[0].numel() <= budget for b in wl["batch"])
                  and all(b[0].shape[0] == 1 for b in wl["stream1"]) and len(set(slen)) >= min(N_STREAM, distinct) - 1
                  and slen[0] == min(dev.lengths[i] for i in keep) and slen[-1] == max(dev.lengths[i] for i in keep)
                  and 0 < len(wl["train"]) <= N_TRAIN
                  and all(torch.equal(x[0], y[0]) for k in wl for x, y in zip(wl[k], wl2[k]))))
        c.append(("the ratio is time([2,1]) / time([2,2])", ratio({"dp21": [1.0, 2.0], "dp22": [2.0, 8.0]}) == [0.5, 0.25]))
        _toy_models(d, vocab)
        models, info = {}, {}
        for n in TIMED + REPORT_ONLY:
            models[n], info[n], v = load(model_path(d, "med", n), n, "cpu")
        c.append((f"each saved model loads with the layers its name says ({ {SHAPE[n]: info[n]['orders'] for n in TIMED} })",
                  all(info[n]["orders"] == EXPECT_ORDERS[n] for n in TIMED)))
        ck = torch.load(model_path(d, "med", "dp22"), map_location="cpu")
        ck["name"] = "dp21"                                   # a [2,2] model saved under the [2,1] name
        bad = os.path.join(d, "bad.pt")
        torch.save(ck, bad)
        try:
            load(bad, "dp21", "cpu")
            refused = False
        except (SystemExit, RuntimeError):
            refused = MUTANT != "no_shape_check"              # a shape mismatch must be refused by our check, not by luck
        c.append(("a checkpoint whose layers differ from its name is refused", refused))
        m0 = copy.deepcopy(models["dp21"])
        before = [p.detach().clone() for p in m0.parameters()]
        train_pass(m0, torch.optim.AdamW(m0.parameters(), lr=1e-2), wl["train"][:1], aid)()
        moved = any(not torch.equal(a, b) for a, b in zip(before, m0.parameters()))
        c.append(("a training pass updates the weights (forward, backward, step)", moved))
        snap = [p.detach().clone() for p in models["dp21"].parameters()]
        res = timing(models, wl, aid, "cpu", rounds=3, warmup=1)
        c.append(("timing the training step works on copies: the models timed for inference are unchanged",
                  all(torch.equal(a, b) for a, b in zip(snap, models["dp21"].parameters()))))
        r = res["batch"]["ratio_dp21_over_dp22"]
        c.append(("the timing runs end to end on made-up streams: three workloads, six models, 3 rounds each, a ratio and an interval",
                  set(res) == set(WORKLOADS) and all(len(v) == 3 for e in res.values() for v in e["times"].values())
                  and all(set(e["times"]) == set(models) for e in res.values()) and 0 < r["ci95"][0] <= r["median"] <= r["ci95"][1]
                  and r["decision"] in ("MEASURED SAVING", "NO CLAIM")))
        text = json.dumps({"settings": {"med": {"models": {n: {**info[n], "acc_on_batch": 0.5} for n in info}, "workloads": res}}})
        c.append(("the result holds times and counts only: no tokens", not any(t in text for t in ("warfarin", "fluconazole", "nore", "DT0"))))
        c.append(("the summary prints every workload", len([ln for ln in lines_of(json.loads(text)) if ln.startswith("STATE BENCH TIMING")]) == 3))
    c.append(("a saving is claimed only if the whole interval is below 0.95",
              tb.decide((0.80, 0.94)) == "MEASURED SAVING" and tb.decide((0.80, 0.96)) == "NO CLAIM"))
    c.append(("the streams folder may not be inside the repository", not m1.data_dir_ok(os.path.join(REPO, "data"))))
    return c


MUTANTS = ["one_length", "ratio_inverted", "no_shape_check", "train_no_step"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<16} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\ntime_state_bench self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--streams", default=ST.STREAMS)
    ap.add_argument("--models_dir", help="default <streams>/models")
    ap.add_argument("--settings", default=",".join(SETTINGS))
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
    streams = os.path.expanduser(a.streams)
    models_dir = os.path.expanduser(a.models_dir or os.path.join(streams, "models"))
    if not (m1.data_dir_ok(streams) and m1.data_dir_ok(models_dir)):
        sys.exit("the streams and models must be outside the repository (data use agreement)")
    dev_name = a.device
    torch.backends.cudnn.benchmark = False
    vocab = ST.make_vocab(streams)
    aid = ST.answer_ids(vocab)
    res = {"device": torch.cuda.get_device_name(0) if str(dev_name).startswith("cuda") else "cpu", "torch": torch.__version__,
           "rounds": a.rounds, "warmup": a.warmup, "budget": ST.BUDGET, "settings": {}}
    for setting in a.settings.split(","):
        models, info = {}, {}
        for n in TIMED + REPORT_ONLY:
            p = model_path(models_dir, setting, n)
            if not os.path.exists(p):
                if n in TIMED:
                    sys.exit(f"missing {p}: the registered comparison needs it")
                print(f"  {setting}: no saved {n} model; left out (report only)", flush=True)
                continue
            models[n], info[n], v = load(p, n, dev_name)
            if v != vocab:
                sys.exit(f"{p}: vocabulary differs from the streams' vocabulary")
        print(f"\n>>> {setting}: reading streams", flush=True)
        dev = ST.Split(os.path.join(streams, f"{setting}_dev.jsonl"), vocab)
        train = ST.Split(os.path.join(streams, f"{setting}_train.jsonl"), vocab)
        wl = make_workloads(dev, train, dev_name)
        del train
        print(f"    workloads: batch {len(wl['batch'])} batches ({n_tokens(wl['batch']):,} tokens), stream1 {len(wl['stream1'])} streams "
              f"({n_tokens(wl['stream1']):,} tokens), train {len(wl['train'])} batches ({n_tokens(wl['train']):,} tokens)", flush=True)
        for n in models:
            info[n]["acc_on_batch"] = accuracy(models[n], wl["batch"], aid)
            if n in TIMED and not info[n]["acc_on_batch"] >= MIN_ACC:
                sys.exit(f"{setting} {n}: {info[n]['acc_on_batch']:.3f} correct on the timed batches; trained weights not loaded?")
        res["settings"][setting] = {"models": info}
        for ln in lines_of(res):
            print(ln, flush=True)
        res["settings"][setting]["workloads"] = timing(models, wl, aid, dev_name, a.rounds, a.warmup)
        with open(a.out, "w") as f:
            json.dump(res, f, indent=1)
        del models, wl
        if str(dev_name).startswith("cuda"):
            torch.cuda.empty_cache()
    s = "\n".join(lines_of(res))
    print("\n" + s)
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write(s + "\n")


if __name__ == "__main__":
    main()
