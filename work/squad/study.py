"""Runs the WikiText-103 + SQuAD study in its registered order (PLAN, "WikiText-103 and SQuAD", 28 December).
For each seed and model: pretrain (pretrain.py), fine-tune on SQuAD (squad.py), score the 1,000 validation questions.
The fine-tuning learning rate is chosen once, on DeltaNet seed 1234, by exact match on 1,000 held-out training questions.
Every step continues after an interruption; "CUDA error: unknown error" (the WSL fault) is retried up to 20 times.

  python work/squad/study.py --root ~/squad_study                      # everything, in order
  python work/squad/study.py --root ~/squad_study --seeds 1234         # first seed only
  python work/squad/study.py --root ~/squad_study --smoke              # timing test, about 30-60 min
  python work/squad/study.py --root ~/squad_study --read               # table of results so far
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS = ["deltanet", "gdp:2,2,2,2,2,2,2,2", "gdp:1,1,1,1,1,1,1,1", "gdp:2,1,1,1,1,1,1,1"]
SEEDS = [1234, 1235, 1236]
PUBLISHED = {"deltanet": (30.726, 19.33), "gdp:2,2,2,2,2,2,2,2": (29.876, None)}
LR_GRID = ["1e-4", "3e-4", "1e-3"]


def tag(m):
    return m if ":" not in m else "gdp-" + m[4:].replace(",", "")


def call(args, log, tries=20):
    """Run one step; retry only the WSL CUDA fault. The step itself continues from its last save."""
    Path(log).parent.mkdir(parents=True, exist_ok=True)
    for i in range(tries):
        with open(log, "a") as fh:
            fh.write(f"\n==== {time.strftime('%Y-%m-%d %H:%M:%S')} attempt {i + 1}: {' '.join(args)}\n")
            fh.flush()
            code = subprocess.run([sys.executable, "-u"] + args, stdout=fh, stderr=subprocess.STDOUT).returncode
        if code == 0:
            return
        tail = open(log, errors="replace").read()[-20000:]
        if "CUDA error: unknown error" not in tail:
            sys.exit(f"STOPPED: {' '.join(args[:2])} ended with code {code}; read the end of {log}")
        print(f"   CUDA fault of WSL, attempt {i + 1} of {tries}; continuing in 60 s", flush=True)
        time.sleep(60)
    sys.exit("STOPPED: too many CUDA faults")


def pretrain(root, m, seed, extra=(), out=None):
    out = out or root / "runs" / f"{tag(m)}_s{seed}"
    if not (out / "summary.json").exists() or extra:
        print(f"== pretrain {m} seed {seed} started {time.strftime('%H:%M')}", flush=True)
        call([f"{HERE}/pretrain.py", "--model", m, "--seed", str(seed), "--data_dir", str(root / "wikitext103"),
              "--out_dir", str(out), *extra], out.parent / f"{out.name}.log")
    return out


def finetune(root, m, seed, pre, lr, out, extra=()):
    if not (out / "finetuned.pt").exists() or extra:
        print(f"== fine-tune {m} seed {seed} lr {lr} started {time.strftime('%H:%M')}", flush=True)
        call([f"{HERE}/squad.py", "finetune", "--data", str(root / "squad"), "--pretrained", str(pre), "--model", m,
              "--lr", lr, "--seed", str(seed), "--out", str(out), *extra], out.parent / f"{out.name}.log")


def evaluate(root, m, ckpt, split, extra=()):
    res = ckpt.parent / f"scores_{split}.json"
    if not res.exists() or extra:
        print(f"== score {m} on {split} started {time.strftime('%H:%M')}", flush=True)
        call([f"{HERE}/squad.py", "evaluate", "--data", str(root / "squad"), "--checkpoint", str(ckpt), "--model", m,
              "--split", split, *extra], ckpt.parent.parent / f"{ckpt.parent.name}_eval_{split}.log")
    return json.loads(res.read_text())


def choose_lr(root):
    f = root / "chosen_lr.json"
    if f.exists():
        return json.loads(f.read_text())["lr"]
    pre = pretrain(root, "deltanet", 1234) / "final.pt"
    scores = {}
    for lr in LR_GRID:
        out = root / "runs" / "deltanet_s1234" / f"ft_lr{lr}"
        finetune(root, "deltanet", 1234, pre, lr, out)
        scores[lr] = evaluate(root, "deltanet", out / "finetuned.pt", "heldout")["exact_match"]
    best = max(LR_GRID, key=lambda lr: (scores[lr], -float(lr)))      # a tie goes to the smaller rate
    f.write_text(json.dumps({"lr": best, "heldout_exact_match": scores}, indent=1))
    print(f"   fine-tuning learning rate chosen: {best} (held-out exact match {scores})", flush=True)
    return best


def read(root):
    print(f"{'model':22s} {'seed':>5s} {'perplexity':>11s} {'exact match':>12s} {'F1':>7s}")
    for m in MODELS:
        for s in SEEDS:
            d = root / "runs" / f"{tag(m)}_s{s}"
            if not (d / "summary.json").exists():
                continue
            ppl = json.loads((d / "summary.json").read_text())["final_val"]["ppl"]
            sc = d / "ft" / "scores_validation.json"
            em, f1 = (json.loads(sc.read_text())[k] for k in ("exact_match", "f1")) if sc.exists() else ("-", "-")
            em, f1 = (f"{x:.2f}" if isinstance(x, float) else x for x in (em, f1))
            print(f"{m:22s} {s:5d} {ppl:11.3f} {em:>12s} {f1:>7s}")
        if m in PUBLISHED:
            p, e = PUBLISHED[m]
            print(f"{'  published (3 seeds)':22s} {'':5s} {p:11.3f} {e if e else '-':>12}")


def smoke(root):
    """Timing and memory: 60 pretraining steps of each model, 60 fine-tuning steps, 10 questions scored. Starts afresh
    each time (only the smoke folder is removed), so the timings are never those of a continued run. The last timing
    line of each step covers steps 51-60, after the kernels are compiled."""
    sm = root / "smoke"
    shutil.rmtree(sm, ignore_errors=True)
    for m in MODELS:
        out = sm / tag(m)
        pretrain(root, m, 1234, ["--stop_after", "60", "--save_every", "60"], out)
        finetune(root, m, 1234, out / "last.pt", "3e-4", sm / f"{tag(m)}_ft", ["--stop_after", "60", "--save_every", "60"])
        ck = sm / f"{tag(m)}_ft" / "last.pt"
        t0 = time.monotonic()
        evaluate(root, m, ck, "validation", ["--limit", "10"])
        print(f"   {m}: 10 questions scored in {time.monotonic() - t0:.0f} s", flush=True)
    for f in sorted(sm.glob("*.log")):
        lines = [l for l in open(f) if "tok/s" in l or "s/step" in l or "exact match" in l]
        print(f"{f.name}: {lines[-1].strip() if lines else 'no timing line'}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    p.add_argument("--models", default=";".join(MODELS), help="separated by ';' (names contain commas)")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--read", action="store_true")
    a = p.parse_args()
    root = a.root.expanduser().resolve()
    if a.read:
        return read(root)
    if a.smoke:
        return smoke(root)
    models = a.models.split(";")
    if set(models) - set(MODELS):
        sys.exit(f"unknown model in {models}")
    for seed in map(int, a.seeds.split(",")):
        for m in models:
            pre = pretrain(root, m, seed) / "final.pt"
            lr = choose_lr(root)
            ft = root / "runs" / f"{tag(m)}_s{seed}" / "ft"
            if m == "deltanet" and seed == 1234 and not ft.exists():
                os.symlink(f"ft_lr{lr}", ft)                       # the selection run is this model's fine-tune
            finetune(root, m, seed, pre, lr, ft)
            r = evaluate(root, m, ft / "finetuned.pt", "validation")
            print(f"   {m} seed {seed}: exact match {r['exact_match']:.2f}, F1 {r['f1']:.2f}", flush=True)
    read(root)


if __name__ == "__main__":
    main()
