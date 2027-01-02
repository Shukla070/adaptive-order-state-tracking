"""Pretrain one language model on WikiText-103 exactly as Lee, Lee and Yang's train_lm.py does (ICLR 2027, Appendix C.4),
with three additions that change no result (PLAN, "WikiText-103 and SQuAD", 28 December):
  1. each batch of 16 is the batch their code draws (same seed per step), cut into micro-batches so it fits 6 GB;
     the gradient is the same up to rounding;
  2. the state is saved every --save_every steps and an interrupted run continues from there (data order is fixed by
     the step number, so the run is the same as an uninterrupted one apart from bf16 rounding);
  3. --stop_after N trains N steps and stops, for a timing test (the schedule is still that of the full run).
Their settings: 14,400 steps, batch 16 x 1024 tokens, AdamW lr 1.2e-3, betas (0.9, 0.995), weight decay 0.1, 300 warm-up
steps, cosine to 10%, gradient clipping 1, bf16 autocast, validation every 1,200 steps on 40 fixed batches.

  python work/squad/pretrain.py --model deltanet --seed 1234 --data_dir ~/squad_study/wikitext103 --out_dir ~/squad_study/runs/deltanet_s1234
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from train_lm import PRESET_TRAIN_DEFAULTS, cosine_lr, get_batch  # noqa: E402  (their file, from the FLINT-EGAM folder)

import models  # noqa: E402

D = PRESET_TRAIN_DEFAULTS["wikitext"]
FIXED = ("model", "seed", "steps", "bs", "seq_len", "lr", "beta2", "warmup", "weight_decay", "grad_clip", "data_dir")


def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


def batch_loss(model, xb, yb, micro, device, backward):
    """Mean cross-entropy over the whole batch, computed micro-batch by micro-batch (equal sizes, so the mean of the
    micro-batch means is the batch mean, as in their code)."""
    n = xb.shape[0] // micro
    total = 0.0
    for i in range(n):
        x, y = xb[i * micro:(i + 1) * micro], yb[i * micro:(i + 1) * micro]
        with amp(device):
            logits = model(x)
            ce = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), y.reshape(-1))
        if not torch.isfinite(ce):
            raise FloatingPointError("non-finite loss")
        if backward:
            (ce / n).backward()
        total += ce.item() / n
    return total


@torch.no_grad()
def evaluate(model, data, bs, seq_len, micro, device, n_batches=40, seed_base=777000):
    """Their evaluate_ppl: 40 batches with seeds 777000 + i; mean of per-batch losses; perplexity = exp(mean)."""
    was = model.training
    model.eval()
    losses = [batch_loss(model, *get_batch(data, bs, seq_len, seed_base + i, device), micro, device, False)
              for i in range(n_batches)]
    model.train(was)
    nll = sum(losses) / len(losses)
    return dict(nll=nll, ppl=math.exp(nll), batches=n_batches)


def save(path, **obj):
    torch.save(obj, str(path) + ".part")
    os.replace(str(path) + ".part", path)


def main(argv=None, build=models.build):
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--data_dir", type=Path, required=True)
    p.add_argument("--out_dir", type=Path, required=True)
    p.add_argument("--steps", type=int, default=D["steps"])
    p.add_argument("--bs", type=int, default=D["bs"])
    p.add_argument("--seq_len", type=int, default=D["seq_len"])
    p.add_argument("--lr", type=float, default=D["lr"])
    p.add_argument("--beta2", type=float, default=D["beta2"])
    p.add_argument("--warmup", type=int, default=D["warmup"])
    p.add_argument("--weight_decay", type=float, default=0.1)
    p.add_argument("--grad_clip", type=float, default=1.0)
    p.add_argument("--micro_bs", type=int, default=2)   # 4 spills out of the 6 GB card (diag_speed.py, 29 Dec)
    p.add_argument("--eval_every", type=int, default=1200)
    p.add_argument("--eval_batches", type=int, default=40)
    p.add_argument("--save_every", type=int, default=200)
    p.add_argument("--stop_after", type=int, default=None, help="timing test: stop after this many steps")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    if a.bs % a.micro_bs:
        sys.exit("--bs must be a multiple of --micro_bs")
    device = torch.device(a.device)
    a.out_dir.mkdir(parents=True, exist_ok=True)
    setting = {k: str(getattr(a, k)) for k in FIXED}
    last = a.out_dir / "last.pt"
    if (a.out_dir / "summary.json").exists():
        print(f"FINISHED already: {a.out_dir / 'summary.json'}")
        return json.loads((a.out_dir / "summary.json").read_text())

    torch.manual_seed(a.seed)
    model = build(a.model, a.seed).to(device)
    decay = [q for q in model.parameters() if not getattr(q, "_no_weight_decay", False)]
    keep = [q for q in model.parameters() if getattr(q, "_no_weight_decay", False)]
    groups = [{"params": decay, "weight_decay": a.weight_decay}] + ([{"params": keep, "weight_decay": 0.0}] if keep else [])
    opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, a.beta2))
    start, best, history = 0, float("inf"), []
    if last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        if st["setting"] != setting:
            sys.exit(f"STOPPED: {last} was made with other settings: {st['setting']}")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start, best, history = st["step"], st["best"], st["history"]
        print(f"CONTINUING after step {start}", flush=True)
    print(f"model {a.model} | parameters {models.flm.n_params(model):,} | factors {models.factor_counts(model)} | "
          f"micro-batch {a.micro_bs} | torch {torch.__version__} | device {device}", flush=True)

    train = np.memmap(a.data_dir / "train.bin", dtype=np.uint16, mode="r")
    val = np.memmap(a.data_dir / "validation.bin", dtype=np.uint16, mode="r")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model.train()
    t0, s0, run_t0 = time.monotonic(), start, time.monotonic()
    for step in range(start, a.steps):
        lr = cosine_lr(step, a.steps, a.lr, a.warmup)
        for g in opt.param_groups:
            g["lr"] = lr
        opt.zero_grad(set_to_none=True)
        xb, yb = get_batch(train, a.bs, a.seq_len, 9000 + step * 8, device)          # their batch for this step
        ce = batch_loss(model, xb, yb, a.micro_bs, device, True)
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip, error_if_nonfinite=True)
        opt.step()
        done = step + 1
        stopping = bool(a.stop_after) and done - start >= a.stop_after
        if done % 50 == 0 or done == a.steps or (stopping and done > s0):
            if device.type == "cuda":
                torch.cuda.synchronize()
            dt = time.monotonic() - t0
            tok = (done - s0) * a.bs * a.seq_len / max(dt, 1e-6)
            mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            print(f"step {done:6d}/{a.steps} | ce {ce:.4f} | lr {lr:.2e} | gnorm {gn.item():.2f} | {tok:,.0f} tok/s | "
                  f"peak {mem:.2f} GB | about {(a.steps - done) * a.bs * a.seq_len / tok / 3600:.1f} h left", flush=True)
            t0, s0 = time.monotonic(), done
        if done % a.eval_every == 0 and done < a.steps:
            v = evaluate(model, val, a.bs, a.seq_len, a.micro_bs, device, a.eval_batches)
            history.append({"step": done, "ppl": v["ppl"]})
            print(f"  [validation at step {done}] perplexity {v['ppl']:.3f}", flush=True)
            if v["ppl"] < best:
                best = v["ppl"]
                save(a.out_dir / "best_val.pt", model=model.state_dict(), step=done, model_name=a.model, val_ppl=best)
            t0, s0 = time.monotonic(), done
        if done % a.save_every == 0 or done == a.steps:
            save(last, model=model.state_dict(), opt=opt.state_dict(), step=done, best=best, history=history,
                 setting=setting)
        if a.stop_after and done - start >= a.stop_after:
            print(f"STOPPED after {a.stop_after} steps as asked ({(time.monotonic() - run_t0) / 60:.1f} min)", flush=True)
            return None

    v = evaluate(model, val, a.bs, a.seq_len, a.micro_bs, device, a.eval_batches)
    save(a.out_dir / "final.pt", model=model.state_dict(), step=a.steps, model_name=a.model, val_ppl=v["ppl"])
    summary = dict(model=a.model, seed=a.seed, parameters=models.flm.n_params(model), factors=models.factor_counts(model),
                   steps=a.steps, final_val=v, best_val_ppl=min(best, v["ppl"]), history=history,
                   setting=setting, torch=torch.__version__)
    (a.out_dir / "summary.json.part").write_text(json.dumps(summary, indent=2))
    os.replace(a.out_dir / "summary.json.part", a.out_dir / "summary.json")
    last.unlink(missing_ok=True)                    # 0.6 GB; final.pt and best_val.pt stay
    print(f"FINISHED: validation perplexity {v['ppl']:.3f} (best during training {summary['best_val_ppl']:.3f})", flush=True)
    return summary


if __name__ == "__main__":
    main()
