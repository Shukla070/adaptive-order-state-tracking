"""Why are fine-tuning and scoring slow, and does pretraining spill out of the 6 GB card? (29 December, after the smoke.)
Measures, on the GPU, nothing else running:
  A. a fine-tuning step (forward and backward, micro-batch 4) at one fixed length, at a new length every step,
     and at new lengths padded on the right to one fixed length;
  B. a scoring forward pass (one sequence, no gradient), the same three ways;
  C. whether right padding changes the outputs at the real positions (it should not: the model is causal);
  D. pretraining memory and speed at micro-batch 4 and 2 (micro-batching changes no result: PLAN, 28 December).
  python work/squad/diag_speed.py            (about 5-10 minutes)
"""
import statistics as st
import time

import torch
import torch.nn.functional as F

import models

DEV = torch.device("cuda")


def timed(fn, reps):
    out = []
    for _ in range(reps):
        torch.cuda.synchronize()
        t = time.monotonic()
        fn()
        torch.cuda.synchronize()
        out.append(time.monotonic() - t)
    return out


def train_step(model, T, pad_to=None):
    L = pad_to or T
    x = torch.randint(0, 50257, (4, L), device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        lg = model(x)
        loss = F.cross_entropy(lg[:, :T].float().reshape(-1, lg.shape[-1]), x[:, :T].reshape(-1))
    loss.backward()
    model.zero_grad(set_to_none=True)


@torch.no_grad()
def score_step(model, T, pad_to=None):
    x = torch.randint(0, 50257, (1, pad_to or T), device=DEV)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        model(x)[:, T - 1]


def three_ways(model, step, base, pad_to, reps=6):
    step(model, base)                                        # compile for this length first
    fixed = timed(lambda: step(model, base), reps)
    lens = iter(range(base + 1, base + 1 + reps))
    varying = timed(lambda: step(model, next(lens)), reps)
    step(model, base + 1, pad_to)
    lens = iter(range(base + 1, base + 1 + reps))
    padded = timed(lambda: step(model, next(lens), pad_to), reps)
    return [st.median(v) for v in (fixed, varying, padded)]


def main():
    torch.manual_seed(0)
    print(f"torch {torch.__version__}, GPU {torch.cuda.get_device_name()}")
    for name in ("deltanet", "gdp:1,1,1,1,1,1,1,1"):
        m = models.build(name, 1234).to(DEV)
        f, v, p = three_ways(m, train_step, 900, 1024)
        print(f"A {name:22s} fine-tuning step: fixed length {f:.3f} s | new length each step {v:.3f} s | "
              f"new lengths padded to 1024 {p:.3f} s")
        f, v, p = three_ways(m, score_step, 850, 896)
        print(f"B {name:22s} scoring pass:     fixed length {f:.3f} s | new length each pass {v:.3f} s | "
              f"new lengths padded to 896 {p:.3f} s")
        m.eval()
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            x = torch.randint(0, 50257, (2, 853), device=DEV)
            a = m(x).float()
            b = m(torch.cat([x, torch.full((2, 43), 50256, device=DEV)], 1))[:, :853].float()
        rel = ((a - b).abs().max() / a.abs().max()).item()
        same = (a.argmax(-1) == b.argmax(-1)).float().mean().item()
        print(f"C {name:22s} right padding: largest change {rel:.2e} of the largest logit; same top token at {100 * same:.2f}% of positions")
        del m
        torch.cuda.empty_cache()
    for name in ("deltanet", "gdp:2,2,2,2,2,2,2,2"):
        m = models.build(name, 1234).to(DEV)
        for micro in (4, 2):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()

            def step():
                x = torch.randint(0, 50257, (micro, 1024), device=DEV)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = m(x)
                    loss = F.cross_entropy(lg.float().reshape(-1, lg.shape[-1]), x.reshape(-1))
                loss.backward()
            step()
            t = st.median(timed(step, 4))
            m.zero_grad(set_to_none=True)
            print(f"D {name:22s} pretraining micro-batch {micro}: peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB, "
                  f"{micro * 1024 / t:,.0f} tok/s (gradients only, no optimiser)")
        del m
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
