"""Why is fine-tuning still slow after padding to multiples of 64? (30 December, after the second smoke: DeltaNet 13.3 s/step,
[2x8] 12.4, [1x8] 3.5, [2,1x7] 3.7.) Runs the real fine-tuning step of squad.py on real SQuAD rows (random weights; speed only)
and times every micro-batch: forward, backward, and whether its padded length was new. Then 10 steps with every micro-batch
padded to one length (832), the fastest the step can be with this code.
  python work/squad/diag_finetune.py [~/squad_study/squad]        (about 15 minutes, nothing else on the GPU)
"""
import os
import random
import statistics as st
import sys
import time

import torch

import models
import squad as S

DEV = torch.device("cuda")


def sync():
    torch.cuda.synchronize()


def run(m, opt, rows, eos, steps, rng, log):
    for _ in range(steps):
        batch = rng.sample(rows, S.BATCH)
        n_total = sum(len(t) for _, t in batch)
        opt.zero_grad(set_to_none=True)
        for i in range(0, S.BATCH, 2):
            x, y = S.make_batch(batch[i:i + 2], eos, DEV)
            sync(); t0 = time.monotonic()
            loss = S.answer_loss(m, x, y, n_total, DEV)
            sync(); t1 = time.monotonic()
            loss.backward()
            sync(); t2 = time.monotonic()
            log.append(("micro", x.shape[1], t1 - t0, t2 - t1))
        t0 = time.monotonic()
        torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
        opt.step()
        sync()
        log.append(("opt", 0, time.monotonic() - t0, 0.0))


def report(name, log, label):
    seen, new, old = set(), [], []
    for kind, T, f, b in log:
        if kind != "micro":
            continue
        (old if T in seen else new).append((T, f, b))
        seen.add(T)
    opt = [f for k, _, f, _ in log if k == "opt"]
    fmt = lambda v: f"forward {st.median(x[1] for x in v):.3f} s, backward {st.median(x[2] for x in v):.3f} s" if v else "none"
    print(f"{name:22s} {label}: {len(new)} new lengths ({fmt(new)}); {len(old)} repeated ({fmt(old)}); "
          f"optimiser {st.median(opt):.3f} s; lengths seen {sorted(seen)}", flush=True)
    slow = sorted(old, key=lambda x: -(x[1] + x[2]))[:5]
    print(f"{'':22s} slowest repeated micro-batches (length, forward, backward): "
          + ", ".join(f"({T}, {f:.2f}, {b:.2f})" for T, f, b in slow), flush=True)


def main():
    data = os.path.expanduser(sys.argv[1] if len(sys.argv) > 1 else "~/squad_study/squad")
    tok = S.get_tokenizer()
    fit, _, _ = S.splits(data)
    rng = random.Random(0)
    rows, _ = S.build_rows(tok, rng.sample(fit, 4000))
    print(f"torch {torch.__version__}; {len(rows)} rows", flush=True)
    for name in ("deltanet", "gdp:1,1,1,1,1,1,1,1"):
        m = models.build(name, 1234).to(DEV)
        m.train()
        opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=1e-4)
        log = []
        run(m, opt, rows, tok.eos_token_id, 30, rng, log)
        report(name, log, "30 steps as in fine-tuning")
        S.PAD_TO, keep = 832, S.PAD_TO
        log = []
        run(m, opt, rows, tok.eos_token_id, 10, rng, log)
        report(name, log, "10 steps, every micro-batch padded to 832")
        S.PAD_TO = keep
        del m, opt
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
