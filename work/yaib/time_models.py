"""Training time and memory per step on random input of the two YAIB tasks' shapes. No patient data, no scores.
Usage (YAIB folder, after install.sh): uv run python <repo>/work/yaib/time_models.py
"""
import statistics
import time

import torch
from icu_benchmarks.constants import RunMode
from icu_benchmarks.models.dl_models.deltaproduct import DeltaProductNet
from icu_benchmarks.models.dl_models.rnn import GRUNet

dev = "cuda" if torch.cuda.is_available() else "cpu"
kw = dict(loss=torch.nn.functional.cross_entropy, optimizer=torch.optim.Adam, run_mode=RunMode.classification)
FEATURES = 104  # 48 measurements and 4 static values, each with a missing indicator


def ms_per_step(model, x, y, steps):
    opt, t = torch.optim.Adam(model.parameters(), 1e-4), []
    for _ in range(steps):
        if dev == "cuda":
            torch.cuda.synchronize()
        a = time.perf_counter()
        opt.zero_grad()
        torch.nn.functional.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
        opt.step()
        if dev == "cuda":
            torch.cuda.synchronize()
        t.append(1e3 * (time.perf_counter() - a))
    return statistics.median(t[steps // 3:])


for task, hours, gru in (("mortality", 25, (77, 2)), ("kidney injury", 169, (139, 3))):
    shape = (64, hours, FEATURES)
    x, y = torch.randn(shape, device=dev), torch.randint(0, 2, shape[:2], device=dev)
    models = {f"GRU {gru[1]}x{gru[0]}": GRUNet(shape, *gru, 2, **kw)}
    for o in ("1-1", "2-1", "2-2"):
        models[f"ours [{o.replace('-', ',')}] width 64"] = DeltaProductNet(shape, 64, 2, orders=o, **kw)
    print(f"{task}: batch 64, {hours} hours, {dev}")
    res = {n: [] for n in models}
    for _ in range(3):  # three rounds, models interleaved, so a slow moment does not hit one model only
        for n, m in models.items():
            m.to(dev).train()
            res[n].append(ms_per_step(m, x, y, 45 if dev == "cuda" else 6))
    for n, m in models.items():
        print(f"  {n:22} {statistics.median(res[n]):8.1f} ms/step   rounds {[round(v, 1) for v in res[n]]}   {sum(p.numel() for p in m.parameters()):,} parameters")
    if dev == "cuda":
        print(f"  peak memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB")
