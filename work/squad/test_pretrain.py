"""Checks of pretrain.py on CPU with a tiny model (their attention arm, which runs without a GPU) and random tokens.
  python work/squad/test_pretrain.py            -> every check passes
  python work/squad/test_pretrain.py --broken X  -> runs a deliberately broken version; its check must fail
"""
import argparse
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch

import pretrain
from models import flm


def tiny(name, seed):
    torch.manual_seed(seed)
    return flm.LMModel("attn", vocab=50257, d_model=32, n_layers=2, d_state=8, k=2, mlp_hidden=64)


def run(tmp, name, extra, build=tiny):
    out = tmp / name
    pretrain.main(["--model", "tiny", "--data_dir", str(tmp / "data"), "--out_dir", str(out), "--steps", "6",
                   "--seq_len", "32", "--warmup", "2", "--eval_every", "4", "--eval_batches", "2", "--save_every", "2",
                   "--device", "cpu"] + extra, build=build)
    return out


def params(out, file="final.pt"):
    return torch.load(out / file, weights_only=False)["model"]


def same(a, b, tol):
    return max((a[k].float() - b[k].float()).abs().max().item() for k in a) <= tol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--broken", choices=["no_divide", "no_opt_state", "wrong_batch"])
    a = ap.parse_args()
    if a.broken == "no_divide":           # each micro-batch's loss not divided by their number
        orig = pretrain.batch_loss
        def bl(model, xb, yb, micro, device, backward):
            n = xb.shape[0] // micro
            for i in range(n):
                ce = torch.nn.functional.cross_entropy(model(xb[i*micro:(i+1)*micro]).float().flatten(0, 1),
                                                       yb[i*micro:(i+1)*micro].flatten())
                if backward:
                    ce.backward()
            return ce.item()
        pretrain.batch_loss = bl
    if a.broken == "wrong_batch":        # a batch drawn with another seed
        g = pretrain.get_batch
        pretrain.get_batch = lambda d, b, s, seed, dev: g(d, b, s, seed + 1 if seed < 700000 else seed, dev)
    tmp = Path(tempfile.mkdtemp())
    try:
        (tmp / "data").mkdir()
        rng = np.random.default_rng(0)
        for split in ("train", "validation"):
            rng.integers(0, 50257, 5000, dtype=np.uint16).tofile(tmp / "data" / f"{split}.bin")
        n = 0
        full = run(tmp, "full", ["--micro_bs", "16"])
        split4 = run(tmp, "split4", ["--micro_bs", "4"])
        assert same(params(full), params(split4), 2e-5), "micro-batches change the training"
        n += 1
        # two steps of pretrain.py against two steps written as in their train_lm.py (whole batch, their batch seeds)
        import train_lm
        one = run(tmp, "two", ["--micro_bs", "4", "--stop_after", "2", "--save_every", "1"])
        torch.manual_seed(1234)
        m = tiny("x", 1234)
        opt = torch.optim.AdamW([{"params": list(m.parameters()), "weight_decay": 0.1}], lr=1.2e-3, betas=(0.9, 0.995))
        data = np.memmap(tmp / "data/train.bin", dtype=np.uint16, mode="r")
        for step in range(2):
            for g in opt.param_groups:
                g["lr"] = train_lm.cosine_lr(step, 6, 1.2e-3, 2)
            opt.zero_grad(set_to_none=True)
            xb, yb = train_lm.get_batch(data, 16, 32, 9000 + step * 8, torch.device("cpu"))
            logits = m(xb)
            torch.nn.functional.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), yb.reshape(-1)).backward()
            torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0)
            opt.step()
        assert same(m.state_dict(), params(one, "last.pt"), 2e-5), "not their training step"
        n += 1
        part = run(tmp, "resumed", ["--micro_bs", "4", "--stop_after", "3"])
        assert not (part / "final.pt").exists() and (part / "last.pt").exists()
        if a.broken == "no_opt_state":   # continuing without the optimizer's state
            st = torch.load(part / "last.pt", weights_only=False)
            st["opt"]["state"] = {}
            torch.save(st, part / "last.pt")
        run(tmp, "resumed", ["--micro_bs", "4"])
        assert same(params(split4), params(part), 1e-6), "an interrupted run differs from an uninterrupted one"
        n += 1
        try:
            run(tmp, "resumed2", ["--micro_bs", "4", "--stop_after", "2"])
            run(tmp, "resumed2", ["--micro_bs", "4", "--lr", "0.002"])
            raise AssertionError("continued a run with other settings")
        except SystemExit:
            n += 1
        s = pretrain.json.loads((split4 / "summary.json").read_text())
        assert [h["step"] for h in s["history"]] == [4] and s["steps"] == 6 and np.isfinite(s["final_val"]["ppl"])
        n += 1
        print(f"PRETRAIN SELF-TEST: {n} checks passed" + (f" (broken version {a.broken} NOT caught)" if a.broken else ""))
    finally:
        shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
