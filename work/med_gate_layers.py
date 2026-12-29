"""Per-layer factor use of the saved medication gate models (a CPU diagnostic; decides nothing).

For each checkpoint in checkpoints/med_gate/, runs the dev quick-evaluation set (500 examples per
group, teacher-forced, hard gates) and reports, for each layer separately: the mean factors per
non-padding token, the share of tokens using at least 2 and all 3 factors, and the mean by token
kind. This says which layer could be rebuilt with fewer factors (the Boxes route to a timed saving).

  python work/med_gate_layers.py --selftest
  python work/med_gate_layers.py --out results/med_gate_layers.json
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import boxes_lib as bl          # noqa: E402
import exp_boxes_gate as bg     # noqa: E402
import exp_med_gate as mg       # noqa: E402
import med_lib as ml            # noqa: E402
import score_med_drugs as sd    # noqa: E402

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KINDS = ["description", "visits", "query", "answer"]      # bg.KIND_NAMES, 'operation' = visit sentences
MUTANT = None


@torch.no_grad()
def layer_use(model, task, device, n=None):
    model.eval()
    brs = bg.branches(model)
    L = len(brs)
    s = torch.zeros(L); s2 = torch.zeros(L); s3 = torch.zeros(L); cnt = torch.zeros(1)
    ks = torch.zeros(L, len(KINDS)); kc = torch.zeros(len(KINDS))
    for b in task.eval_batches(n):
        bd = bl.Batch(*[t.to(device) for t in b])
        model(bd.x)
        nt = torch.stack([br.last_n for br in brs]).float().cpu()        # (L, B, T)
        if MUTANT == "mean_over_layers":
            nt = nt.mean(0, keepdim=True).expand_as(nt)
        valid = b.kinds >= 0
        K = brs[0].base.n_h
        for i in range(L):
            v = nt[i][valid]
            s[i] += v.sum(); s2[i] += (v >= 2).sum(); s3[i] += (v >= K).sum()
            for ki in range(len(KINDS)):
                sel = b.kinds == ki
                ks[i, ki] += nt[i][sel].sum()
        cnt += valid.sum()
        for ki in range(len(KINDS)):
            kc[ki] += (b.kinds == ki).sum()
    model.train()
    out = []
    for i in range(L):
        out.append(dict(layer=i, order=round((s[i] / cnt).item(), 4),
                        share_2plus=round((s2[i] / cnt).item(), 4), share_all=round((s3[i] / cnt).item(), 4),
                        by_kind={KINDS[k]: round((ks[i, k] / kc[k]).item(), 3) for k in range(len(KINDS)) if kc[k] > 0}))
    return out


def _force(model, gates):
    """gates: per layer a list of K 0/1 values applied to every token ('rule' mode)."""
    for br, g in zip(bg.branches(model), gates):
        br.mode = "rule"
        br.ext_vec = torch.tensor(g, dtype=torch.float32)


def _patch_rule():
    """In rule mode the branch reads self.ext of shape (B, T, K); build it from ext_vec on the fly."""
    orig = bg.GatedBranch.gates_for

    def gates_for(self, x):
        if self.mode == "rule" and getattr(self, "ext_vec", None) is not None:
            B, T, _ = x.shape
            self.ext = self.ext_vec.to(x.device).expand(B, T, -1)
        return orig(self, x)
    bg.GatedBranch.gates_for = gates_for


def _checks():
    _patch_rule()
    torch.manual_seed(0)
    task = ml.MedTask(ml._toy_dir(), eval_split="dev", eval_per_bucket=10)
    a = bl.make_args(models="delta", d=32, heads=2, head_dim=16)
    model = mg.build(task.vocab_size, a, 64)
    c = []
    _force(model, [[1, 1, 1], [1, 1, 1]])
    r = layer_use(model, task, "cpu")
    c.append(("all gates open: 3 factors in both layers, every token uses all 3",
              [x["order"] for x in r] == [3.0, 3.0] and [x["share_all"] for x in r] == [1.0, 1.0]))
    _force(model, [[1, 1, 1], [1, 0, 0]])
    r = layer_use(model, task, "cpu")
    c.append(("layer 0 open, layer 1 at one factor: orders [3, 1], shares 2+ [1, 0], kinds follow the layer",
              [x["order"] for x in r] == [3.0, 1.0] and [x["share_2plus"] for x in r] == [1.0, 0.0]
              and all(v == 1.0 for v in r[1]["by_kind"].values())))
    _force(model, [[1, 1, 0], [1, 1, 0]])
    r = layer_use(model, task, "cpu")
    c.append(("two factors everywhere: order 2, share 2+ = 1, share all 3 = 0",
              [x["order"] for x in r] == [2.0, 2.0] and [x["share_all"] for x in r] == [0.0, 0.0]))
    return c


MUTANTS = ["mean_over_layers"]


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks()
    for n, ok in base:
        print(f"  {'ok  ' if ok else 'FAIL'} {n}")
    caught = 0
    for m in MUTANTS:
        MUTANT = m
        failed = [n for n, ok in _checks() if not ok]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m} ({len(failed)} fail)")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nmed_gate_layers self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--ckpt_dir", default=os.path.join(REPO, "checkpoints", "med_gate"))
    ap.add_argument("--med_dir", default=os.path.join(REPO, "med_data", "v1"))
    ap.add_argument("--out", default=os.path.join(REPO, "results", "med_gate_layers.json"))
    ap.add_argument("--device", default=bl.DEVICE)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not selftest():
        sys.exit("self-test failed")
    task = ml.MedTask(a.med_dir, "dev", 2, None, 500)
    res = {}
    for p in sorted(glob.glob(os.path.join(a.ckpt_dir, "gate_K3_seed*.pt"))):
        model, ck = sd.load_model(p, task, a.device)
        r = layer_use(model, task, a.device)
        res[os.path.basename(p)] = r
        print(f"  {os.path.basename(p)}: " + "  ".join(
            f"layer {x['layer']}: order {x['order']:.3f} (2+ {x['share_2plus']:.3f}, all 3 {x['share_all']:.3f})" for x in r))
        for x in r:
            print(f"      layer {x['layer']} by kind {x['by_kind']}")
    with open(a.out, "w") as f:
        json.dump(res, f, indent=1)
    print(f"written: {a.out}")


if __name__ == "__main__":
    main()
