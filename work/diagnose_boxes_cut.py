"""Diagnostic, not a pre-registered run: re-score the cut0 arm of the 27 Oct
cut-and-fine-tune in float32 (the precision of every Boxes run) and float64 (what
the run actually used, because the self-test leaked torch's default dtype), and
attribute the cut's shock to the two halves of the cut.

Per parent seed, on the quick-evaluation set (500 per bucket, as every Boxes run):
  parent     learned gates
  cut0       first layer forced open, second layer's factor 2 removed (the cut model)
  open_only  first layer forced open, second layer keeps its learned gate
  cut1_only  first layer keeps its learned gate, second layer's factor 2 closed
and the per-layer fraction of non-padding tokens whose factor 2 is open under the
learned gates.

Run 29 Oct 2026 in Claude's workspace on CPU (PLAN.md, "Cut-and-fine-tune on Boxes --
result"); output results/boxes_cut_diagnostic.{json,log}. To repeat from the repo root:
  python work/diagnose_boxes_cut.py . results/boxes_cut_diagnostic.json
"""
import json, os, statistics, sys, time
REPO = sys.argv[1]
sys.path.insert(0, os.path.join(REPO, "work"))
import torch
import exp_boxes_cut as C
eg, bl, eo = C.eg, C.bl, C.eo

_orig = eg.GatedBranch.gates_for


def gates_for(self, x):
    if getattr(self, "forced", None) is not None:
        B, T, _ = x.shape
        g = self.forced.to(x.device, torch.float32).expand(B, T, -1)
        self.last_n = g.sum(-1)
        return g
    return _orig(self, x)


eg.GatedBranch.gates_for = gates_for


def set_forced(model, per_layer):
    for br, f in zip(eg.branches(model), per_layer):
        br.forced = None if f is None else torch.tensor(f, dtype=torch.float32)


def quickE(model, task):
    return eo.extrap_score(eg.evaluate(model, task, "fixed21", "cpu", n=eo.QUICK_N)[0])


@torch.no_grad()
def usage(model, task):
    """Per layer: fraction of non-padding tokens with factor 2 open (learned gates)."""
    set_forced(model, [None, None])
    model.eval()
    on = [0.0, 0.0]; tot = 0.0
    for b in task.eval_batches(eo.QUICK_N):
        model(b.x)
        valid = b.kinds >= 0
        for i, br in enumerate(eg.branches(model)):
            on[i] += (br.last_n[valid] >= 2).float().sum().item()
        tot += valid.sum().item()
    model.train()
    return [o / tot for o in on]


def main():
    a = bl.make_args(models="delta", batch_size=64, boxes_dir=os.path.join(REPO, "boxes_data"), device="cpu", quick_n=eo.QUICK_N)
    t0 = time.time()
    task = bl.BoxesTask(a.boxes_dir, None, a.max_train_ops, a.train_n, a.eval_per_bucket)
    print(f"task loaded {time.time() - t0:.0f}s", flush=True)
    run = json.load(open(os.path.join(REPO, "results", "boxes_cut.json")))["runs"]
    out = {}
    for s in C.PARENT_SEEDS:
        rec = {"run_parent_quick_E": run[f"boxes_cut|cut0|seed{s}"]["parent_quick_E"],
               "run_cut0_E": run[f"boxes_cut|cut0|seed{s}"]["late_E"]}
        path = os.path.join(REPO, "checkpoints", "boxes_gate", f"learned_g0.003_seed{s}.pt")
        for dt in (torch.float32, torch.float64):
            torch.set_default_dtype(dt)
            parent, ck = C.load_parent(path, task.vocab_size, a)
            cut = C.make_cut(parent, task.vocab_size, a, ck["d_ff"])
            name = str(dt).split(".")[-1]
            set_forced(parent, [None, None]); rec[f"parent_{name}"] = quickE(parent, task)
            rec[f"cut0_{name}"] = quickE(cut, task)
            if dt == torch.float32:
                rec["usage_factor2_by_layer"] = usage(parent, task)
                set_forced(parent, [(1, 1), None]); rec["open_only_float32"] = quickE(parent, task)
                set_forced(parent, [None, (1, 0)]); rec["cut1_only_float32"] = quickE(parent, task)
                set_forced(parent, [(1, 1), (1, 0)]); rec["forced_both_float32"] = quickE(parent, task)
            torch.set_default_dtype(torch.float32)
        out[s] = rec
        print(s, json.dumps({k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in rec.items()}), flush=True)
    json.dump(out, open(sys.argv[2], "w"), indent=1)


if __name__ == "__main__":
    main()
