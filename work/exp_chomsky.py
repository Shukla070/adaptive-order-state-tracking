"""Chomsky-hierarchy benchmark: DeltaNet and DeltaProduct on parity and modular arithmetic, under the protocol of
DeltaProduct's Appendix C.2, so our rows can sit in its published table. Fixed orders only; the gate comes after the
fixed-order results, in its own registration.

Protocol (DeltaProduct, NeurIPS 2025, Appendix C.2, quoted 12 December 2026):
  3 layers; 1 head of dimension 128 (modular arithmetic with brackets: 12 heads of 32); causal depthwise
  convolution of width 4 after the q/k/v projections; eigenvalues in [-1, 1]; no forget gate.
  AdamW, learning rate 5e-4, warm-up over the first 10% of steps, cosine annealing to 1e-6; batch 1024;
  weight decay 0.1; gradient clipping at norm 1.0 for modular arithmetic only.
  20k steps for parity, 100k for modular arithmetic. Train lengths 3-40, test lengths 40-256.
  Three runs per model, the best reported. Scaled accuracy: 0 = chance, 1 = perfect.
Not stated there, chosen here: precision (bfloat16 autocast over float32 weights, as Grazzi et al. ran); the MLP
and normalisation are flash-linear-attention's defaults (the code the DeltaProduct authors used); test set 8,192
examples (Grazzi et al.'s count); cycle navigation and even pairs at 20k steps without clipping.
We additionally report the median over runs and k/n runs solved (scaled accuracy >= 0.9), because a best-of-three
score hides failures.

Model variants (13 December; PLAN "Chomsky parity — review of our setup"):
  as_run   what ran on 12-13 Dec: fla's default output gate (use_gate=True) and our fork's trainable beta bias.
  authors  as the DeltaProduct authors' own training script builds the model: use_gate=False, and the beta bias held
           at 0 and kept out of the optimiser (upstream has no such parameter). The default from 13 December.
Models are saved by default to checkpoints/chomsky/<variant>/ (git-ignored); --reeval scores saved models again on the
test set three ways: bf16 with the chunk kernel (as trained), bf16 with fla's recurrent kernel (float32 state), and
float32 throughout with the recurrent kernel (the chunk kernel refuses float32).

Models: dp1 (DeltaProduct with one factor = DeltaNet [-1,1]), dp2, dp3, dp4, built from the flash-linear-attention
DeltaProduct in this repository (use_forget_gate=False, allow_neg_eigval=True, num_householder=n).

    python work/exp_chomsky.py --selftest                          # CPU, a tiny stand-in model
    python work/exp_chomsky.py --smoke                             # GPU: time per step for every task x model
    python -u work/exp_chomsky.py --task parity --models dp1,dp2,dp3,dp4 --seeds 1,2,3 \
        --out results/chomsky_parity.json > results/chomsky_parity.log 2>&1
    python -u work/exp_chomsky.py --task parity --models dp1 --variant authors \
        --out results/chomsky_parity_authors.json > results/chomsky_parity_authors.log 2>&1
    python work/exp_chomsky.py --reeval checkpoints/chomsky/authors --out results/chomsky_reeval.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import chomsky_tasks as C          # noqa: E402

import torch                       # noqa: E402
import torch.nn as nn              # noqa: E402
import torch.nn.functional as F    # noqa: E402

MUTANT = None                      # set only by the self-test
LR, MIN_LR, WARM_FRAC, WD, BATCH = 5e-4, 1e-6, 0.10, 0.1, 1024   # the "c2" setting; see SETTINGS
STEPS = {"parity": 20_000, "mod_arith": 100_000, "mod_arith_brackets": 100_000, "cycle_nav": 20_000, "even_pairs": 20_000}
CLIP = {"mod_arith": 1.0, "mod_arith_brackets": 1.0}
SHAPE = {"mod_arith_brackets": (12, 32)}           # (heads, head dim); otherwise DEFAULT_SHAPE
DEFAULT_SHAPE = (1, 128)
N_LAYERS, CONV = 3, 4
SETTING = "c2"
# Training settings. "c2": DeltaProduct Appendix C.2 (the registered protocol). "grazzi_repo": the DeltaNet [-1,1]
# parity configuration shipped in Grazzi et al.'s repository (xlstm/experiments/parity_delta_net_2.yaml): 2 layers,
# d_model 128 with 4 heads, batch 256, learning rate 1e-3 with 2 000 warm-up steps and cosine decay to 1e-3 of it,
# weight decay 0, 20 000 steps, bf16 autocast over float32 weights. Its warm-up (10% of 20 000) and floor (1e-6) equal
# ours, so only the values below change. Parity only.
SETTINGS = {"c2": {"lr": 5e-4, "wd": 0.1, "batch": 1024, "layers": 3, "shape": (1, 128)},
            "grazzi_repo": {"lr": 1e-3, "wd": 0.0, "batch": 256, "layers": 2, "shape": (4, 32), "task": "parity"},
            # their xlstm/experiments/mod_arithmetic_delta_net_2.yaml: lr 1e-3, 10 000 warm-up steps of 100 000 (10%),
            # cosine to 1e-6, weight decay 0.1, NO gradient clipping, batch 256, 2 layers, 4 heads of 32
            "grazzi_repo_mod": {"lr": 1e-3, "wd": 0.1, "batch": 256, "layers": 2, "shape": (4, 32), "task": "mod_arith",
                                "no_clip": True},
            # H2 (PLAN "Cost of order beyond the demand", 16 Dec): Grazzi et al.'s repository has no configuration for
            # even pairs or cycle navigation, so they run at its parity configuration, labelled as such. Parity itself
            # stays under grazzi_repo, so H2's parity arm appends to protocol v2's runs.
            "grazzi_parity_cfg": {"lr": 1e-3, "wd": 0.0, "batch": 256, "layers": 2, "shape": (4, 32),
                                  "task": ("even_pairs", "cycle_nav")}}
ANSWER_TASKS = {"parity", "mod_arith", "even_pairs", "cycle_nav"}     # tasks --answer grazzi / at_last is defined for


def arg_error(setting, tasks, answer, steps):
    """Why a combination of options is refused, or None. Kept apart from main so the self-test can check it."""
    want = SETTINGS[setting].get("task")
    if want and MUTANT != "guard_open":
        allowed = (want,) if isinstance(want, str) else tuple(want)
        if not set(tasks) <= set(allowed) or steps:
            return f"setting {setting} is defined for {', '.join(allowed)} only, at their own step counts"
    if answer != "ours" and not set(tasks) <= ANSWER_TASKS:
        return "--answer grazzi / at_last is defined for parity, modular arithmetic, even pairs and cycle navigation only"
    return None
NO_CLIP = False


def apply_setting(name):
    global LR, WD, BATCH, N_LAYERS, DEFAULT_SHAPE, SETTING, NO_CLIP
    if MUTANT == "setting_ignored":
        return
    s = SETTINGS[name]
    LR, WD, BATCH, N_LAYERS, DEFAULT_SHAPE, SETTING = s["lr"], s["wd"], s["batch"], s["layers"], s["shape"], name
    NO_CLIP = s.get("no_clip", False) and MUTANT != "clip_kept"


def run_args():
    """What main passes to train_one: the current setting's batch and learning rate (defaults are bound at import)."""
    return {"batch": BATCH, "lr": LR}


def run_kwargs(a):
    """Everything main passes to train_one besides task, factors, seed, steps and device. One place, so the self-test can
    check that every option reaches the run (on 14 Dec --backend did not, and swap test C1 failed)."""
    kw = {"workers": a.workers, "variant": a.variant, "backend": a.backend,
          "backward_in_autocast": a.backward_in_autocast, **run_args()}
    if MUTANT == "backend_dropped":
        kw.pop("backend")
    return kw
N_TEST, N_VAL = 8192, 2048
SOLVED = 0.9
SEED_TEST, SEED_VAL = 20_000, 10_000
VARIANTS = {"as_run": {"use_gate": True, "train_beta_bias": True},
            "authors": {"use_gate": False, "train_beta_bias": False}}


# ----------------------------------------------------------------------------- data

ANSWER = "ours"   # --answer grazzi: the answer slot is a PAD token read one step after the last symbol, the target is a
                  # symbol token, and the loss and argmax run over every output, not only the answer classes.
                  # --answer at_last: as grazzi, but read at the last symbol itself (for modular arithmetic, at '='),
                  # which is where Grazzi et al.'s data read it: their targets are shifted by one (shift=1), so the
                  # answer is predicted from the token before their PAD slot (16 Dec; grazzi kept for provenance).


def answer_offset(task):
    """Token id of answer class 0 under --answer grazzi / at_last. Parity, even pairs and modular arithmetic answer with
    their own symbol tokens (class c -> the task's c-th symbol), as Grazzi et al.'s data do. Cycle navigation answers
    with five position tokens placed after the vocabulary, as their cycle_navigation.py does (tokens 4-8 there): its
    three symbols are moves, so class c + 2 would be a move or no token at all."""
    if task == "cycle_nav" and MUTANT != "cycle_on_symbols":
        return C.vocab_size(task)
    return 2


def convention(xs, ys, task):
    """Apply --answer to a batch built by chomsky_tasks (which ends every example in QUERY, answer = class index)."""
    if ANSWER == "ours" or MUTANT == "convention_ignored":
        return xs, ys
    k = answer_offset(task)
    if ANSWER == "at_last" and MUTANT != "slot_kept":
        return [x[:-1] for x in xs], [y + k for y in ys]          # no slot: read at the last symbol
    return [x[:-1] + [C.PAD] for x in xs], [y + k for y in ys]     # class c -> its answer token


def answer_logits(logits, q, task):
    if ANSWER in ("grazzi", "at_last") and MUTANT != "convention_ignored":
        return logits[torch.arange(logits.shape[0], device=logits.device), q]     # every output
    return class_logits(logits, q, C.N_CLASSES[task])


PAD_TO = 0   # --pad_to: right-pad every batch to at least this many tokens (Grazzi et al. pad to 256); 0 = longest


def collate(xs, device="cpu"):
    """Right-pad with PAD. -> (ids (B, T) long, query index (B,) long)."""
    T = max(max(len(x) for x in xs), 0 if MUTANT == "pad_ignored" else PAD_TO)
    ids = torch.full((len(xs), T), C.PAD, dtype=torch.long)
    for i, x in enumerate(xs):
        ids[i, :len(x)] = torch.tensor(x)
    q = torch.tensor([len(x) - 1 for x in xs])
    if MUTANT == "gather_wrong":
        q = (q - 1).clamp(min=0)
    return ids.to(device), q.to(device)


def worker_seed(seed, worker):
    return seed * 1000 + (0 if MUTANT == "same_worker_seed" else worker)


class Stream(torch.utils.data.IterableDataset):
    """Endless training batches; each DataLoader worker draws from its own seeded generator."""

    def __init__(self, task, seed, batch, lo, hi):
        super().__init__()
        self.task, self.seed, self.batch, self.lo, self.hi = task, seed, batch, lo, hi

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = random.Random(worker_seed(self.seed, info.id if info else 0))
        while True:
            xs, ys, _ = C.batch(self.task, rng, self.batch, self.lo, self.hi)
            xs, ys = convention(xs, ys, self.task)
            ids, q = collate(xs)
            yield ids, q, torch.tensor(ys)


def fixed_set(task, seed, n, lo, hi):
    rng = random.Random(seed)
    return convention(*C.batch(task, rng, n, lo, hi)[:2], task)


def eval_lengths():
    return C.TRAIN_LENGTHS if MUTANT == "eval_short" else C.TEST_LENGTHS


# ----------------------------------------------------------------------------- model

class Tiny(nn.Module):
    """CPU stand-in for the self-test: an embedding, a GRU and a head."""

    def __init__(self, vocab, d=32):
        super().__init__()
        self.emb, self.rnn, self.head = nn.Embedding(vocab, d), nn.GRU(d, d, batch_first=True), nn.Linear(d, vocab)

    def forward(self, ids):
        return self.head(self.rnn(self.emb(ids))[0])


class FlaWrap(nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, ids):
        return self.m(input_ids=ids).logits


def out_size(task):
    """The head needs at least as many outputs as answer classes; classes are read from the first outputs. Under
    --answer grazzi / at_last, cycle navigation adds its five answer tokens after the vocabulary."""
    if ANSWER != "ours" and task == "cycle_nav":
        return C.vocab_size(task) + C.N_CLASSES[task]
    return max(C.vocab_size(task), C.N_CLASSES[task])


def parse_model(name):
    """'dp4' -> 4 (every layer); 'dp2-1' -> (2, 1), factors per layer from the first (17 Dec, per-layer shapes)."""
    body = name[2:]
    return tuple(int(k) for k in body.split("-")) if "-" in body else int(body)


def model_name(n_h):
    return f"dp{n_h}" if isinstance(n_h, int) else "dp" + "-".join(str(k) for k in n_h)


def layer_orders(m):
    return [mod.num_householder for mod in m.modules() if hasattr(mod, "num_householder") and hasattr(mod, "use_gate")]


def variant_report(m):
    """-> (number of DeltaProduct layers, layers with an output gate, layers whose beta bias trains or is non-zero)."""
    layers = [mod for mod in m.modules() if hasattr(mod, "num_householder") and hasattr(mod, "use_gate")]
    gated = sum(bool(mod.use_gate) for mod in layers)
    bias_live = sum(1 for mod in layers if hasattr(mod, "beta_bias")
                    and (mod.beta_bias.requires_grad or bool(mod.beta_bias.detach().abs().sum() > 0)))
    return len(layers), gated, bias_live


def build(task, n_h, device, backend="fla", seed=0, variant="authors"):
    torch.manual_seed(seed)
    V = out_size(task)
    if backend == "tiny":
        return Tiny(V).to(device), {"params": sum(p.numel() for p in Tiny(V).parameters())}
    if backend == "grazzi_deltanet":
        return build_grazzi_deltanet(V, device)
    from fla.models import GatedDeltaProductConfig
    from fla.models.gated_deltaproduct import GatedDeltaProductForCausalLM
    want = VARIANTS[variant]
    orders = tuple(n_h) if isinstance(n_h, (tuple, list)) else (n_h,) * N_LAYERS
    if len(orders) != N_LAYERS:
        raise SystemExit(f"shape {orders} has {len(orders)} layers; this setting builds {N_LAYERS}")
    n_h = orders[0]
    H, dh = SHAPE.get(task, DEFAULT_SHAPE)
    use_gate = want["use_gate"] or MUTANT == "gate_kept"
    cfg = GatedDeltaProductConfig(hidden_size=H * dh, num_hidden_layers=N_LAYERS, num_heads=H, head_dim=dh, expand_v=1,
                                  vocab_size=V, allow_neg_eigval=True, num_householder=n_h, use_forget_gate=False,
                                  use_short_conv=True, conv_size=CONV, fuse_cross_entropy=False,
                                  max_position_embeddings=512, use_gate=use_gate)
    m = GatedDeltaProductForCausalLM(cfg).to(device)          # float32 weights; autocast at run time
    if MUTANT != "shape_ignored":
        import copy
        for i, k in enumerate(orders):                         # per-layer shapes: rebuild the blocks that differ
            if k != cfg.num_householder:
                ci = copy.deepcopy(cfg)
                ci.num_householder = k
                blk = type(m.model.layers[i])(ci, i)
                # The layer sets its own starting weights and marks its modules; the library then leaves those alone. Until
                # 26 Dec the rebuilt block ignored the marks, so its convolutions started at 0.02 instead of about 0.29
                # (test S1's [2,1] and [1,2], second layer).
                for mod in reversed(list(blk.modules())):        # children first, as Module.apply
                    if MUTANT == "block_reinit" or not getattr(mod, "_is_hf_initialized", False):
                        m._init_weights(mod)
                m.model.layers[i] = blk.to(device)
    if not want["train_beta_bias"] and MUTANT != "bias_trainable":
        for mod in m.modules():
            if hasattr(mod, "beta_bias"):
                with torch.no_grad():
                    mod.beta_bias.zero_()
                mod.beta_bias.requires_grad_(False)
    if not (cfg.allow_neg_eigval and cfg.num_householder == n_h and not cfg.use_forget_gate):
        raise SystemExit("the model was not built as DeltaProduct [-1,1] with the requested factors")
    if MUTANT is None and layer_orders(m) != list(orders):
        raise RuntimeError(f"built factors per layer {layer_orders(m)}, asked {list(orders)}")
    n_layers, gated, bias_live = variant_report(m)
    if MUTANT is None and (n_layers != N_LAYERS or gated != (N_LAYERS if want["use_gate"] else 0)
                           or (not want["train_beta_bias"] and bias_live)):
        raise RuntimeError(f"variant {variant} not built as asked: {n_layers} layers, {gated} gated, {bias_live} live biases")
    return FlaWrap(m), {"params": sum(p.numel() for p in m.parameters() if p.requires_grad), "hidden": H * dh,
                        "heads": H, "head_dim": dh, "variant": variant}


def build_grazzi_deltanet(V, device):
    """Grazzi et al.'s DeltaNet [-1,1], configured exactly as their experiments/main.py does (DeltaNetConfig() defaults,
    then hidden size, sigmoid_scale 2.0, layers, heads, vocabulary, short convolution). Needs THEIR copy of fla (in
    ~/venvs/grazzi); refuses ours. Used only by the swap test (PLAN "Swap test C")."""
    import inspect
    from fla.models import DeltaNetConfig, DeltaNetForCausalLM
    if "sigmoid_scale" not in inspect.signature(DeltaNetConfig.__init__).parameters:
        raise RuntimeError("backend grazzi_deltanet needs Grazzi et al.'s fla copy (their environment), not ours")
    H, dh = DEFAULT_SHAPE
    cfg = DeltaNetConfig()
    cfg.hidden_size, cfg.sigmoid_scale, cfg.num_hidden_layers = H * dh, 2.0, N_LAYERS
    cfg.num_heads, cfg.vocab_size, cfg.use_short_conv = H, V, True
    m = DeltaNetForCausalLM(cfg).to(device)
    layers = [mod for mod in m.modules() if hasattr(mod, "sigmoid_scale") and hasattr(mod, "b_proj")]
    if len(layers) != N_LAYERS or any(l.sigmoid_scale != 2.0 or l.num_heads != H for l in layers):
        raise RuntimeError(f"their DeltaNet not built as asked: {len(layers)} layers")
    return FlaWrap(m), {"params": sum(p.numel() for p in m.parameters()), "hidden": H * dh, "heads": H,
                        "head_dim": dh, "variant": "grazzi_deltanet"}


def trainable(model):
    return [p for p in model.parameters() if p.requires_grad]


def class_logits(logits, q, n_classes):
    """Logits at each example's QUERY position, restricted to the answer classes."""
    at = logits[torch.arange(logits.shape[0], device=logits.device), q]
    return at if MUTANT == "argmax_full" else at[:, :n_classes]


# ----------------------------------------------------------------------------- schedule, evaluation, aggregation

def lr_factor(step, total):
    """Linear warm-up over the first 10% of steps, then cosine from LR down to MIN_LR."""
    warm = max(1, int(WARM_FRAC * total))
    if step < warm and MUTANT != "no_warmup":
        return (step + 1) / warm
    t = min(1.0, max(0.0, (step - warm) / max(1, total - warm)))
    return (MIN_LR + 0.5 * (LR - MIN_LR) * (1 + math.cos(math.pi * t))) / LR


def clip_for(task):
    if NO_CLIP:
        return None
    return 1.0 if MUTANT == "clip_all" else CLIP.get(task)


@torch.no_grad()
def accuracy(model, task, xs, ys, device, batch=256, autocast=False):
    model.eval()
    right = 0
    for i in range(0, len(xs), batch):
        ids, q = collate(xs[i:i + batch], device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            lg = model(ids)
        right += int((answer_logits(lg.float(), q, task).argmax(-1).cpu() == torch.tensor(ys[i:i + batch])).sum())
    model.train()
    return right / len(xs)


def aggregate(scores):
    """Scaled accuracies of the runs of one model -> best (as published), median, k/n solved, sorted list."""
    s = sorted(scores)
    return {"best": s[-1], "median": statistics.median(s), "solved": sum(x >= SOLVED for x in s), "n": len(s), "sorted": s}


# ----------------------------------------------------------------------------- training

def train_one(task, n_h, seed, steps, device, backend="fla", workers=4, eval_every=2000, batch=BATCH, log=print,
              save_path=None, lr=LR, variant="authors", backward_in_autocast=False):
    """lr other than LR is for the CPU self-test's stand-in model only; every real run uses the protocol's LR."""
    model, info = build(task, n_h, device, backend, seed, variant)
    opt = torch.optim.AdamW(trainable(model), lr=lr, weight_decay=WD)
    info = {**info, "setting": SETTING, "batch": batch, "lr": lr, "weight_decay": WD, "layers": N_LAYERS,
            "backend": backend, "pad_to": PAD_TO, "backward_in_autocast": backward_in_autocast, "answer": ANSWER}
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: lr_factor(s, steps))
    amp = backend in ("fla", "grazzi_deltanet")
    loader = torch.utils.data.DataLoader(Stream(task, seed, batch, *C.TRAIN_LENGTHS), batch_size=None,
                                         num_workers=workers, persistent_workers=workers > 0,
                                         prefetch_factor=4 if workers > 0 else None)
    val = fixed_set(task, SEED_VAL, N_VAL, *eval_lengths())
    clip = clip_for(task)
    curve, t_data, t0 = [], 0.0, time.perf_counter()
    it = iter(loader)
    for step in range(steps):
        td = time.perf_counter()
        ids, q, y = next(it)
        ids, q, y = ids.to(device, non_blocking=True), q.to(device), y.to(device)
        t_data += time.perf_counter() - td
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            lg = model(ids)
        loss = F.cross_entropy(answer_logits(lg.float(), q, task), y)
        if not torch.isfinite(loss):
            raise SystemExit(f"{task} dp{n_h} seed {seed}: loss is {loss.item()} at step {step}")
        opt.zero_grad(set_to_none=True)
        if backward_in_autocast:     # as Grazzi et al.'s main.py; their fused MLP's backward needs it
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
                loss.backward()
        else:
            loss.backward()
        if clip:
            nn.utils.clip_grad_norm_(trainable(model), clip)
        opt.step()
        sched.step()
        if (step + 1) % eval_every == 0 or step + 1 == steps:
            a = accuracy(model, task, *val, device, autocast=amp)
            curve.append((step + 1, round(loss.item(), 4), round(C.scaled_accuracy(a, task), 4)))
            el = time.perf_counter() - t0
            log(f"    {task} {model_name(n_h)} seed {seed} step {step + 1:>6}  loss {loss.item():.4f}  val scaled {curve[-1][2]:.3f}  "
                f"{1000 * el / (step + 1):.0f} ms/step (data {1000 * t_data / (step + 1):.0f})")
    test = fixed_set(task, SEED_TEST, N_TEST, *eval_lengths())
    indist = fixed_set(task, SEED_TEST + 1, N_VAL, *C.TRAIN_LENGTHS)
    a_test, a_in = accuracy(model, task, *test, device, autocast=amp), accuracy(model, task, *indist, device, autocast=amp)
    row = {"task": task, "model": model_name(n_h), "n_h": n_h if isinstance(n_h, int) else list(n_h), "seed": seed, "steps": steps, **info,
           "test_acc": a_test, "test_scaled": C.scaled_accuracy(a_test, task),
           "indist_acc": a_in, "indist_scaled": C.scaled_accuracy(a_in, task), "curve": curve,
           "minutes": (time.perf_counter() - t0) / 60, "data_fraction": t_data / max(1e-9, time.perf_counter() - t0)}
    if save_path:
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        torch.save({"state_dict": model.state_dict(), "row": row}, save_path)
    del loader, it
    return row


# ----------------------------------------------------------------------------- smoke (GPU): time per step

def smoke(tasks, models, device, steps=60, warm=10, workers=4, backward_in_autocast=False):
    out = []
    for task in tasks:
        for name in models:
            n_h = parse_model(name)
            model, info = build(task, n_h, device, "fla", 0)
            opt = torch.optim.AdamW(trainable(model), lr=LR, weight_decay=WD)
            loader = iter(torch.utils.data.DataLoader(Stream(task, 0, BATCH, *C.TRAIN_LENGTHS), batch_size=None,
                                                      num_workers=workers, prefetch_factor=4 if workers else None))
            torch.cuda.reset_peak_memory_stats()
            t_data = t_all = 0.0
            for s in range(warm + steps):
                td = time.perf_counter()
                ids, q, y = next(loader)
                ids, q, y = ids.to(device), q.to(device), y.to(device)
                torch.cuda.synchronize()
                d = time.perf_counter() - td
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(ids)
                loss = F.cross_entropy(answer_logits(lg.float(), q, task), y)
                opt.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=backward_in_autocast):
                    loss.backward()
                if CLIP.get(task):
                    nn.utils.clip_grad_norm_(trainable(model), CLIP[task])
                opt.step()
                torch.cuda.synchronize()
                if s >= warm:
                    t_all += time.perf_counter() - td
                    t_data += d
            ms = 1000 * t_all / steps
            test = fixed_set(task, SEED_TEST, 1024, *C.TEST_LENGTHS)
            accuracy(model, task, test[0][:256], test[1][:256], device, autocast=True)   # warm-up: compile kernels first
            t0 = time.perf_counter()
            accuracy(model, task, *test, device, autocast=True)
            ev = (time.perf_counter() - t0) * N_TEST / 1024
            hours = (ms * STEPS[task] / 1000 + ev * (STEPS[task] // 2000 + 1) * N_VAL / N_TEST) / 3600
            row = {"task": task, "model": name, **info, "ms_per_step": ms, "data_ms_per_step": 1000 * t_data / steps,
                   "peak_mem_gb": torch.cuda.max_memory_allocated() / 1e9, "loss": loss.item(),
                   "hours_per_run": hours, "steps_per_run": STEPS[task]}
            out.append(row)
            print(f"  {task:<19} {name}  {info['params']:>9,} params  {ms:6.1f} ms/step (data {row['data_ms_per_step']:.1f})  "
                  f"peak {row['peak_mem_gb']:.2f} GB  -> {hours:5.2f} h per run of {STEPS[task]:,} steps", flush=True)
            del model, opt, loader
            torch.cuda.empty_cache()
    return out


# ----------------------------------------------------------------------------- self-test (CPU)

def _checks():
    c = []
    xs = [[2, 3, 1], [2, 1], [3, 2, 3, 2, 1]]
    ids, q = collate(xs)
    c.append(("collate right-pads with PAD and points at each example's QUERY",
              ids.shape == (3, 5) and all(ids[i, int(q[i])] == C.QUERY for i in range(3)) and int(ids[1, 2]) == C.PAD))
    torch.manual_seed(0)
    m = Tiny(out_size("parity"))
    lg = m(ids)
    single = torch.stack([m(torch.tensor([x]))[0, -1] for x in xs])
    c.append(("the logits read at QUERY equal those of each example run alone (padding after QUERY changes nothing)",
              torch.allclose(lg[torch.arange(3), q], single, atol=1e-5)))
    big = torch.zeros(2, 4, 7)
    big[:, -1, 6] = 9.0                                     # a non-class output wins over everything
    big[:, -1, 1] = 1.0
    picked = class_logits(big, torch.tensor([3, 3]), 2).argmax(-1)
    c.append(("answers are read from the class outputs only", picked.tolist() == [1, 1]))
    T = 1000
    f = [lr_factor(s, T) for s in range(T)]
    c.append((f"learning rate: warm-up over the first 10% to {LR}, cosine down to {MIN_LR} (start {f[0]:.3f}, "
              f"step 100 {f[100]:.3f}, end {f[-1] * LR:.2e})",
              abs(f[0] - 0.01) < 1e-9 and abs(f[99] - 1.0) < 1e-9 and all(a >= b for a, b in zip(f[100:], f[101:]))
              and abs(f[-1] * LR - MIN_LR) < 2e-6))
    c.append(("gradient clipping for modular arithmetic only",
              clip_for("mod_arith") == 1.0 and clip_for("mod_arith_brackets") == 1.0 and clip_for("parity") is None))
    s0, s1 = Stream("parity", 7, 4, 3, 40), Stream("parity", 7, 4, 3, 40)
    r = [random.Random(worker_seed(7, w)).random() for w in range(4)]
    a, b = next(iter(s0)), next(iter(s1))
    c.append(("each data worker draws its own stream, and the same seed repeats the same batches",
              len(set(r)) == 4 and torch.equal(a[0], b[0])))
    xs_t, _ = fixed_set("parity", SEED_TEST, 300, *eval_lengths())
    xs_v, _ = fixed_set("parity", SEED_VAL, 300, *eval_lengths())
    lens = [len(x) for x in xs_t]
    c.append((f"test examples have the test lengths ({min(lens)}-{max(lens)}) and differ from validation",
              min(lens) >= C.TEST_LENGTHS[0] and max(lens) <= C.TEST_LENGTHS[1] and xs_t[:20] != xs_v[:20]))
    g = aggregate([0.31, 0.95, 0.92])
    c.append(("aggregation: best as published, plus median and runs solved",
              g["best"] == 0.95 and g["median"] == 0.92 and g["solved"] == 2 and g["sorted"] == [0.31, 0.92, 0.95]))
    try:
        ma, _ = build("parity", 2, "cpu", "fla", 0, "authors")
        mr, _ = build("parity", 2, "cpu", "fla", 0, "as_run")
        ra, rr = variant_report(ma), variant_report(mr)
        n_opt = sum(p.numel() for p in trainable(ma))
        n_all = sum(p.numel() for p in ma.parameters())
        frozen = sum(p.numel() for p in ma.parameters() if not p.requires_grad)
        c.append((f"variant authors: {ra[0]} layers, {ra[1]} with an output gate, {ra[2]} live beta biases, "
                  f"{frozen} weights outside the optimiser; as_run: {rr[1]} gated, {rr[2]} live biases",
                  ra == (N_LAYERS, 0, 0) and rr[0] == N_LAYERS and rr[1] == N_LAYERS and frozen == N_LAYERS * 2 * 1
                  and n_opt == n_all - frozen))
    except ImportError as e:
        c.append((f"variant check needs flash-linear-attention ({e})", False))
    try:
        import fla.layers.gated_deltaproduct as L
        from fla.ops.delta_rule import fused_recurrent_delta_rule
        before = L.chunk_delta_rule
        with recurrence("recurrent"):
            inside = L.chunk_delta_rule
        with recurrence("chunk"):
            kept = L.chunk_delta_rule
        c.append(("evaluation can swap the layer's recurrence for the float32-state recurrent kernel, and restores it",
                  inside is fused_recurrent_delta_rule and kept is before and L.chunk_delta_rule is before))
    except ImportError as e:
        c.append((f"kernel swap check needs flash-linear-attention ({e})", False))
    lines = []
    row = train_one("even_pairs", 1, 1, 400, "cpu", backend="tiny", workers=0, eval_every=400, batch=64, log=lines.append,
                    lr=1e-2)
    c.append((f"end to end on CPU with a stand-in model (learning rate 1e-2): even pairs learned in 400 steps (in-distribution scaled "
              f"{row['indist_scaled']:.2f}), one evaluation logged, test scored on {N_TEST:,} examples",
              row["indist_scaled"] > 0.8 and len(row["curve"]) == 1 and len(lines) == 1))
    import types
    fake = types.SimpleNamespace(workers=3, variant="authors", backend="grazzi_deltanet", backward_in_autocast=True)
    kw = run_kwargs(fake)
    tp = inspect_params(train_one)
    c.append((f"every run option reaches train_one: {sorted(kw)}",
              kw.get("backend") == "grazzi_deltanet" and kw.get("variant") == "authors" and kw.get("workers") == 3
              and kw.get("backward_in_autocast") is True
              and {"batch", "lr"} <= set(kw) and set(kw) <= tp))
    global ANSWER
    old_a = ANSWER
    try:
        ANSWER = "grazzi"
        xs_g, ys_g = fixed_set("parity", 5, 64, *C.TRAIN_LENGTHS)
        lg = torch.randn(len(xs_g), 50, out_size("parity"))
        al = answer_logits(lg, torch.tensor([len(x) - 1 for x in xs_g]), "parity")
        ANSWER = "ours"
        xs_o, ys_o = fixed_set("parity", 5, 64, *C.TRAIN_LENGTHS)
    finally:
        ANSWER = old_a
    c.append(("--answer grazzi: the answer slot is PAD, targets are symbol tokens (class + 2), loss over every output",
              all(x[-1] == C.PAD for x in xs_g) and all(x[-1] == C.QUERY for x in xs_o)
              and [y + 2 for y in ys_o] == ys_g and al.shape[1] == out_size("parity")
              and all(xg[:-1] == xo[:-1] for xg, xo in zip(xs_g, xs_o))))
    try:
        apply_setting("grazzi_repo_mod")
        got = (run_args(), WD, N_LAYERS, DEFAULT_SHAPE, clip_for("mod_arith"))
        ANSWER = "grazzi"
        xm, ym = fixed_set("mod_arith", 7, 200, *C.TRAIN_LENGTHS)
        inv = {v: k for k, v in C.vocab("mod_arith").items()}
    finally:
        SETTINGS_RESET()
        ANSWER = old_a
    c.append((f"setting grazzi_repo_mod: {got[0]}, weight decay {got[1]}, {got[2]} layers, clipping {got[4]}; under "
              f"--answer grazzi a modular-arithmetic target is the number token itself, after '=' and a PAD slot",
              got == ({"batch": 256, "lr": 1e-3}, 0.1, 2, (4, 32), None) and clip_for("mod_arith") == 1.0
              and all(x[-1] == C.PAD and inv[x[-2]] == "=" for x in xm)
              and all(inv[y] in {str(n) for n in range(C.MOD)} for y in ym)))
    try:
        ANSWER = "grazzi"
        xg, yg = fixed_set("mod_arith", 9, 100, *C.TRAIN_LENGTHS)
        pg = fixed_set("parity", 9, 100, *C.TRAIN_LENGTHS)
        ANSWER = "at_last"
        xl, yl = fixed_set("mod_arith", 9, 100, *C.TRAIN_LENGTHS)
        pl = fixed_set("parity", 9, 100, *C.TRAIN_LENGTHS)
        ids_l, q_l = collate(xl)
        lg = torch.randn(len(xl), ids_l.shape[1], out_size("mod_arith"))
        al = answer_logits(lg, q_l, "mod_arith")
    finally:
        ANSWER = old_a
    sym = {v: k for k, v in C.vocab("parity").items()}
    c.append(("--answer at_last: read at the last symbol ('=' for modular arithmetic, the last bit for parity), no PAD "
              "slot; same examples and targets as grazzi, one token shorter",
              all(a == b[:-1] for a, b in zip(xl, xg)) and yl == yg and pl[1] == pg[1]
              and all(inv[x[-1]] == "=" for x in xl) and all(sym[x[-1]] in ("a", "b") for x in pl[0])
              and q_l.tolist() == [len(x) - 1 for x in xl] and al.shape[1] == out_size("mod_arith")
              and torch.equal(al, lg[torch.arange(len(xl)), q_l])))
    try:
        ANSWER = "at_last"
        ev, ey = fixed_set("even_pairs", 11, 200, *C.TRAIN_LENGTHS)
        cv, cy = fixed_set("cycle_nav", 11, 200, *C.TRAIN_LENGTHS)
        o_cyc = out_size("cycle_nav")
        ANSWER = "ours"
        ev_o, ey_o = fixed_set("even_pairs", 11, 200, *C.TRAIN_LENGTHS)
        cv_o, cy_o = fixed_set("cycle_nav", 11, 200, *C.TRAIN_LENGTHS)
        o_cyc_ours = out_size("cycle_nav")
    finally:
        ANSWER = old_a
    vc = C.vocab_size("cycle_nav")
    c.append((f"H2 conventions: even pairs answers with its symbol tokens; cycle navigation with {o_cyc - vc} position "
              f"tokens after its {vc}-token vocabulary (outputs {o_cyc}), never seen as input; read at the last symbol",
              ey == [y + 2 for y in ey_o] and all(x[-1] in (2, 3) for x in ev)
              and all(a == b[:-1] for a, b in zip(ev, ev_o)) and all(a == b[:-1] for a, b in zip(cv, cv_o))
              and cy == [y + vc for y in cy_o] and all(vc <= y < o_cyc for y in cy)
              and all(t < vc for x in cv for t in x)
              and o_cyc == vc + C.N_CLASSES["cycle_nav"] and o_cyc_ours == max(vc, C.N_CLASSES["cycle_nav"])))
    try:
        apply_setting("grazzi_parity_cfg")
        gp = (run_args(), WD, N_LAYERS, DEFAULT_SHAPE, clip_for("cycle_nav"))
        ANSWER = "at_last"
        try:
            m5, _ = build("cycle_nav", 5, "cpu", "fla", 0, "authors")
            l5 = [mod for mod in m5.modules() if hasattr(mod, "num_householder") and hasattr(mod, "use_gate")]
            nh5 = {mod.num_householder for mod in l5}
            emb = [p.shape[0] for n, p in m5.named_parameters() if "embed" in n]
        except ImportError:
            l5, nh5, emb = [], set(), []
    finally:
        SETTINGS_RESET()
        ANSWER = old_a
    errs = [arg_error("grazzi_parity_cfg", ["cycle_nav"], "at_last", 0),
            arg_error("grazzi_parity_cfg", ["even_pairs", "cycle_nav"], "grazzi", 0),
            arg_error("grazzi_parity_cfg", ["parity"], "grazzi", 0),
            arg_error("grazzi_parity_cfg", ["mod_arith"], "ours", 0),
            arg_error("grazzi_repo", ["even_pairs"], "grazzi", 0),
            arg_error("grazzi_parity_cfg", ["cycle_nav"], "grazzi", 5000),
            arg_error("c2", ["mod_arith_brackets"], "grazzi", 0),
            arg_error("c2", ["mod_arith_brackets"], "ours", 0)]
    c.append((f"setting grazzi_parity_cfg: {gp[0]}, weight decay {gp[1]}, {gp[2]} layers of {gp[3]}; accepted for even "
              f"pairs and cycle navigation only; dp5 built with {len(l5)} layers of {sorted(nh5)} factors, "
              f"embedding rows {sorted(set(emb))}",
              gp == ({"batch": 256, "lr": 1e-3}, 0.0, 2, (4, 32), None)
              and errs[0] is None and errs[1] is None and all(errs[2:7]) and errs[7] is None
              and len(l5) == 2 and nh5 == {5} and set(emb) == {vc + C.N_CLASSES["cycle_nav"]}))
    try:
        def scales(shape):
            """Spread of the starting weights of the last layer, by kind of weight."""
            out, at = {}, f".layers.{N_LAYERS - 1}."
            for n, q in build("parity", shape, "cpu", "fla", 0, "authors")[0].named_parameters():
                if at in n and n.endswith("weight") and q.dim() > 1:
                    out.setdefault(n.split(at)[1].split(".")[1], []).append(q.detach().flatten())
            return {k: float(torch.cat(v).std()) for k, v in out.items()}
        apply_setting("grazzi_repo")
        u, w = scales(2), scales((1,) * (N_LAYERS - 1) + (2,))
        worst = max(abs(w[k] / u[k] - 1) for k in u)
        c.append((f"a per-layer shape starts from the same weight scales as a uniform model (last layer, {len(u)} kinds, "
                  f"largest difference {100 * worst:.0f}%)", set(u) == set(w) and worst < 0.10))
    except ImportError as e:
        c.append((f"starting-weight check needs flash-linear-attention ({e})", False))
    finally:
        SETTINGS_RESET()
    try:
        apply_setting("grazzi_repo_mod")
        try:
            sh = {k: layer_orders(build("mod_arith", v, "cpu", "fla", 0, "authors")[0])
                  for k, v in (("dp2-1", parse_model("dp2-1")), ("dp1-2", parse_model("dp1-2")), ("dp2", parse_model("dp2")))}
        except ImportError:
            sh = {}
        except SystemExit as e:                   # a wrong layer count must fail this check, not end the self-test
            sh = {"refused": str(e)}
    finally:
        SETTINGS_RESET()
    c.append((f"per-layer shapes: dp2-1 -> {sh.get('dp2-1')}, dp1-2 -> {sh.get('dp1-2')}, dp2 -> {sh.get('dp2')}; names "
              f"round-trip",
              sh == {"dp2-1": [2, 1], "dp1-2": [1, 2], "dp2": [2, 2]} and parse_model("dp4") == 4
              and model_name(parse_model("dp2-1")) == "dp2-1" and model_name(3) == "dp3"))
    global PAD_TO
    old = PAD_TO
    try:
        PAD_TO = 256
        ids_p, q_p = collate([[2, 3, 1], [3, 1]])
        PAD_TO = 0
        ids_0, q_0 = collate([[2, 3, 1], [3, 1]])
    finally:
        PAD_TO = old
    c.append((f"--pad_to 256 pads batches to {ids_p.shape[1]} tokens with PAD after QUERY; QUERY positions unchanged",
              ids_p.shape[1] == 256 and torch.equal(q_p, q_0) and torch.equal(ids_p[:, :ids_0.shape[1]], ids_0)
              and bool((ids_p[:, ids_0.shape[1]:] == C.PAD).all())))
    try:
        apply_setting("grazzi_repo")
        g = (run_args(), WD, N_LAYERS)
        try:
            mg, _ = build("parity", 1, "cpu", "fla", 0, "authors")
            lay = [mod for mod in mg.modules() if hasattr(mod, "num_householder") and hasattr(mod, "use_gate")]
            heads = {getattr(mod, "num_heads", None) for mod in lay}
        except ImportError:
            lay, heads = [], set()
        apply_setting("c2")
        back = (run_args(), WD, N_LAYERS, DEFAULT_SHAPE)
        c.append((f"setting grazzi_repo: batch {g[0]['batch']}, lr {g[0]['lr']}, weight decay {g[1]}, {g[2]} layers, "
                  f"built {len(lay)} layers with heads {sorted(h for h in heads if h is not None)}; c2 restored",
                  g == ({"batch": 256, "lr": 1e-3}, 0.0, 2) and len(lay) == 2 and heads == {4}
                  and back == ({"batch": 1024, "lr": 5e-4}, 0.1, 3, (1, 128))))
    finally:
        SETTINGS_RESET()
    return c


def inspect_params(fn):
    import inspect
    return set(inspect.signature(fn).parameters)


def SETTINGS_RESET():
    """Put the module back on the registered setting, even under a mutant (the self-test must leave c2 in place)."""
    global LR, WD, BATCH, N_LAYERS, DEFAULT_SHAPE, SETTING, NO_CLIP
    s = SETTINGS["c2"]
    LR, WD, BATCH, N_LAYERS, DEFAULT_SHAPE, SETTING = s["lr"], s["wd"], s["batch"], s["layers"], s["shape"], "c2"
    NO_CLIP = False


MUTANTS = ["gather_wrong", "argmax_full", "no_warmup", "clip_all", "same_worker_seed", "eval_short", "gate_kept",
           "bias_trainable", "kernel_not_swapped", "setting_ignored", "pad_ignored", "backend_dropped",
           "convention_ignored", "clip_kept", "slot_kept", "cycle_on_symbols", "guard_open", "shape_ignored", "block_reinit"]


def selftest():
    global MUTANT
    MUTANT = None
    base = _checks()
    for n, ok in base:
        print(f"  {'ok  ' if ok else 'FAIL'} {n}")
    caught = 0
    for mu in MUTANTS:
        MUTANT = mu
        try:
            failed = [n for n, ok in _checks() if not ok]
        except Exception as e:  # noqa: BLE001
            failed = [f"crash: {type(e).__name__}: {e}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {mu:<18} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nexp_chomsky self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


# ----------------------------------------------------------------------------- re-evaluation of saved models (GPU)

class recurrence:
    """Swap the recurrence the DeltaProduct layer calls (fla's chunk kernel, bf16 only) for fla's fused recurrent kernel,
    which keeps its state in float32 and accepts float32 inputs. Restored on exit. Evaluation only."""

    def __init__(self, kind):
        self.kind = kind

    def __enter__(self):
        import fla.layers.gated_deltaproduct as L
        self.L, self.orig = L, L.chunk_delta_rule
        if self.kind == "recurrent" and MUTANT != "kernel_not_swapped":
            from fla.ops.delta_rule import fused_recurrent_delta_rule
            L.chunk_delta_rule = fused_recurrent_delta_rule
        return self

    def __exit__(self, *exc):
        self.L.chunk_delta_rule = self.orig
        return False


EVAL_MODES = (("bf16_chunk", True, "chunk"), ("bf16_recurrent", True, "recurrent"), ("float32_recurrent", False, "recurrent"))


def reeval(folder, out):
    """Score every saved model in `folder` on the same test set as training did, three ways: bf16 autocast with the chunk
    kernel (as trained), bf16 inputs with the recurrent kernel (float32 state), and float32 throughout with the
    recurrent kernel. Also the training lengths, as a check that every path computes the same model. Failures are
    recorded, not hidden."""
    global ANSWER, PAD_TO
    rows = []
    for fn in sorted(os.listdir(folder)):
        if not fn.endswith(".pt"):
            continue
        ck = torch.load(os.path.join(folder, fn), map_location="cuda")
        r = ck["row"]
        apply_setting(r.get("setting", "c2"))              # rebuild at the shape it was trained with
        ANSWER, PAD_TO = r.get("answer", "ours"), r.get("pad_to", 0)    # and score it as it was trained (16 Dec fix)
        nh = tuple(r["n_h"]) if isinstance(r["n_h"], list) else r["n_h"]
        model, _ = build(r["task"], nh, "cuda", "fla", r["seed"], r.get("variant", "as_run"))
        model.load_state_dict(ck["state_dict"])
        test = fixed_set(r["task"], SEED_TEST, N_TEST, *eval_lengths())
        indist = fixed_set(r["task"], SEED_TEST + 1, N_VAL, *C.TRAIN_LENGTHS)
        res = {"file": fn, "task": r["task"], "model": r["model"], "seed": r["seed"], "variant": r.get("variant", "as_run"),
               "test_scaled_logged": r["test_scaled"]}
        for name, amp, kind in EVAL_MODES:
            try:
                with recurrence(kind):
                    res[name] = C.scaled_accuracy(accuracy(model, r["task"], *test, "cuda", autocast=amp), r["task"])
                    res[name + "_indist"] = C.scaled_accuracy(accuracy(model, r["task"], *indist, "cuda", autocast=amp),
                                                              r["task"])
            except Exception as e:  # noqa: BLE001
                res[name] = f"failed: {type(e).__name__}: {str(e)[:120]}"
        rows.append(res)
        show = {k: (res[k] if isinstance(res[k], str) else f"{res[k]:.3f}") for k, _, _ in EVAL_MODES}
        ind = {k: res.get(k + "_indist") for k, _, _ in EVAL_MODES}
        print(f"  {fn}: logged {res['test_scaled_logged']:.3f} | " + "  ".join(f"{k} {v}" for k, v in show.items())
              + " | training lengths " + "  ".join(f"{v:.3f}" if isinstance(v, float) else "-" for v in ind.values()),
              flush=True)
        del model
        torch.cuda.empty_cache()
    SETTINGS_RESET()
    ANSWER, PAD_TO = "ours", 0
    with open(out, "w") as f:
        json.dump(rows, f, indent=1)
    return 0 if rows else "no saved models found"


# ----------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--task", choices=C.TASKS)
    ap.add_argument("--tasks", default="parity,mod_arith,mod_arith_brackets,cycle_nav", help="for --smoke")
    ap.add_argument("--models", default="dp1,dp2,dp3,dp4")
    ap.add_argument("--seeds", default="1,2,3")
    ap.add_argument("--steps", type=int, help="default: the protocol's steps for the task")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--out")
    ap.add_argument("--save_dir", help="default: checkpoints/chomsky/<variant>/")
    ap.add_argument("--no_save", action="store_true")
    ap.add_argument("--variant", choices=sorted(VARIANTS), default="authors")
    ap.add_argument("--reeval", help="a folder of saved models: score each on the test set under bf16 and in float32")
    ap.add_argument("--backend", choices=["fla", "grazzi_deltanet"], default="fla",
                    help="grazzi_deltanet: Grazzi et al.'s DeltaNet, run in their environment (swap test only)")
    ap.add_argument("--pad_to", type=int, default=0, help="right-pad every batch to at least this many tokens")
    ap.add_argument("--answer", choices=["ours", "grazzi", "at_last"], default="ours",
                    help="grazzi: PAD answer slot after the last symbol, symbol-token targets, loss over all outputs; "
                         "at_last: the same, read at the last symbol (as Grazzi et al.'s shifted targets do)")
    ap.add_argument("--backward_in_autocast", action="store_true",
                    help="run the backward pass inside bf16 autocast, as Grazzi et al.'s trainer does")
    ap.add_argument("--setting", choices=sorted(SETTINGS), default="c2",
                    help="c2: DeltaProduct Appendix C.2 (registered); grazzi_repo: Grazzi et al.'s repository config (parity); "
                         "grazzi_repo_mod: theirs for modular arithmetic; grazzi_parity_cfg: the parity config for even "
                         "pairs and cycle navigation (H2)")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not torch.cuda.is_available():
        sys.exit("needs the GPU (the DeltaProduct kernels are Triton)")
    if a.backend == "fla":
        if not selftest():
            sys.exit("self-test fails; refusing to run")
    else:
        # Their environment has their fla, so the checks of ours cannot run there. The runner script runs the full
        # self-test in the project environment first and passes this file's checksum; refuse without it.
        import hashlib
        me = hashlib.sha256(open(__file__, "rb").read()).hexdigest()
        if os.environ.get("CHOMSKY_SELFTEST_PASSED") != me:
            sys.exit("backend grazzi_deltanet: run through work/run_swap_c.sh, which self-tests this file first")
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)}", flush=True)
    if a.reeval:
        if not a.out:
            sys.exit("--out is required with --reeval")
        sys.exit(reeval(a.reeval, a.out))
    models = a.models.split(",")
    if not a.smoke and (not a.task or not a.out):
        sys.exit("--task and --out are required for a run")
    tasks_here = a.tasks.split(",") if a.smoke else [a.task]
    err = arg_error(a.setting, tasks_here, a.answer, a.steps)
    if err:
        sys.exit(err)
    apply_setting(a.setting)
    global PAD_TO, ANSWER
    PAD_TO, ANSWER = a.pad_to, a.answer
    if a.smoke:
        rows = smoke(tasks_here, models, "cuda", workers=a.workers, backward_in_autocast=a.backward_in_autocast)
        out = a.out or os.path.join(REPO, "results", "chomsky_smoke.json")
        with open(out, "w") as f:
            json.dump(rows, f, indent=1)
        tot = {}
        for r in rows:
            tot[r["task"]] = tot.get(r["task"], 0) + 3 * r["hours_per_run"]
        print("\nhours for 3 runs of every model listed: " + ", ".join(f"{t} {h:.1f}" for t, h in tot.items())
              + f"; all {sum(tot.values()):.1f}")
        return
    if not a.task or not a.out:
        sys.exit("--task and --out are required for a run")
    steps = a.steps or STEPS[a.task]
    res = {"task": a.task, "steps": steps, "protocol": "DeltaProduct Appendix C.2" if a.setting == "c2" else a.setting,
           "setting": a.setting, "variant": a.variant, "backend": a.backend, "pad_to": a.pad_to,
           "backward_in_autocast": a.backward_in_autocast, "answer": a.answer, "runs": []}
    if os.path.exists(a.out):
        res = json.load(open(a.out))
        if (res.get("variant", "as_run") != a.variant or res["task"] != a.task or res.get("setting", "c2") != a.setting
                or res.get("backend", "fla") != a.backend or res.get("pad_to", 0) != a.pad_to
                or res.get("backward_in_autocast", False) != a.backward_in_autocast
                or res.get("answer", "ours") != a.answer):
            sys.exit(f"{a.out} holds {res['task']} runs of variant {res.get('variant', 'as_run')}; refusing to mix in "
                     f"{a.task} / {a.variant}. Use another --out.")
        print(f"resuming: {len(res['runs'])} runs already in {a.out}", flush=True)
    sub = a.variant if a.setting == "c2" else f"{a.variant}_{a.setting}"
    if a.backend != "fla":
        sub = f"{a.backend}_{a.setting}"
    if a.pad_to:
        sub += f"_pad{a.pad_to}"
    if a.backward_in_autocast:
        sub += "_bwdamp"
    if a.answer != "ours":
        sub += f"_answer{a.answer}"
    save_dir = None if a.no_save else (a.save_dir or os.path.join(REPO, "checkpoints", "chomsky", sub))
    done = {(r["model"], r["seed"]) for r in res["runs"]}
    for name in models:
        for seed in [int(s) for s in a.seeds.split(",")]:
            if (name, seed) in done:
                continue
            sp = os.path.join(save_dir, f"chomsky_{a.task}_{name}_s{seed}.pt") if save_dir else None
            row = train_one(a.task, parse_model(name), seed, steps, "cuda", save_path=sp, **run_kwargs(a))
            res["runs"].append(row)
            print(f"  RUN {a.task} {name} seed {seed}: test scaled {row['test_scaled']:.3f}  in-distribution "
                  f"{row['indist_scaled']:.3f}  ({row['minutes']:.1f} min)", flush=True)
            with open(a.out, "w") as f:
                json.dump(res, f, indent=1)
    lines = []
    for name in models:
        sc = [r["test_scaled"] for r in res["runs"] if r["model"] == name]
        if sc:
            g = aggregate(sc)
            lines.append(f"CHOMSKY {a.task} {name}: best {g['best']:.3f} (as published), median {g['median']:.3f}, "
                         f"solved {g['solved']}/{g['n']}, sorted {[round(x, 3) for x in g['sorted']]}")
    print("\n" + "\n".join(lines))
    with open(a.out.replace(".json", "_summary.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
