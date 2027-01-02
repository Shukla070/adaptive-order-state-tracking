"""Trainer and model sweep for the clinical state-tracking benchmark (PLAN.md, "Model sweep on the clinical
state-tracking benchmark"). RUN LOCALLY: reads the streams of work/state_bench_build.py (v2, outside the
repository) and the dev subsets of work/state_bench_floors.py; logs and results hold accuracies and counts only.

Two settings, trained separately (different tables, different vocabularies):
  med   medication streams, T1 ("? drug" -> YES/NO) and T2 ("?ALERT" -> YES/NO), one model for both
  icu   ICU drip streams, T3 ("? drug" -> B1-B4/OFF)
Models, two layers, d 128, 4 heads x 32, every model's MLP width set so its parameter count matches [2,2]'s
(the MIMIC sweeps' recipe, boxes_lib):
  transformer  causal attention with rotary positions (boxes_lib "attn")
  lstm         one LSTM per layer
  decay        decay-only linear recurrence (Mamba-2 style): S_t = a_t S_{t-1} + k_t v_t^T, one learned decay per
               head and token; additive, no delta-rule correction
  deltanet     DeltaProduct with one factor per layer, [1,1]
  dp22         DeltaProduct [2,2]
  dp21         DeltaProduct [2,1] (two factors in layer 1, one in layer 2: the gate's shape on MIMIC)
Training: AdamW (0.9, 0.95), lr 1e-3 constant after 200 warmup steps, weight decay 0.01, clip 1.0, float32;
batches filled to a token budget (16,384) from streams of similar length, every stream whole; loss only at
the query positions, cross-entropy over the task's answers; T2 queries weighted 10.
Scores on dev, every eval_every steps; the decision uses the late average (mean of the last 4 evaluations) of
each task's PRIMARY score:
  T1  state accuracy on the queries order-blind memory cannot see (the drug was stopped before)  [floors]
  T2  state accuracy on all T2 state queries                                                   [floors]
  T3  state accuracy on the queries whose deciding event is more than 32 tokens back             [floors]
Also reported: full state accuracy, NEVER accuracy, far (> 512 tokens), counting (T1), by stream length, by
distance. The test split is not read.

    python work/state_bench_train.py --selftest
    python work/state_bench_train.py --smoke
    nohup python -u work/state_bench_train.py > results/state_bench_sweep.log 2>&1 &
    python work/state_bench_train.py --summary
"""
from __future__ import annotations

import argparse
import contextlib
import json
import math
import os
import random
import statistics
import sys
import tempfile
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
import boxes_lib as bl              # noqa: E402
import exp_med_gate as mg          # noqa: E402  (exact Mann-Whitney)
import mimic_screen as m1          # noqa: E402
import state_bench_build as B      # noqa: E402
import state_bench_floors as SF    # noqa: E402

MUTANT = None                      # set only by the self-test
STREAMS = os.path.expanduser("~/mimic_task/state_bench/v2")
OUT = os.path.join(REPO, "results", "state_bench_sweep.json")
FLOORS_JSON = os.path.join(REPO, "results", "state_bench_floors.json")
MODELS = ("transformer", "lstm", "decay", "deltanet", "dp22", "dp21")
SETTINGS = {"med": ("T1", "T2"), "icu": ("T3",)}
RUNS = 5
D, LAYERS, HEADS, DH, CHUNK, CONV_K = 128, 2, 4, 32, 32, 4
REF_D_FF = 2 * D
LR, WD, WARMUP, CLIP, BETAS = 1e-3, 0.01, 200, 1.0, (0.9, 0.95)
BUDGET = 16384
T2_WEIGHT = 10.0
STEPS = {"med": 10000, "icu": 5000}          # provisional: fixed after the smoke's timing (PLAN.md)
N_EVALS = 20
LATE_K = 4
MARGIN, MAJORITY_SHARE = 0.03, 0.8
LATE_RISE = 0.03
TRACK_MARGIN = 0.10
LEN_EDGES, DIST_EDGES = (128, 512, 2048), (32, 128, 512)
SPECIALS = ["<pad>", "<unk>", "+", "-", "?", "?ALERT", "drug_other", "drip_other", "YES", "NO"]
ANSWERS = {"T1": ("YES", "NO"), "T2": ("YES", "NO"), "T3": tuple(B.VALUES)}
TCODE = {"T1": 0, "T2": 1, "T3": 2}
PAIRS = SF.PAIRS
SMOKE_STEPS = 100
SMOKE_MEM_GB = 5.5

# ----------------------------------------------------------------------------- models


def decay_sequential(q, k, v, la):
    """Reference, one token at a time. q,k: (B,H,T,dk); v: (B,H,T,dv); la: (B,H,T) log decay (<= 0)."""
    Bn, H, T, dk = q.shape
    S = q.new_zeros(Bn, H, dk, v.shape[-1])
    out = []
    for t in range(T):
        S = la[:, :, t, None, None].exp() * S + k[:, :, t, :, None] * v[:, :, t, None, :]
        out.append(torch.einsum("bhk,bhkv->bhv", q[:, :, t], S))
    return torch.stack(out, 2)


def decay_chunked(q, k, v, la, chunk=64):
    """Same maths, chunk-parallel: inside a chunk the decay between s <= t is exp(L_t - L_s) <= 1."""
    Bn, H, T, dk = q.shape
    dv = v.shape[-1]
    pad = (-T) % chunk
    if pad:                                         # k = v = 0 and decay 1 on padding: no effect, cut off
        q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
        la = F.pad(la, (0, pad))
    n = (T + pad) // chunk
    q, k, v = q.reshape(Bn, H, n, chunk, dk), k.reshape(Bn, H, n, chunk, dk), v.reshape(Bn, H, n, chunk, dv)
    if MUTANT == "decay_no_decay":
        la = torch.zeros_like(la)
    L = la.reshape(Bn, H, n, chunk).cumsum(-1)
    diff = L[..., :, None] - L[..., None, :]
    causal = torch.ones(chunk, chunk, dtype=torch.bool, device=q.device)
    if MUTANT != "decay_future":
        causal = causal.tril()
    Dm = diff.clamp(max=0).masked_fill(~causal, float("-inf")).exp()
    A = (q @ k.transpose(-1, -2)) * Dm
    intra = A @ v
    S = q.new_zeros(Bn, H, dk, dv)
    out = []
    for i in range(n):
        Li = L[:, :, i]
        out.append(intra[:, :, i] + (q[:, :, i] * Li.exp()[..., None]) @ S)
        w = (Li[..., -1:] - Li).exp()
        S = Li[..., -1].exp()[..., None, None] * S + (k[:, :, i] * w[..., None]).transpose(-1, -2) @ v[:, :, i]
    return torch.stack(out, 2).reshape(Bn, H, n * chunk, dv)[:, :, :T]


class DecayMixer(nn.Module):
    variant, mode = "decay", None

    def __init__(self, d, H, dh, conv_k, chunk=64):
        super().__init__()
        self.H, self.dh, self.chunk = H, dh, chunk
        self.q, self.k, self.v = (nn.Linear(d, H * dh, bias=False) for _ in range(3))
        self.cq, self.ck, self.cv = (bl.ShortConv(H * dh, conv_k) for _ in range(3))
        self.a = nn.Linear(d, H)
        nn.init.normal_(self.a.weight, std=0.02)
        with torch.no_grad():                       # decays from about 0.88 to 0.999 across heads at the start
            self.a.bias.copy_(torch.linspace(2.0, 7.0, H))
        self.norm, self.out = bl.RMSNorm(H, dh), nn.Linear(H * dh, d, bias=False)

    def forward(self, x):
        Bn, T, _ = x.shape

        def split(t):
            return t.reshape(Bn, T, self.H, self.dh).transpose(1, 2)
        q, k = F.normalize(split(self.cq(self.q(x))), dim=-1), F.normalize(split(self.ck(self.k(x))), dim=-1)
        v = split(self.cv(self.v(x)))
        la = F.logsigmoid(self.a(x)).transpose(1, 2)
        o = decay_chunked(q, k, v, la, self.chunk)
        return self.out(self.norm(o.transpose(1, 2)).flatten(2))


class ContiguousAttention(bl.CausalAttention):
    """boxes_lib's causal attention with q, k, v made contiguous before the attention call. The short convolution
    returns a transposed view, so v reached attention with last-dimension stride T; no fused kernel accepts that, and
    PyTorch fell back to the kernel that stores the full T x T table (smoke 2, 23 Nov). Same maths."""

    def forward(self, x):
        B, T, _ = x.shape

        def split(t):
            return t.reshape(B, T, self.H, self.dh).transpose(1, 2)
        q, k, v = bl.rope(split(self.cq(self.q(x)))), bl.rope(split(self.ck(self.k(x)))), split(self.cv(self.v(x)))
        if MUTANT != "attn_strided":
            q, k, v = q.contiguous(), k.contiguous(), v.contiguous()
        return F.scaled_dot_product_attention(q, k, v, is_causal=self.causal).transpose(1, 2)


class LSTMMixer(nn.Module):
    variant, mode = "lstm", None

    def __init__(self, d, H, dh):
        super().__init__()
        self.lstm = nn.LSTM(d, H * dh, batch_first=True)
        self.norm, self.out = bl.RMSNorm(H * dh), nn.Linear(H * dh, d, bias=False)

    def forward(self, x):
        o, _ = self.lstm(x)
        return self.out(self.norm(o))


def model_args(name, d=D, layers=LAYERS, heads=HEADS, dh=DH):
    n = 2 if name in ("dp22", "dp21") else 1
    return bl.make_args(models="delta", d=d, layers=layers, heads=heads, head_dim=dh, n_h=n, chunk=CHUNK, conv_k=CONV_K)


def build_model(name, V, d_ff, dims=None):
    a = model_args(name, **(dims or {}))
    if name == "transformer":
        m = bl.build(V, a, "attn", None, d_ff, attn_causal=MUTANT != "attn_noncausal")
        for blk in m.blocks:
            blk.mix.attn.__class__ = ContiguousAttention          # same parameters, contiguous inputs to attention
        return m
    m = bl.build(V, a, "delta", None, d_ff)
    if name == "dp21":
        m.blocks[1].mix.delta = bl.DeltaProductBranch(a.d, a.heads, a.head_dim, 1, a.chunk, a.conv_k)
    elif name == "decay":
        for blk in m.blocks:
            blk.mix = DecayMixer(a.d, a.heads, a.head_dim, a.conv_k)
    elif name == "lstm":
        for blk in m.blocks:
            blk.mix = LSTMMixer(a.d, a.heads, a.head_dim)
    elif name not in ("deltanet", "dp22"):
        raise ValueError(name)
    return m


def layer_orders(m):
    return [blk.mix.delta.n_h if hasattr(blk.mix, "delta") else None for blk in m.blocks]


def widths(V, dims=None):
    """MLP width per model so that each matches [2,2] at the reference width."""
    target = bl.n_params(build_model("dp22", V, REF_D_FF, dims))
    out = {}
    for name in MODELS:
        if MUTANT == "params_unmatched":
            out[name] = REF_D_FF
            continue
        p1, p2 = (bl.n_params(build_model(name, V, w, dims)) for w in (1, 2))
        out[name] = max(1, round((target - (p1 - (p2 - p1))) / (p2 - p1)))
    return out, target


def attention_kernel(x):
    """On the GPU, attention must use the memory-efficient kernel (memory linear in length): the default may fall
    back to the kernel that stores the full T x T table, which runs out of memory at 6,000 tokens (smoke, 23 Nov).
    Same maths; fails loudly if that kernel is unavailable."""
    if x.is_cuda and MUTANT != "attn_default_kernel":
        return sdpa_kernel([SDPBackend.EFFICIENT_ATTENTION])
    return contextlib.nullcontext()


def hidden(model, x):
    with attention_kernel(x):
        h = model.emb(x)
        for blk in model.blocks:
            h = blk(h)
        return model.norm(h)

# ----------------------------------------------------------------------------- data


def make_vocab(streams):
    vj = json.load(open(os.path.join(streams, "vocab.json")))
    toks = SPECIALS + list(vj["gaps"]) + list(vj["values"]) + list(vj["drugs"]) + list(vj["drips"])
    return {t: i for i, t in enumerate(dict.fromkeys(toks))}


class Split:
    """The streams of one file: token ids, and per query (pos, task code, answer index, weight)."""

    def __init__(self, path, vocab, keep_empty=False):
        self.ids, self.labels, self.raw_labels, self.unk = [], [], [], 0
        with open(path) as f:
            for line in f:
                j = json.loads(line)
                if not j["labels"] and not keep_empty:
                    continue
                ids = np.fromiter((vocab.get(t, 1) for t in j["tokens"]), dtype=np.int64, count=len(j["tokens"]))
                self.unk += int((ids == 1).sum())
                lab = []
                for pos, ans, task, kind, *_ in j["labels"]:
                    lab.append((pos - 1 if MUTANT == "label_off_by_one" else pos, TCODE[task], ANSWERS[task].index(ans),
                                T2_WEIGHT if (task == "T2" and MUTANT != "t2_unweighted") else 1.0))
                self.ids.append(ids)
                self.labels.append(np.array(lab, dtype=np.float64).reshape(-1, 4))
                self.raw_labels.append(j["labels"])
        self.lengths = [len(x) for x in self.ids]


def batches_by_budget(lengths, budget, rng=None):
    """Indices grouped so that (longest in batch) x (batch size) <= budget; similar lengths together."""
    order = sorted(range(len(lengths)), key=lambda i: lengths[i] * (rng.uniform(0.9, 1.1) if rng else 1.0))
    out, cur, mx = [], [], 0
    for i in order:
        m = max(mx, lengths[i])
        if cur and m * (len(cur) + 1) > budget:
            out.append(cur)
            cur, m = [], lengths[i]
        cur.append(i)
        mx = m
    if cur:
        out.append(cur)
    if rng:
        rng.shuffle(out)
    return out


def collate(split, idxs, device):
    T = max(split.lengths[i] for i in idxs)
    x = np.zeros((len(idxs), T), dtype=np.int64)
    rows, lab = [], []
    for b, i in enumerate(idxs):
        x[b, :split.lengths[i]] = split.ids[i]
        rows.append(np.full(len(split.labels[i]), b))
        lab.append(split.labels[i])
    lab = np.concatenate(lab) if lab else np.zeros((0, 4))
    t = lambda a, dt=torch.long: torch.as_tensor(a, dtype=dt, device=device)     # noqa: E731
    return t(x), t(np.concatenate(rows)), t(lab[:, 0]), t(lab[:, 1]), t(lab[:, 2]), t(lab[:, 3], torch.float32)


def answer_ids(vocab):
    return {TCODE[t]: torch.tensor([vocab[a] for a in ans]) for t, ans in ANSWERS.items()}


def loss_and_preds(model, batch, aid):
    x, rows, pos, task, tgt, w = batch
    h = hidden(model, x)[rows, pos]
    logits = model.head(h)
    total, preds = h.new_zeros(()), torch.full_like(tgt, -1)
    for tc, ids in aid.items():
        sel = task == tc
        if sel.any():
            lg = logits[sel][:, ids.to(logits.device)]
            total = total + (F.cross_entropy(lg, tgt[sel], reduction="none") * w[sel]).sum()
            preds[sel] = lg.argmax(-1)
    return total / w.sum().clamp(min=1e-9), preds

# ----------------------------------------------------------------------------- dev annotations and scores


class Dev:
    """Per dev query: task, kind, stream length, token distance, membership of the judged / far / counting subsets."""

    def __init__(self, streams, setting, vocab, floors_subsets, floors_json=None):
        fname = "med" if setting == "med" else "icu"
        self.split = Split(os.path.join(streams, f"{fname}_dev.jsonl"), vocab, keep_empty=True)
        subs = json.load(open(floors_subsets))
        scan = SF.scan_med if fname == "med" else SF.scan_icu
        recs = {}
        with open(os.path.join(streams, f"{fname}_dev.jsonl")) as f:
            for s, line in enumerate(f):
                j = json.loads(line)
                for r in scan(j["tokens"], j["labels"], s):
                    recs[(s, r["q"])] = r
        sets = {}
        for t in SETTINGS[setting]:
            st = subs.get(t, {})
            sets[(t, "judged")] = {tuple(z) for z in st.get("judged", [])}
            sets[(t, "far")] = {tuple(z) for z in st.get("far_over_512", [])}
            sets[(t, "counting")] = {tuple(z) for z in st.get("counting", [])}
        shift = 1 if MUTANT == "subset_shift" else 0
        self.meta = []
        for s, raw in enumerate(self.split.raw_labels):
            for qi, (pos, ans, task, kind, *_) in enumerate(raw):
                r = recs[(s, qi)]
                key = (s, qi + shift)
                judged = (kind in PAIRS[task]) if not sets[(task, "judged")] else key in sets[(task, "judged")]
                self.meta.append({"task": task, "kind": kind, "len": self.split.lengths[s], "dist": r["dist"], "judged": judged,
                                  "far": key in sets[(task, "far")], "counting": key in sets[(task, "counting")]})
        self.check = self._check_against_floors(floors_json) if floors_json else None

    def _check_against_floors(self, path):
        """The judged subset read here must have the floors' per-kind counts (same streams, same rule)."""
        fj = json.load(open(path))["tasks"]
        bad = []
        for t in sorted({m["task"] for m in self.meta}):
            if fj.get(t, {}).get("verdict", "").startswith("SHORTCUT"):
                want = fj[t]["judged_subset"]["kinds"]
            else:                                   # NEEDS TRACKING: judged on every state query
                want = {"all": fj[t]["describe"]["state_queries"]}
                got = sum(m["task"] == t and m["judged"] for m in self.meta)
                if isinstance(want["all"], int) and got != want["all"]:
                    bad.append(f"{t}: {got} judged here, {want['all']} state queries in the floors")
                want = {}
            for k, n in want.items():
                got = sum(m["task"] == t and m["kind"] == k and m["judged"] for m in self.meta)
                if isinstance(n, int) and got != n:
                    bad.append(f"{t} {k}: {got} here, {n} in the floors")
            if any(m["judged"] and m["kind"] not in PAIRS[t] for m in self.meta if m["task"] == t):
                bad.append(f"{t}: a judged query that is not a state query")
        return bad


def state_acc(meta, correct, task, sel=lambda m: True):
    accs, ns = [], []
    for k in PAIRS[task]:
        xs = [c for m, c in zip(meta, correct) if m["task"] == task and m["kind"] == k and sel(m)]
        if not xs:
            return None, 0
        accs.append(sum(xs) / len(xs))
        ns.append(len(xs))
    return sum(accs) / 2, min(ns)


def plain_acc(meta, correct, task, sel):
    xs = [c for m, c in zip(meta, correct) if m["task"] == task and sel(m)]
    return (sum(xs) / len(xs) if xs else None), len(xs)


def bucket(x, edges):
    if x is None:
        return "none"
    for e in edges:
        if x <= e:
            return f"<={e}"
    return f">{edges[-1]}"


def scores(meta, correct, detail=False):
    out = {}
    for task in sorted({m["task"] for m in meta}):
        full, _ = state_acc(meta, correct, task)
        judged, nj = state_acc(meta, correct, task, lambda m: m["judged"])
        r = {"primary": judged, "full": full}
        if detail:
            r["n_judged_min_kind"] = nj
            r["per_kind"] = {k: plain_acc(meta, correct, task, lambda m, k=k: m["kind"] == k)[0] for k in PAIRS[task]}
            other = "NEVER" if task != "T2" else "WARFARIN_ONLY"
            r[f"{other.lower()}"] = plain_acc(meta, correct, task, lambda m: m["kind"] == other)[0]
            fa, nf = state_acc(meta, correct, task, lambda m: m["far"])
            r["far"] = {"state_acc": fa, "min_kind": nf, "acc": plain_acc(meta, correct, task, lambda m: m["far"])}
            if task == "T1":
                r["counting"] = plain_acc(meta, correct, task, lambda m: m["counting"])
            r["by_length"] = {b: state_acc(meta, correct, task, lambda m, b=b: bucket(m["len"], LEN_EDGES) == b)[0]
                              for b in [f"<={e}" for e in LEN_EDGES] + [f">{LEN_EDGES[-1]}"]}
            r["by_distance"] = {b: state_acc(meta, correct, task, lambda m, b=b: bucket(m["dist"], DIST_EDGES) == b)[0]
                                for b in [f"<={e}" for e in DIST_EDGES] + [f">{DIST_EDGES[-1]}"]}
        out[task] = r
    return out


@torch.no_grad()
def evaluate(model, dev, aid, device, budget=BUDGET):
    model.eval()
    correct = [None] * len(dev.meta)
    starts = np.cumsum([0] + [len(l) for l in dev.split.labels])
    for idxs in batches_by_budget(dev.split.lengths, budget):
        idxs = [i for i in idxs if len(dev.split.labels[i])]
        if not idxs:
            continue
        batch = collate(dev.split, idxs, device)
        _, preds = loss_and_preds(model, batch, aid)
        tgt = batch[4]
        ok = (preds == tgt).cpu().tolist()
        j = 0
        for i in idxs:
            for q in range(len(dev.split.labels[i])):
                correct[starts[i] + q] = ok[j]
                j += 1
    model.train()
    return correct

# ----------------------------------------------------------------------------- training


def set_seed(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def train_one(name, setting, run, train, dev, vocab, d_ff, steps, device, eval_every, dims=None, log_every=250, max_minutes=0,
              save_path=None, budget=BUDGET, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    seed = 1000 * (list(SETTINGS).index(setting) + 1) + 17 * MODELS.index(name) + run
    set_seed(seed)
    model = build_model(name, len(vocab), d_ff, dims).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, betas=BETAS, weight_decay=WD)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / WARMUP))
    aid = answer_ids(vocab)
    rng = random.Random(seed * 7919 + 1)
    queue, curve, losses, run_l = [], [], [], []
    t0, diverged, truncated, oom, step = time.time(), False, False, False, 0
    for step in range(1, steps + 1):
        if not queue:
            queue = batches_by_budget(train.lengths, budget, rng)
        idxs = queue.pop()
        try:
            loss, _ = loss_and_preds(model, collate(train, idxs, device), aid)
            opt.zero_grad(set_to_none=True)
            loss.backward()
        except torch.cuda.OutOfMemoryError:
            oom = truncated = True
            say(f"  [{setting} {name} run{run}] OUT OF MEMORY at step {step} (batch of {len(idxs)} x {max(train.lengths[i] for i in idxs)} "
                f"tokens); this run stops and is flagged", flush=True)
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            break
        nn.utils.clip_grad_norm_(model.parameters(), CLIP)
        opt.step()
        sched.step()
        if not math.isfinite(loss.item()):
            diverged = True
            say(f"  [{setting} {name} run{run}] loss not finite at step {step}; stopping", flush=True)
            break
        run_l.append(loss.item())
        if step % log_every == 0:
            losses.append((step, sum(run_l) / len(run_l)))
            run_l = []
            say(f"  [{setting} {name} run{run}] step {step:6d}  loss {losses[-1][1]:.4f}  {(time.time() - t0) / 60:.1f} min", flush=True)
        if eval_every and step % eval_every == 0:
            sc = scores(dev.meta, evaluate(model, dev, aid, device, budget))
            curve.append((step, {t: {"primary": v["primary"], "full": v["full"]} for t, v in sc.items()}))
            say(f"  [{setting} {name} run{run}]   eval " + "  ".join(f"{t} primary {_f(v['primary'])} full {_f(v['full'])}"
                                                               for t, v in sc.items()), flush=True)
        if max_minutes and (time.time() - t0) / 60 > max_minutes:
            truncated = True
            break
    minutes = (time.time() - t0) / 60
    te = time.time()
    final = scores(dev.meta, evaluate(model, dev, aid, device, budget), detail=True)
    eval_minutes = (time.time() - te) / 60
    if save_path:
        torch.save({"state_dict": model.state_dict(), "name": name, "setting": setting, "d_ff": d_ff, "dims": dims, "vocab": vocab,
                    "layer_orders": layer_orders(model)}, save_path)
    return {"model": name, "setting": setting, "run": run, "seed": seed, "params": bl.n_params(model), "d_ff": d_ff,
            "layer_orders": layer_orders(model), "steps": step, "diverged": diverged, "truncated": truncated, "oom": oom,
            "minutes": minutes, "eval_minutes": eval_minutes, "curve": curve, "loss": losses, "final": final}, model


def _f(x):
    return "n/a" if x is None else f"{x:.4f}"

# ----------------------------------------------------------------------------- decisions (registered in PLAN.md)


def late(curve, task, key="primary"):
    xs = [c[task][key] for _, c in curve if c.get(task, {}).get(key) is not None]
    k = 3 if MUTANT == "late_last3" else LATE_K
    if len(xs) < LATE_K:
        return None
    return sum(xs[-k:]) / k


def late_rise(curves, task, steps):
    vals = [{st: c[task]["primary"] for st, c in cv if c.get(task, {}).get("primary") is not None} for cv in curves]
    common = sorted(set.intersection(*(set(v) for v in vals))) if vals else []
    early = [st for st in common if st <= 0.75 * steps]
    if not early or common[-1] == early[-1]:
        return float("nan")
    return statistics.median(v[common[-1]] for v in vals) - statistics.median(v[early[-1]] for v in vals)


def compare(a, b):
    """'BETTER' / 'WORSE' / 'NO CLEAR DIFFERENCE' for a against b (lists of late scores)."""
    ma, mb = statistics.median(a), statistics.median(b)
    need = math.ceil(MAJORITY_SHARE * min(len(a), len(b)))
    above, below = sum(x > mb for x in a), sum(x > ma for x in b)
    if ma - mb >= MARGIN and above >= need:
        return "BETTER"
    if mb - ma >= MARGIN and below >= need:
        return "WORSE"
    return "NO CLEAR DIFFERENCE"


def floor_of(task, floors):
    t = floors["tasks"][task]
    return 0.5 if t["verdict"].startswith("SHORTCUT") else t["best_shortcut_state_accuracy"]


def decide(runs, floors, steps, need_runs=RUNS):
    """-> {setting: {task: {...}}}. runs: list of run records. A comparison is decided only when both models have all
    their registered runs (need_runs); before that it reads INCOMPLETE (k/n)."""
    out = {}
    for setting, tasks in SETTINGS.items():
        for task in tasks:
            by = {m: [r for r in runs if r["setting"] == setting and r["model"] == m and not r["diverged"] and not r.get("oom")]
                  for m in MODELS}
            sc = {m: [x for x in (late(r["curve"], task) for r in rs) if x is not None] for m, rs in by.items()}
            rise = {m: late_rise([r["curve"] for r in rs], task, steps[setting]) for m, rs in by.items() if rs}
            nc = {m for m, x in rise.items() if x == x and x > LATE_RISE}
            fl = floor_of(task, floors)
            d = {"scores": {m: sorted(round(x, 4) for x in v) for m, v in sc.items() if v},
                 "median": {m: round(statistics.median(v), 4) for m, v in sc.items() if v},
                 "rise": {m: round(x, 4) for m, x in rise.items() if x == x}, "not_converged": sorted(nc), "floor": fl,
                 "tracks": {m: statistics.median(v) >= fl + TRACK_MARGIN for m, v in sc.items() if v}}

            def cmp(a_, b_):
                if MUTANT != "decide_any_n" and (len(sc.get(a_, [])) < need_runs or len(sc.get(b_, [])) < need_runs):
                    return f"INCOMPLETE ({len(sc.get(a_, []))}/{need_runs} and {len(sc.get(b_, []))}/{need_runs} runs)", None
                if not sc.get(a_) or not sc.get(b_):
                    return "INCOMPLETE", None
                if a_ in nc or b_ in nc:
                    return "NOT CONVERGED", None
                return compare(sc[a_], sc[b_]), mg.mw_p_below(sc[b_], sc[a_]) if len(sc[a_]) + len(sc[b_]) <= 12 else None
            v, p = cmp("dp22", "deltanet")
            d["order"] = ({"BETTER": "ORDER MATTERS", "WORSE": "ORDER HURTS"}.get(v, v), p)
            if MUTANT != "decide_any_n" and (len(sc.get("dp21", [])) < need_runs or len(sc.get("dp22", [])) < need_runs):
                d["dp21"] = (f"INCOMPLETE ({len(sc.get('dp21', []))}/{need_runs} and {len(sc.get('dp22', []))}/{need_runs} runs)", None)
            elif sc.get("dp21") and sc.get("dp22"):
                keeps = statistics.median(sc["dp21"]) >= statistics.median(sc["dp22"]) - MARGIN
                d["dp21"] = ("NOT CONVERGED" if {"dp21", "dp22"} & nc else ("KEEPS" if keeps else "LOSES"),
                             mg.mw_p_below(sc["dp21"], sc["dp22"]) if len(sc["dp21"]) + len(sc["dp22"]) <= 12 else None)
            d["vs_baselines"] = {b: cmp("dp22", b) for b in ("transformer", "lstm", "decay")}
            out.setdefault(setting, {})[task] = d
    return out


def summary_text(res, floors):
    runs = list(res["runs"].values())
    steps = res.get("steps", STEPS)
    dec = decide(runs, floors, steps, res.get("runs_planned", RUNS))
    L_ = ["Clinical state-tracking benchmark, model sweep (late average of the primary score; dev)"]
    for setting, tasks in dec.items():
        for task, d in tasks.items():
            L_.append(f"  {setting} {task}  (floor {d['floor']:.4f}; tracks = median >= floor + {TRACK_MARGIN})")
            for m in MODELS:
                if m in d["scores"]:
                    L_.append(f"    {m:<12} median {d['median'][m]:.4f}  runs {d['scores'][m]}  rise {d['rise'].get(m, float('nan')):+.4f}"
                              f"{'  NOT CONVERGED' if m in d['not_converged'] else ''}  {'tracks' if d['tracks'][m] else 'does not track'}")
            p = d["order"][1]
            L_.append(f"    ORDER ([2,2] v [1,1]): {d['order'][0]}" + (f"  (p([1,1] below [2,2]) {p:.3f})" if p is not None else ""))
            if "dp21" in d:
                L_.append(f"    [2,1]: {d['dp21'][0]}" + (f"  (p(below [2,2]) {d['dp21'][1]:.3f})" if d['dp21'][1] is not None else ""))
            L_.append("    [2,2] against baselines: " + "; ".join(f"{b} {v}" for b, (v, _) in d["vs_baselines"].items()))
    bad = [k for k, r in res["runs"].items() if r["diverged"] or r["truncated"]]
    if bad:
        L_.append(f"  WARNING: diverged, truncated or out of memory (left out of every decision): {', '.join(sorted(bad))}")
    return "\n".join(L_)

# ----------------------------------------------------------------------------- self-test


def _toy_dir(d):
    med, icu = SF._builder_streams(300)
    rng = random.Random(5)
    for kind, data in (("med", med), ("icu", icu)):
        for sp in ("train", "dev"):
            with open(os.path.join(d, f"{kind}_{sp}.jsonl"), "w") as f:
                for t_, l_ in data:
                    if sp == "train" or rng.random() < 0.6:
                        f.write(json.dumps({"tokens": t_, "labels": l_}) + "\n")
    names = ["warfarin", "fluconazole", "metronidazole_local", "amiodarone", "drug_a", "drug_b", "drug_c"]
    json.dump({"drugs": names, "drips": ["nore", "prop", "fent", "vaso", "insu", "hepa"], "values": list(B.VALUES),
               "gaps": [g for _, g in B.GAPS] + ["DT5"]}, open(os.path.join(d, "vocab.json"), "w"))
    res, subs = SF.run(d, "dev")
    json.dump(subs, open(os.path.join(d, "floors_dev_subsets.json"), "w"))
    json.dump(res, open(os.path.join(d, "floors.json"), "w"))
    return res


TOY = {"d": 32, "layers": 2, "heads": 2, "dh": 16}


def _checks():
    c = []
    torch.manual_seed(0)
    # 1. the decay recurrence: chunked equals the step-by-step reference, across chunk edges
    q, k, v = (torch.randn(2, 2, 150, 8, dtype=torch.float64) for _ in range(3))
    q, k = F.normalize(q, dim=-1), F.normalize(k, dim=-1)
    la = F.logsigmoid(torch.randn(2, 2, 150, dtype=torch.float64) + 2)
    err = (decay_chunked(q, k, v, la, 64) - decay_sequential(q, k, v, la)).abs().max().item()
    c.append((f"decay recurrence: chunked equals the step-by-step reference (max error {err:.1e})", err < 1e-9))
    # 2. every model is causal (outputs before t do not depend on tokens from t on) and right padding changes nothing
    V = 40
    ws, target = widths(V, TOY)
    x = torch.randint(2, V, (2, 75))
    y = x.clone()
    y[:, 50:] = torch.randint(2, V, (2, 25))
    causal, padok = {}, {}
    for name in MODELS:
        m = build_model(name, V, ws[name], TOY).eval()
        with torch.no_grad():
            a1, a2 = hidden(m, x)[:, :50], hidden(m, y)[:, :50]
            causal[name] = torch.allclose(a1, a2, atol=1e-5)
            short = hidden(m, x[:, :40])
            padded = hidden(m, torch.cat([x[:, :40], torch.zeros(2, 23, dtype=torch.long)], 1))[:, :40]
            padok[name] = torch.allclose(short, padded, atol=1e-5)
    c.append((f"every model is causal and right padding changes nothing ({causal}, {padok})", all(causal.values()) and all(padok.values())))
    seen, real = [], F.scaled_dot_product_attention

    def spy(q_, k_, v_, **kw):
        seen.append((q_.stride(-1), k_.stride(-1), v_.stride(-1)))
        return real(q_, k_, v_, **kw)
    F.scaled_dot_product_attention = spy
    try:
        with torch.no_grad():
            hidden(build_model("transformer", V, ws["transformer"], TOY).eval(), x)
    finally:
        F.scaled_dot_product_attention = real
    c.append((f"attention gets q, k, v with last-dimension stride 1, as the GPU's memory-efficient kernel requires ({seen})",
              len(seen) == TOY["layers"] and all(st == (1, 1, 1) for st in seen)))
    # 3. shapes and sizes
    ps = {n: bl.n_params(build_model(n, V, ws[n], TOY)) for n in MODELS}
    steps_ = {n: bl.n_params(build_model(n, V, ws[n] + 1, TOY)) - ps[n] for n in MODELS}
    orders = {n: layer_orders(build_model(n, V, ws[n], TOY)) for n in ("deltanet", "dp22", "dp21")}
    c.append((f"layer orders [1,1] / [2,2] / [2,1] ({orders}); every model's size matched to [2,2] within half an MLP step "
              f"({ps} against {target})", orders == {"deltanet": [1, 1], "dp22": [2, 2], "dp21": [2, 1]}
              and all(abs(ps[n] - target) <= steps_[n] / 2 + 1 for n in MODELS)))
    with tempfile.TemporaryDirectory() as d:
        fres = _toy_dir(d)
        vocab = make_vocab(d)
        train = Split(os.path.join(d, "med_train.jsonl"), vocab)
        # 4. data: no unknown tokens; label positions are query tokens; T2 weighted; batches within budget, every stream once
        raw = [json.loads(l) for l in open(os.path.join(d, "med_train.jsonl"))]
        raw = [r for r in raw if r["labels"]]
        posok = all(r["tokens"][int(lb[0])] not in ("+", "-") and r["tokens"][int(lb[0]) - (0 if r["tokens"][int(lb[0])] == "?ALERT" else 1)] in ("?", "?ALERT")
                    for r, lab in zip(raw, train.labels) for lb in lab)
        w_ok = all((lb[3] == T2_WEIGHT) == (lb[1] == TCODE["T2"]) for lab in train.labels for lb in lab)
        bs = batches_by_budget(train.lengths, 400, random.Random(1))
        flat = sorted(i for b in bs for i in b)
        within = all(max(train.lengths[i] for i in b) * len(b) <= max(400, max(train.lengths[i] for i in b)) for b in bs)
        c.append((f"data: {train.unk} unknown tokens; every label sits on its query token; T2 weighted {T2_WEIGHT}; "
                  f"{len(bs)} batches within the token budget, every stream exactly once",
                  train.unk == 0 and posok and w_ok and within and flat == list(range(len(train.ids)))))
        # 5. the dev subsets read here match the floors (per-kind counts), and scores computed by hand
        dev = Dev(d, "icu", vocab, os.path.join(d, "floors_dev_subsets.json"), os.path.join(d, "floors.json"))
        devm = Dev(d, "med", vocab, os.path.join(d, "floors_dev_subsets.json"), os.path.join(d, "floors.json"))
        judged_icu = sum(m["judged"] for m in dev.meta)
        c.append((f"dev subsets match the floors' per-kind counts (icu problems {dev.check}, med problems {devm.check}; "
                  f"{judged_icu} judged T3 queries; T3 verdict {fres['tasks']['T3']['verdict']})",
                  dev.check == [] and devm.check == [] and judged_icu > 0))
        meta = [{"task": "T1", "kind": "ACTIVE", "judged": True}, {"task": "T1", "kind": "ACTIVE", "judged": False},
                {"task": "T1", "kind": "STOPPED", "judged": True}, {"task": "T1", "kind": "NEVER", "judged": False}]
        sa_full, _ = state_acc(meta, [1, 0, 0, 1], "T1")
        sa_j, _ = state_acc(meta, [1, 0, 0, 1], "T1", lambda m: m["judged"])
        c.append((f"state accuracy by hand: full (0.5 + 0) / 2 = {sa_full}, judged (1 + 0) / 2 = {sa_j}", sa_full == 0.25 and sa_j == 0.5))
        # 6. a model that answers from the query token itself: predictions are taken at the query position
        aid = answer_ids(vocab)
        batch = collate(train, list(range(min(6, len(train.ids)))), "cpu")
        x_, rows, pos, task, tgt, w = batch
        c.append(("predictions are read at the query token (gathered position holds '?ALERT' or a queried drug)",
                  all(int(x_[r, p]) not in (vocab["+"], vocab["-"], vocab["<pad>"]) and (int(x_[r, p]) == vocab["?ALERT"] or int(x_[r, p - 1]) == vocab["?"])
                      for r, p in zip(rows.tolist(), pos.tolist()))))
        # 7. a short training run of every model end to end; a model saved and reloaded gives the same outputs
        ok, info = True, {}
        for name in MODELS:
            ws_t, _ = widths(len(vocab), TOY)
            r, model = train_one(name, "med", 0, train, devm, vocab, ws_t[name], 8, "cpu", eval_every=2, dims=TOY, log_every=4,
                                 save_path=os.path.join(d, f"{name}.pt"), budget=600, verbose=False)
            ck = torch.load(os.path.join(d, f"{name}.pt"), weights_only=False)
            m2 = build_model(name, len(vocab), ck["d_ff"], ck["dims"])
            m2.load_state_dict(ck["state_dict"])
            model.eval(); m2.eval()
            with torch.no_grad():
                same = torch.allclose(hidden(model, x_), hidden(m2, x_))
            ok &= (not r["diverged"]) and same and len(r["curve"]) == 4 and r["final"]["T1"]["primary"] is not None
            info[name] = round(r["loss"][-1][1], 3) if r["loss"] else None
        c.append((f"every model trains end to end, is scored, saved and reloads identically (last losses {info})", ok))
    # 8. decisions on made-up scores
    cur = lambda vals: [(s, {"T1": {"primary": v, "full": v}}) for s, v in zip(range(500, 500 * (len(vals) + 1), 500), vals)]  # noqa: E731
    flat_ = lambda x: cur([x - 0.01, x, x, x, x, x])                                                                            # noqa: E731
    runs = [{"setting": "med", "model": m, "run": i, "diverged": False, "truncated": False, "curve": flat_(base + 0.002 * i)}
            for m, base in (("dp22", 0.90), ("deltanet", 0.84), ("dp21", 0.885), ("transformer", 0.905), ("lstm", 0.55), ("decay", 0.86))
            for i in range(5)]
    floors = {"tasks": {"T1": {"verdict": "SHORTCUT, judged", "best_shortcut_state_accuracy": 0.95},
                        "T2": {"verdict": "NEEDS TRACKING", "best_shortcut_state_accuracy": 0.84},
                        "T3": {"verdict": "SHORTCUT, judged", "best_shortcut_state_accuracy": 0.98}}}
    dd = decide(runs, floors, {"med": 3000, "icu": 3000})["med"]["T1"]
    rising = [dict(r, curve=cur([0.70, 0.72, 0.74, 0.76, 0.80, 0.90])) if r["model"] == "deltanet" else r for r in runs]
    dr = decide(rising, floors, {"med": 3000, "icu": 3000})["med"]["T1"]
    one = decide([r for r in runs if r["run"] == 0], floors, {"med": 3000, "icu": 3000})["med"]["T1"]
    c.append((f"decisions: ORDER MATTERS when [2,2] leads by 0.06 in 5/5 ({dd['order'][0]}); [2,1] {dd['dp21'][0]}; against the "
              f"transformer {dd['vs_baselines']['transformer'][0]}, the LSTM {dd['vs_baselines']['lstm'][0]}; a still-rising [1,1] gives "
              f"{dr['order'][0]}; late average of the last 4 ({late(cur([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), 'T1'):.2f})",
              dd["order"][0] == "ORDER MATTERS" and dd["dp21"][0] == "KEEPS" and dd["vs_baselines"]["transformer"][0] == "NO CLEAR DIFFERENCE"
              and dd["vs_baselines"]["lstm"][0] == "BETTER" and dr["order"][0] == "NOT CONVERGED"
              and abs(late(cur([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]), "T1") - 0.45) < 1e-9 and dd["tracks"]["dp22"] and not dd["tracks"]["lstm"]))
    c.append((f"with one run per model nothing is decided ({one['order'][0]}; [2,1] {one['dp21'][0]})",
              one["order"][0].startswith("INCOMPLETE") and one["dp21"][0].startswith("INCOMPLETE")))
    c.append(("the results hold no identifier or date", m1.LEAK_RE.search(json.dumps(dd)) is None))
    return c


MUTANTS = ["decay_future", "decay_no_decay", "attn_noncausal", "params_unmatched", "label_off_by_one", "t2_unweighted",
           "subset_shift", "late_last3", "attn_strided", "decide_any_n"]      # attn_default_kernel is checked by the GPU smoke (the worst batch), not here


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<17} ({len(failed)} fail: {failed[0][:70] if failed else '-'})", flush=True)
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nstate_bench_train self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def load_res(path):
    return json.load(open(path)) if os.path.exists(path) else {"runs": {}}


def save_res(path, res):
    if m1.LEAK_RE.search(json.dumps(res)):
        sys.exit("STOPPED: the results contain something shaped like an identifier or a date")
    with open(path + ".tmp", "w") as f:
        json.dump(res, f)
    os.replace(path + ".tmp", path)


def smoke(a, device):
    """Each model in each setting for SMOKE_STEPS steps on a dev sample; the worst batch's memory; minutes per 1,000 steps."""
    vocab = make_vocab(a.streams)
    out, ok = {}, True
    for setting in SETTINGS:
        fname = "med" if setting == "med" else "icu"
        train = Split(os.path.join(a.streams, f"{fname}_train.jsonl"), vocab)
        dev = Dev(a.streams, setting, vocab, os.path.join(a.streams, "floors_dev_subsets.json"), a.floors)
        print(f"{setting}: {len(train.ids):,} training streams, unknown tokens {train.unk}; dev check against the floors: "
              f"{dev.check or 'OK'}", flush=True)
        ok &= train.unk == 0 and dev.split.unk == 0 and dev.check == []
        ws, target = widths(len(vocab))
        aid = answer_ids(vocab)
        worst = sorted(range(len(train.ids)), key=lambda i: -train.lengths[i])
        worst = worst[: max(1, BUDGET // train.lengths[worst[0]])]
        for name in a.models.split(","):
            torch.cuda.reset_peak_memory_stats() if device == "cuda" else None
            model = None
            try:
                r, model = train_one(name, setting, 0, train, dev, vocab, ws[name], SMOKE_STEPS, device, eval_every=0, log_every=50)
                loss, _ = loss_and_preds(model, collate(train, worst, device), aid)
                loss.backward()
                err = None if not r.get("oom") else "out of memory during the smoke steps"
            except (torch.cuda.OutOfMemoryError, RuntimeError) as e:          # noqa: PERF203
                err = f"{type(e).__name__}: {str(e).splitlines()[0][:120]}"
                r, loss = {"diverged": True, "params": 0, "layer_orders": None, "final": None, "minutes": 0.0, "eval_minutes": 0.0}, torch.tensor(float("nan"))
            mem = torch.cuda.max_memory_allocated() / 2 ** 30 if device == "cuda" else 0.0
            if err:
                ok = False
                out[f"{setting}|{name}"] = dict(ok=False, error=err, peak_gb=round(mem, 2), worst_batch_tokens=len(worst) * train.lengths[worst[0]])
                print(f"SMOKE {setting} {name:<12} FAIL  {err}  (peak {mem:.2f} GB; worst batch {len(worst)} x {train.lengths[worst[0]]} tokens)", flush=True)
                del model
                torch.cuda.empty_cache() if device == "cuda" else None
                continue
            ev_min = r["eval_minutes"]
            per1k = r["minutes"] / SMOKE_STEPS * 1000
            good = not r["diverged"] and math.isfinite(loss.item()) and mem <= SMOKE_MEM_GB and abs(r["params"] - target) / target < 0.01
            ok &= good
            hours = (per1k * STEPS[setting] / 1000 + ev_min * N_EVALS) / 60
            out[f"{setting}|{name}"] = dict(ok=good, params=r["params"], d_ff=ws[name], orders=r["layer_orders"], min_per_1k_steps=round(per1k, 2),
                                            eval_min=round(ev_min, 2), peak_gb=round(mem, 2), worst_batch_tokens=len(worst) * train.lengths[worst[0]],
                                            hours_per_run_at_default_steps=round(hours, 2), primary=r["final"])
            print(f"SMOKE {setting} {name:<12} {'OK  ' if good else 'FAIL'} params {r['params']:,} (target {target:,})  d_ff {ws[name]}  "
                  f"{per1k:.1f} min / 1,000 steps  eval {ev_min:.2f} min  worst batch {mem:.2f} GB  -> {hours:.2f} h per run at "
                  f"{STEPS[setting]} steps", flush=True)
            del model
            torch.cuda.empty_cache() if device == "cuda" else None
    total = sum(v.get("hours_per_run_at_default_steps", 0) for v in out.values()) * RUNS
    print(f"\nSMOKE {'OK' if ok else 'FAILED'}; the full sweep at the provisional steps would take about {total:.0f} h "
          f"({RUNS} runs per model and setting)")
    save_res(a.out.replace(".json", "_smoke.json"), {"runs": {}, "smoke": out, "ok": ok, "total_hours": total})
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--streams", default=STREAMS)
    ap.add_argument("--floors", default=FLOORS_JSON)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--settings", default="med,icu")
    ap.add_argument("--runs", type=int, default=RUNS)
    ap.add_argument("--steps_med", type=int, default=STEPS["med"])
    ap.add_argument("--steps_icu", type=int, default=STEPS["icu"])
    ap.add_argument("--save_dir", default=None, help="default <streams>/models (outside the repository)")
    ap.add_argument("--device", default=bl.DEVICE)
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    a.streams = os.path.expanduser(a.streams)
    floors = json.load(open(a.floors))
    if a.summary:
        s = summary_text(load_res(a.out), floors)
        print(s)
        open(a.out.replace(".json", "_summary.txt"), "w").write(s + "\n")
        return
    if not m1.data_dir_ok(a.streams):
        sys.exit("the streams must be outside the repository (data use agreement)")
    if not selftest():
        sys.exit("self-test fails; refusing to run")
    if a.smoke:
        sys.exit(0 if smoke(a, a.device) else 1)
    save_dir = os.path.expanduser(a.save_dir or os.path.join(a.streams, "models"))
    if not m1.data_dir_ok(save_dir):
        sys.exit("models trained on credentialed data stay outside the repository")
    os.makedirs(save_dir, exist_ok=True)
    steps = {"med": a.steps_med, "icu": a.steps_icu}
    res = load_res(a.out)
    res["steps"] = steps
    res["runs_planned"] = a.runs
    vocab = make_vocab(a.streams)
    ws, target = widths(len(vocab))
    settings = a.settings.split(",")
    models = a.models.split(",")
    data = {}
    for r_ in range(a.runs):
        for setting in settings:
            for name in models:
                key = f"{setting}|{name}|run{r_}"
                sig = json.dumps(dict(steps=steps[setting], budget=BUDGET, lr=LR, d_ff=ws[name], dims=[D, LAYERS, HEADS, DH]), sort_keys=True)
                if res["runs"].get(key, {}).get("sig") == sig:
                    continue
                if setting not in data:
                    fname = "med" if setting == "med" else "icu"
                    data[setting] = (Split(os.path.join(a.streams, f"{fname}_train.jsonl"), vocab),
                                     Dev(a.streams, setting, vocab, os.path.join(a.streams, "floors_dev_subsets.json"), a.floors))
                    if data[setting][1].check:
                        sys.exit(f"dev subsets do not match the floors: {data[setting][1].check}")
                train, dev = data[setting]
                print(f"\n>>> {key}  (params {target:,}, d_ff {ws[name]})", flush=True)
                r, _ = train_one(name, setting, r_, train, dev, vocab, ws[name], steps[setting], a.device,
                                 eval_every=steps[setting] // N_EVALS, save_path=os.path.join(save_dir, key.replace("|", "_") + ".pt"))
                r["sig"] = sig
                res["runs"][key] = r
                save_res(a.out, res)
                print(f"<<< {key}  " + "  ".join(f"{t} late {_f(late(r['curve'], t))}" for t in SETTINGS[setting])
                      + f"  ({r['minutes']:.1f} min)", flush=True)
    s = summary_text(res, floors)
    print("\n" + s)
    open(a.out.replace(".json", "_summary.txt"), "w").write(s + "\n")


if __name__ == "__main__":
    main()
