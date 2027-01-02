"""SCONE (Long et al., ACL 2016): five instructions in English change a small world; predict the world after each of them.

Input: the first world, then the instructions, each followed by a marker. The model never sees a later world: it must carry the
state itself (published systems are given the current world at every step). Output at each marker: the whole world, slot by
slot. Score: share of examples whose world after instruction 5 is entirely right, the published measure ("5utts").
Data: https://github.com/lil-lab/scone (CC BY-SA 4.0). The test files are refused unless --final is given.

  python work/exp_scone.py --selftest --data <scone>/data
  python work/exp_scone.py --data <scone>/data --domains tangrams --models 1-1,2-2,lstm,blind --seeds 1,2,3 --out results/x.json
Models: 1-1, 2-1, 2-2, ... = our layer (work/boxes_lib.py) with that many factors per layer; attn, lstm = the same blocks with
attention or an LSTM; blind = 2-2 shown only the first world and the current instruction (it cannot track anything).
"""
import argparse
import json
import math
import os
import random
import re
import statistics as st
import sys
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from boxes_lib import DEVICE, Block, RMSNorm, n_params  # noqa: E402

SLOTS = {"alchemy": (7, 4), "scene": (10, 2), "tangrams": (5, 1)}      # things in the world, symbols for each
MAX_TURNS = 5


def world(env, domain):
    """'1:yy 2:ooo 3:_' -> a list of slots * symbols characters; '_' is empty."""
    n, w = SLOTS[domain]
    out = ["_"] * (n * w)
    for part in env.split():
        i, what = part.split(":")
        if domain == "tangrams" and what == "_":
            continue
        what = what.replace("_", "") if domain == "alchemy" else what
        if len(what) > w or not 1 <= int(i) <= n:
            raise ValueError(f"unexpected world: {env}")
        for j, c in enumerate(what):
            out[(int(i) - 1) * w + j] = c
    return out


def words(text):
    return re.findall(r"[a-z]+|\d+|[^\sa-z\d]", text.lower())


def read(folder, domain, split, final=False):
    if split == "test" and not final:
        raise SystemExit("the test file is read once, at the end: pass --final")
    with open(os.path.join(folder, domain, f"{split}_sequences.json")) as fh:
        raw = json.load(fh)
    return [([world(e["initial_env"], domain)] + [world(u["after_env"], domain) for u in e["utterances"]],
             [words(u["instruction"]) for u in e["utterances"]]) for e in raw]


class Coder:
    """Vocabulary from the training part only."""
    def __init__(self, train, domain):
        self.width = len(train[0][0][0])
        count = {}
        for _, ins in train:
            for t in (w for i in ins for w in i):
                count[t] = count.get(t, 0) + 1
        self.symbols = sorted({c for ws, _ in train for w in ws for c in w})
        self.sym = {c: i for i, c in enumerate(self.symbols)}
        names = ["<pad>", "<unk>", "<q>"] + [f"s{p}:{c}" for p in range(self.width) for c in self.symbols]
        self.tok = {t: i for i, t in enumerate(names + ["w:" + t for t in sorted(count) if count[t] > 1])}

    def sequence(self, worlds, ins):
        ids = [self.tok[f"s{p}:{c}"] for p, c in enumerate(worlds[0])]
        marks = []
        for i in ins:
            ids += [self.tok.get("w:" + t, 1) for t in i] + [2]
            marks.append(len(ids) - 1)
        return ids, marks, [[self.sym.get(c, -1) for c in w] for w in worlds[1:]]

    def rows(self, data, blind=False):
        if not blind:
            return [self.sequence(*e) for e in data]
        return [self.sequence([ws[0], ws[t + 1]], [ins[t]]) for ws, ins in data for t in range(len(ins))]


def batch(rows, device=DEVICE):
    T = max(len(r[0]) for r in rows)
    x = torch.zeros(len(rows), T, dtype=torch.long)
    for i, r in enumerate(rows):
        x[i, :len(r[0])] = torch.tensor(r[0])
    return x.to(device), torch.tensor([r[1] for r in rows], device=device), torch.tensor([r[2] for r in rows], device=device)


def relabel(x, y, coder, gen):
    """Tangrams: rename the five shapes at random in each example, in the first world and in all answers. The text never names a shape,
    so the example stays right. x: (B, T) token ids; y: (B, turns, slots) symbols. '_' (empty) keeps its name."""
    K, W = len(coder.symbols), coder.width
    empty = coder.sym["_"]
    named = [c for c in range(K) if c != empty]
    to = torch.arange(K).repeat(len(x), 1)
    for r in to:
        r[named] = torch.tensor(named)[torch.randperm(len(named), generator=gen)]
    to, x = to.to(x.device), x.clone()
    first = 3 + K * torch.arange(W, device=x.device)
    x[:, :W] = first + to.gather(1, x[:, :W] - first)
    return x, to.gather(1, y.flatten(1)).view_as(y)


class LSTMBlock(nn.Module):
    def __init__(self, d, d_ff):
        super().__init__()
        self.n1, self.rnn, self.n2 = RMSNorm(d), nn.LSTM(d, d, batch_first=True), RMSNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, d_ff, bias=False), nn.SiLU(), nn.Linear(d_ff, d, bias=False))

    def forward(self, x):
        x = x + self.rnn(self.n1(x))[0]
        return x + self.mlp(self.n2(x))


class Tracker(nn.Module):
    def __init__(self, coder, model, d=128, heads=4, dropout=0.1):
        super().__init__()
        self.shape = (coder.width, len(coder.symbols))
        self.emb, self.drop = nn.Embedding(len(coder.tok), d), nn.Dropout(dropout)
        nn.init.normal_(self.emb.weight, std=0.02)
        kind = "2-2" if model == "blind" else model
        if kind == "lstm":
            blocks = [LSTMBlock(d, 2 * d) for _ in range(2)]
        elif kind == "attn":
            blocks = [Block(d, heads, d // heads, "attn", None, 1, 2 * d, 32, 4, True) for _ in range(2)]
        else:
            blocks = [Block(d, heads, d // heads, "delta", None, int(k), 2 * d, 32, 4, True) for k in kind.split("-")]
        self.blocks, self.norm, self.head = nn.ModuleList(blocks), RMSNorm(d), nn.Linear(d, self.shape[0] * self.shape[1])

    def forward(self, x, marks):
        h = self.drop(self.emb(x))
        for b in self.blocks:
            h = h + self.drop(b(h) - h)
        h = self.norm(h).gather(1, marks[..., None].expand(-1, -1, h.shape[-1]))
        return self.head(h).unflatten(-1, self.shape)           # (examples, turns, slots, symbols)


@torch.no_grad()
def score(net, rows, turns, bs=128):
    """Share of examples with the whole world right after each turn."""
    net.eval()
    ok = []
    for i in range(0, len(rows), bs):
        x, m, y = batch(rows[i:i + bs])
        ok.append((net(x, m).argmax(-1) == y).all(-1).reshape(-1))
    net.train()
    return torch.cat(ok).reshape(-1, turns).float().mean(0).tolist()


def train(data, dev, domain, model, seed, a):
    """7% of the training examples are held out to choose the epoch (as in Suhr and Artzi); dev is scored once, at that epoch."""
    order = list(range(len(data)))
    random.Random(0).shuffle(order)                             # the same held-out examples for every model and seed
    cut = round(0.07 * len(data))
    held, fit = [data[i] for i in order[:cut]], [data[i] for i in order[cut:]]
    coder, blind = Coder(fit, domain), model == "blind"
    torch.manual_seed(seed)
    rng, gen = random.Random(seed), torch.Generator().manual_seed(seed)
    net = Tracker(coder, model, a.d, a.heads, a.dropout).to(DEVICE)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    rows, val = coder.rows(fit, blind), coder.rows(held, blind)
    bs = a.batch * (MAX_TURNS if blind else 1)
    total = a.epochs * math.ceil(len(rows) / bs)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / (0.05 * total), 0.5 * (1 + math.cos(math.pi * s / total))))
    best, curve, t0 = (-1.0, 0, None), [], time.time()
    for ep in range(1, a.epochs + 1):
        rng.shuffle(rows)
        for i in range(0, len(rows), bs):
            x, m, y = batch(rows[i:i + bs])
            if a.relabel and domain == "tangrams":
                x, y = relabel(x, y, coder, gen)
            loss = F.cross_entropy(net(x, m).flatten(0, 2), y.flatten(), ignore_index=-1)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
        s = score(net, val, MAX_TURNS)[-1]
        curve.append(round(s, 4))
        if s > best[0]:
            best = (s, ep, {k: v.detach().clone() for k, v in net.state_dict().items()})
    net.load_state_dict(best[2])
    return {"domain": domain, "model": model, "seed": seed, "held_out": best[0], "epoch": best[1], "curve": curve, "loss": loss.item(),
            "by_turn": score(net, coder.rows(dev, blind), MAX_TURNS), "parameters": n_params(net), "minutes": round((time.time() - t0) / 60, 1)}


def selftest(folder):
    """Each check must also fail on a deliberately broken version."""
    n = 0
    for dom, env, want in (("alchemy", "1:yy 2:ooo 3:pppp 4:_ 5:g 6:r 7:_", "yy__ooo_pppp____g___r_______"),
                           ("scene", "1:bo 2:__ 10:o_", "bo________________o_"), ("tangrams", "1:A 2:C 3:B", "ACB__")):
        assert "".join(world(env, dom)) == want, (dom, "".join(world(env, dom)))
        n += 1
    try:
        read(folder, "scene", "test")
        raise AssertionError("the test file was read")
    except SystemExit:
        n += 1
    for dom in SLOTS:
        data = read(folder, dom, "train")
        assert all(len(ws) == 6 and len(i) == 5 for ws, i in data)
        c = Coder(data, dom)
        e = data[1]
        ids, marks, y = c.sequence(*e)
        assert [ids[m] for m in marks] == [2] * 5 and [c.symbols[k] for k in y[-1]] == e[0][-1]
        x, m, _ = batch([(ids, marks, y)], "cpu")
        for model in ("2-1", "lstm", "attn"):
            torch.manual_seed(0)
            net = Tracker(c, model, 32, 4, 0.0)
            base = net(x, m)
            later = x.clone()
            later[0, marks[1] + 1:] = 5                          # later words must not change earlier answers
            assert torch.allclose(net(later, m)[0, :2], base[0, :2], atol=1e-5), "the model sees the future"
            early = x.clone()
            early[0, c.width] = 5                                # an early word must reach the last answer
            assert ids[c.width] != 5 and not torch.equal(net(early, m)[0, 4], base[0, 4]), "the past is lost"
            n += 2
        if dom == "tangrams":
            X, _, Y = batch([(ids, marks, y)] * 50, "cpu")
            nx, ny = relabel(X, Y, c, torch.Generator().manual_seed(0))
            assert (nx[:, c.width:] == X[:, c.width:]).all() and len({tuple(r.tolist()) for r in nx}) > 20
            for r, q in zip(nx, ny):                            # the same renaming must turn the old worlds into the new ones
                new = [(int(t) - 3) % len(c.symbols) for t in r[:c.width]]
                name = {c.sym[k]: v for k, v in zip(e[0][0], new)}
                name[c.sym["_"]] = c.sym["_"]
                assert len(set(name.values())) == len(name) and [[name[k] for k in t] for t in y] == q.tolist()
            n += 1
        b = c.rows([e], True)
        assert len(b) == 5 and all(r[0][:c.width] == ids[:c.width] and len(r[1]) == 1 for r in b) and b[4][2][0] == y[4]
        n += 1
    print(f"SELF-TEST: {n} checks passed")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--selftest", action="store_true")
    p.add_argument("--domains", default="tangrams,alchemy,scene")
    p.add_argument("--models", default="1-1,2-2,lstm,blind")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--d", type=int, default=128)
    p.add_argument("--heads", type=int, default=4)
    p.add_argument("--relabel", action="store_true", help="tangrams: random names for the shapes in every training example")
    p.add_argument("--out")
    a = p.parse_args()
    if a.selftest:
        return selftest(a.data)
    setting = {k: v for k, v in vars(a).items() if k in ("epochs", "batch", "lr", "dropout", "d", "heads", "relabel")}
    done = json.load(open(a.out)) if a.out and os.path.exists(a.out) else []
    for seed in map(int, a.seeds.split(",")):
        for dom in a.domains.split(","):
            data, dev = read(a.data, dom, "train"), read(a.data, dom, "dev")
            for model in a.models.split(","):
                if any((r["domain"], r["model"], r["seed"], r["setting"]) == (dom, model, seed, setting) for r in done):
                    continue
                r = {**train(data, dev, dom, model, seed, a), "setting": setting}
                done.append(r)
                print(f"{dom} {model} run {seed}: dev after 1..5 instructions {[round(100 * x, 1) for x in r['by_turn']]}, held out "
                      f"{100 * r['held_out']:.1f} at epoch {r['epoch']} of {a.epochs}, loss {r['loss']:.3f}, {r['minutes']} min", flush=True)
                if a.out:
                    with open(a.out + ".part", "w") as fh:
                        json.dump(done, fh, indent=1)
                    os.replace(a.out + ".part", a.out)
    for dom in a.domains.split(","):
        for model in a.models.split(","):
            v = sorted(100 * r["by_turn"][-1] for r in done if (r["domain"], r["model"], r["setting"]) == (dom, model, setting))
            if v:
                print(f"{dom:<9}{model:<6} dev, all five instructions: median {st.median(v):.1f}  runs {[round(x, 1) for x in v]}")


if __name__ == "__main__":
    main()
