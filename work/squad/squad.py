"""Supervised SQuAD for a pretrained WikiText-103 model, following Lee, Lee and Yang (ICLR 2027), Appendix E.2
(PLAN, "WikiText-103 and SQuAD", 28 December).

What the paper fixes, followed here: SQuAD v1.1 (Rajpurkar et al. 2016); 5,000 fine-tuning steps, batch 16, context 1,024;
loss on the answer tokens only; 5% of training contexts held out by hash; 1,000 official-validation questions chosen
by SHA-256 of the question id; context windows of at most 768 tokens with half-window stride; up to 32 greedy answer
tokens; among non-empty window answers the one with the highest mean generated-token log-probability; exact match and
F1 with the official SQuAD normalisation, maximum over the gold answers.
What the paper does not give, fixed here before any run: the prompt (`window + "\\nQuestion: " + q + "\\nAnswer:"`, answer
`" " + text + EOS`); the training window (the first window that holds the whole answer); AdamW betas (0.9, 0.95), weight
decay 0.1, 100 warm-up steps, cosine to 10% (their schedule function), clipping 1, bf16 autocast; learning rate from
{1e-4, 3e-4, 1e-3}, chosen once on the DeltaNet model by exact match on 1,000 held-out questions, then the same for every
model; held-out split: first 8 hex digits of SHA-256(context) mod 100 < 5; decoding stops at EOS or a token with a newline.

  python work/squad/squad.py prepare  --out ~/squad_study/squad
  python work/squad/squad.py finetune --data ~/squad_study/squad --pretrained <run>/final.pt --model deltanet --lr 3e-4 --out <dir>
  python work/squad/squad.py evaluate --data ~/squad_study/squad --checkpoint <dir>/finetuned.pt --model deltanet --split validation
"""
from __future__ import annotations

import argparse
import collections
import contextlib
import hashlib
import json
import math
import os
import random
import re
import string
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

WINDOW, STRIDE, MAX_NEW, CONTEXT = 768, 384, 32, 1024
PAD_TO = 64   # every sequence is padded on the right to a multiple of 64 tokens: the GPU kernels are slow on each new
              # length (diag_speed.py, 29 Dec); the model reads left to right, so the padding changes no output before it
STEPS, BATCH, WARMUP = 5000, 16, 100
LR_GRID = (1e-4, 3e-4, 1e-3)
N_EVAL = 1000


# ---------------------------------------------------------------- official SQuAD v1.1 scoring
def normalize_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def exact_match(pred, gold):
    return float(normalize_answer(pred) == normalize_answer(gold))


def f1(pred, gold):
    p, g = normalize_answer(pred).split(), normalize_answer(gold).split()
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    prec, rec = same / len(p), same / len(g)
    return 2 * prec * rec / (prec + rec)


def best_over(metric, pred, golds):
    return max(metric(pred, g) for g in golds)


# ---------------------------------------------------------------- splits
def h8(text):
    return int(hashlib.sha256(text.encode("utf-8")).hexdigest()[:8], 16)


def is_heldout(context):
    return h8(context) % 100 < 5


def pick_questions(records, n=N_EVAL):
    """The first n questions by SHA-256 of the question id."""
    return sorted(records, key=lambda r: hashlib.sha256(r["id"].encode("utf-8")).hexdigest())[:n]


# ---------------------------------------------------------------- prompts
def window_starts(n):
    """Starts of windows of at most WINDOW tokens, stride STRIDE, covering n tokens."""
    starts, s = [0], 0
    while s + WINDOW < n:
        s += STRIDE
        starts.append(s)
    return starts


def question_ids(tok, q):
    return tok("\nQuestion: " + q.strip() + "\nAnswer:")["input_ids"]


def context_tokens(tok, context):
    e = tok(context, return_offsets_mapping=True)
    return e["input_ids"], e["offset_mapping"]


def answer_span(offsets, start, end):
    """Tokens covering characters [start, end) of the context, or None."""
    toks = [i for i, (a, b) in enumerate(offsets) if a < end and b > start]
    return (toks[0], toks[-1]) if toks else None


def train_row(tok, rec):
    """(prompt ids, target ids) for the first gold answer, or None with the reason."""
    ids, offs = context_tokens(tok, rec["context"])
    text, start = rec["answers"]["text"][0], rec["answers"]["answer_start"][0]
    span = answer_span(offs, start, start + len(text))
    if span is None:
        return None, "answer not found"
    w = next((s for s in window_starts(len(ids)) if s <= span[0] and span[1] < s + WINDOW), None)
    if w is None:
        return None, "answer longer than a window"
    target = tok(" " + text.strip())["input_ids"] + [tok.eos_token_id]
    prompt = ids[w:w + WINDOW] + question_ids(tok, rec["question"])
    if len(target) > MAX_NEW + 1:
        return None, "answer longer than 32 tokens"
    if len(prompt) + len(target) > CONTEXT + 1:
        return None, "longer than the context"
    return (prompt, target), None


# ---------------------------------------------------------------- model pieces
def amp(device):
    return torch.autocast("cuda", dtype=torch.bfloat16) if device.type == "cuda" else contextlib.nullcontext()


def hidden(model, x):
    """Their LMModel.forward up to the final norm."""
    h = model.emb(x)
    for b in model.blocks:
        h = b(h)
    return model.norm(h)


def logits_of(model, h):
    return 30.0 * torch.tanh(model.head(h) / 30.0)           # their soft-capped output


def make_batch(rows, eos, device):
    """Inputs, targets and mask (the answer positions) for prompt + answer rows, padded on the right with EOS."""
    seqs = [p + t for p, t in rows]
    T = -(-(max(len(s) for s in seqs) - 1) // PAD_TO) * PAD_TO
    x = torch.full((len(rows), T), eos, dtype=torch.long)
    y = torch.full((len(rows), T), -100, dtype=torch.long)
    for i, (p, t) in enumerate(rows):
        s = p + t
        x[i, :len(s) - 1] = torch.tensor(s[:-1])
        y[i, len(p) - 1:len(s) - 1] = torch.tensor(t)            # position j predicts token j + 1
    return x.to(device), y.to(device)


def answer_loss(model, x, y, n_total, device):
    """Sum of answer-token cross-entropies divided by the batch's number of answer tokens; head only where needed."""
    with amp(device):
        h = hidden(model, x)
        sel = y != -100
        lg = logits_of(model, h[sel])
    return F.cross_entropy(lg.float(), y[sel], reduction="sum") / n_total


@torch.no_grad()
def generate(model, prompt, tok, device):
    """Greedy answer of at most MAX_NEW tokens; stops at EOS or a newline. Returns (text, mean log-probability)."""
    ids, lps, out = list(prompt), [], []
    for _ in range(MAX_NEW):
        L = len(ids)
        x = torch.tensor([ids + [tok.eos_token_id] * (-(-L // PAD_TO) * PAD_TO - L)], device=device)
        with amp(device):
            lg = logits_of(model, hidden(model, x)[:, L - 1])          # the last real token, not the padding
        lp = torch.log_softmax(lg.float(), -1)[0]
        nxt = int(lp.argmax())
        if nxt == tok.eos_token_id or "\n" in tok.decode([nxt]):
            break
        out.append(nxt)
        lps.append(float(lp[nxt]))
        ids.append(nxt)
    return tok.decode(out).strip(), (sum(lps) / len(lps) if lps else -math.inf)


def answer(model, tok, rec, device):
    """Best non-empty window answer by mean log-probability."""
    ids, _ = context_tokens(tok, rec["context"])
    q = question_ids(tok, rec["question"])
    best = ("", -math.inf)
    for s in window_starts(len(ids)):
        text, score = generate(model, ids[s:s + WINDOW] + q, tok, device)
        if text and score > best[1]:
            best = (text, score)
    return best[0]


def score(model, tok, records, device, log=None):
    model.eval()
    preds, em, fs = {}, [], []
    t0 = time.monotonic()
    for i, r in enumerate(records):
        p = answer(model, tok, r, device)
        preds[r["id"]] = p
        em.append(best_over(exact_match, p, r["answers"]["text"]))
        fs.append(best_over(f1, p, r["answers"]["text"]))
        if log and (i + 1) % 100 == 0:
            log(f"  scored {i + 1}/{len(records)}: exact match {100 * sum(em) / len(em):.2f}, "
                f"F1 {100 * sum(fs) / len(fs):.2f} ({time.monotonic() - t0:.0f} s)")
    return dict(exact_match=100 * sum(em) / len(em), f1=100 * sum(fs) / len(fs), n=len(em)), preds


# ---------------------------------------------------------------- data
def load_records(data, split):
    return json.loads((Path(data) / f"{split}.json").read_text())


def get_tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained("gpt2")


def build_rows(tok, records):
    rows, dropped = [], collections.Counter()
    for r in records:
        row, why = train_row(tok, r)
        if row:
            rows.append(row)
        else:
            dropped[why] += 1
    return rows, dict(dropped)


def splits(data):
    train = load_records(data, "train")
    fit = [r for r in train if not is_heldout(r["context"])]
    held = pick_questions([r for r in train if is_heldout(r["context"])])
    val = pick_questions(load_records(data, "validation"))
    return fit, held, val


# ---------------------------------------------------------------- commands
def cmd_prepare(a):
    from datasets import load_dataset
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("rajpurkar/squad")
    for split in ("train", "validation"):
        recs = [dict(id=r["id"], context=r["context"], question=r["question"],
                     answers=dict(text=list(r["answers"]["text"]), answer_start=list(r["answers"]["answer_start"])))
                for r in ds[split]]
        (out / f"{split}.json").write_text(json.dumps(recs))
        print(f"{split}: {len(recs)} questions")
    fit, held, val = splits(out)
    print(f"training questions {len(fit)}, held-out questions scored {len(held)}, validation questions scored {len(val)}")
    tok = get_tokenizer()
    rows, dropped = build_rows(tok, fit)
    found = sum(normalize_answer(tok.decode(t[:-1])) == normalize_answer(r["answers"]["text"][0])
                for (p, t), r in zip(rows, [r for r in fit if train_row(tok, r)[0]]))
    lengths = sorted(len(p) + len(t) for p, t in rows)
    multi = sum(len(window_starts(len(context_tokens(tok, r["context"])[0]))) > 1 for r in val)
    print(f"GPT-2 tokenizer: {len(rows)} training rows, dropped {dropped}; answer tokens decode to the answer in "
          f"{found}/{len(rows)}; row length median {lengths[len(lengths) // 2]}, max {lengths[-1]}; "
          f"validation questions with more than one window {multi}/{len(val)}")


def cmd_finetune(a, build=None, tok=None):
    import models
    import train_lm
    build = build or models.build
    tok = tok or get_tokenizer()
    device = torch.device(a.device)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if (out / "finetuned.pt").exists():
        print(f"FINISHED already: {out / 'finetuned.pt'}")
        return
    fit, _, _ = splits(a.data)
    rows, dropped = build_rows(tok, fit)
    print(f"{len(rows)} training rows; dropped {dropped}", flush=True)
    order = list(range(len(rows)))
    random.Random(a.seed).shuffle(order)
    model = build(a.model, a.seed).to(device)
    model.load_state_dict(torch.load(a.pretrained, map_location=device, weights_only=False)["model"])
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.1)
    setting = dict(model=a.model, seed=a.seed, lr=a.lr, steps=a.steps, pretrained=str(a.pretrained))
    start = 0
    last = out / "last.pt"
    if last.exists():
        st = torch.load(last, map_location=device, weights_only=False)
        if st["setting"] != setting:
            sys.exit(f"STOPPED: {last} was made with other settings")
        model.load_state_dict(st["model"])
        opt.load_state_dict(st["opt"])
        start = st["step"]
        print(f"CONTINUING after step {start}", flush=True)
    model.train()
    t0, s0 = time.monotonic(), start
    for step in range(start, a.steps):
        for g in opt.param_groups:
            g["lr"] = train_lm.cosine_lr(step, a.steps, a.lr, WARMUP)
        batch = [rows[order[(step * BATCH + i) % len(rows)]] for i in range(BATCH)]
        n_total = sum(len(t) for _, t in batch)
        opt.zero_grad(set_to_none=True)
        loss = 0.0
        for i in range(0, BATCH, a.micro_bs):
            x, y = make_batch(batch[i:i + a.micro_bs], tok.eos_token_id, device)
            l = answer_loss(model, x, y, n_total, device)
            l.backward()
            loss += l.item()
        if not math.isfinite(loss):
            raise FloatingPointError("non-finite loss")
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        done = step + 1
        stopping = bool(a.stop_after) and done - start >= a.stop_after
        if done % 50 == 0 or done == a.steps or (stopping and done > s0):
            if device.type == "cuda":
                torch.cuda.synchronize()
            per = (time.monotonic() - t0) / (done - s0)             # since the last line, so compilation is not counted twice
            mem = torch.cuda.max_memory_allocated() / 2**30 if device.type == "cuda" else 0.0
            print(f"step {done}/{a.steps} | answer loss {loss:.4f} | {per:.2f} s/step | peak {mem:.2f} GB | "
                  f"about {(a.steps - done) * per / 3600:.1f} h left", flush=True)
            t0, s0 = time.monotonic(), done
        if done % a.save_every == 0 or done == a.steps:
            torch.save(dict(model=model.state_dict(), opt=opt.state_dict(), step=done, setting=setting), str(last) + ".part")
            os.replace(str(last) + ".part", last)
        if a.stop_after and done - start >= a.stop_after:
            print(f"STOPPED after {a.stop_after} steps as asked", flush=True)
            return
    torch.save(dict(model=model.state_dict(), setting=setting), str(out / "finetuned.pt") + ".part")
    os.replace(str(out / "finetuned.pt") + ".part", out / "finetuned.pt")
    last.unlink(missing_ok=True)
    print("FINISHED fine-tuning", flush=True)


def cmd_evaluate(a, build=None, tok=None):
    import models
    build = build or models.build
    tok = tok or get_tokenizer()
    device = torch.device(a.device)
    _, held, val = splits(a.data)
    recs = {"heldout": held, "validation": val}[a.split][:a.limit]
    model = build(a.model, 0).to(device)
    model.load_state_dict(torch.load(a.checkpoint, map_location=device, weights_only=False)["model"])
    res, preds = score(model, tok, recs, device, log=lambda s: print(s, flush=True))
    res.update(split=a.split, model=a.model, checkpoint=str(a.checkpoint))
    out = Path(a.checkpoint).parent
    (out / f"scores_{a.split}.json").write_text(json.dumps(res, indent=2))
    (out / f"predictions_{a.split}.json").write_text(json.dumps(preds, indent=1))
    print(f"{a.split}: exact match {res['exact_match']:.2f}, F1 {res['f1']:.2f} on {res['n']} questions", flush=True)
    return res


def main(argv=None, build=None, tok=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    q = sub.add_parser("prepare")
    q.add_argument("--out", required=True)
    q = sub.add_parser("finetune")
    for k in ("--data", "--pretrained", "--model", "--out"):
        q.add_argument(k, required=True)
    q.add_argument("--lr", type=float, required=True)
    q.add_argument("--seed", type=int, default=1234)
    q.add_argument("--steps", type=int, default=STEPS)
    q.add_argument("--micro_bs", type=int, default=2)
    q.add_argument("--save_every", type=int, default=200)
    q.add_argument("--stop_after", type=int)
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    q = sub.add_parser("evaluate")
    for k in ("--data", "--checkpoint", "--model"):
        q.add_argument(k, required=True)
    q.add_argument("--split", choices=["heldout", "validation"], required=True)
    q.add_argument("--limit", type=int, default=N_EVAL)
    q.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args(argv)
    if a.cmd == "prepare":
        return cmd_prepare(a)
    if a.cmd == "finetune":
        return cmd_finetune(a, build, tok)
    return cmd_evaluate(a, build, tok)


if __name__ == "__main__":
    main()
