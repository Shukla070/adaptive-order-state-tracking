"""Checks of squad.py on CPU: a small byte-level BPE tokenizer trained here (the same kind as GPT-2's), made-up records in
SQuAD's format, and a tiny model (their attention arm). The real run uses GPT-2's tokenizer and SQuAD v1.1.
  python work/squad/test_squad.py              -> every check passes
  python work/squad/test_squad.py --broken X   -> a deliberately broken version; its check must fail
"""
import argparse
import json
import math
import random
import shutil
import tempfile
from pathlib import Path

import torch

import squad as S
from models import flm

BROKEN = ["label_shift", "no_token_weight", "first_window", "keep_articles", "split_by_question", "no_newline_stop",
          "read_padding"]


def tokenizer(texts):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers
    from transformers import PreTrainedTokenizerFast
    t = Tokenizer(models.BPE())
    t.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    t.decoder = decoders.ByteLevel()
    t.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=600, special_tokens=["<|endoftext|>"],
                                                     initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    return PreTrainedTokenizerFast(tokenizer_object=t, eos_token="<|endoftext|>")


def records(n, rng, long_every=7):
    words = "river city king paper stone light music north garden energy market history bridge winter".split()
    recs = []
    for i in range(n):
        sent = [" ".join(rng.choice(words) for _ in range(rng.randint(6, 14))) + "." for _ in range(rng.randint(3, 8))]
        if i % long_every == 0:
            sent = sent * 40                                    # a context longer than one window
        ans = f"the {rng.choice(words)} {rng.choice(words)} of {1000 + i}"
        k = rng.randrange(len(sent))
        sent.insert(k, f"It was {ans}.")
        ctx = " ".join(sent)
        recs.append(dict(id=f"q{i:05d}", context=ctx, question=f"What was it number {i}?",
                         answers=dict(text=[ans, ans.replace("the ", "")], answer_start=[ctx.index(ans), ctx.index(ans) + 4])))
    return recs


def tiny(name, seed):
    torch.manual_seed(seed)
    return flm.LMModel("attn", vocab=600, d_model=32, n_layers=2, d_state=8, k=2, mlp_hidden=64)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--broken", choices=BROKEN)
    a = ap.parse_args()
    b = a.broken
    if b == "label_shift":
        orig = S.make_batch
        def mb(rows, eos, device):
            x, y = orig(rows, eos, device)
            return x, torch.roll(y, 1, 1)
        S.make_batch = mb
    if b == "no_token_weight":
        S.answer_loss = lambda model, x, y, n, device: torch.nn.functional.cross_entropy(
            S.logits_of(model, S.hidden(model, x)[y != -100]).float(), y[y != -100])
    if b == "first_window":
        def ans(model, tok, rec, device):
            ids, _ = S.context_tokens(tok, rec["context"])
            return S.generate(model, ids[:S.WINDOW] + S.question_ids(tok, rec["question"]), tok, device)[0]
        S.answer = ans
    if b == "keep_articles":
        S.normalize_answer = lambda s: " ".join("".join(c for c in s.lower() if c not in set(S.string.punctuation)).split())
    if b == "no_newline_stop":
        import inspect
        src = inspect.getsource(S.generate).replace(' or "\\n" in tok.decode([nxt])', "")
        assert src != inspect.getsource(S.generate)
        exec(src, S.__dict__)
    if b == "read_padding":             # the next token read at the end of the padding, not at the last real token
        import inspect
        src = inspect.getsource(S.generate).replace("[:, L - 1]", "[:, -1]")
        assert src != inspect.getsource(S.generate)
        exec(src, S.__dict__)
    if b == "split_by_question":
        S.is_heldout = lambda ctx: random.random() < 0.05
    n = 0
    rng = random.Random(0)
    recs = records(140, rng)
    tok = tokenizer([r["context"] + " " + r["question"] for r in recs])
    eos = tok.eos_token_id

    # 1. official scoring
    assert S.exact_match("The Eiffel Tower!", "eiffel   tower") == 1.0
    assert S.exact_match("a dog", "dog") == 1.0 and S.exact_match("dogs", "dog") == 0.0
    assert abs(S.f1("the big red dog", "red dog") - 2 * (1 * 2 / 3) / (1 + 2 / 3)) < 1e-9
    assert S.best_over(S.exact_match, "1941", ["in 1941", "1941"]) == 1.0 and S.f1("", "x") == 0.0
    n += 1
    # 2. windows cover every token, at most 768 each, stride 384
    for m in (1, 768, 769, 1152, 1153, 3000):
        st = S.window_starts(m)
        assert st[0] == 0 and all(y - x == S.STRIDE for x, y in zip(st, st[1:])) and st[-1] + S.WINDOW >= m
        assert len(st) == 1 or st[-2] + S.WINDOW < m
    n += 1
    # 3. training rows: the answer is inside the window and the target is the answer + EOS
    rows, dropped = S.build_rows(tok, recs)
    assert len(rows) == len(recs) and not dropped, dropped
    for (p, t), r in zip(rows, recs):
        assert t[-1] == eos and tok.decode(t[:-1]).strip() == r["answers"]["text"][0]
        assert r["answers"]["text"][0] in tok.decode(p), "answer not in the window"
        assert len(p) + len(t) <= S.CONTEXT + 1
    assert any(len(S.context_tokens(tok, r["context"])[0]) > S.WINDOW for r in recs)
    n += 1
    # 4. labels sit exactly on the answer tokens
    x, y = S.make_batch(rows[:5], eos, torch.device("cpu"))
    for i, (p, t) in enumerate(rows[:5]):
        assert y[i][y[i] != -100].tolist() == t and x[i, len(p) - 1].item() == p[-1]
        assert (y[i] != -100).nonzero()[0].item() == len(p) - 1
    n += 1
    # 5. hidden + head equals their forward
    m = tiny("x", 0)
    with torch.no_grad():
        assert torch.allclose(S.logits_of(m, S.hidden(m, x)), m(x), atol=1e-5)
    n += 1
    # 6. token-weighted loss is the same in micro-batches as in one batch
    batch = rows[:8]
    nt = sum(len(t) for _, t in batch)
    whole = S.answer_loss(m, *S.make_batch(batch, eos, torch.device("cpu")), nt, torch.device("cpu"))
    parts = sum(S.answer_loss(m, *S.make_batch(batch[i:i + 2], eos, torch.device("cpu")), nt, torch.device("cpu"))
                for i in range(0, 8, 2))
    assert abs(whole.item() - parts.item()) < 1e-5, "micro-batches change the loss"
    n += 1
    # 7. greedy generation stops at EOS or a newline; mean log-probability; best window chosen
    nl = next(i for i in range(len(tok)) if "\n" in tok.decode([i]))
    plan = {}
    def fake_logits(model, h):
        L = h.shape[0]
        out = torch.full((L, len(tok)), -5.0)
        want = plan["seq"][min(plan["i"], len(plan["seq"]) - 1)]
        plan["i"] += 1
        out[:, want] = 5.0
        return out
    real = S.logits_of
    S.logits_of = fake_logits
    hid = S.hidden
    S.hidden = lambda model, x: torch.zeros(x.shape[0], x.shape[1], 1)
    a_tok, b_tok = tok(" stone")["input_ids"][0], tok(" light")["input_ids"][0]
    plan.update(seq=[a_tok, b_tok, nl, a_tok], i=0)
    text, lp = S.generate(None, [1, 2], tok, torch.device("cpu"))
    assert text == "stone light", f"did not stop at the newline: {text!r}"
    assert abs(lp - torch.log_softmax(torch.tensor([5.0] + [-5.0] * (len(tok) - 1)), 0)[0].item()) < 1e-5
    plan.update(seq=[eos], i=0)
    assert S.generate(None, [1], tok, torch.device("cpu"))[0] == ""
    S.logits_of, S.hidden = real, hid
    long = next(r for r in recs if len(S.context_tokens(tok, r["context"])[0]) > S.WINDOW + S.STRIDE)
    calls = iter([("first", -3.0), ("", 0.0), ("best", -0.5), ("third", -1.0)] + [("x", -9.0)] * 1000)
    g = S.generate
    S.generate = lambda model, prompt, tok, device: next(calls)
    assert S.answer(None, tok, long, torch.device("cpu")) == "best", "not the best window"
    S.generate = g
    n += 1
    # 7b. padding to a multiple of PAD_TO changes nothing: batches are padded, and greedy answers equal those of an
    # unpadded reference (the tiny model is causal, as every model of the study is)
    assert x.shape[1] % S.PAD_TO == 0 and x.shape[1] > max(len(p) + len(t) for p, t in rows[:5]) - 1 - S.PAD_TO
    def reference(model, prompt):
        ids, out = list(prompt), []
        with torch.no_grad():
            for _ in range(S.MAX_NEW):
                nxt = int(S.logits_of(model, S.hidden(model, torch.tensor([ids]))[:, -1])[0].argmax())
                if nxt == eos or "\n" in tok.decode([nxt]):
                    break
                out.append(nxt); ids.append(nxt)
        return tok.decode(out).strip()
    mg = tiny("x", 3)
    for w in (0.0, 0.2):                                     # untrained, and with a bias towards "stone" so answers are long
        with torch.no_grad():
            mg.head.weight[a_tok] += w
        for r in recs[:6]:
            prompt = S.context_tokens(tok, r["context"])[0][:100] + S.question_ids(tok, r["question"])
            assert S.generate(mg, prompt, tok, torch.device("cpu"))[0] == reference(mg, prompt), "padding changes the answer"
    n += 1
    # 8. splits: held out by context; 1,000 questions by hash of the id
    tmp = Path(tempfile.mkdtemp())
    try:
        many = records(400, random.Random(1), long_every=1000)
        for r in many[::3]:
            r["context"] = many[0]["context"]                 # several questions on one context
        (tmp / "train.json").write_text(json.dumps(many))
        (tmp / "validation.json").write_text(json.dumps(recs))
        fit, held, val = S.splits(tmp)
        assert not ({r["context"] for r in fit} & {r["context"] for r in S.load_records(tmp, "train") if S.is_heldout(r["context"])})
        assert not ({r["context"] for r in fit} & {r["context"] for r in held}), "a held-out context is also trained on"
        assert [r["id"] for r in val] == sorted((r["id"] for r in recs), key=lambda i: S.hashlib.sha256(i.encode()).hexdigest())[:1000]
        n += 1
        # 9. fine-tuning end to end on CPU, interrupted and continued = uninterrupted; evaluation runs
        (tmp / "pre").mkdir()
        torch.save(dict(model=tiny("x", 0).state_dict()), tmp / "pre" / "final.pt")
        base = ["finetune", "--data", str(tmp), "--pretrained", str(tmp / "pre" / "final.pt"), "--model", "tiny",
                "--lr", "1e-3", "--steps", "6", "--micro_bs", "4", "--save_every", "2", "--device", "cpu"]
        S.main(base + ["--out", str(tmp / "ft_a")], build=tiny, tok=tok)
        S.main(base + ["--out", str(tmp / "ft_b"), "--stop_after", "3"], build=tiny, tok=tok)
        S.main(base + ["--out", str(tmp / "ft_b")], build=tiny, tok=tok)
        A = torch.load(tmp / "ft_a" / "finetuned.pt", weights_only=False)["model"]
        B = torch.load(tmp / "ft_b" / "finetuned.pt", weights_only=False)["model"]
        assert all(torch.allclose(A[k], B[k], atol=1e-6) for k in A), "an interrupted fine-tune differs"
        res = S.main(["evaluate", "--data", str(tmp), "--checkpoint", str(tmp / "ft_a" / "finetuned.pt"), "--model", "tiny",
                      "--split", "validation", "--limit", "5", "--device", "cpu"], build=tiny, tok=tok)
        assert res["n"] == 5 and 0 <= res["f1"] <= 100
        n += 1
    finally:
        shutil.rmtree(tmp)
    print(f"SQUAD SELF-TEST: {n} checks passed" + (f" (broken version {b} NOT caught)" if b else ""))


if __name__ == "__main__":
    main()
