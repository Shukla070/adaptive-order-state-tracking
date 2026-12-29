"""Per-drug scores for a saved medication-task model: precision, recall, F1, wrong drugs per
answer, exact match, and examples of right and wrong answers.

The model writes each answer freely (greedy decoding, one token at a time, until "."), and the
answer is read as a set of drugs. Scores on the dev split (the test split is not read):
  exact match      the whole list right (must equal the exact match the training run recorded,
                   which is computed with the true answer fed in: the two agree example by example
                   for a correct implementation -- checked)
  precision        of the drugs the model wrote, the share that are on the true list
  recall           of the drugs on the true list, the share the model wrote
  F1               2PR / (P + R); "micro" pools every drug of every answer, "per answer" averages
                   each answer's F1 (an empty answer for an empty list counts as F1 = 1)
  wrong per answer drugs written but not on the list + drugs on the list but not written
  malformed        answers that are not "drug and drug ... ." or "none ." (counted, then scored on
                   the drug tokens they contain)
Broken down by number of changes in the window (0 .. 4, 5+), by final list length, and for the
"hard" examples (3+ changes, no shortcut answers them).

Synthetic data only. Reads a checkpoint written by work/exp_med_gate.py.

    python work/score_med_drugs.py --selftest
    python work/score_med_drugs.py --checkpoint checkpoints/med_gate/gate_K3_seed0.pt \\
        --out results/med_drug_scores_gate_seed0.json [--limit N] [--device cpu]
"""

import argparse
import collections
import json
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
import boxes_lib as bl  # noqa: E402
import med_baselines as mb  # noqa: E402
import med_lib as ml  # noqa: E402
import exp_med_gate as mg  # noqa: E402

import torch  # noqa: E402

MAX_NEW = 48          # longest true answer in dev is 34 tokens with the final "."
MUTANT = None

# ----------------------------------------------------------------------------- reading answers


def parse_answer(tokens):
    """Generated tokens (strings, up to and including '.') -> (set of drugs, malformed?)."""
    if tokens and tokens[-1] == ".":
        body = tokens[:-1]
    else:
        body = list(tokens)
    if body == ["none"]:
        return set(), False
    drugs = [t for i, t in enumerate(body) if i % 2 == 0]
    links = [t for i, t in enumerate(body) if i % 2 == 1]
    well = (bool(tokens) and tokens[-1] == "." and len(body) % 2 == 1 and all(l == "and" for l in links)
            and all(d not in ("and", "none", ".") for d in drugs)
            and (len(set(drugs)) == len(drugs) or MUTANT == "duplicates_allowed"))
    found = {t for t in body if t not in ("and", "none", ".")}
    if MUTANT == "parse_keeps_and":
        found = set(body)
    return found, not well


def true_drugs(row):
    a = mb.answer_text(row)
    return set() if a == "none" else set(a.split(" and "))


def counts(pred, true):
    tp = len(pred & true)
    return tp, len(pred) - tp, len(true) - tp


def f1_from(tp, fp, fn):
    if tp + fp + fn == 0:
        return 1.0
    return 2 * tp / (2 * tp + fp + fn)


def _f(x):
    return "  n/a" if x is None else f"{x:.3f}"


def summarise(items):
    """items: [(pred_set, true_set, malformed)] -> dict of scores."""
    if not items:
        return None
    TP = FP = FN = 0
    per_f1, exact, wrong, bad = [], 0, 0, 0
    for p, t, m in items:
        tp, fp, fn = counts(p, t)
        TP, FP, FN = TP + tp, FP + fp, FN + fn
        per_f1.append(f1_from(tp, fp, fn))
        exact += (p == t) and not m
        wrong += fp + fn
        bad += m
    # pooled scores are undefined (None, printed n/a) when they would divide by zero, and for a group
    # whose true lists are all empty: there is no recall, and precision would only say "every drug
    # written is wrong", which wrong drugs per answer already reports
    if MUTANT == "empty_as_zero":            # the old convention: 0/0 read as 1.0, F1 printed as 0.000
        P = TP / (TP + FP) if TP + FP else 1.0
        R = TP / (TP + FN) if TP + FN else 1.0
        micro = 2 * P * R / (P + R) if P + R else 0.0
    else:
        P = TP / (TP + FP) if TP + FP and TP + FN else None
        R = TP / (TP + FN) if TP + FN else None
        micro = None if P is None or R is None else (2 * P * R / (P + R) if P + R else 0.0)
    if MUTANT == "f1_arithmetic" and micro is not None:
        micro = (P + R) / 2
    return dict(n=len(items), exact=exact / len(items), precision=P, recall=R, f1_micro=micro,
                f1_per_answer=sum(per_f1) / len(per_f1), wrong_per_answer=wrong / len(items),
                malformed=bad / len(items))

# ----------------------------------------------------------------------------- decoding


@torch.no_grad()
def greedy(model, prompts, dot, max_new=MAX_NEW, bs=256):
    """prompts: list of id lists. Equal-length prompts are decoded together (no padding).
    -> list of generated id lists (each up to and including the first '.')."""
    model.eval()
    dev = next(model.parameters()).device
    out = [None] * len(prompts)
    by_len = collections.defaultdict(list)
    for i, p in enumerate(prompts):
        by_len[len(p)].append(i)
    if MUTANT == "pad_mixed_lengths":            # mixing lengths with right padding changes the outputs
        by_len = {0: list(range(len(prompts)))}
    for _, idx in sorted(by_len.items()):
        for s in range(0, len(idx), bs):
            chunk = idx[s:s + bs]
            L = max(len(prompts[i]) for i in chunk)
            x = torch.zeros(len(chunk), L, dtype=torch.long)
            for j, i in enumerate(chunk):
                x[j, :len(prompts[i])] = torch.tensor(prompts[i])
            x = x.to(dev)
            gen = [[] for _ in chunk]
            done = [False] * len(chunk)
            for _ in range(max_new):
                nxt = model(x)[:, -1].argmax(-1)
                for j in range(len(chunk)):
                    if not done[j]:
                        gen[j].append(int(nxt[j]))
                        done[j] = int(nxt[j]) == dot
                if all(done):
                    break
                x = torch.cat([x, nxt[:, None]], 1)
            for j, i in enumerate(chunk):
                out[i] = gen[j]
    return out


@torch.no_grad()
def teacher_forced_exact(model, encoded):
    """Exact match with the true answer fed in (as the training run scores): one bool per example."""
    model.eval()
    dev = next(model.parameters()).device
    res = []
    for ids, P, _ in encoded:
        t = torch.tensor(ids, dtype=torch.long, device=dev)[None]
        logits = model(t[:, :-1])[0]
        start = P - 1 + (1 if MUTANT == "tf_off_by_one" else 0)
        res.append(bool((logits[start:].argmax(-1) == t[0, start + 1:]).all()))
    return res

# ----------------------------------------------------------------------------- scoring a model


def group_keys(row):
    keys = [ml.ops_group(row["numops"]), ml.len_group(row["n_final"])]
    if row["numops"] >= 3 and not mb.shortcut_solved(row):
        keys.append(ml.HARD)
    return keys


def score_model(model, task, rows, n_examples=8, check_tf=True, log=print, keys=None, max_new=MAX_NEW, gen_bs=256):
    keys = keys or group_keys
    inv = {i: w for w, i in task.vocab.items()}
    enc = [task.encode(r, grow=False) for r in rows]
    t0 = time.time()
    gen = greedy(model, [list(e[0][:e[1]]) for e in enc], task.dot, max_new=max_new, bs=gen_bs)
    log(f"  decoded {len(rows)} answers in {(time.time() - t0) / 60:.1f} min")
    items, by = [], collections.defaultdict(list)
    examples = {"right": [], "wrong": []}
    for r, g in zip(rows, gen):
        toks = [inv.get(i, "<unk>") for i in g]
        pred, bad = parse_answer(toks)
        tru = true_drugs(r)
        it = (pred, tru, bad)
        items.append(it)
        for k in keys(r):
            by[k].append(it)
        kind = "right" if (pred == tru and not bad) else "wrong"
        if len(examples[kind]) < n_examples and (kind == "wrong" or r["numops"] >= 3):
            examples[kind].append(dict(prompt=r["prompt"], true=mb.answer_text(r), model=" ".join(toks),
                                       numops=r["numops"], missing=sorted(tru - pred), extra=sorted(pred - tru)))
    seq = [g == list(e[0][e[1]:]) for e, g in zip(enc, gen)]       # the exact tokens, as training scores
    seq_by = collections.defaultdict(list)
    for r, q in zip(rows, seq):
        for k in keys(r):
            seq_by[k].append(q)
    out = dict(all=summarise(items), by_group={k: summarise(v) for k, v in sorted(by.items())}, examples=examples)
    out["all"]["exact_sequence"] = sum(seq) / len(seq)
    for k, v in seq_by.items():
        out["by_group"][k]["exact_sequence"] = sum(v) / len(v)
    out["all"]["right_set_wrong_order"] = sum(p == t and not m and not q for (p, t, m), q in zip(items, seq)) / len(seq)
    if check_tf:
        tf = teacher_forced_exact(model, enc)
        out["exact_check"] = dict(teacher_forced=sum(tf) / len(tf), greedy=sum(seq) / len(seq),
                                  disagreements=disagreements(tf, seq, [p == t and not m for p, t, m in items]))
    return out


def disagreements(tf, seq, sets):
    """Teacher-forced exact match scores the exact token sequence, so it is compared with greedy's exact
    sequence; a set comparison would count a right list in the wrong order as a disagreement."""
    ref = sets if MUTANT == "cross_check_on_sets" else seq
    return sum(a != b for a, b in zip(tf, ref))


def sample_rows(rows, per_w, seed=1234):
    """MIMIC: one fixed random sample of at most per_w dev examples per history length (W4, W8, W12),
    the same for every model (the full dev split, ~98 000 examples, takes hours per model). 0 = all."""
    if not per_w:
        return rows
    by = collections.defaultdict(list)
    for i, r in enumerate(rows):
        by[r["n_updates"]].append(i)
    rng = random.Random() if MUTANT == "sample_unseeded" else random.Random(seed)
    keep = []
    for w in sorted(by):
        idx = by[w]
        if MUTANT == "sample_first_n":
            keep += idx[:per_w]
        else:
            keep += idx if len(idx) <= per_w else rng.sample(idx, per_w)
    return [rows[i] for i in sorted(keep)]


def split_private(out, private):
    """MIMIC rows are credentialed: their example text goes to a private file, never into the
    results. -> (results dict, examples or None)."""
    if not private or MUTANT == "examples_in_results":
        return out, None
    pub = {k: v for k, v in out.items() if k != "examples"}
    return pub, out.get("examples")


def load_any(path, task, device):
    """A gated medication model (exp_med_gate.py) or a fixed-order MIMIC model (exp_mimic_order.py)."""
    ck = torch.load(path, map_location="cpu")
    if ck.get("kind") == "fixed":
        import exp_mimic_order as emo
        return emo.load_fixed(path, task, device)
    return load_model(path, task, device)


def load_model(path, task, device):
    ck = torch.load(path, map_location="cpu")
    if ck["vocab_size"] != task.vocab_size:
        raise SystemExit(f"checkpoint vocabulary {ck['vocab_size']} != rebuilt task vocabulary {task.vocab_size}: "
                         f"not the data the model was trained on")
    a = bl.make_args(models="delta", **ck["build"])
    model = mg.build(task.vocab_size, a, ck["d_ff"], k=ck.get("K", mg.K))
    model.load_state_dict(ck["state_dict"])
    return model.to(device), ck

# ----------------------------------------------------------------------------- self-test


class _Oracle(torch.nn.Module):
    """Test stand-in: predicts the next token of whichever known sequence the input continues."""

    def __init__(self, seqs, vocab, override=None):
        super().__init__()
        self.seqs, self.vocab = [list(q) for q in seqs], vocab
        self.override = override or {}          # {prefix tuple: next token}, checked first
        self.dummy = torch.nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, T = x.shape
        out = torch.full((B, T, self.vocab), -1.0)
        for b in range(B):
            row = x[b].tolist()
            for t in range(T):
                nxt = self.override.get(tuple(row[:t + 1]), 0)
                for q in ([] if tuple(row[:t + 1]) in self.override else self.seqs):
                    if len(q) > t + 1 and q[:t + 1] == row[:t + 1]:
                        nxt = q[t + 1]
                        break
                out[b, t, nxt] = 1.0
        return out



def _checks():
    c = []
    c.append(("parse: 'aspirin and lisinopril .' -> 2 drugs, well formed",
              parse_answer(["aspirin", "and", "lisinopril", "."]) == ({"aspirin", "lisinopril"}, False)))
    c.append(("parse: 'none .' -> empty; 'aspirin and and .' -> {aspirin}, malformed; no '.' -> malformed",
              parse_answer(["none", "."]) == (set(), False)
              and parse_answer(["aspirin", "and", "and", "."]) == ({"aspirin"}, True)
              and parse_answer(["aspirin"]) == ({"aspirin"}, True)
              and parse_answer(["aspirin", "and", "aspirin", "."]) == ({"aspirin"}, True)))
    pub, priv = split_private({"all": {}, "examples": {"right": [{"prompt": "x"}]}}, private=True)
    toy = [{"n_updates": w, "pos": i} for w in (4, 8, 12) for i in range(100)] + [{"n_updates": 8, "pos": 100 + i} for i in range(5)]
    sa, sb = sample_rows(toy, 20), sample_rows(toy, 20)
    per = collections.Counter(r["n_updates"] for r in sa)
    c.append(("MIMIC sample: 20 per history length, the same rows on every call, not just the first rows of the file",
              per == {4: 20, 8: 20, 12: 20} and sa == sb and any(r["pos"] >= 20 for r in sa) and sample_rows(toy, 0) == toy))
    c.append(("MIMIC: example text is split off the results into a private file",
              "examples" not in pub and priv == {"right": [{"prompt": "x"}]}
              and split_private({"examples": 1}, private=False) == ({"examples": 1}, None)))
    c.append(("cross-check: a right list in the wrong order is wrong in both greedy sequence and teacher-forced "
              "scoring, so they agree (0 disagreements); a set comparison would count 1",
              disagreements([False, True], [False, True], [True, True]) == 0))
    s = summarise([({"a", "b"}, {"a", "c"}, False), (set(), set(), False), ({"a"}, {"a"}, False), ({"x"}, set(), True)])
    # pooled: tp 2, fp 2 (b, x), fn 1 (c) -> P 0.5, R 2/3, F1 = 2*0.5*0.667/(1.167) = 0.5714
    c.append(("scores: pooled P 0.5, R 0.667, F1 0.571; per-answer F1 (0.5+1+1+0)/4 = 0.625; exact 2/4; wrong 3/4; malformed 1/4",
              abs(s["precision"] - 0.5) < 1e-12 and abs(s["recall"] - 2 / 3) < 1e-12 and abs(s["f1_micro"] - 4 / 7) < 1e-12
              and abs(s["f1_per_answer"] - 0.625) < 1e-12 and s["exact"] == 0.5 and s["wrong_per_answer"] == 0.75
              and s["malformed"] == 0.25))
    e = summarise([(set(), set(), False), ({"x"}, set(), False), (set(), set(), False)])
    c.append(("scores: a group with only empty true lists -> precision, recall, F1 n/a; exact 2/3; wrong 1/3",
              e["precision"] is None and e["recall"] is None and e["f1_micro"] is None
              and abs(e["exact"] - 2 / 3) < 1e-12 and abs(e["wrong_per_answer"] - 1 / 3) < 1e-12))
    # decoding on a small untrained model and the toy task of med_lib
    torch.manual_seed(0)
    task = ml.MedTask(ml._toy_dir(), eval_split="dev", eval_per_bucket=10)
    a = bl.make_args(models="delta", d=32, heads=2, head_dim=16)
    model = mg.build(task.vocab_size, a, 64)
    enc = [e for es in task.eval_sets.values() for e in es]
    prompts = [list(e[0][:e[1]]) for e in enc]
    together = greedy(model, prompts, task.dot, max_new=6)
    alone = [greedy(model, [p], task.dot, max_new=6)[0] for p in prompts]
    c.append(("decoding: batched equals one at a time (prompts of different lengths)", together == alone))
    # greedy and teacher-forced exact match must agree example by example; a stand-in model that knows
    # the right answer for one example and starts another with a wrong first drug gives them something to
    # disagree about (an untrained model is wrong everywhere, which would make agreement trivial)
    right, wrong_first = enc[0], enc[1]
    P = wrong_first[1]
    true_first = wrong_first[0][P]
    bad_first = task.vocab["lisinopril"] if true_first != task.vocab["lisinopril"] else task.vocab["aspirin"]
    # wrong only at the first answer token: after the prompt it says bad_first; given the true first
    # token it continues the true answer correctly
    oracle = _Oracle([list(right[0]), list(wrong_first[0])], task.vocab_size,
                     override={tuple(wrong_first[0][:P]): bad_first})
    pair = [right, wrong_first]
    tf = teacher_forced_exact(oracle, pair)
    gen = greedy(oracle, [list(e[0][:e[1]]) for e in pair], task.dot, max_new=12)
    gr = [g == list(e[0][e[1]:]) for e, g in zip(pair, gen)]
    c.append(("exact match: greedy and teacher-forced agree (right: True, wrong first drug: False)",
              tf == gr == [True, False]))
    return c


MUTANTS = ["sample_first_n", "sample_unseeded", "parse_keeps_and", "f1_arithmetic", "pad_mixed_lengths", "tf_off_by_one", "empty_as_zero",
           "cross_check_on_sets", "duplicates_allowed", "examples_in_results"]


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
            failed = [f"crash: {type(e).__name__}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<20} ({len(failed)} fail: {failed[0] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nscore_med_drugs self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok

# ----------------------------------------------------------------------------- main


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--checkpoint")
    ap.add_argument("--med_dir", default=os.path.join(REPO, "med_data", "v1"))
    ap.add_argument("--out")
    ap.add_argument("--limit", type=int, default=0, help="score only the first N dev examples (a test)")
    ap.add_argument("--device", default=bl.DEVICE)
    ap.add_argument("--task", default="synthea", choices=["synthea", "mimic"])
    ap.add_argument("--per_w", type=int, default=2000,
                    help="MIMIC: score a fixed random sample of this many dev examples per history length (0 = all)")
    ap.add_argument("--examples_out", help="MIMIC: where the example answers go (outside the repository); "
                    "default <med_dir>/scores/<checkpoint>_examples.json")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if not a.checkpoint:
        ap.print_help(); return
    if not selftest():
        sys.exit("self-test fails; refusing to score")
    if a.task == "mimic":
        import mimic_lib as mlb
        import mimic_screen as m1
        if not m1.data_dir_ok(a.med_dir):
            sys.exit("the MIMIC data folder is inside the repository: refusing (data use agreement)")
        ex_out = a.examples_out or os.path.join(a.med_dir, "scores",
                                                os.path.basename(a.checkpoint).replace(".pt", "_examples.json"))
        if not m1.data_dir_ok(ex_out):
            sys.exit("MIMIC example answers must be written outside the repository")
        task = mlb.MimicTask(a.med_dir, "dev", eval_per_group=10,
                             vocab=torch.load(a.checkpoint, map_location="cpu")["vocab"])
        keys = mlb.group_keys
    else:
        task = ml.MedTask(a.med_dir, "dev", 2, None, 10)
        keys = group_keys
    model, ck = load_any(a.checkpoint, task, a.device)
    rows = [json.loads(l) for l in open(os.path.join(a.med_dir, "dev.jsonl"))]
    if a.task == "mimic":
        rows = sample_rows(rows, a.per_w)
    if a.limit:
        rows = rows[:a.limit]
    print(f"  model {a.checkpoint} (seed {ck.get('seed')}, K {ck.get('K')}, gamma {ck.get('gamma')}); {len(rows)} dev examples", flush=True)
    # MIMIC lists run to ~40 medicines (two tokens each): room for the longest answer in the data
    longest = max(len(r["masked_content"].split()) for r in rows) + 2
    out = score_model(model, task, rows, keys=keys, max_new=max(MAX_NEW, longest),
                      gen_bs=32 if a.task == "mimic" else 256)     # MIMIC: long inputs, ~5 000-word vocabulary
    out.update(checkpoint=a.checkpoint, seed=ck.get("seed"), K=ck.get("K"), gamma=ck.get("gamma"), n_dev=len(rows), limit=a.limit,
               per_w=a.per_w if a.task == "mimic" else None)
    s = out["all"]
    print(f"  ALL  exact (sequence, as training) {s['exact_sequence']:.3f}  exact (right set) {s['exact']:.3f}  "
          f"right set in wrong order or repeated {s['right_set_wrong_order']:.3f}")
    print(f"  ALL  precision {_f(s['precision'])}  recall {_f(s['recall'])}  F1 {_f(s['f1_micro'])}"
          f"  (per answer {s['f1_per_answer']:.3f})  wrong drugs per answer {s['wrong_per_answer']:.3f}  malformed {s['malformed']:.3f}")
    for k, v in out["by_group"].items():
        print(f"  {k:<8} n {v['n']:>5}  exact seq {v['exact_sequence']:.3f}  set {v['exact']:.3f}  P {_f(v['precision'])}  R {_f(v['recall'])}  F1 {_f(v['f1_micro'])}"
              f"  wrong/answer {v['wrong_per_answer']:.3f}")
    print(f"  cross-check: exact match greedy {out['exact_check']['greedy']:.4f} vs teacher-forced "
          f"{out['exact_check']['teacher_forced']:.4f}; disagreements {out['exact_check']['disagreements']}")
    pub, priv = split_private(out, a.task == "mimic")
    if priv is not None:
        os.makedirs(os.path.dirname(ex_out), exist_ok=True)
        with open(ex_out, "w") as f:
            json.dump(priv, f, indent=1, default=sorted)
        print(f"  example answers (credentialed; not to be shared): {ex_out}")
    if a.out:
        with open(a.out, "w") as f:
            json.dump(pub, f, indent=1, default=sorted)
        print(f"  written: {a.out}")


if __name__ == "__main__":
    main()
