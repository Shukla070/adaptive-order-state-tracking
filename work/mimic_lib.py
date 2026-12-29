"""The MIMIC-IV medication-list task (data from work/mimic_task.py), in the form the Boxes training
code expects. The data is credentialed: it stays outside the repository, and nothing here prints or
returns example text.

Differences from the Synthea task (work/med_lib.py, whose tokeniser and encoding are reused):
  * training uses every row of train.jsonl (all four-update windows, whatever their number of
    changes; agreed 4 November), optionally a fixed random subset (train_n);
  * evaluation groups, three separate views of the same examples:
      by history length   W4, W8, W12            (W8 and W12 are longer than training)
      by changes          c0-2, c3-4, c5-9, c10-19, c20+
      by list length      L0-9, L10-19, L20-29, L30+
  * E (the decision score) = mean exact match over W8 and W12;
  * the shortcut floor = the same mean for the no-tracking answers of work/med_baselines.py.

    python work/mimic_lib.py --selftest
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import tempfile
from collections import defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import boxes_lib as bl     # noqa: E402
import med_baselines as mb  # noqa: E402
import med_lib as ml       # noqa: E402

W_GROUPS = ["W4", "W8", "W12"]
EVAL_BS = 32
EXTRAP = ("W8", "W12")
CHG = [("c0-2", 0, 2), ("c3-4", 3, 4), ("c5-9", 5, 9), ("c10-19", 10, 19), ("c20+", 20, 10 ** 9)]
LEN = [("L0-9", 0, 9), ("L10-19", 10, 19), ("L20-29", 20, 29), ("L30+", 30, 10 ** 9)]
MUTANT = None


def _pick(n, table):
    for name, lo, hi in table:
        if lo <= n <= hi:
            return name
    raise ValueError(n)


def group_keys(r):
    """The three groups one example belongs to."""
    ln = r["n_start"] if MUTANT == "len_from_start" else r["n_final"]
    return [f"W{r['n_updates']}", _pick(r["numops"], CHG), _pick(ln, LEN)]


def E(final):
    gs = W_GROUPS if MUTANT == "E_includes_W4" else EXTRAP
    return sum(final[g] for g in gs) / len(gs)


def _read(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


class MimicTask(ml.MedTask):
    metric = "exact"
    kind_names = ["description", "visits", "query", "answer"]

    def __init__(self, data_dir, eval_split="dev", train_n=None, eval_per_group=2000, seed=1234, vocab=None):
        """vocab: a saved model's vocabulary; then the training rows are not read (scoring only)."""
        rng = random.Random(seed)
        self.vocab = dict(vocab) if vocab else {"<pad>": 0, "<unk>": 1}
        train_rows = [] if vocab else list(_read(os.path.join(data_dir, "train.jsonl")))
        if train_n and train_n < len(train_rows):
            train_rows = rng.sample(train_rows, train_n)
        self.train = [self.encode(r, grow=True) for r in train_rows]
        del train_rows
        self.dot = self.vocab.get(".", None) or self._id(".", True)
        rows = list(_read(os.path.join(data_dir, f"{eval_split}.jsonl")))
        fam = defaultdict(list)
        for r in rows:
            for k in group_keys(r):
                fam[k].append(r)
        ext = [r for r in rows if f"W{r['n_updates']}" in EXTRAP]
        by_w = defaultdict(list)
        for r in ext:
            by_w[f"W{r['n_updates']}"].append(mb.shortcut_solved(r))
        self.shortcut = {"E_any": sum(sum(v) / len(v) for v in by_w.values()) / len(by_w) if len(by_w) == len(EXTRAP) else None}
        names = W_GROUPS + [n for n, _, _ in CHG] + [n for n, _, _ in LEN]
        self.group_names = [n for n in names if fam[n]]
        self.eval_sets, self.n_unk = {}, 0
        for gi, n in enumerate(self.group_names):
            rs = fam[n] if len(fam[n]) <= eval_per_group else rng.sample(fam[n], eval_per_group)
            self.eval_sets[gi] = [self.encode(r, grow=False) for r in rs]
            self.n_unk += sum(int((e[0] == self.UNK).sum()) for e in self.eval_sets[gi])
        self.bucket_of_group = list(range(len(self.group_names)))
        self.vocab_size = len(self.vocab)
        self.eval_split = eval_split
        self.n_eval_rows = len(rows)
        self.train_len_desc = (f"train on all {len(self.train)} four-update windows, eval on {eval_split}: "
                               + ", ".join(f"{n} {len(self.eval_sets[i])}" for i, n in enumerate(self.group_names)))
        print(f"mimic: vocab {self.vocab_size}, train {len(self.train)}, UNK tokens in eval: {self.n_unk}", flush=True)

    def encode(self, row, grow):
        ids, P, _ = super().encode(row, grow)
        return ids, P, 0            # one training bucket; groups come from group_keys at evaluation

    def eval_batches(self, n=None, bs=None):
        """Smaller evaluation batches than Boxes' 128: MIMIC histories run to ~280 tokens and the
        vocabulary is ~5 000 words, so a batch of 128 overflowed the 6 GB GPU (smoke, 4 November)."""
        bs = 128 if MUTANT == "eval_bs_boxes" else (bs or EVAL_BS)
        return super().eval_batches(n, bs)


# ----------------------------------------------------------------------------- self-test

def _toy_dir():
    """Rows in mimic_task.py's format with made-up medicines (no real data)."""
    d = tempfile.mkdtemp(prefix="mimictask_")

    def ex(start, visits, final, numops, W):
        s = "At the start the patient takes " + (" and ".join(start) if start else "no medications") + ". "
        s += " ".join(f"Visit {i + 1} (day 1): {v}." for i, v in enumerate(visits)) + " Medications now:"
        ans = " and ".join(final) or "none"
        return dict(sentence_masked=s + " <extra_id_0> .", masked_content="<extra_id_0> " + ans,
                    prompt=s, answer=ans + " .",          # all the fields mimic_task.make_row writes that are read here
                    numops=numops, n_start=len(start), n_final=len(final), n_updates=W)
    v4 = ["started a", "started b", "no medication changes", "stopped a"]
    rows = {"train": [ex(["x"], v4, ["b", "x"], 3, 4), ex([], ["started c"] * 4, ["c"], 1, 4)],
            "dev": [ex(["x"], v4, ["b", "x"], 3, 4),
                    ex(["x"] * 12, v4 * 2, ["b", "x"], 6, 8),
                    ex([], v4 * 3, ["b"], 9, 12),
                    ex(["y"], ["renewed y"] * 8, ["y"], 0, 8)]}
    for k, rs in rows.items():
        with open(os.path.join(d, f"{k}.jsonl"), "w") as f:
            f.write("\n".join(json.dumps(r) for r in rs) + "\n")
    return d


def _checks():
    c = []
    t = MimicTask(_toy_dir(), eval_per_group=10)
    sizes = {n: len(t.eval_sets[i]) for i, n in enumerate(t.group_names)}
    c.append(("groups: W4 1, W8 2, W12 1; changes c0-2 1, c3-4 1, c5-9 2; lengths by the final list (L0-9 4)",
              sizes == {"W4": 1, "W8": 2, "W12": 1, "c0-2": 1, "c3-4": 1, "c5-9": 2, "L0-9": 4}))
    big = MimicTask(_toy_dir(), eval_per_group=100)
    for i in big.eval_sets:
        big.eval_sets[i] = big.eval_sets[i] * 40          # 40+ rows per group
    c.append(("evaluation batches hold at most 32 examples", max(b.x.shape[0] for b in big.eval_batches()) <= EVAL_BS))
    c.append(("E = mean of W8 and W12 only", abs(E({"W4": 1.0, "W8": 0.6, "W12": 0.2}) - 0.4) < 1e-12))
    c.append(("every training row is used (no change filter)", len(t.train) == 2))
    t2 = MimicTask(_toy_dir(), eval_per_group=10, vocab=t.vocab)
    c.append(("with a saved vocabulary: no training rows read, same vocabulary, same encoded evaluation",
              len(t2.train) == 0 and t2.vocab == t.vocab
              and all((a[0] == b[0]).all() for i in t.eval_sets for a, b in zip(t.eval_sets[i], t2.eval_sets[i]))))
    c.append(("shortcut floor over W8 and W12: copy-start solves the W8 renewal example only -> (1/2 + 0/1) / 2",
              abs(t.shortcut["E_any"] - 0.25) < 1e-12))
    return c


MUTANTS = ["len_from_start", "E_includes_W4", "eval_bs_boxes"]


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
    print(f"\nmimic_lib self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    sys.exit(0 if selftest() else 1)
