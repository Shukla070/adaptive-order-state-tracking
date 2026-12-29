"""The medication-tracking task (Synthea), in the form the Boxes training code expects.

Data: the jsonl files written by work/med_synthea.py (train / dev / test, split by patient).
Layout as Boxes: the prompt ends at the mask, the closing "." follows it, and the answer is the
medication list in alphabetical order ("amlodipine and lisinopril" | "none").

MedTask subclasses boxes_lib.BoxesTask and reuses its batching, kinds and scoring unchanged
(boxes_lib itself is not edited). Differences:
  * tokeniser keeps each drug name one token ("amoxicillin+clavulanate", "sodium_fluoride");
    Boxes' tokeniser would split them at "_" and "+";
  * evaluation on a chosen split (--eval_split, default dev; test is kept for the end);
  * evaluation groups: by number of list changes, named exactly as Boxes ("ops=0" .. "ops>=5",
    used by the decision), and by final list length ("len=0" .. "len>=7", report only). Each
    evaluation example appears once in each family, so the two families are separate views of
    the same examples and neither changes the other's numbers;
  * a report-only group "hard>=3": examples with 3 or more changes that none of the shortcuts in
    work/med_baselines.py answers (amendment 31 October), and the shortcut floor of the eval
    split (self.shortcut, self.shortcut["E_any"]), which the sweep's UNINFORMATIVE rule uses.

    python work/med_lib.py --selftest [--med_dir med_data/<version>]
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import boxes_lib as bl  # noqa: E402
import med_baselines as mb  # noqa: E402

MAX_OPS_BUCKET = bl.BOXES_MAX_BUCKET          # 5: ops 0..4 and ops >= 5, as Boxes
LEN_BUCKETS = [("len=0", 0, 0), ("len1-2", 1, 2), ("len3-4", 3, 4), ("len5-6", 5, 6), ("len>=7", 7, 10 ** 9)]
HARD = "hard>=3"
MUTANT = None


def medtok(text):
    if MUTANT == "boxes_tokeniser":
        return bl._tok(text)
    return mb.medtok(text)


def len_group(n):
    for name, lo, hi in LEN_BUCKETS:
        if lo <= n <= hi:
            return name
    raise ValueError(n)


def ops_group(n):
    b = min(n, MAX_OPS_BUCKET)
    return f"ops={b}" if b < MAX_OPS_BUCKET else f"ops>={b}"


def _read(path):
    with open(path) as f:
        for line in f:
            yield json.loads(line)


class MedTask(bl.BoxesTask):
    metric = "exact"
    kind_names = ["description", "visits", "query", "answer"]

    def __init__(self, med_dir, eval_split="dev", max_train_ops=2, train_n=None, eval_per_bucket=2000, seed=1234):
        rng = random.Random(seed)
        self.vocab = {"<pad>": 0, "<unk>": 1}
        cap = 10 ** 9 if MUTANT == "no_train_filter" else max_train_ops
        train_rows = [r for r in _read(os.path.join(med_dir, "train.jsonl")) if r["numops"] <= cap]
        if train_n and train_n < len(train_rows):
            train_rows = rng.sample(train_rows, train_n)
        self.train_numops = sorted({r["numops"] for r in train_rows})
        self.train = [self.encode(r, grow=True) for r in train_rows]
        self.dot = self.vocab["."]
        rows = list(_read(os.path.join(med_dir, f"{eval_split}.jsonl")))
        fam = defaultdict(list)
        for r in rows:
            fam[ops_group(r["numops"])].append(r)
            fam[len_group(r["n_final"] if MUTANT != "len_from_start" else r["n_start"])].append(r)
        if MUTANT == "hard_all_extrap":
            fam[HARD] = [r for r in rows if r["numops"] >= 3]
        else:
            fam[HARD] = [r for r in rows if r["numops"] >= 3 and not mb.shortcut_solved(r)]
        self.shortcut = mb.shortcut_report(rows)
        names = [ops_group(b) for b in range(MAX_OPS_BUCKET + 1)] + [n for n, _, _ in LEN_BUCKETS] + [HARD]
        self.group_names = [n for n in names if fam[n]]
        self.eval_sets, self.n_unk = {}, 0
        for gi, n in enumerate(self.group_names):
            rs = fam[n] if len(fam[n]) <= eval_per_bucket else rng.sample(fam[n], eval_per_bucket)
            self.eval_sets[gi] = [self.encode(r, grow=False) for r in rs]
            self.n_unk += sum(int((e[0] == self.UNK).sum()) for e in self.eval_sets[gi])
        self.bucket_of_group = list(range(len(self.group_names)))
        self.vocab_size = len(self.vocab)
        self.eval_split = eval_split
        self.train_len_desc = (f"train on numops<={max_train_ops} ({len(self.train)} ex), eval on {eval_split}: "
                               + ", ".join(f"{n} {len(self.eval_sets[i])}" for i, n in enumerate(self.group_names)))
        print(f"med: vocab {self.vocab_size}, train {len(self.train)}, UNK tokens in eval: {self.n_unk}", flush=True)

    def encode(self, row, grow):
        prompt = medtok(row["sentence_masked"].split("<extra_id_0>")[0])
        answer = medtok(row["masked_content"].replace("<extra_id_0>", "")) + ["."]
        ids = np.array([self._id(w, grow) for w in prompt + answer], dtype=np.int32)
        return ids, len(prompt), min(row["numops"], MAX_OPS_BUCKET)

# ----------------------------------------------------------------------------- self-test


def _toy_dir():
    import tempfile
    d = tempfile.mkdtemp(prefix="medtask_")

    def ex(start, visits, final, numops):
        s = "At the start the patient takes " + (" and ".join(start) if start else "no medications") + ". "
        s += " ".join(f"Visit {i + 1} (wellness): {v}." for i, v in enumerate(visits)) + " Medications now:"
        return dict(sentence_masked=s + " <extra_id_0> .", masked_content="<extra_id_0> " + (" and ".join(final) or "none"),
                    numops=numops, n_start=len(start), n_final=len(final))
    rows = {
        "train": [ex(["lisinopril"], ["started amoxicillin+clavulanate"], ["amoxicillin+clavulanate", "lisinopril"], 1),
                  ex(["aspirin"], ["no medication changes"], ["aspirin"], 0),
                  ex([], ["started a", "started b", "started c"], ["a", "b", "c"], 3)],
        "dev": [ex(["lisinopril"], ["stopped lisinopril"], [], 1),
                ex(["sodium_fluoride"], ["stopped sodium_fluoride", "started aspirin", "started lisinopril"],
                   ["aspirin", "lisinopril"], 3),
                ex(["aspirin", "lisinopril", "x", "y", "z"], ["renewed aspirin"], ["aspirin", "lisinopril", "x", "y", "z"], 0),
                ex(["a"], ["started b", "stopped b", "started c", "renewed a, renewed c"], ["a", "c"], 3)],
    }
    for s, rs in rows.items():
        with open(os.path.join(d, f"{s}.jsonl"), "w") as f:
            for r in rs:
                f.write(json.dumps(r) + "\n")
    return d


def _checks():
    c = []
    c.append(("tokeniser: drug names stay one token",
              medtok("started amoxicillin+clavulanate, given sodium_fluoride.")
              == ["started", "amoxicillin+clavulanate", ",", "given", "sodium_fluoride", "."]))
    t = MedTask(_toy_dir(), eval_split="dev", eval_per_bucket=10)
    c.append(("train: only numops <= 2 (the numops-3 row is dropped)", t.train_numops == [0, 1] and len(t.train) == 2))
    inv = {i: w for w, i in t.vocab.items()}
    ids, P, _ = t.train[0]
    c.append(("encode: answer = list tokens + '.'", [inv[int(i)] for i in ids[P:]] == ["amoxicillin+clavulanate", "and", "lisinopril", "."]))
    c.append(("encode: prompt ends with the query 'Medications now'", [inv[int(i)] for i in ids[P - 2:P]] == ["Medications", "now"]))
    names = t.group_names
    c.append(("groups: ops=0, ops=1, ops=3, len=0, len1-2, len5-6, hard>=3 (empty groups omitted)",
              names == ["ops=0", "ops=1", "ops=3", "len=0", "len1-2", "len5-6", "hard>=3"]))
    sizes = {n: len(t.eval_sets[i]) for i, n in enumerate(names)}
    c.append(("groups: each dev example once per family (4 + 4)",
              sum(v for k, v in sizes.items() if k.startswith("ops")) == 4
              and sum(v for k, v in sizes.items() if k.startswith("len")) == 4))
    c.append(("hard>=3: of the two numops-3 rows, only the one no shortcut answers; floor E_any 0.5",
              sizes.get("hard>=3") == 1 and t.shortcut["E_any"] == 0.5))
    b = next(iter(t.eval_batches(bs=64)))
    k = b.kinds[0][b.kinds[0] >= 0].tolist()
    c.append(("kinds: description, then visits, then query, then answer, in order",
              k == sorted(k) and set(k) == {0, 1, 2, 3}))
    c.append(("UNK: 'sodium_fluoride' unseen in train counts as UNK in dev", t.n_unk > 0))
    return c


MUTANTS = ["boxes_tokeniser", "no_train_filter", "len_from_start", "hard_all_extrap"]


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
            failed = [f"crash: {e}"]
        MUTANT = None
        caught += bool(failed)
        print(f"  {'caught' if failed else 'MISSED'}  {m:<18} ({len(failed)} fail: {failed[0] if failed else '-'})")
    good = all(ok for _, ok in base) and caught == len(MUTANTS)
    print(f"\n{len(base)} checks: {'ALL PASS' if all(ok for _, ok in base) else 'FAILURES'}; mutants caught {caught}/{len(MUTANTS)}")
    return good


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    ap.print_help()
