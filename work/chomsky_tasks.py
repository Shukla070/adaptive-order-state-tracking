"""Formal-language tasks of the Chomsky-hierarchy benchmark, as used by Grazzi et al. (ICLR 2025) and DeltaProduct
(NeurIPS 2025, Appendix C.2), written from the task definitions (their code is AGPL-licensed and is not copied).

Tasks (answer classes; chance level):
  parity             a string over {a, b}: is the number of b even or odd?                      2; 1/2
  mod_arith          n op n op ... n =   with n in 0..4, op in {+, -, *}, * before + and -; result mod 5   5; 1/5
  mod_arith_brackets an expression with brackets, unary minus, +, -, *; result mod 5               5; 1/5
  cycle_nav          moves {stay, +1, -1} on a cycle of 5 from position 0; final position         5; 1/5
  even_pairs         a string over {a, b}: are the first and last symbols the same?               2; 1/2
Every example is a token sequence whose last token is QUERY; the model's output at QUERY is scored against the
answer class. Length L is the length of the whole sequence including QUERY, counted as Grazzi et al. count it (their
answer position is our QUERY position); mod_arith uses odd lengths only, as theirs does; mod_arith_brackets builds an
expression of L - 2 tokens followed by "=" (their trailing pad is not part of ours). Training lengths 3-40, test
lengths 40-256 (their protocol), uniform.
cycle_nav uses a cycle of 5 (Deletang et al., ICLR 2023), not Grazzi et al.'s default vocabulary; it is not in the
published DeltaProduct table and is used to test our order predictions.

Each task has a generator (which also returns the answer it built) and a separate label function that works the
answer out from the tokens alone; the self-test requires the two to agree, and checks the arithmetic against Python's
own evaluation. `--grazzi DIR` additionally checks our label functions on samples from Grazzi et al.'s generators
(run where their repository is available; their code is only imported, never copied into this repository).

    python work/chomsky_tasks.py --selftest
    python work/chomsky_tasks.py --grazzi <path to unlocking_state_tracking/xlstm/experiments/data/formal_language/tasks>
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import random
import sys

MUTANT = None                      # set only by the self-test
PAD, QUERY = 0, 1
MOD = 5
CYCLE = 5
TRAIN_LENGTHS = (3, 40)
TEST_LENGTHS = (40, 256)

# symbols per task, after PAD and QUERY
SYMBOLS = {
    "parity": ["a", "b"],
    "even_pairs": ["a", "b"],
    "cycle_nav": ["stay", "+1", "-1"],
    "mod_arith": [str(n) for n in range(MOD)] + ["+", "-", "*", "="],
    "mod_arith_brackets": [str(n) for n in range(MOD)] + ["+", "-", "*", "(", ")", "="],
}
N_CLASSES = {"parity": 2, "even_pairs": 2, "cycle_nav": CYCLE, "mod_arith": MOD, "mod_arith_brackets": MOD}
TASKS = tuple(SYMBOLS)


def vocab(task):
    """token name -> id; PAD 0, QUERY 1, then the task's symbols."""
    return {"<pad>": PAD, "<query>": QUERY, **{s: i + 2 for i, s in enumerate(SYMBOLS[task])}}


def vocab_size(task):
    return 2 + len(SYMBOLS[task])

# ----------------------------------------------------------------------------- label functions (from tokens only)


def label_parity(sym):
    return sum(s == "b" for s in sym) % 2


def label_even_pairs(sym):
    same = sym[0] == sym[-1]
    if MUTANT == "even_pairs_inverted":
        same = not same
    return 0 if same else 1


def label_cycle(sym):
    step = {"stay": 0, "+1": 1, "-1": -1}
    return sum(step[s] for s in sym) % (CYCLE + 1 if MUTANT == "cycle_mod6" else CYCLE)


def eval_flat(sym):
    """n op n ... n (no brackets, no unary minus), * before + and -, mod 5."""
    if MUTANT == "no_precedence":                     # left to right, ignoring precedence
        v = int(sym[0])
        for op, n in zip(sym[1::2], sym[2::2]):
            v = v + int(n) if op == "+" else v - int(n) if op == "-" else v * int(n)
        return v % MOD
    total, term, sign = 0, int(sym[0]), 1
    for op, n in zip(sym[1::2], sym[2::2]):
        if op == "*":
            term *= int(n)
        else:
            total += sign * term
            sign, term = (1 if op == "+" else -1), int(n)
    return (total + sign * term) % MOD


def label_mod_arith(sym):
    assert sym[-1] == "="
    return eval_flat(sym[:-1])


class _Parser:
    """Recursive descent: expr := term (('+'|'-') term)* ; term := unary ('*' unary)* ; unary := '-' unary | atom ;
    atom := number | '(' expr ')'. Values mod 5."""

    def __init__(self, toks):
        self.t, self.i = toks, 0

    def peek(self):
        return self.t[self.i] if self.i < len(self.t) else None

    def take(self, want=None):
        tok = self.t[self.i]
        if want is not None and tok != want:
            raise ValueError(f"expected {want}, got {tok}")
        self.i += 1
        return tok

    def expr(self):
        v = self.term()
        while self.peek() in ("+", "-"):
            op = self.take()
            w = self.term()
            v = v + w if op == "+" else v - w
        return v % MOD

    def term(self):
        v = self.unary()
        while self.peek() == "*":
            self.take()
            v = v * self.unary()
        return v % MOD

    def unary(self):
        if self.peek() == "-":
            self.take()
            v = self.unary()
            return v % MOD if MUTANT == "unary_ignored" else (-v) % MOD
        return self.atom()

    def atom(self):
        if self.peek() == "(":
            self.take("(")
            v = self.expr()
            self.take(")")
            return v
        return int(self.take()) % MOD


def label_mod_arith_brackets(sym):
    assert sym[-1] == "="
    p = _Parser(sym[:-1])
    v = p.expr()
    if p.i != len(sym) - 1:
        raise ValueError("trailing tokens")
    return v


LABEL = {"parity": label_parity, "even_pairs": label_even_pairs, "cycle_nav": label_cycle,
         "mod_arith": label_mod_arith, "mod_arith_brackets": label_mod_arith_brackets}

# ----------------------------------------------------------------------------- generators


def _gen_bracket_expr(n, rng):
    """An expression of exactly n tokens and its value mod 5 (the grammar of Grazzi et al.'s task)."""
    if n < 5:
        t = rng.randrange(MOD)
        if n == 1:
            return [str(t)], t
        if n == 2:
            return ["-", str(t)], (-t) % MOD
        if n == 3:
            return ["(", str(t), ")"], t
        return ["(", "-", str(t), ")"], (-t) % MOD
    left_n = rng.randrange(1, n - 3)                  # 1 .. n-4
    right_n = n - left_n - 3
    ls, lv = _gen_bracket_expr(left_n, rng)
    rs, rv = _gen_bracket_expr(right_n, rng)
    op = rng.randrange(3)
    sym = "+-*"[op]
    val = (lv + rv) if op == 0 else (lv - rv) if op == 1 else (lv * rv)
    return ["("] + ls + [sym] + rs + [")"], val % MOD


def sample(task, rng, length):
    """One example of total length `length` (including QUERY): (symbols before QUERY, answer class as built)."""
    if task in ("parity", "even_pairs"):
        sym = [rng.choice("ab") for _ in range(length - 1)]
        ans = sum(s == "b" for s in sym) % 2 if task == "parity" else (0 if sym[0] == sym[-1] else 1)
    elif task == "cycle_nav":
        moves = [rng.choice((0, 1, -1)) for _ in range(length - 1)]
        sym = [{0: "stay", 1: "+1", -1: "-1"}[m] for m in moves]
        ans = sum(moves) % CYCLE
    elif task == "mod_arith":
        if length % 2 == 0:
            raise ValueError("mod_arith uses odd lengths")
        k = (length - 1) // 2                         # numbers
        nums = [rng.randrange(MOD) for _ in range(k)]
        ops = [rng.choice("+-*") for _ in range(k - 1)]
        sym = [str(nums[0])]
        for o, n in zip(ops, nums[1:]):
            sym += [o, str(n)]
        ans = eval_flat(sym) if MUTANT != "no_precedence" else _eval_true_flat(sym)
        sym = sym + ["="]
    elif task == "mod_arith_brackets":
        expr, ans = _gen_bracket_expr(max(length, 5) - 2, rng)
        sym = expr + ["="]
    else:
        raise ValueError(task)
    return sym, ans


def _eval_true_flat(sym):
    """Python's own evaluation of a flat expression (used to keep the generator's answer correct under mutants)."""
    return eval("".join(sym)) % MOD                     # noqa: S307 (digits and + - * only)


def draw_length(task, rng, lo, hi):
    if task == "mod_arith":                           # odd lengths in [lo, hi], as in Grazzi et al.
        k_lo, k_hi = (lo + 1) // 2, (hi + 1) // 2
        L = 2 * rng.randint(k_lo, k_hi) - 1
        return min(max(L, 3), hi if hi % 2 else hi - 1)
    hi_ = hi - 1 if MUTANT == "length_exclusive" else hi
    L = rng.randint(max(lo, 3), hi_)
    return max(L, 5) if task == "mod_arith_brackets" else L      # their minimum expression length


def encode(task, sym):
    v = vocab(task)
    ids = [v[s] for s in sym] + [QUERY]
    if MUTANT == "query_inside":
        ids = ids[:-2] + [QUERY, ids[-2]]
    return ids


def batch(task, rng, size, lo, hi):
    """-> (list of id lists, answers, lengths). Each id list ends in QUERY; the model is scored at its last position."""
    xs, ys = [], []
    for _ in range(size):
        L = draw_length(task, rng, lo, hi)
        sym, ans = sample(task, rng, L)
        xs.append(encode(task, sym))
        ys.append(ans)
    return xs, ys, [len(x) for x in xs]


def scaled_accuracy(acc, task):
    """(accuracy - chance) / (1 - chance): 0 = chance, 1 = perfect (Grazzi et al., DeltaProduct)."""
    c = 1.0 / N_CLASSES[task]
    return (acc - c) / (1 - c)

# ----------------------------------------------------------------------------- check against Grazzi et al.'s generators


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def grazzi_check(tasks_dir, n_per_range=2000, seed=7):
    """Our label functions on Grazzi et al.'s samples (train and test lengths). -> {task: (agree, total)}."""
    out = {}
    rngs = [(3, 40), (40, 256)]
    # parity: tokens 1 = a, 2 = b; answer token 1 = even, 2 = odd
    m = _load(os.path.join(tasks_dir, "parity.py"), "g_parity")
    agree = tot = 0
    for lo, hi in rngs:
        res, mask = m.parity(batch_size=n_per_range, vocab_size=3, min_sequence_length=lo, max_sequence_length=hi,
                             context_length=hi + 1, seed=seed)
        for r, k in zip(res, mask):
            p = int(k.argmax())
            sym = ["a" if t == 1 else "b" for t in r[:p]]
            agree += label_parity(sym) == int(r[p]) - 1
            tot += 1
    out["parity"] = (agree, tot)
    # even pairs: tokens 1 = a, 2 = b; answer token 1 = same, 2 = different
    m = _load(os.path.join(tasks_dir, "even_pairs.py"), "g_even")
    agree = tot = 0
    for lo, hi in rngs:
        res, mask = m.even_pairs(batch_size=n_per_range, vocab_size=3, min_sequence_length=lo, max_sequence_length=hi,
                                 context_length=hi + 1, seed=seed)
        for r, k in zip(res, mask):
            p = int(k.argmax())
            sym = ["a" if t == 1 else "b" for t in r[:p]]
            agree += label_even_pairs(sym) == int(r[p]) - 1
            tot += 1
    out["even_pairs"] = (agree, tot)
    # cycle navigation with vocabulary 9 -> cycle of 5: tokens 1 = stay, 2 = +1, 3 = -1; answer token = position + 4
    m = _load(os.path.join(tasks_dir, "cycle_navigation.py"), "g_cycle")
    agree = tot = 0
    for lo, hi in rngs:
        res, mask = m.cycle_navigation(batch_size=n_per_range, vocab_size=9, min_sequence_length=lo, max_sequence_length=hi,
                                       context_length=hi + 1, seed=seed)
        for r, k in zip(res, mask):
            p = int(k.argmax())
            sym = [{1: "stay", 2: "+1", 3: "-1"}[int(t)] for t in r[:p]]
            agree += label_cycle(sym) == int(r[p]) - 4
            tot += 1
    out["cycle_nav"] = (agree, tot)
    # modular arithmetic: tokens 5..9 = numbers 0..4, 1 '+', 2 '-', 3 '*', 4 '='; answer token = value + 5
    m = _load(os.path.join(tasks_dir, "modular_arithmetic.py"), "g_mod")
    agree = tot = 0
    name = {1: "+", 2: "-", 3: "*", 4: "="}
    for lo, hi in rngs:
        res, mask = m.modular_arithmetic(batch_size=n_per_range, vocab_size=10, min_sequence_length=lo, max_sequence_length=hi,
                                         context_length=hi + 1, seed=seed)
        for r, k in zip(res, mask):
            p = int(k.argmax())
            sym = [str(int(t) - 5) if t >= 5 else name[int(t)] for t in r[:p]]
            agree += label_mod_arith(sym) == int(r[p]) - 5
            tot += 1
    out["mod_arith"] = (agree, tot)
    # modular arithmetic with brackets, vocabulary 12: 0..4 numbers, 5 '+', 6 '-', 7 '*', 8 '(', 9 ')', 10 '=', 11 pad
    try:
        m = _load(os.path.join(tasks_dir, "modular_arithmetic_with_brackets.py"), "g_modb")
        name = {5: "+", 6: "-", 7: "*", 8: "(", 9: ")", 10: "="}
        agree = tot = 0
        theirs = []
        for lo, hi in rngs:
            res, mask = m.modular_arithmetic_with_brackets(batch_size=n_per_range, vocab_size=12, min_sequence_length=lo,
                                                           max_sequence_length=hi, context_length=hi + 2, seed=seed)
            for r, k in zip(res, mask):
                p = int(k.argmax())
                sym = [str(int(t)) if t < 5 else name[int(t)] for t in r[:p]]
                agree += label_mod_arith_brackets(sym) == int(r[p])
                tot += 1
                if (lo, hi) == (40, 256):
                    theirs.append(int(r[p]))
        out["mod_arith_brackets"] = (agree, tot)
        rng = random.Random(seed)
        ours = batch("mod_arith_brackets", rng, len(theirs), 40, 256)[1]
        tv = 0.5 * sum(abs(theirs.count(k) / len(theirs) - ours.count(k) / len(ours)) for k in range(MOD))
        out["brackets answer distribution, test lengths"] = (
            [round(theirs.count(k) / len(theirs), 3) for k in range(MOD)], [round(ours.count(k) / len(ours), 3) for k in range(MOD)], round(tv, 3))
    except ImportError as e:                           # their file needs sympy at import time
        out["mod_arith_brackets"] = f"not run: {e}"
    return out

# ----------------------------------------------------------------------------- self-test


def _checks():
    c = []
    rng = random.Random(11)
    # 1. generator answers equal the label functions', on train and test lengths, for every task
    agree = {}
    for t in TASKS:
        ok = n = 0
        for lo, hi in (TRAIN_LENGTHS, TEST_LENGTHS):
            for _ in range(400):
                L = draw_length(t, rng, lo, hi)
                sym, ans = sample(t, rng, L)
                ok += LABEL[t](sym) == ans
                n += 1
        agree[t] = ok / n
    c.append((f"every task: the answer the generator built equals the label function's ({agree})", all(v == 1.0 for v in agree.values())))
    # 2. arithmetic against Python's own evaluation (flat with precedence; brackets with unary minus)
    bad = 0
    for _ in range(3000):
        k = rng.randint(1, 12)
        sym = [str(rng.randrange(MOD))]
        for _ in range(k - 1):
            sym += [rng.choice("+-*"), str(rng.randrange(MOD))]
        bad += eval_flat(sym) != eval("".join(sym)) % MOD          # noqa: S307
        expr, _ = _gen_bracket_expr(rng.randint(1, 60), rng)
        bad += label_mod_arith_brackets(expr + ["="]) != eval("".join(expr)) % MOD   # noqa: S307
    c.append((f"arithmetic agrees with Python's evaluation on 6,000 expressions ({bad} disagreements)", bad == 0))
    # 3. lengths: inside the range, both ends reached, odd for mod_arith; bracket expressions have exactly L - 2 tokens
    rng = random.Random(3)
    span = {}
    ok = True
    for t in TASKS:
        for lo, hi in (TRAIN_LENGTHS, TEST_LENGTHS):
            Ls = [draw_length(t, rng, lo, hi) for _ in range(6000)]
            if t == "mod_arith":                       # odd lengths 2k - 1, k from (lo + 1) // 2 to (hi + 1) // 2 (theirs)
                want_lo, want_hi = max(2 * ((lo + 1) // 2) - 1, 3), 2 * ((hi + 1) // 2) - 1
            elif t == "mod_arith_brackets":
                want_lo, want_hi = max(lo, 5), hi
            else:
                want_lo, want_hi = max(lo, 3), hi
            ok &= min(Ls) == want_lo and max(Ls) == want_hi and (t != "mod_arith" or all(L % 2 for L in Ls))
            span[(t, lo)] = (min(Ls), max(Ls))
    for _ in range(300):
        L = rng.randint(5, 256)
        sym, _ = sample("mod_arith_brackets", rng, L)
        ok &= len(sym) + 1 == L and len(encode("mod_arith_brackets", sym)) == L
    c.append(("lengths stay in range, reach both ends, odd for modular arithmetic; every example is exactly its length with QUERY last", ok))
    # 4. answers are balanced; no single-class or last-token shortcut beats chance by more than 0.05 on test lengths
    rng = random.Random(5)
    worst = {}
    for t in TASKS:
        xs, ys, _ = batch(t, rng, 3000, *TEST_LENGTHS)
        counts = [ys.count(k) for k in range(N_CLASSES[t])]
        major = max(counts) / len(ys)
        by_last = {}
        eq = vocab(t).get("=")
        for x, y in zip(xs, ys):
            last = x[-3] if x[-2] == eq else x[-2]          # the last symbol before "=" and QUERY
            by_last.setdefault(last, []).append(y)
        last_acc = sum(max(v.count(k) for k in set(v)) for v in by_last.values()) / len(ys)
        worst[t] = (round(major, 3), round(last_acc, 3))
    c.append((f"(majority class, last-symbol rule) on test lengths: {worst}; the last symbol adds at most 0.02 over the "
              f"majority class, and the majority class is within 0.05 of chance except with brackets (answer 0 is "
              f"commoner there by the grammar; compared with Grazzi et al.'s own distribution under --grazzi)",
              all(worst[t][1] <= worst[t][0] + 0.02 for t in TASKS)
              and all(worst[t][0] <= 1 / N_CLASSES[t] + 0.05 for t in TASKS if t != "mod_arith_brackets")
              and worst["mod_arith_brackets"][0] <= 0.36))
    # 5. encoding: QUERY only at the end, no padding inside, ids inside the vocabulary
    rng = random.Random(9)
    ok = True
    for t in TASKS:
        xs, ys, Ls = batch(t, rng, 200, *TRAIN_LENGTHS)
        ok &= all(x[-1] == QUERY and QUERY not in x[:-1] and PAD not in x and max(x) < vocab_size(t) and len(x) == L
                  for x, L in zip(xs, Ls))
    c.append(("each example ends in QUERY, holds no other QUERY or padding, and stays inside its vocabulary", ok))
    # 6. same seed, same data
    a = batch("mod_arith_brackets", random.Random(1), 50, *TEST_LENGTHS)
    b = batch("mod_arith_brackets", random.Random(1), 50, *TEST_LENGTHS)
    c.append(("the same seed gives the same examples", a == b))
    c.append(("scaled accuracy: chance is 0, perfect is 1", scaled_accuracy(0.2, "mod_arith") == 0 and scaled_accuracy(1.0, "parity") == 1))
    return c


MUTANTS = ["even_pairs_inverted", "cycle_mod6", "no_precedence", "unary_ignored", "length_exclusive", "query_inside"]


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
        print(f"  {'caught' if failed else 'MISSED'}  {m:<20} ({len(failed)} fail: {failed[0][:70] if failed else '-'})")
    ok = all(g for _, g in base) and caught == len(MUTANTS)
    print(f"\nchomsky_tasks self-test: {'ALL PASS' if ok else 'FAILURES'} ({len(base)} checks, {caught}/{len(MUTANTS)} broken versions caught)")
    return ok


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--grazzi", help="folder holding Grazzi et al.'s task generators")
    ap.add_argument("--n", type=int, default=2000, help="samples per length range per task for --grazzi")
    a = ap.parse_args()
    if a.selftest:
        sys.exit(0 if selftest() else 1)
    if a.grazzi:
        res = grazzi_check(a.grazzi, a.n)
        allok = True
        for t, v in res.items():
            if t.startswith("brackets answer"):
                print(f"  {t}: theirs {v[0]}, ours {v[1]}, total variation {v[2]}")
                allok &= v[2] <= 0.03
            elif isinstance(v, tuple):
                print(f"  {t:<20} our label = their answer on {v[0]:,} of {v[1]:,} samples")
                allok &= v[0] == v[1]
            else:
                print(f"  {t:<20} {v}")
                allok = False
        print("GRAZZI CHECK:", "ALL AGREE" if allok else "DISAGREEMENT OR NOT RUN")
        sys.exit(0 if allok else 1)
    ap.print_help()


if __name__ == "__main__":
    main()
