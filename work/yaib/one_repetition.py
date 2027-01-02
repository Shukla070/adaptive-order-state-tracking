"""Run YAIB for one chosen repetition of its cross-validation, so that a long run can stop and continue.

YAIB can train the first N repetitions but cannot start at a later one. This calls YAIB's own main() with the outer loop
restricted to one repetition; the split of patients depends only on the seed and the repetition, so it is YAIB's own.
YAIB sets the random seed once at the start; here that happens at the start of every repetition.
Usage (YAIB folder): uv run python <repo>/work/yaib/one_repetition.py <0-4> <icu-benchmarks arguments>
"""
import builtins
import sys

from icu_benchmarks import cross_validation
from icu_benchmarks.run import main

rep = int(sys.argv[1])
sys.argv = ["icu-benchmarks"] + sys.argv[2:]
calls = 0


def only_this_repetition(n):
    """The first range() in execute_repeated_cv is the loop over repetitions; every later one is over folds."""
    global calls
    calls += 1
    if calls == 1:
        if not 0 <= rep < n:
            raise ValueError(f"repetition {rep} is not in 0..{n - 1}")
        return [rep]
    return builtins.range(n)


cross_validation.range = only_this_repetition
main(tuple(sys.argv[1:]))
