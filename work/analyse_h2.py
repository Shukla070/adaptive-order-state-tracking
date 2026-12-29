"""H2 test 1 verdict (PLAN "H2 test 1 — result, 23 December"). Usage: python work/analyse_h2.py [results_dir]"""
import json, os, statistics as st, sys
from math import comb

R = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results")
TASKS = [("parity", "chomsky_parity_v2.json", ("dp1", "dp2", "dp4")),
         ("even_pairs", "chomsky_even_pairs_h2.json", ("dp1", "dp2", "dp4")),
         ("cycle_nav", "chomsky_cycle_nav_h2.json", ("dp2", "dp3", "dp5"))]


def fisher(a, n, b, m):
    """One-sided P(at least a successes in the first arm | margins)."""
    N, K = n + m, a + b
    return sum(comb(K, k) * comb(N - K, n - k) for k in range(a, min(n, K) + 1) if 0 <= n - k <= N - K) / comb(N, n)


def wilson(k, n, z=1.96):
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** .5) / d
    return max(0, c - h), min(1, c + h)


tot, every = [0, 0, 0, 0], True
for task, f, models in TASKS:
    runs = json.load(open(os.path.join(R, f)))["runs"]
    cell = {}
    for m in models:
        rs = [r for r in runs if r["model"] == m]
        v, k = [r["test_scaled"] for r in rs], sum(r["test_scaled"] >= .9 for r in rs)
        cell[m] = (k, len(v), sum(r["indist_scaled"] >= .99 for r in rs))
        lo, hi = wilson(k, len(v))
        print(f"{task:10s} {m}: solved {k}/{len(v)} [{lo:.2f}, {hi:.2f}]  median {st.median(v):.3f}  fit {cell[m][2]}/{len(v)}")
    d, x = cell[models[0]], cell[models[2]]
    if d[1] - d[2] > 2:
        print(f"  {task}: failed baseline, excluded"); continue
    tot = [tot[0] + d[0], tot[1] + d[1], tot[2] + x[0], tot[3] + x[1]]; every &= d[0] >= x[0]
p = fisher(*tot)
v = "HOLDS" if p < .05 and every else "FAILS" if tot[2] * tot[1] >= tot[0] * tot[3] else "UNCLEAR"
print(f"POOLED d {tot[0]}/{tot[1]} against d+3 {tot[2]}/{tot[3]}, one-sided Fisher p {p:.3f} -> H2 {v}")
