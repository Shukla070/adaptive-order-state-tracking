"""The least number of Householder factors per token, when the layer may track more than the group itself. (PLAN, 26 December)

The demand model asked for matrices that form a representation of the group G. A layer with a non-linear readout only needs
matrices whose products DETERMINE the group element: they may generate a larger group that maps onto G (a cover). And a layer
whose factors can see the previous tokens (our short convolution) may finish a token's work one token late.
Exact constructions, float64, CPU, seconds.   python work/exp_cover_demand.py
"""
import random, sys
import numpy as np
from itertools import permutations
rng = np.random.default_rng(0); rnd = random.Random(0)

def comp(p, q): return tuple(p[i] for i in q)                       # p after q
def ctype(p):
    seen, t = set(), []
    for i in range(len(p)):
        c, j = 0, i
        while j not in seen: seen.add(j); j = p[j]; c += 1
        if c: t.append(c)
    return tuple(sorted(t, reverse=True))
def sgn(p): return (-1) ** sum(c - 1 for c in ctype(p))
def std(p):                                                         # (n-1)-dimensional representation, orthonormal basis
    n = len(p); P = np.zeros((n, n)); P[list(p), range(n)] = 1
    B = np.linalg.svd(np.ones((1, n)))[2][1:].T
    return B.T @ P @ B
def rank(M): return int(np.linalg.matrix_rank(M - np.eye(len(M)), tol=1e-8))
def reflections(M):
    """Householder vectors v1..vk with H(v1)...H(vk) = M; k = rank(M - I) for an orthogonal M (Cartan-Dieudonne-Scherk)."""
    M = M.copy(); vs = []; d = len(M)
    while rank(M):
        best = None
        for _ in range(50):
            x = rng.normal(size=d); v = M @ x - x
            if np.linalg.norm(v) < 1e-9: continue
            v /= np.linalg.norm(v); N = (np.eye(d) - 2 * np.outer(v, v)) @ M
            if rank(N) == rank(M) - 1: best = (v, N); break
        if best is None: raise ValueError("no reflection lowers the rank")
        vs.append(best[0]); M = best[1]
    return vs

def track(tokens, mats, words=300, length=200):
    """Is the group element readable from the state after every token of long random words?"""
    d = len(next(iter(mats.values()))); v = rng.normal(size=d); seen = {}
    e = tuple(range(len(tokens[0])))
    for _ in range(words):
        s, g = v.copy(), e
        for _ in range(length):
            t = rnd.choice(tokens); s = mats[t] @ s; g = comp(t, g)
            k = tuple(np.round(s, 5) + 0.0)
            if seen.setdefault(k, g) != g: return False, len(seen)
    return True, len(seen)

ok = True
def show(name, cond, detail):
    global ok; ok &= bool(cond); print(("PASS " if cond else "FAIL ") + name + " | " + detail)

# 1. S4, swaps and 4-cycles
S4 = list(permutations(range(4))); T = [g for g in S4 if ctype(g) in ((2, 1, 1), (4,))]
for label, sign4, want in (("S4 representation (standard)", 1, 3), ("S4 cover: 4-cycles take a minus sign", -1, 2)):
    m = {g: std(g) * (sign4 if ctype(g) == (4,) else 1) for g in T}
    r = {c: {rank(m[g]) for g in T if ctype(g) == c} for c in ((2, 1, 1), (4,))}
    good, n = track(T, m)
    k = {len(reflections(m[g])) for g in T if ctype(g) == (4,)}
    show(label, good and r[(2, 1, 1)] == {1} and r[(4,)] == {want} and k == {want},
         f"swap {r[(2,1,1)]}, 4-cycle {r[(4,)]} factors; group element readable: {good}; states visited {n}")
# 2. all of S4 at its floor (an element of order above 2 needs at least 2 factors, any other at least 1)
m = {g: std(g) * (-1 if ctype(g) in ((4,), (2, 2)) else 1) for g in S4 if g != (0, 1, 2, 3)}
good, n = track(list(m), m); r = {ctype(g): rank(m[g]) for g in m}
show("S4, every element", good and r == {(2, 1, 1): 1, (3, 1): 2, (2, 2): 1, (4,): 2}, f"{r}; readable: {good}; states {n}")
# 3. A5 from its double swaps, one factor each (the reflections of the icosahedron)
A5 = [p for p in permutations(range(5)) if sgn(p) == 1]; f = (1 + 5 ** .5) / 2
def ico():
    c = lambda p: tuple(sorted(range(5), key=lambda i: p[i]))
    ax = [np.array(v) / np.linalg.norm(v) for v in ((1, 0, 0), (0, 1, 0), (0, 0, 1))]
    # build by closure: a (order 2), b (order 3) with ab of order 5 on both sides
    a, b = (1, 0, 3, 2, 4), None
    for q in A5:
        if ctype(q) == (3, 1, 1) and ctype(comp(a, q)) == (5,): b = q; break
    def rot(u, t):
        u = np.array(u) / np.linalg.norm(u); K = np.array([[0, -u[2], u[1]], [u[2], 0, -u[0]], [-u[1], u[0], 0]])
        return np.eye(3) + np.sin(t) * K + (1 - np.cos(t)) * K @ K
    Ra = rot((0, 0, 1), np.pi)
    # angle x between the axes: trace of a rotation by 2pi/5 is 1 + 2cos(2pi/5)
    lo = None
    for x in np.linspace(0, np.pi, 20001):
        t = np.trace(Ra @ rot((np.sin(x), 0, np.cos(x)), 2 * np.pi / 3)) - (1 + 2 * np.cos(2 * np.pi / 5))
        if lo is not None and lo[1] * t <= 0:
            u, w = lo[0], x
            for _ in range(80):
                h = (u + w) / 2; th = np.trace(Ra @ rot((np.sin(h), 0, np.cos(h)), 2 * np.pi / 3)) - (1 + 2 * np.cos(2 * np.pi / 5))
                if th * lo[1] <= 0: w = h
                else: u = h
            x0 = u; break
        lo = (x, t)
    Rb = rot((np.sin(x0), 0, np.cos(x0)), 2 * np.pi / 3)
    R = {tuple(range(5)): np.eye(3)}; todo = [tuple(range(5))]
    while todo:
        g = todo.pop()
        for q, M in ((a, Ra), (b, Rb)):
            h = comp(q, g)
            if h not in R: R[h] = M @ R[g]; todo.append(h)
    return R
I = ico()
hom = max(np.abs(I[comp(p, q)] - I[p] @ I[q]).max() for p in A5 for q in A5)
D = [g for g in A5 if ctype(g) == (2, 2, 1)]
show("icosahedral matrices are a representation of A5", len(I) == 60 and hom < 1e-7, f"60 elements, worst error {hom:.1e}")
m = {g: -I[g] for g in D}; good, n = track(D, m)
show("A5 from double swaps, cover", good and {rank(x) for x in m.values()} == {1}, f"1 factor each (2 in every faithful representation of A5); readable: {good}; states {n}")
# 4. finishing a token's work one token late: S5, swaps cost 1, 5-cycles cost 4, at most 3 factors per token
S5 = list(permutations(range(5))); sw = [g for g in S5 if ctype(g) == (2, 1, 1, 1)]; cy = [g for g in S5 if ctype(g) == (5,)]
V = {g: reflections(std(g)) for g in sw + cy}
def late(p, K, window, words=400, length=128):
    """Factors wait in a queue; the readout supplies the missing ones, so the answer is right at every token. What must be done now
    has to be readable from the last `window` + 1 tokens, so a queue that stays busy for more than `window` tokens counts as lost."""
    done = 0
    for _ in range(words):
        S = np.eye(4); true = np.eye(4); pend = []; busy = 0; fail = False
        for t in range(length):
            g = rnd.choice(cy) if rnd.random() < p else rnd.choice(sw)
            true = std(g) @ true
            pend = pend + list(reversed(V[g]))                      # applied first to last
            for v in pend[:K]: S = S - 2 * np.outer(v, v @ S)
            pend = pend[K:]; busy = busy + 1 if pend else 0
            if busy > window: fail = True; break
            if t % 16 == 0:
                R = S.copy()
                for v in pend: R = R - 2 * np.outer(v, v @ R)
                assert np.abs(R - true).max() < 1e-8
        done += not fail
    return done / words
L = {(K, w): late(.1, K, w) for K in (4, 3, 2) for w in (0, 3)}
show("S5 with 10% 5-cycles, factors allowed to arrive late", L[4, 0] == 1 and L[3, 0] < .01 and L[3, 3] > .5,
     "share of 128-token sequences tracked exactly, not late / up to 3 tokens late (convolution of 4): "
     + "; ".join(f"{K} factors {L[K,0]:.3f} / {L[K,3]:.3f}" for K in (4, 3, 2)))
# broken versions: each must be rejected
bad1 = {g: std(g) for g in T}; w = T[0]; bad1[w] = std(T[1])
bad2 = {g: np.eye(3) if ctype(g) == (4,) else std(g) for g in T}
two = {g: np.diag([1. if g[0] == 0 else -1., 1.]) for g in T}
for nme, m in (("one token given another's matrix", bad1), ("4-cycles act as identity", bad2), ("a representation that forgets", two)):
    good, _ = track(T, m); show("rejects: " + nme, not good, f"readable: {good}")
print("ALL PASS" if ok else "SOMETHING FAILED"); sys.exit(not ok)
