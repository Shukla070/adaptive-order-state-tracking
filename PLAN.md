# Adaptive-Order DeltaProduct — Master Plan and Record

**Version 9** · 27 October 2026 · supersedes v1–v8 entirely (9: architecture finish lines and the medical application — Part 7, "Plan, 26–27 October"; 8: stopping rule applied, main deliverable redefined)
Utkarsh Shukla · B.Tech AI, NITK Surathkal · Guide: Anand Kumar M

> **12 December 2026 — read `STATUS.md` first.** This file is now the append-only research record: every
> registration, result, amendment and correction, dated. The current state of the project is in `STATUS.md` and
> the live queue in `OPEN_WORK.md`; where they differ from anything below, they are current. The status board in
> Part 1 and the plans in Part 7 are as of 27 October and stay as history. New entries are added, dated, before
> "### Revised plan, 8 October" in Part 7, and each new result updates STATUS.md in the same step. Nothing here is
> deleted; corrections are added.

This is the single living document for the project. It carries the full record
from the first day, the current scientific position with evidence, what is
proved versus measured versus open, and the plan forward. Where an earlier
version of this document said something we have since disproved, the correction
is recorded rather than quietly deleted.

---

## Part 0 — What this project is

A year-long major project in core sequence-model architecture research. Not an
application. The goal is to find a real gap in the linear-attention /
state-tracking line of work, propose a mechanism that closes it, and publish.

The vehicle is **DeltaProduct** (Siems, Carstensen, Zela, Hutter, Pontil,
Grazzi — NeurIPS 2025, arXiv 2502.10297). DeltaProduct builds each recurrent
state-transition matrix as a product of `n_h` generalized Householder factors,
where `n_h` is a **fixed global hyperparameter**. Our mechanism makes that count
**per-token and learned**.

**Where we actually are:** the mechanism works and is implemented, but the more
valuable finding turned out to be a correction to the *cost model everyone in
this line of work has been assuming*, including DeltaProduct itself and
including us until 11 September. Part 3 is that correction. It is the strongest
thing we have and it is ours.

**Update, 8 October.** The learned gate now works on the toy task: trained on the
same hard gates evaluation uses, with the budget penalty from the first step, it
reaches the exact allocation (1 factor per transposition, 4 per 5-cycle, accuracy
≥ 0.9986) in **13 of 20** runs. That is short of the 15/20 reliability bar set in
advance, so — by that rule — the per-token gate is no longer the main
deliverable. It becomes the *instrument*: the main deliverable is a layer whose
order is learned by the gate and then built at that size, which turns the saving
into measured wall-clock time with standard kernels. Per-token savings stay as
the extension (they need a ragged kernel). Part 7 has the plan.

**Update, 27 October.** The main deliverable now has measured instances. On
Boxes, a layer built at the order the gate chose ([2, 1]) keeps fixed 2's
accuracy and is 21% faster at batch-64 prediction and 27% faster per training
step (Part 7, 24 October). On S₅, per-token skipping through the faster path is
23–30% faster than the best fixed-4 layer given the same kernels, at 16k–64k
tokens per batch, with sequence accuracy equal to exact arithmetic (25 October).
The plan from here — architecture finish lines first, the medical application's
data pipeline in parallel, the learned gate on a new task only after the finish
lines — is Part 7, "Plan, 26–27 October". In the status board below, the last
four rows are new; earlier rows are kept as they were written.

---

## Part 1 — Status board

| | Status | Evidence |
|---|---|---|
| Environment, GPU build, full reproduction pipeline | **done** | RTX 4050 6 GB / WSL |
| DeltaProduct S₃ reproduction | **done** | matches published 1/0 pattern |
| DeltaProduct S₅ reproduction | **done** | token 0.864 @ len 512, trained @ 128 |
| float64 oracle for the algebra | **done** | all 120 S₅ elements, 4.4e-16 |
| Halting gate, wired into the real kernel | **done** | 7/7 tests, gradient verified |
| `K ≥ ℓ` is forced by rank | **proved** | `exp_beta_reachability.py` E1 |
| The parity wall (β pinned ⟹ `K ≡ ℓ mod 2`) | **proved** | E2/E3, all 120, 1.2e-15 |
| No wider representation of S₅ helps | **proved** | E4, 10 reps, regular rep pays 96 |
| **Demand ≠ transposition length** | **proved** | `exp_minimal_order.py` V1–V5 |
| Capability at matched compute | **measured**, 3 of 5 points | sweep p = 0.05 / 0.1 / 0.25 |
| Group-closure prediction | **supported** (5 alphabets, perfect split at n_h=3) | `results/group_closure_results.md` |
| Threshold pinned at n_h=4 for S₅ | **no** — fails at every order, 250k steps | `results/gc_s5t1_long.json` |
| High-demand regime is trainable at all | **yes** — `S5_c5_t:4` reached token 0.9994 / seq 0.9415, parity resolved on both halves. The "wall" was a sampling artifact | `results/escape_census.json`; Part 3c |
| Every "failed" cell is bistable, not broken | **measured**, 33 runs | escape rates 0.10–0.33 at 20k steps; Part 3c |
| "Under-training ruled out" (250k run) | **false** — 250k+cosine+3× data scored 0.5661, the 70th percentile of ten 20k constant-LR runs (best 0.7631) | `results/escape_s5t1.json`; Part 3c |
| "Models stall at the A₅ ceiling (0.545)" | **refuted** — best run resolves *odd* targets at 0.7199; the gap shrinks as runs improve | parity split, Part 3c |
| Two distinct failure modes, not one | **measured** — `S5_c5_t:4` bistable and solves; `S5_c5_t1:4` grinds continuously 0.25–0.76 | Part 3c |
| Learned gate (trained end-to-end) | **first evidence**, not established — the gate closed on **1 of 3 seeds**, at every γ | `results/gate_train_p10.json`; Part 3d |
| Where it closes, the gate recovers the oracle allocation | **measured** on that one seed — cost 1.298 vs oracle 1.298, mae 0.00, corr 1.00 over 256 000 tokens, at both γ = 0.03 and γ = 0.1 | Part 3d |
| Gate closure is itself bistable, independently of accuracy | **measured** — accuracy 0.98–1.00 on every arm including the ones where cost stayed at exactly 4.000 | Part 3d |
| Learned gate, penalty-weight sweep (10 runs) | **measured** — 3 of 10 runs recover the demand structure at 2.199 factors/token, token 0.9998; no run under-allocates | `results/gate_gamma_sweep.json`; Part 3e |
| Learned gate across all configurations | **measured** — 7 of 49 runs recover the structure, from 4 distinct seeds; best allocation 1.2985 (exact) on one seed of the earliest configuration only | Part 3e |
| **Main deliverable (8 Oct)** | **redefined** — layer sized by the learned gate, measured wall-clock saving; per-token savings become the extension | Part 7, revised plan |
| Learned gate, hard gates + penalty from step 1 (7 Oct) | **measured** — **13 of 20** seeds reach the exact 1.2985 with token ≥ 0.9986 [0.43, 0.82]; all 7 failures under-allocate 5-cycles and never learn the task. Stopping-rule threshold (15/20) **not met** | `results/gate_early_B20.json`; Part 3e |
| Gate must be evaluated in float32 | **measured** — bf16 sigmoid saturates above logit 6.2364 with exactly zero gradient; fp32 threshold 17.33 | `results/gate_fp32gate.json`; Part 3e |
| State tracking in natural language (Boxes) | **measured**, fixed order only — DeltaProduct n_h=2 reaches 0.968 exact match after one operation vs 0.312 for equal-size attention; hybrid does not help | `results/boxes_hybrid.json`; Part 3f |
| Training time by fixed order | **measured** (found 11 Oct in existing files) — 0.45 / 0.58 / 0.79 / 1.00 of the 4-factor time for orders 1–4 | §5.1 result files; Part 7, review of 11 Oct |
| Real wall-clock saving (ragged expansion) | ~~not done~~ **done 11–25 Oct** — see the next rows | Part 7 |
| Restart procedure for gate training (S₅) | **measured** — 18/20 exact [0.70, 0.97], 3% extra steps; a procedure, not the gate's per-run reliability (13/20) | `results/gate_restart.json`; Part 7 (14 Oct) |
| Per-token faster path, S₅ inference | **measured** — 0.70–0.77 of the best fixed-4 time with the same kernels at ≥ 16k tokens per batch (3 models); 18–56% slower at 0.5k–4k; sequence accuracy = exact path (0.9956 pooled) | `results/s5_kernel_timing.json`, `results/ragged_fix.json`; Part 7 (25 Oct) |
| Learned gate on a real task (Boxes) | **measured** — γ 0.003: late E 0.851 at 1.395 factors/token (notional; the gated model is 5–11% slower); γ 0.1 loses accuracy | `results/boxes_gate.json`; Part 7 (22–24 Oct) |
| Layer built at the gate's order (Boxes [2, 1]) | **measured** — accuracy holds (late E 0.877 vs 0.855, 8 runs each); 0.79 / 0.90 / 0.73 of fixed-2 time (batch-64 inference / batch 1 / training step), pure PyTorch | `results/boxes_timing.json`; Part 7 (24 Oct) |

---

## Part 2 — What we have established

### 2.1 The reproduction is sound

We rebuilt DeltaProduct from the authors' code and reproduced both published
state-tracking results on a 6 GB laptop GPU. S₅ with `n_h = 4`, one layer,
12 heads × 32, 500k samples, 100 epochs (7h45m): **token accuracy 0.864 at
length 512 after training at length 128**, with whole-sequence accuracy perfect
through position ~121 and still 0.50 at ~250. Graceful length extrapolation,
matching the paper qualitatively. Earlier S₅ failures were under-resourcing
(data, width, optimizer steps), not architecture.

This matters because every comparison we make is against this baseline. If the
baseline were broken, nothing downstream would mean anything.

### 2.2 What β is, and the two hard bounds

A generalized Householder factor is `H(β,k) = I − β·kkᵀ` with `‖k‖=1`,
`β ∈ [0,2]`. It touches only direction `k`, scaling that component by `(1−β)`:
β=0 is the identity, β=1 the delta-rule projection, β=2 a reflection. A
transposition *is* a reflection, which is the origin of "a permutation of
transposition length ℓ needs ℓ factors."

**Bound 1 — rank.** Each factor differs from `I` by a rank-1 matrix, so
`rank(A − I) ≤ K`. And `rank(P − I) = n − cycles(p) = ℓ(p)`. Therefore `K ≥ ℓ`
is forced **for every β**, free or pinned. Verified over d ∈ {5,8,16},
K ∈ 0..6.

**Bound 2 — parity, and why the gate needs a learnable β.** With β pinned at 2,
`det(A) = (−1)^K` while `det(P) = (−1)^ℓ`, so only `K ≡ ℓ (mod 2)` is
reachable. Constructively: padding ℓ factors up to K requires building
identities out of the spare factors, and there are only two ways — a *pair* of
identical reflections (costs 2), or a *single* closed factor β=0 (costs 1).
Pinned β has only the pair, hence even padding only.

Verified by explicit construction on **all 120 elements at every K**, worst
reconstruction error **1.17e-15**:

```
LEARNABLE β ∈ [0,2]              PINNED β = 2
       K=0  K=1  K=2  K=3  K=4          K=0  K=1  K=2  K=3  K=4
L=0      .    .    .    .    .     L=0     .    x    .    x    .
L=1      x    .    .    .    .     L=1     x    .    x    .    x
L=2      x    x    .    .    .     L=2     x    x    .    x    .
L=3      x    x    x    .    .     L=3     x    x    x    .    x
L=4      x    x    x    x    .     L=4     x    x    x    x    .
```

**Consequence for the implementation:** the gate must be able to drive β to 0,
not mask a fixed β. Our patch multiplies the gate into β *after* the
`sigmoid()*2`, so it was already correct — but now we know why it had to be
rather than having guessed.

**Consequence for the claim:** since the gate can never go below the demand,
the adaptive cost is a *hard floor*, not a convenient number. Our claimed
operating point is optimal, not merely achievable.

---

## Part 3 — The central finding: the demand is not the transposition length

### 3.1 The result that forced it

From the matched-compute sweep at **p = 1.0**, where every input token is a
5-cycle (ℓ = 4):

```
fixed n_h=1   token 0.0648
fixed n_h=2   token 0.1207
fixed n_h=3   token 0.9994   seq 0.9535    <-- solves it
fixed n_h=4   token 0.9995   seq 0.9600
```

Three factors track a sequence of 5-cycles. But Bound 1 says three factors
cannot represent one. Both results are solid, so a joining assumption is wrong,
and it is this one: *that the matrix the layer must apply is the permutation
matrix of the token.* It is not. The layer may apply `ρ(g)` for **any faithful
representation ρ of the group it needs to track**, and ρ is its choice.

### 3.2 The explanation, verified

Five-cycles are even, so an alphabet of 5-cycles generates **A₅, not S₅**. And
A₅ — unlike S₅ — has a **3-dimensional faithful representation**: it is the
rotation group of the icosahedron. In SO(3) every non-identity rotation fixes
exactly its axis, so `rank(R − I) = 2`, and by Cartan–Dieudonné every 3-D
rotation is a product of exactly **two** reflections.

`work/exp_minimal_order.py` builds this group from geometry and verifies every
step:

- 60 distinct rotations, closed, orthogonality error 1.4e-16
- element-order profile `{1:1, 2:15, 3:20, 5:24}` — A₅'s
- the isomorphism exhibited explicitly, via the action on the 5 inscribed
  octahedra: faithful, all images even, onto all 60, homomorphism verified
- **every non-identity element has rank 2**, including the 5-cycles
- each factors as exactly 2 Householder reflections, worst error **1.31e-15**

```
element type              count   L (perm rep)   rank in 3-D
identity                      1              0             0
double transposition         15              2             2
3-cycle                      20              2             2
5-cycle                      24              4             2
```

### 3.3 The corrected cost model

> **Corrected 25 and 26 December:** this is the least count among representations of the group itself, not a lower bound for a layer.
> See "Second correction to the demand model". The S₅ rows and the measurements are unaffected.

> **D(g) = min over faithful representations ρ of ⟨alphabet⟩ of rank(ρ(g) − I)**

| group | \|G\| | min faithful dim | D over non-identity | ℓ range | adaptivity can help? |
|---|---|---|---|---|---|
| S₃ | 6 | 2 | 1, 2 | 1–2 | yes |
| S₄ | 24 | 3 | 1, 2, 3 | 1–3 | yes |
| **A₄** | 12 | 3 | **2 only** | 2 | **no** |
| **A₅** | 60 | 3 | **2 only** | 2–4 | **no** |
| S₅ | 120 | 4 | 1, 2, 3, 4 | 1–4 | yes |

Three things follow, and the third is the interesting one.

**(a) ℓ is right for symmetric groups.** In the standard (n−1)-dim rep of Sₙ,
`rank(ρ(g) − I) = ℓ(g)` exactly. So our oracle is correct wherever the alphabet
generates S₅ — the p = 0.05 / 0.1 / 0.25 results stand as measured.

**(b) ℓ is wrong for A₅**, by a factor of 2 on 5-cycles. Our p=1.0 "negative
control" charged the oracle 4 when 2 would do. The control fired for the right
reason (no gap exists at p=1) but with the wrong number, and `fixed3` solving is
the tell. This also retires an anomaly open since the start of the project:
**A₅ trains at n_h=2 because 2 is genuinely sufficient**, not because the theory
was loose.

**(c) The demand is a property of the alphabet, not the token.** This is the
testable, counterintuitive prediction:

> Adding **one transposition** — the cheapest token that exists, ℓ=1 — to an
> alphabet of 5-cycles closes it over S₅ instead of A₅, destroys the
> 3-dimensional representation, and **raises the cost of every 5-cycle from 2
> to 4**. An easy token makes the task harder.

No per-token difficulty model can produce that. If it holds, per-token
difficulty is the wrong frame — and that is a correction to DeltaProduct's own
framing, not just to ours.

**Our data already contains the natural experiment**, though not cleanly:

| | alphabet | generates | `fixed3` token acc |
|---|---|---|---|
| p = 0.25 | 10 transpositions + 24 five-cycles | S₅ | **0.5516** |
| p = 1.0 | 24 five-cycles | A₅ | **0.9994** |

Removing the *easy* tokens took `fixed3` from 0.55 to 0.9994 on the same
5-cycles. Suggestive, not decisive — the mixture and the group both changed.
`work/exp_group_closure.py` separates them.

### 3.4 The honest cost to us

Where D is constant over non-identity elements — A₄ and A₅ — **adaptive order
cannot help at all**. The script prints this as a failure of our own mechanism,
by design. We can now predict *before running* which alphabets our method can
help on, which is a stronger position than claiming it always helps.

---

## Part 3b — The high-demand training wall (13 Sept)

`S5_c5_t1` (24 five-cycles + one transposition, 96% high-demand tokens) was run
at **250 000 steps, warmup + cosine, 300k samples** — 10× the steps and 3× the
data of every earlier cell.

| n_h | 20k steps | 250k + schedule |
|---|---|---|
| 2 | 0.0904 | **0.3617** |
| 3 | 0.1094 | **0.4828** |
| 4 | 0.4851 | **0.5661** |

**It still does not solve at any order.** So the failure is not under-training,
which was the standing explanation and is now dead.

Two things were bought for the six hours:

1. **The ordering is now clean.** At 20k the numbers were 0.09 / 0.11 / 0.48 —
   no order at all. At 250k they are monotone in n_h, which is what capacity
   predicts. The measurement is trustworthy now even though the task is not
   solved.

2. **They stop at the A₅ ceiling.** A model that tracks A₅ but cannot resolve
   the parity bit scores ≈0.545 (computed, not fitted). n_h=4 landed at 0.5661.
   The models learn the even structure — affordable at D=2 — and cannot learn
   the single bit separating S₅ from A₅, even where they provably have the
   capacity.

### The wall, stated

Across six independent runs the architecture solves S₅ tasks easily when
transpositions dominate (0.9999 at p = 0.05–0.25) and A₅ tasks easily (0.999).
It fails whenever **most tokens require the maximum order in S₅**:

| frac(D = max) | ≤ 0.25 | ≥ 0.50 |
|---|---|---|
| trains | 6 of 7 | **0 of 4** |

> ## RETRACTED — 13 September, by measurement
>
> This paragraph previously read *"This is resource-independent, reproducible,
> and not reported anywhere in the literature."* **The wall does not exist as
> stated.** The escape census (`results/escape_census.json`, 33 runs of the
> unmodified architecture) shows every cell we called a failure is *bistable*:
> it escapes the plateau some fraction of the time, and each historical number
> was one unlucky draw.
>
> | cell | historical (n=1) | escapes / runs | rate | 95% CI |
> |---|---|---|---|---|
> | `A5_c5:2` | 0.1259 | **3 / 10** | 0.30 | [0.11, 0.60] |
> | `A5_c5_dt:2` | 0.0443 | **2 / 10** | 0.20 | [0.06, 0.51] |
> | `A5_c5_dt:4` | 0.0429 | **1 / 10** | 0.10 | [0.02, 0.40] |
> | `S5_c5_t:4` | 0.0706 | **1 / 3** † | 0.33 | [0.06, 0.79] |
>
> † the census crashed at run 34 of 40 on an unrelated indexing bug; seeds 4–10
> of this cell are outstanding.
>
> **The decisive observation is `S5_c5_t:4` seed 3.** That is a *high-demand S₅
> cell* — 24 five-cycles and 10 transpositions, so frac(D=max) = 0.71, squarely
> in the "0 of 4" column. It reached **token 0.9994, sequence 0.9415**, with
> parity accuracy **0.9995 on even targets and 0.9994 on odd**. It resolves the
> parity bit completely.
>
> So two claims die together:
>
> 1. **The wall.** A high-demand S₅ cell trains to 0.9994. "0 of 4" was a 32%
>    coincidence, exactly as the sensitivity table in `AUDIT.md` §3 predicted.
> 2. **The A₅ ceiling reading below.** The architecture *can* learn the bit
>    separating S₅ from A₅ at n_h=4. The 0.5661 in the table above is not a
>    capability ceiling; it is a run that did not escape.
>
> **What the phenomenon actually is.** Not a representational limit but a
> low-probability escape from a loss plateau. Escapes are abrupt and scattered
> in time — across the census they occurred before step 5 000, between 5–10k,
> 10–15k and 15–20k, with some runs still descending at the 20 000-step cutoff.
> The 20 000-step escape rates above are therefore *lower bounds*.
>
> **This is better news than the wall was.** An optimisation-basin problem is
> more tractable than a representational one, and "why is the escape rare, and
> can it be made reliable" is a question worth a project. See Part 3c.

**And it is good news for this project.** Adaptive order is only useful when
demand is *heterogeneous* — a few expensive tokens among many cheap ones — and
that is exactly the regime that trains. The broken regime is the one where
adaptivity has nothing to offer anyway.

---

## Part 3c — The plateau escape (13 September, replaces the wall)

### What we measured

33 runs of the **unmodified** architecture across four cells, 20 000 steps,
constant learning rate, data held fixed and only the run varied. Every cell is
bistable. Escape from the plateau is abrupt: the loss sits at chance (≈3.6 for
A₅ cells, ≈4.0 for S₅ cells) for thousands of steps and then falls by two orders
of magnitude within one logging interval.

Escape times observed, bracketed by the logging interval:

| cell | escapes at |
|---|---|
| `A5_c5:2` | <5k, <5k, 5–10k |
| `A5_c5_dt:2` | 5–10k, 10–15k |
| `A5_c5_dt:4` | 15–20k |
| `S5_c5_t:4` | 10–15k |

### The hypothesis this suggests, and its test

If escape is a **memoryless waiting process** at rate λ per step, then
`P(escape by T) = 1 − exp(−λT)`, and the 20 000-step rates imply:

| cell | λ per step | median escape step | P(escape) @100k |
|---|---|---|---|
| `A5_c5:2` | 1.8e-05 | ~38 900 | 0.83 |
| `A5_c5_dt:2` | 1.1e-05 | ~62 100 | 0.67 |
| `A5_c5_dt:4` | 5.3e-06 | ~131 600 | 0.41 |
| `S5_c5_t:4` | 2.0e-05 | ~34 200 | 0.87 |

**This is a hypothesis, not a result.** It is fitted from seven escape events
and the memorylessness is untested. It makes one sharp prediction — *run longer
and most of these "failures" train* — and that prediction is cheap to falsify.

### The confound it exposes in our longest run

`S5_c5_t1:4` ran 250 000 steps with **warmup + cosine decay** and did not escape
(0.5661). Under the model above at the `S5_c5_t:4` rate, `P(no escape by 250k)
= 0.006`. Three readings are possible: that cell is genuinely much harder; the
memoryless model is wrong; or **the cosine schedule prevented a late escape by
decaying the learning rate to zero.**

The 20 000-step census runs held LR constant and could escape at any point. The
250 000-step run could not escape late. That makes the schedule a confound, not
a control — and it means **"under-training is ruled out" is no longer
established**, since the run was not under-trained but possibly decayed into the
plateau.

**The experiment that separates these:** `S5_c5_t1:4`, ten runs, **constant LR**,
20 000 steps (~2.1 h). If it escapes at a comparable rate, the schedule was the
problem and the longest run in the project was measuring its own optimiser.

### The answer (14 September) — the hypothesis was the wrong shape

Ten runs of `S5_c5_t1:4`, constant LR, 20 000 steps
(`results/escape_s5t1.json`):

```
0.2453  0.3807  0.3966  0.4070  0.4750  0.4941  0.5376  0.6169  0.6939  0.7631
```

**This cell is not bistable at all.** No run near 0.999, none near 0.04; the
outcomes fill the middle continuously. The escape-fraction framing does not
apply to it, and the "4/10" a 0.5 threshold produces is an artifact of where the
cutoff was put. `exp_beta_param.py` now detects this case and says so rather
than printing a misleading fraction.

So the project contains **two different failure modes** that had been lumped
together, and they track the fraction of transpositions in the alphabet:

| cell | transpositions | behaviour | when it succeeds |
|---|---|---|---|
| `S5_c5_t:4` | 10 of 34 (29%) | **bistable** — 0.047, 0.051, 0.958, 0.993, … | solves outright, parity resolved on both halves |
| `S5_c5_t1:4` | 1 of 25 (4%) | **continuous grind** — 0.25 to 0.76, loss still falling | never solves at this budget |

`S5_c5_t1` has to learn a 120-element group from data in which the only
parity-flipping generator appears in 4% of tokens. That is a data and curriculum
problem, not an architectural one.

### Three things this settles

**1. "Under-training is ruled out" is definitively wrong.** The 250 000-step run
— with cosine decay *and* 3× the data — scored **0.5661**. That is the 70th
percentile of these 20 000-step constant-LR runs, and the best of them reached
**0.7631**. Twelve times the steps and three times the data bought nothing
measurable. Whatever stopped that run, it was not a shortage of optimiser steps.

**2. The A₅ ceiling reading is refuted, by the diagnostic that finally applies.**
`S5_c5_t1` generates S₅, so it *has* odd targets and the parity split is real
here (unlike every A₅ cell, where it is undefined):

| run | even | odd | gap |
|---|---|---|---|
| seed 6 (best) | 0.7989 | **0.7199** | 0.079 |
| seed 1 | 0.7680 | 0.6046 | 0.163 |
| seed 5 (worst) | 0.3492 | 0.1201 | 0.229 |

A model trapped in A₅ scores ~0 on odd targets. **None of these do**; the best
resolves odd targets at 0.72. And the gap *shrinks* as runs get better, which is
gradual learning of the whole group, not a coset ceiling. The 0.5661 in Part 3b
was never "the A₅ ceiling at 0.545" — 0.5661 and 0.545 were a coincidence, and
we read a mechanism into it.

**3. The cosine hypothesis is neither confirmed nor cleanly refuted — it was the
wrong question.** It assumed this cell had the abrupt-escape structure and that a
decaying LR was suppressing a jump. There is no jump here to suppress. The
hypothesis was a reasonable inference from the other four cells and it did not
survive contact with this one.

### What is actually open

Why does `S5_c5_t1:4` plateau in the middle instead of solving, when
`S5_c5_t:4` — the same group, the same order, more transpositions — solves
outright? The obvious candidate is generator scarcity, and it is directly
testable:

- **Constant LR at 250k steps**, 3 seeds (~7.8 h). The exact comparison to the
  cosine run, with the schedule removed. Loss was still descending at 20k in
  5 of 10 runs.
- **Oversample the transposition** to 10–30% and see whether the cell moves from
  "grind" to "bistable". If it does, demand heterogeneity is not the variable
  that matters — generator coverage is.

---

## Part 3d — The learned gate, first end-to-end run (15 September)

Until this run, every adaptive number in this document came from the **oracle**
— a control condition handed the correct per-token order from ground truth. This
is the first experiment in which the halting gate received no supervision on the
allocation and had to infer it from the task loss and a budget penalty.

`work/exp_gate_train.py`, p = 0.10, 18 runs: three arms (`fixed4`, `oracle`,
`learned`) × four budget weights γ ∈ {0, 0.01, 0.03, 0.1} × three seeds.
20 000 steps each, penalty off for 4 000 steps then ramped over 4 000. Gates are
soft while training and **hard at evaluation**, so every cost below is an integer
factor count, not a sum of sigmoids.

### The headline, stated as a fraction

**The gate closed on 1 of 3 seeds.** On that seed it did not merely approach the
oracle allocation — it reproduced it:

| seed 1 | token | seq | cost | mae | corr | D=1 tokens get | D=4 tokens get |
|---|---|---|---|---|---|---|---|
| oracle | 0.9996 | 0.9770 | 1.298 | 0.00 | 1.00 | 1.000 | 4.000 |
| learned γ=0.03 | 0.9999 | 0.9910 | **1.298** | **0.00** | **1.00** | **1.000** | **4.000** |
| learned γ=0.1 | 1.0000 | 0.9970 | **1.298** | **0.00** | **1.00** | **1.000** | **4.000** |
| fixed4 | 0.9998 | 0.9885 | 4.000 | — | — | — | — |

mae is the mean absolute difference between spent and demanded order, over
**256 000 evaluated tokens**, and it is 0.00 — not a small number, zero to the
reported precision. Every low-demand token received exactly one factor and every
high-demand token exactly four. This matters because a gate can reach the right
*average* by closing uniformly, which would be worthless; the by-demand split is
the test that separates the two, and the script prints a FLAT warning when it is
not passed. Two independent γ values reached the same allocation.

The accuracy differences against the oracle (seq 0.9970 vs 0.9770) are inside the
noise floor of §5.3 and are **not** claimed as the gate beating the oracle.

### And on 2 of 3 seeds it did not close at all

Seeds 2 and 3: cost **exactly 4.000** at every γ, including γ = 0.1, with
corr 0.00 and D=1 tokens receiving all four factors.

Note what is *not* failing. Token accuracy is 0.98–1.00 on every arm in the
experiment, the non-closing ones included. **The task is learned in all 18 runs;
it is the gate that is bimodal.** That is a different phenomenon from the
plateau bistability of Part 3c, where accuracy itself was the bimodal quantity.

### The γ = 0 control is informative

γ = 0 installs the gate and never penalises it. On seed 1 that arm still reached
cost 3.369 with corr 0.43 (D=1 tokens averaging 3.30 against D=4 tokens at
4.00), so **the task loss alone had begun closing the gate on easy tokens before
any budget pressure was applied**. On seeds 2 and 3 the γ = 0 arm sat at 4.000
with corr 0.00. The seed split is therefore visible *before* the penalty exists,
which points away from the penalty weight as the cause.

### What this does not establish

- Not a speedup of any kind. Path A still expands all K factors and multiplies
  the disabled ones by zero. Cost here is **required work per token**.
- Not a reliable mechanism. One escaping seed out of three is first evidence,
  and the next run is aimed at making it reproducible, not at writing it up.
- Only one cell (p = 0.10) and only one task family.

### The suspected mechanism, and why γ is probably the wrong lever

γ = 0.1 left seeds 2 and 3 at cost *exactly* 4.000 — not 3.9, not 3.5. A gate
under insufficient pressure drifts down; a saturated one does not move. The
initialisation is the obvious suspect:

- `init_open_bias = 4.0` gives λ = σ(4) = 0.982, whose derivative is **0.018**
- `nn.init.zeros_(self.mlp[-1].weight)` makes the gate **input-independent at
  init** — every token receives the same order until that weight leaves zero

So the gate begins as a constant function sitting in the flat tail of a sigmoid,
and the budget penalty pushes only the bias, uniformly. Only the task loss can
create input-dependence, and on seed 1 it did. This is a hypothesis, not a
finding; the next run tests it directly and it can fail.

---

## Part 3e — The learned gate, penalty-weight sweep and reliability history (18–19 September)

Part 3d was three seeds in one configuration. This is the follow-up: the gate
trained end to end at p = 0.10 under two penalty weights, five runs each, data
held fixed and only the run varied (`results/gate_gamma_sweep.json`).

Ideal allocation on this cell is **1.2985** factors per token (90% of tokens
require 1, 10% require 4).

| γ | run | token | seq | n̄ | n̄ \| D=1 | n̄ \| D=4 | corr | under-alloc |
|---|---|---|---|---|---|---|---|---|
| 0.1 | 1 | 0.99840 | 0.9405 | 3.9103 | 3.900 | 4.000 | 0.104 | 0.000 |
| 0.1 | 2 | 0.99985 | 0.9870 | **2.1990** | **2.000** | 4.000 | **1.000** | 0.000 |
| 0.1 | 3,4,5 | ≥0.99896 | — | 4.0000 | 4.000 | 4.000 | 0.000 | 0.000 |
| 0.3 | 1 | 1.00000 | 0.9995 | 3.8206 | 3.801 | 4.000 | 0.155 | 0.000 |
| 0.3 | 2 | 0.99980 | 0.9805 | **2.1990** | **2.000** | 4.000 | **1.000** | 0.000 |
| 0.3 | 3 | 0.99956 | 0.9640 | **3.0995** | **3.000** | 4.000 | **1.000** | 0.000 |
| 0.3 | 4,5 | ≥0.99978 | — | 4.0000 | 4.000 | 4.000 | 0.000 | 0.000 |

**What holds.** Three of ten runs separate the two requirement classes exactly,
with no supervision on the allocation. **No token is under-allocated in any run
of this sweep**, and 5-cycles receive all four factors in every run. (Not
universal: seed 16 of the 2 October logit-wall experiment under-allocates 3–5%
of tokens, in both arms, in runs where the task itself was not learned.) Token accuracy is
≥ 0.998 everywhere in this sweep, including the runs where the gate never
closes, so here adding the gate is accuracy-neutral. (Not across all 49 runs:
five fall below 0.998, the lowest `gate_fp32gate` seed 7 at 0.7944 — a run that
separated the classes at 3.0995 while losing the task, and is correctly not
counted as recovered.) The best runs are both cheaper and more accurate
than `fixed3` on the same cell (3 factors, 0.9696).

**What does not hold.** 3/10 is not a reliable mechanism, and the best runs stop
at 2.199 rather than the exact 1.2985 — swaps get two factors instead of one.

### The reliability history, across every configuration tried

| configuration | γ | runs | recovered | lowest n̄ (token) |
|---|---|---|---|---|
| pre-repair init, seeds 1–3 (`gate_train_p10`) | 0, 0.01, 0.03, 0.1 | 12 | 2 | **1.2985** (0.99990) |
| pre-repair init, seeds 4–10 (`gate_bias40_more`) | 0.03 | 7 | 1 | 2.1990 (0.99961) |
| gate re-initialised (`gate_fixedinit`) | 0.03 | 10 | 0 | — |
| float32 halting (`gate_fp32gate`) | 0.03 | 10 | 1 | 2.1990 (0.99984) |
| penalty-weight sweep (`gate_gamma_sweep`) | 0.1, 0.3 | 10 | 3 | 2.1990 (0.99985) |
| **total** | | **49** | **7** | |

The **exact** allocation of 1.2985 — one factor to every transposition, four to
every 5-cycle — was reached only in the earliest configuration, twice. Nothing
since has gone below 2.199. Either one of the later "fixes" is a regression, or
those two cells were lucky draws. Settling this is the first item in the queue,
and it gates the value of everything built on top.

**Corrections to the table above (1 October, from the result files).**

- **Order and label.** The rows are now chronological. `gate_bias40_more` ran
  *before* the initialisation repair, not after it, and was not a bias sweep in
  effect: its log header printed "init bias 4", but its measured mean order at
  step 1 is **0.933–0.945** on all seven runs — the 0.9375 that HuggingFace
  `post_init` leaves (bias 0, weights N(0, 0.02)). Every repaired run starts at
  3.81 (bf16) or 3.82 (fp32).
- **`gate_train_p10` did not start open either.** That script logged n̄ as 0.000
  during warmup, so this was first inferred: its step-1 losses for seeds 1–3
  (4.8671 / 4.8718 / 4.8681) differ from the open-gate runs on the same seeds
  (4.8658 / 4.8721 / 4.8686). **Confirmed 1 October by fingerprint:** rebuilding
  with `--gate_init hf_default` reproduces all six `gate_train_p10` step-1 losses
  (oracle and learned, seeds 1–3) to the stored 4 decimals, with the gate
  starting at n̄ 0.935–0.946. The same rebuild reproduces all seven
  `gate_bias40_more` seeds exactly on step-1 loss, n̄ and gate |W| (20 of 20
  lines MATCH). The pre-repair model is therefore rebuilt exactly at step 1.
- **Runs are not independent outcomes.** The 7 recovered runs come from 4 seeds:
  `gate_train_p10` seed 1 (twice), `gate_bias40_more` seed 7, seed 2 under the
  float32 code (three times, at γ = 0.03, 0.1, 0.3, with near-identical
  trajectories), and seed 3 at γ = 0.3 (the same seed stayed at 4.000 at
  γ = 0.1). Outcome is strongly seed-correlated but not seed-determined, and no
  configuration has yet been run twice identically.
- **The seed that reached 1.2985 has never been re-run with the initialisation
  it was trained from.** Seeds 1–3 were re-run only with the repaired, open gate.
- **Saturation before the penalty.** In 36 of the 37 runs that logged it, the
  gate is fully open (n̄ ≥ 3.99, output |W| 15–23) by step 2000, inside the
  penalty-free warmup — including the pre-repair runs that started at 0.94. The
  exception is `gate_bias40_more` seed 7 (2.82 at step 2000), which is also that
  configuration's only success. In bf16 (`gate_fixedinit`, and 5 of 7
  `gate_bias40_more` runs) |W| is then bit-identical from step 2000 to 20 000.
- **Gate weight norm at the pre-repair start.** `gate_bias40_more`'s step-1
  output |W| is 6.3–7.0. A back-of-envelope estimate of 4.1 suggested a
  mismatch; it was wrong. The default construction measured directly
  (`check_gate_init.py` sections A and D) gives 6.66, in the same range.

### Precision: why the gate is evaluated in float32

`work/check_gate_precision.py`. In bfloat16 a sigmoid rounds to exactly 1.0 for
every logit above **6.2364**, with gradient exactly zero; the fp32 threshold is
17.3287. A gate driven into that region is frozen open and the budget penalty
can never close it. Measured directly: with logits set to 10 and 300 steps of
budget-only optimisation, bf16 gives gradient 0 and n̄ stays at 4.0000, while
fp32 closes from 3.9995 to 0.0625. With small logits both precisions agree
(gradients 9.359 vs 9.304), so the effect is specific to saturation. The gate is
therefore computed in float32; the recurrence stays in bf16, as the kernels
require.

### Gate initialisation

The gate's output layer starts with zero weights and bias 4.0, giving
λ = σ(4) = 0.982 and an initial effective order of 3.8233 for every token: the
gate starts open and input-independent, and must learn to close. Verified in the
training code path — the model class's default initialisation gave 0.9376
instead, which would start the gate almost shut. **Both runs made before this
repair (`gate_train_p10`, `gate_bias40_more`) started from that default**, so
the only exact allocation in the project came from a gate that started almost
shut, not open. `exp_gate_train.py --gate_init hf_default` rebuilds that start.

### Rebuilding the earliest configuration (1–2 October)

`results/gate_hfinit_p10.json`. The pre-repair start (`--gate_init hf_default`),
p = 0.10, 20 000 steps, seeds 1, 2, 3 at γ ∈ {0.03, 0.1}, then seed 1 again at
both γ. All 8 runs match `gate_train_p10` at step 1. Warmup logged every 250 steps.

| seed | γ | n̄ (original) | n̄ (this run) | n̄ \| D=1 | token |
|---|---|---|---|---|---|
| 1 | 0.03 | 1.2985 | **2.1990**, repeat **1.4778** | 2.0, repeat 1.199 | 0.99996, repeat **0.8937** |
| 1 | 0.1 | 1.2985 | **1.2985**, repeat **2.1990** | 1.0, repeat 2.0 | 0.99996, 0.99993 |
| 2 | 0.03, 0.1 | 4.0, 4.0 | 4.0, 4.0 | 4.0 | ≥ 0.9995 |
| 3 | 0.03, 0.1 | 4.0, 4.0 | 4.0, 4.0 | 4.0 | ≥ 0.9996 |

**What it settles.**

1. **There is no regression.** The exact allocation is reproduced (seed 1,
   γ = 0.1), and the *identical* configuration repeated gives 2.199. So 1.2985
   and 2.199 both come from one configuration; the later changes did not raise a
   floor. Item 1 of Part 7 closes on its failure condition, in the form "the
   earlier cells were partly draws".
2. **Whether the gate closes is set by the seed; where it closes is not.** Seed 1
   separated the classes in 4 of 4 runs; seeds 2 and 3 in 0 of 8 across both
   configurations. Among seed 1's runs the closure level varied between identical
   repeats (1.2985 / 2.199; 2.199 / 1.4778). So the seed fixes the outcome's
   class and run-to-run noise picks the level.
   **Corrected 3 October:** not in general. Six seeds that all closed on 2 October
   (12, 13, 15, 25, 29, 30) closed again in only 4 of 12 runs of the same
   configuration up to step 12 000 (`gate_hard_6seeds.json`) — below the base
   rate. Seeds 1–3 looked
   determined; across seeds 11–30 the seed is at most a weak predictor.
3. **The class is decided in the first ~1 000 steps, before any penalty.** Seeds
   2 and 3 reach n̄ = 4.00 by step 500–1 000 and their gate |W| is then
   bit-identical to step 20 000 (bf16 saturation, Part 3e). Seed 1 never fully
   opens: n̄ sits at 2.7–3.3 through the warmup, and drops to its final level
   within 2 000 steps of the penalty switching on. Across all 45 runs that logged
   their warmup, no bf16 run that was fully open by step 2 000 ever closed.
   **Corrected 3 October:** one has since — seed 12 (hard-gate arm) was fully
   open at step 2 000 with 91% of probabilities saturated, lost saturation by
   step 6 000 as the gate's inputs drifted (0.35), then closed. Saturation is
   usually permanent, not always.
4. **One run lost accuracy late.** Seed 1, γ = 0.03, repeat: task loss rose from
   0.004 to 0.012 and n̄ from 1.43 to 1.88 at the final logged step; evaluation
   token accuracy 0.8937. One logged point, so no trend is claimed; it fails the
   ≥ 0.99 rule and is not counted as recovered.

**Consequence.** The lever is not the penalty weight or the precision but the
gate saturating open during the penalty-free warmup. That is a property of our
gate (an unbounded sigmoid in bf16 with nothing opposing it for 4 000 steps),
not of DeltaProduct.

### The logit wall, 20 seeds per arm (2 October)

`results/gate_wall_seeds.json` (seeds 11–30, γ = 0.1, pre-repair start, each seed
with and without a wall at |z| = 5) and `results/gate_wall_anchor.json` (wall on,
seeds 1–3). Driver `work/run_gate_wall.sh`. Single run per seed and arm.

| | no wall | wall at 5 |
|---|---|---|
| any halting probability saturated (exactly 1.0) | 20 / 20 | **0 / 20** (and 0/3 anchors) |
| gate closed with the class structure (corr = 1.00) | **10 / 20** [0.30, 0.70] | 8 / 20 [0.22, 0.61] |
| … and token accuracy ≥ 0.99 (separated) | 4 / 20 [0.08, 0.42] | 1 / 20 [0.01, 0.24] |
| exact allocation 1.2985 with accuracy ≥ 0.99 | 1 / 20 | 0 / 20 |
| task loss > 0.05 at step 4 000 (slow to learn) | 1 / 20 | 5 / 20 |

**1. The wall removes saturation and does not improve closure.** It does what it
was built to do — no probability ever reaches 1.0, largest logit ≤ 6.00 — yet
the gate stays open in 11 of 20 seeds, and the anchors behave as before (seed 1
closes to 1.2985; seeds 2 and 3 do not). It also slows task learning (seed 17
never learns the task). By the criterion written before the run, saturation is
not *the* cause of non-closure, and the wall is dropped. Control
(`gate_wall_nobudget.json`, wall on, γ = 0, seeds 11–13): 0/3 closed, soft order
held at 3.922 throughout, so the wall does not close the gate on its own in
training — the drag seen in self-test T17d needs the task loss to be absent.

**2. Without the wall, saturation sets the level in every run that closed — but
being unsaturated is not enough to close.** Saturated fraction at step 4 000, when
the penalty switches on:

| saturated fraction at step 4 000 | predicted if exactly the kept factors saturate | final n̄ |
|---|---|---|
| 0.323–0.327 (4 runs) | 0.9·1/4 + 0.1 = 0.325 | 1.2985 |
| 0.572 (1 run) | 0.9·2/4 + 0.1 = 0.550 | 2.199 |
| 0.750–0.797 (5 runs) | 0.9·3/4 + 0.1 = 0.775 | 3.0995 |
| 1.000 (7 runs) | 1.0 | 4.000 |
| 0.954, 0.889 (seeds 19, 28) | — | **4.000** |

(Seed 16, which did not learn the task, is omitted.)

In all 10 runs that closed, the saturated fraction was already at its final
level by step 1 000 — before the penalty — and the factors kept open match it.
(This matches fractions; which individual factors saturated was not logged.)
But seeds 19 and 28 had 5–11% of probabilities unsaturated when the penalty
started, and 22–45% by the end, and closed none of them. So saturation is a lock,
not the only one — the same conclusion as the wall arm, where nothing saturated
and 11 of 20 seeds still kept every factor open. Something else formed in the
penalty-free warmup holds them open; a task solution already built on all four
factors is the obvious candidate, untested.

**3. A new problem, and probably ours: accuracy is lost at evaluation, not in
training.** Of the runs that closed and then scored below 0.99, 12 of 13 end
training with a task loss of 0.003–0.028 (no wall: 6/6; wall: 6/7, the seventh
collapsed late), the same as runs that evaluate at 0.999. E.g. seed 12, no wall:
final training loss 0.0058, evaluated token accuracy **0.652**. Training uses
soft gates and evaluation hard {0, 1} gates; soft n̄ at the end exceeds the hard
cost (1.333 against 1.2985 for seed 12), so the "closed" factors still carry a
little β in training and the model relies on it. **Inferred, not yet measured:**
these runs were not evaluated with soft gates, and no checkpoints were kept.
This is why 10 closures yield only 4 usable runs.

**4. Closure rate from the pre-repair start.** Seeds 11–30 at γ = 0.1: 10/20
close with the right structure [0.30, 0.70]. Seeds 1–10 under the same start,
mostly at γ = 0.03, closed on 2 of 10 seeds (1 and 7) [0.06, 0.51], counting
closure regardless of accuracy. The intervals overlap; the difference could be
γ, the seed sample, or chance, and is not claimed.

### Hard gates late in training, 6 seeds (3 October)

`results/gate_hard_6seeds.json`. Seeds 12, 13, 15, 25, 29, 30 — all of which
closed on 2 October, five of them losing accuracy at evaluation. Same
configuration as the 2 October no-wall arm, two arms per seed: soft gates
throughout, and hard (straight-through) gates from step 12 000. Every run is now
evaluated with both soft and hard gates. Step 1 matched 2 October in 12 of 12.

| seed | soft arm: cost, hard / soft token | hard-from-12 000 arm: cost, hard token | 2 Oct |
|---|---|---|---|
| 12 | 4.000 | 1.659 (corr 0.86), 0.9996 | 1.2985, 0.652 |
| 13 | **3.0995**, 0.9990 / 0.9997 | 3.0995, **0.9834** | 3.0995, 0.878 |
| 15 | **2.199**, 0.9928 / 1.0000 | 4.000 | 1.2985, 0.966 |
| 25 | 4.000 | 4.000, 0.9630 | 3.0995, 0.780 |
| 29 | 4.000 | 4.000 | 1.2985, 0.974 |
| 30 | 4.000 | **3.0995**, 0.9951 | 3.0995, 0.973 |

Separated (corr ≥ 0.99 and token ≥ 0.99): soft arm 2/6, hard arm 1/6.

1. **The planned test of the evaluation mismatch did not get its cases.** Only 4
   of 12 runs had closed by step 12 000 (a fifth, seed 13's hard arm, was closed
   by the switch itself), so the seeds did not repeat their 2 October behaviour;
   and
   neither closed run in the soft arm lost accuracy: hard vs soft token 0.9990 vs
   0.9997 and 0.9928 vs 1.0000. The gap is in the predicted direction and small.
   No collapsed run was available to explain.
2. **But the switch itself shows the model relies on partly-open factors.**
   Switching soft gates to hard at step 12 000 raised the task loss immediately:
   seed 13 from 0.004 to **0.937** — its soft order was 3.97 just before, and
   snapping to {0, 1} took transpositions' fourth factor away (order 3.00) —
   seed 12 from 0.005 to 0.123, seed 30 from 0.048 to 0.074. This is the soft/hard dependence measured
   in training rather than inferred from evaluation.
3. **Hard gates from step 12 000 are not a fix in this form.** The shock is
   recovered in 2 of 3 cases within 2 000 steps; seed 13 ended at 0.9834. Usable
   runs did not rise (1/6 vs 2/6). A switch earlier, an annealed switch, or hard
   gates throughout would avoid a late shock; none has been run.
4. **Saturation can dissolve** (seed 12, hard arm; see correction to point 3
   above), and seed 30 (soft arm) again shows the second lock: 23% unsaturated
   at step 4 000 and no closure.

Stopping rule status (Part 7): hard-gate training tried once, penalty from step 1
not yet. Best usable rate still about 4 in 20.

### Penalty from step 1, 3-seed probe (6 October)

`results/gate_early_probe_{A,B}.json`, driver `work/run_gate_early_penalty.sh`
with seeds 11–13. Both arms: γ = 0.1 ramped from step 1 over 4 000 steps (no
penalty-free warmup), first factor always on (`--min_order 1`; without it a
500-step smoke closed every factor by step 250 and the layer wrote nothing).
Decision rule written before the run: 0/3 usable stops an arm, 2–3/3 earns the
full 20 seeds.

| | seed 11 | seed 12 | seed 13 | usable |
|---|---|---|---|---|
| **A** pre-repair start, soft gates | 1.199, hard tok 0.022 | **1.2985**, hard tok 0.219, *soft tok 0.995* | 1.0995, hard tok 0.040 | **0/3** |
| **B** open start, hard gates from step 1 | **1.2985**, 1.0000 | **1.2985**, 0.9992 | **1.2985**, 1.0000 | **3/3** |

(cost in factors per token from the learned gate, hard evaluation; usable = class
split corr ≥ 0.99 and hard token accuracy ≥ 0.99.)

1. **Arm B reached the exact allocation in 3 of 3 runs** — one factor to every
   transposition, four to every 5-cycle, no under-allocation, token accuracy
   ≥ 0.9992 — with no supervision on the allocation. Before this, the exact
   allocation with accuracy kept had appeared in 1 of 20 runs (2 October) and in
   2 of 12 runs, both on one seed, in the earliest configuration. Its gate never saturated (≤ 2.4% of
   probabilities), and in seed 11 the allocation settled at 1.30 by step 750,
   together with the task.
2. **But it is still a race, not yet a reliable mechanism.** The 2 500-step smoke
   test of the *same configuration and seed* (seed 11) had not escaped: loss 2.30
   at step 2 500 with half the 5-cycles under-allocated, where this run was at
   0.004. bf16 run-to-run variation decides it, as on the plateau cells (Part
   3c). Three of three is [0.44, 1.00]; the rule needs 15 of 20.
3. **Arm A fails both ways.** Seeds 11 and 13 under-allocated 5-cycles (3 and 2
   factors) and never learned the task. Seed 12 found the exact allocation and
   scored **0.995 with soft gates but 0.219 with hard gates** — the first direct
   measurement of the soft/hard mismatch inferred on 2 October (Part 3e, the
   logit wall, point 3), and an extreme case of it.
4. Read together: training on the gates evaluation uses (hard, straight-through)
   from the first step removes the mismatch, and starting open with the penalty
   from step 1 avoids the warmup lock. Which of B's three differences from A
   matters (open start, hard gates, or both) is not separated.

Costs are required work per token; Path A still computes every factor, so none
of this is a wall-clock saving.

### Arm B on 20 seeds (7 October) — the stopping-rule run

`results/gate_early_B20.json`: open start, hard straight-through gates and the
penalty from step 1, first factor always on, γ = 0.1, seeds 11–30.

**13 of 20 usable** [0.43, 0.82] — and all 13 are *exact*: one factor for every
transposition, four for every 5-cycle, token accuracy 0.9986–1.0000. Costs,
sorted: 1.0 ×3, 1.0995 ×3, 1.2654, 1.2985 ×13.

1. **Every failure is the same failure.** All 7 under-allocate the 5-cycles
   (three runs gave them 1 factor, three gave 2, one 3.67 on average) and never
   learn the task (final loss 0.81–3.49). None of the earlier failure
   modes appears: nothing saturated open, and no run that found the allocation
   lost accuracy at evaluation (hard and soft evaluation agree in all 20).
2. **The outcome is visible by step 500, before the task is learned.** Order at
   step 500: 1.28–1.31 in 11 of the 13 successes (already the right allocation,
   at task loss ≈ 4), 1.00–1.17 in all 7 failures (one success, seed 18, was
   also at 1.17). Successes reach task loss
   < 0.1 by step 750–1 250, except seed 17 (step 18 000).
3. **Seed does not decide it.** Seed 11 succeeded in the 6 October probe and
   failed here; seeds 12 and 13 succeeded both times.
4. **Stopping rule (Part 7): triggered.** 13/20 is below the pre-registered
   15/20. By the rule as written, the per-token gate goes on hold and the
   per-layer learned order becomes the main deliverable. Any decision to amend
   the rule instead must be recorded here, dated, with its reason, before
   further runs.

**Decision, 8 October: the rule is applied, not amended.** No further runs aimed at
per-token reliability on this cell; 13/20 exact stands as the per-token result.
An amendment (one more attempt with automatic restarts of runs that are visibly
failing at step 500) was considered and declined: it would make the *recipe*
reliable rather than the mechanism, and it would spend more effort on the toy
cell while the two largest gaps — no measured speedup, no real task — stayed
untouched. The restart recipe is postponed, not discarded; it costs one night
whenever a write-up needs a reliability figure. Part 7 records the new plan.

### The A₅ experiment, first attempt (8–9 October)

The working recipe from S₅ (open start, hard straight-through gates and the
penalty from step 1, first factor always on, γ = 0.1), on the all-5-cycle
alphabet (p = 1.0), scored with `--demand model` (every token: D = 2).

**3-seed probe, `results/gate_a5_probe.json`: 0 of 3 usable** [0.00, 0.56].
All three runs fell from 4 factors to exactly 1.000 by step 250 and stayed there
for 20 000 steps; token accuracy 0.0663–0.0669 under both hard and soft gates.
One factor cannot represent A₅ (D = 2), so nothing was learned. Neither the
prediction (2 factors) nor its pre-registered failure (3 or 4) was tested: the
gate shut before the task existed.

**Diagnosis, 5 000-step smoke tests, seeds 11–12**
(`results/gate_a5_smoke_gamma.json`, `results/gate_a5_smoke_slowgate.json`):

| arm | step 250 | step 2 000 | final order | token (hard) |
|---|---|---|---|---|
| γ = 0 (no penalty) | 4.000 | 4.000, loss 1.3–1.5 | 4.000, 4.000 | 0.9986, 0.9993 |
| γ = 0.1 | 1.000 | 1.000 | 1.000, 1.000 | 0.0616, 0.0608 |
| γ = 0.1, gate lr 1e-4 (10× slower) | 1.21–1.25 | 1.000 | 1.000, 1.000 | 0.0608, 0.0634 |

1. **The penalty causes the collapse; the task gradient does not.** Without it
   the gate stays at 4 and the task is learned by step ~2 000–2 500.
2. **It is a race, and the penalty wins it at any penalty strength.** The gate
   shut at γ_eff = 0.006. Adam normalises step size, so a small but consistent
   push moves the gate at full speed while the task gradient is still noise.
   Slowing the gate 10× only delays the collapse from step 250 to 500; the task
   needs ~2 000 steps at full order.
3. **Why S₅ did not show this:** 90% of S₅ tokens are transpositions, learnable
   at 1 factor, so the task starts improving immediately and the 5-cycles push
   their factors back open. With every token a 5-cycle, 1 factor makes no
   progress on anything and nothing pushes back. The recipe was tuned on a mix
   where the cheapest order already learns something; that is our setup, not
   the mechanism.
4. **New hazard for the obvious fix.** In the γ = 0 runs the halting logits rose
   to 18.3–19.2 once the task was learned, above the float32 saturation point
   (17.33): 3 of 4 factors at exactly λ = 1 (sat 0.74–0.75), zero gradient. A
   plain penalty delay would therefore lock the gate open — the same lock as the
   September warmup, now in float32. The logit wall (Part 3e) exists for this.

**Delayed penalty, 10 000-step smoke (9 October)** — penalty off for 3 000
steps, ramped to γ = 0.1 by step 7 000 (`results/gate_a5_smoke_delay.json`,
`results/gate_a5_smoke_wallctl.json`):

| arm | task learned (loss < 0.05) | logits at end | final order | token hard / soft |
|---|---|---|---|---|
| delay, no wall, seed 11 | step ~2 500 | zmax 18.7, sat 0.74 | 4.000 | 0.9985 / 0.9985 |
| delay, wall 5, seed 11 | step ~2 000 | zmax 5.0, sat 0 | 4.000 at step 7 750 (crashed) | — |
| wall 5, no penalty, seeds 11, 12 | step ~2 000 / ~4 000 | zmax 5.0, sat 0 | 4.000, 4.000 | 0.9998 / 0.9343, 0.9960 / 0.7528 |

1. **The float32 lock is real.** Without the wall, the logits passed 17.33 by
   step 1 500 and three of four factors were frozen open before the penalty
   started. The wall prevents it (zmax held at 5.0, sat 0 throughout).
2. **The wall alone closes nothing** (control: order 4.000 in both runs), so any
   closure in the wall arm is the penalty's.
3. **Not yet known whether the penalty can trim a learned model.** The wall arm
   ran only 750 steps at full penalty before a CUDA "unknown error" stopped
   the job at step 7 750 (most likely a WSL/driver fault from the laptop
   sleeping, not a code error — the next job in the chain ran normally). Order
   was still 4.000, but the gate weight norm had started rising (4.03 → 4.81
   over the last 500 steps), so something was moving. One arm, unfinished:
   no conclusion. Seed 12 of the delay arms never ran.
4. **Soft evaluation is unreliable with the wall** (0.75–0.93 soft vs ≥ 0.996
   hard): the wall holds λ near 0.993, and the product over factors is visibly
   below 1. Models are trained and scored with hard gates, so this is a
   reporting caveat, not a defect.

**Why this matters for the main deliverable.** A layer built at the gate's
*largest* order saves nothing on the S₅ mix: the 5-cycles there genuinely need
4. A per-layer saving exists only where the hand-chosen order over-provisions —
which is exactly the A₅ case (transposition length says 4; the demand model says
2; fixed n_h = 3 is already known to solve it at 0.9994). So the A₅ run is not a
side test: on the group tasks it is the only route to a measured saving, and
Boxes is the other.

**Next:** the delayed-penalty, wall-5 arm at full length (20 000 steps),
γ ∈ {0.1, 0.3}, three runs each. Reading, fixed before the run:
- settles at **2** with token ≥ 0.99 → the prediction holds; go to 20 runs.
- settles at **3** with token ≥ 0.99 → the pre-registered failure of the
  prediction for learned models (the known risk: fixed n_h = 2 learned A₅ to
  only 0.1207 in 20 000 steps). Still a 25% smaller layer to build and time.
- stays at **4** → a trained model defends its factors; the penalty only acts
  before learning. Next lever: a larger γ after the task is learned.
- drops below 2 and loses accuracy → γ too strong once the task is learned.

**Result, 20 000 steps, wall 5, penalty from step 3 000 (9 October;
`results/gate_a5_delay_wall.json`)** — token accuracy with hard gates:

| γ | run 11 | run 12 | run 13 |
|---|---|---|---|
| 0.1 | 4.000, 0.9996 | 4.000, 0.9997 | **3.373**, 0.9997 (still falling: 3.58 at 9k, 3.38 at 20k) |
| 0.3 | **1.000, 0.0559** (shut 4 → 1 between steps 7k and 8k; never recovered) | 4.000, 0.9984 | **3.000**, 0.9994 (exactly 3 from step 12k on) |

1. **No run reached 2.** By the rule written before the run, the prediction
   fails for this recipe: five of six runs ended at 3–4 with accuracy ≥ 0.99.
   Per the plan, there is no 20-run follow-up of this recipe.
2. **The meaning attached to that failure condition is wrong for the run at 3.**
   The rule said a gate at 3 or 4 means the model "is not using the 3-D
   representation". But the irreducible representations of A₅ have dimensions
   1, 3, 3, 4, 5, and a 5-cycle has rank(ρ − I) = 2, 2, 4, 4 in the four
   non-trivial ones. A₅ is simple, so any non-trivial representation is
   faithful, and the only faithful representations with 5-cycle rank ≤ 3 are a
   single 3-dimensional irrep plus trivial parts. So a 3-factor model that
   tracks A₅ exactly and homomorphically *must* be using a 3-D representation —
   and is carrying one factor it does not need. That inference assumes exact,
   homomorphic per-head tracking, which is not verified (no checkpoint was
   saved). The rule stands as written; only its interpretation is corrected.
3. **What the gate does in practice: it trims greedily and stops one factor
   short.** Removing a factor whose β is not already ≈ 0 costs task loss under
   hard gates (run 13 at γ = 0.3: task loss 0.61 at step 7 000 as it dropped a
   factor, recovered by 8 000). Nothing drives the spare factor's β to zero first,
   so the last redundant factor is defended. A larger γ does not fix this — it
   turns the trim into a collapse (run 11).
4. **Outcomes are bistable here too** (4, 3.37, 3, 1 at similar settings), so
   these are counts, not trends.
5. **Reporting defect found:** the summary's "separated" criterion uses the
   correlation between allocation and demand, which is undefined when every
   token has the same demand (reported as 0.00). For single-demand alphabets
   only the settled order and accuracy are meaningful.

**For the deliverable:** one run in six gives a gate-chosen layer of 3 factors
at 0.9994, where transposition length says 4. Fixed n_h = 3 is known to solve
this task (0.9994, one run, §5.1). That is enough to build and time 3 against 4
— the first measurable saving — but the gate's choice is not yet reliable.

**Context for the 2-factor goal:** fixed n_h = 2 on this alphabet escapes the
plateau in 3 of 10 runs within 20 000 steps (`A5_c5:2`, Part 3b corrections),
so 2 factors are learnable, slowly and rarely. The demand model's capacity claim
is supported by those fixed-order runs; what failed is the gate's ability to
find that solution by trimming a trained model.

---

## Part 3f — State tracking in natural language: the Boxes dataset (21 September)

First experiment outside group word problems, run by Shashwat Chaturvedi on the
`nlp_experiment` branch (`experiments/hybrid_delta_attn.ipynb`; numbers
transcribed into `results/boxes_hybrid.json`).

**Task.** Kim & Schuster (ACL 2023) Boxes: a description of the contents of
seven boxes, then operations (move / remove / put), then a query about one box;
the model must write that box's contents. Scored by exact match on the answer.
Training uses the 78 402 examples with at most two operations; testing uses
2 000 examples for each of 0–4 operations and 1 020 with five or more, so three
or more operations is extrapolation.

**Models.** Three parameter-matched models (~469k), 2 layers, width 128, 4 heads
× 32, three seeds each: DeltaProduct at **fixed n_h = 2**, causal attention with
RoPE, and a hybrid that runs both branches and mixes their normalised outputs
with a learned weight. Separate pure-PyTorch implementation in float32, verified
against a sequential float64 reference; **no halting gate**.

| operations | DeltaProduct | attention | hybrid |
|---|---|---|---|
| 0 | 0.988 (0.981–0.993) | 0.979 (0.947–0.984) | 0.995 (0.993–0.998) |
| 1 | **0.968** (0.948–0.975) | 0.312 (0.243–0.387) | 0.933 (0.910–0.942) |
| 2 | **0.929** (0.872–0.936) | 0.240 (0.215–0.267) | 0.861 (0.818–0.863) |
| 3 | **0.886** (0.781–0.905) | 0.193 (0.156–0.238) | 0.774 (0.652–0.803) |
| 4 | **0.863** (0.742–0.887) | 0.243 (0.147–0.244) | 0.749 (0.692–0.758) |
| ≥5 | **0.818** (0.712–0.839) | 0.196 (0.111–0.225) | 0.649 (0.569–0.703) |

Median of three seeds, range in brackets.

**What this establishes.** The recurrent layer applies state updates in text that
an equal-size attention model does not: both read the description correctly at
zero operations, but from one operation onwards DeltaProduct holds at 0.968 while
attention falls to 0.312. It also extrapolates, reaching 0.818 at five or more
operations after training on at most two.

**What it does not establish.**

- **Nothing about adaptive order.** n_h is fixed at 2 and there is no gate. The
  decisive follow-up is an n_h ∈ {1, 2, 3} sweep: if n_h = 1 already matches,
  adaptive order has nothing to offer on Boxes.
- **Nothing general about attention.** This is one small configuration trained
  from scratch for 8 000 steps.
- **The hybrid comparison is confounded.** Parameter matching left the hybrid a
  feed-forward width of 256 against 455 for the DeltaProduct arm, and its learned
  mixing weight stayed near one half (0.51–0.59). On a pure-recall control task
  all three models tie, so neither branch holds an advantage that mixing could
  combine; a router between attention and recurrence is therefore **not**
  motivated by this data.

---

## Part 4 — Claim structure

**Claim 1 — capability at matched compute (measured, 3 of 5 points).**
Fixed order is integer-valued, so it occupies discrete points on the cost axis.
Where D varies across the alphabet, a fixed-order model must provision D_max
while an adaptive one pays E[D]. For every budget B with `E[D] ≤ B < D_max`, no
fixed-order model both fits the budget and solves the task.

*Status:* holds at p = 0.05, 0.1, 0.25. Oracle solves at cost 1.150 / 1.300 /
1.752 where the cheapest solving fixed order costs 4. The gap shrinks
monotonically as predicted by E[ℓ] = 1+3p (3.48× → 3.08× → 2.29×).
*Caveats:* the cost is **notional** — Path A still expands to 4·T and zeroes
betas, so wall-clock is unchanged (761s vs 756s at p=0.1). Realizing it needs
ragged expansion. And p=0.5 is inconclusive (Part 6.2).

**Claim 2 — the demand model (proved for the algebra; prediction pending).**
Part 3. This is now the headline. It is a correction to an assumption the field
shares, it is proved to machine precision for the algebraic half, and it makes
a sharp falsifiable prediction we have not yet run.

**Claim 3 — learnability (reframed 13 September).**
At p=1.0, D=2, so `n_h=2` is sufficient *in principle* — and `fixed2` scored
**0.1207**. Representable but not learned: the gap Shakerinava et al. (ICLR 2026)
describe for diagonal models, now shown for Householder products.

*Correction to the strength of this.* The 0.1207 is **one run of a bistable
cell**, and every such cell we have since measured escapes 10–33% of the time
(Part 3c). So the honest claim is not "representable but not learnable" — we have
a counterexample to that, `S5_c5_t:4` at 0.9994 — but the weaker and more precise:

> **Representable, and learnable only with low probability per run.** The
> optimisation reaches the solution on a minority of runs; the rest sit on a
> plateau at chance for the whole budget.

That is still the Shakerinava phenomenon, and arguably a sharper version of it,
because it is a statement about the *optimisation landscape* rather than about
what the architecture can express. It also makes the claim measurable — an escape
rate — rather than a binary. Restating it needs escape fractions on the p=1.0
cell, which we have not run.

---

## Part 5 — The full experimental record

### 5.1 Matched-compute sweep (20 000 steps, 1 layer, 12 heads × 32, seed 666)

Alphabet is 10 transpositions + 24 five-cycles throughout; only the mixture rate
p changes. **The generated group is S₅ for every p < 1.**

| p | E[ℓ] | fixed1 | fixed2 | fixed3 | fixed4 | oracle | verdict |
|---|---|---|---|---|---|---|---|
| 0.05 | 1.150 | 0.2009 | 0.6148 | 0.8689 | 0.9999 | **1.0000** @ 1.150 | CLAIM HOLDS |
| 0.10 | 1.300 | 0.1583 | 0.4659 | 0.9696 | 0.9999 | **0.9999** @ 1.300 | CLAIM HOLDS |
| 0.25 | 1.752 | 0.0671 | 0.1176 | 0.5516 | 0.9997 | **0.9999** @ 1.752 | CLAIM HOLDS |
| 0.50 | 2.501 | 0.0402 | 0.0313 | 0.0332 | 0.7070 | 0.9875 @ 2.501 | INCONCLUSIVE |
| 1.00 | 4.000 | 0.0648 | 0.1207 | **0.9994** | 0.9995 | 0.9998 @ 4.000 | DOES NOT HOLD ✓ |

(token accuracy; the p=1.0 verdict is the intended negative control and it
fired correctly.)

> **Caveat, 13 September.** Every cell above is a **single draw**, and cells of
> this kind are bistable (Part 3c). Values near 0.999 or near 0.04 are deep in a
> basin and robust; the mid-range entries — `fixed2` 0.4659, `fixed3` 0.5516,
> `fixed4` 0.7070, `fixed3` 0.8689 — are exactly where a bistable cell lands when
> sampled once and must not be read as capability measurements. The sweep needs
> re-running over runs before any of these numbers goes in a document.

### 5.2 Error forensics at p = 0.1 (20 000 steps)

| | fixed1 | fixed3 | fixed4 |
|---|---|---|---|
| token / seq | 0.1822 / 0.0000 | 0.9740 / 0.7145 | 0.9999 / 0.9940 |
| per-hard-token success q | 0.7124 | 0.9947 | 1.0000 |
| continue/start ratio | 6.5× | 38.2× | 937.6× |
| mean wrong-run length | 30.13 | **2.00** (median 1) | 1.11 (max 2) |
| accuracy vs target ℓ, spread | 0.0859 | 0.0046 | 0.0002 |
| sequences with any error | 2000/2000 | 571/2000 | 12/2000 |

Readings:

- **Not a decoding failure.** F4 is flat for every arm — accuracy does not
  depend on which element the cumulative target is. The readout is fine; the
  recurrence is where it breaks.
- **Errors are clustered, not independent and not absorbing.** Both naive models
  were falsified before the run: independent errors predict seq acc
  `0.974^128 = 0.034` (observed 0.7145); permanent corruption predicts token acc
  0.746 (observed 0.9740).
- **`fixed3` recovers.** 38× persistence but a *median wrong-run of 1* and mean
  2.0. A corrupted group-tracking state has no mechanism to heal itself, so
  something outside the transition matrices is carrying information — the
  additive `v kᵀ` channel is the obvious suspect and is unexamined.
- **`fixed1` is the control that shows what real failure looks like**: q collapses
  to 0.71, accuracy hits 0.02 by the third hard token, wrong-runs average 30.

### 5.3 Noise floor — important

`fixed3` at p=0.1, **identical config and seed**, produced **0.9696 / 0.6645**
in the sweep and **0.9740 / 0.7145** in the forensics run. bf16 kernels use
non-deterministic atomics. So:

> **run-to-run noise is ≈0.005 token accuracy and ≈0.05 sequence accuracy.**
> Any claim resting on a smaller difference is noise. Every headline number
> from here needs ≥3 seeds with a reported spread.

The big contrasts (0.55 vs 0.9994) are two orders of magnitude outside this.
The small ones are not.

> **Scope correction, 13 September.** The figure above was measured on `fixed3`
> at p=0.1 — a cell that *reliably solves*. It does not transfer, and applying it
> to bistable cells is what licensed every single-seed claim in this document.
>
> On a **bistable** cell the spread at fixed seed is **0.84 token accuracy**:
> `A5_c5:n_h=2` produced 0.1177 and 0.9598 from the identical configuration and
> the identical seed, with byte-identical step-1 loss. There the run either
> escapes the plateau or does not, and bf16 non-determinism alone decides.
>
> So there are two regimes and they need different statistics:
>
> | cell type | statistic to report |
> |---|---|
> | reliably solving | accuracy ± spread over ≥3 runs; ±0.005 is the floor |
> | bistable | **escape fraction k/N plus the sorted list.** Never a mean |
>
> Three seeds is not enough on a bistable cell. Telling a 25% escape rate from a
> 75% one at p<0.05 with 80% power needs about **20 runs per arm** (`AUDIT.md` §5).

---

## Part 6 — Open problems and what could kill us

### 6.1 `fixed3` at p ≤ 0.25 is unexplained

> **26 December:** likely explained. The short convolution lets a token's work finish later, which this argument missed. See
> "Review of the September to November claims", point 5. Not tested.

At p=0.1 the alphabet generates S₅, so D(5-cycle)=4 and `fixed3` provably
cannot represent one. Yet it reaches q=0.9947 per hard token.

The multi-head escape is closed: a direct sum of representations is faithful iff
some summand is, and every non-faithful rep of S₅ has kernel ⊇ A₅ (the only
normal subgroups are 1, A₅, S₅). A faithful summand needs rank 4; each head has
rank ≤ 3. So **no arrangement of 12 heads can track S₅ exactly by homomorphic
per-head representations.** Whatever `fixed3` is doing is non-homomorphic or
approximate.

**Decisive cheap test:** train `fixed3` at length 128, evaluate at 512. An
approximation degrades with length; an exact mechanism does not. We already have
this machinery.

### 6.2 p = 0.5 is an optimization cliff, not a capability failure

The alphabet — hence D — is identical at p = 0.25 and p = 0.5. Yet `fixed4`
solved p=0.25 by step 2000 and was still at 0.7070 after 20 000 steps at p=0.5.
The loss traces show delayed onset: `fixed4` sat at 4.67 until step 11 000, and
the oracle sat at ~3.94 until step 16 000 then fell to 0.07 by 20 000. Both were
still descending when the budget ran out.

So difficulty is **non-monotone in the mixture rate**, peaking near p=0.5, with
identical capability requirements at either side. Hypothesis: at low p the
transposition-dominated data provides a curriculum that bootstraps the harder
tokens; at p=1 there is only one demand to learn; at p=0.5 neither dominates.
Testable by curriculum (train at 0.1, fine-tune at 0.5). Worth a paragraph in
the paper either way.

### 6.3 The costs are notional

Path A gives no wall-clock saving. This is the single largest gap between what
we claim and what we have demonstrated, and a reviewer will raise it first. We
should raise it first instead.

### 6.4 The gate is trained, but it closes only sometimes

`budget_loss` is now wired into a training loop and run (Part 3d). The gate
closed on **1 of 3 seeds**; on that seed it reproduced the oracle allocation
exactly, and on the other two it never left full order.

Everything in Parts 3, 4 and 5 still comes from the **oracle**, which reads
ground truth, and is labelled as such. Exactly one result in this document —
Part 3d — describes a learned adaptive model, and it is a 1-in-3 outcome, not a
working mechanism. The phrase "trained end-to-end" is accurate for that single
run and must not be attached to any other table here. (Overclaiming this on a
departmental form is the error recorded in Part 9; the safeguard is that the
claim now has a specific run, a specific seed count, and a specific file behind
it.)

### 6.5 Risks that would genuinely hurt

| risk | severity | mitigation |
|---|---|---|
| Group closure prediction fails | high — Claim 2 dies | it is one run; find out now |
| Learned gate never matches the oracle | high | measure the oracle–gate gap early |
| Ragged expansion is slower in practice | medium | benchmark before promising speedups |
| Everything is S₅-specific | medium | the demand model is general; show it on S₄, A₄, S₃ |

---

## Part 7 — Plan forward

### Review, 11 October — before the next run

**A measurement we already had.** Every matched-compute sweep and escape-census
run recorded its training time (`train_s`), and fixed orders build a layer with
exactly that many factors. Same script, same GPU, 20 000 steps, batch 128:

| order | 20k-step training time, s (5 sweeps, §5.1 files) | relative to 4 |
|---|---|---|
| 1 | 342.5 – 379.6 | 0.45 |
| 2 | 440.7 – 454.9 | 0.58 |
| 3 | 598.7 – 606.3 | 0.79 |
| 4 | 758.7 – 761.3 | 1.00 |

So the cost of each fixed order **is measured**, five times over, within 3%
at orders 2–4 (11% at order 1). The status line "no wall-clock measured" was true only of
the *adaptive* layer (Path A computes every factor: oracle 756 s vs fixed4
761 s). The fixed-order run planned for tonight would have re-measured this.
These are end-to-end training times; inference has not been timed.

**What the record supports, by route.**

- *Per-token gate on the heterogeneous S₅ mix:* works in 13 of 20 runs, exact
  allocation at 1.2985 factors per token. Notional only, because Path A runs
  every factor. If cost tracks expanded sequence length — the table above
  suggests it roughly does — a ragged expansion at 1.30 would land between
  fixed1 and fixed2, about half of fixed4. **That is a projection, not a
  measurement.**
- *Per-layer order built at the gate's choice (the 8 October deliverable):*
  on the S₅ mix the largest order any token needs is 4, so the saving is zero —
  Tier 3's own abandon condition (Part 7b) holds there. On A₅ the gate chose 3
  in 1 of 6 runs (and 2 factors were never reached), and a 3-factor layer
  trains in 0.79 of the time. A plain sweep over n_h = 1–4 finds 3 just as
  well, so on present evidence the gate adds nothing over a sweep there.
- *A₅ learnability:* with 4 factors and the gate open, the task was learned in
  12 of 12 runs; fixed 3: 1 run (0.9994); fixed 2: 3 of 10 (Part 3b census).

**Ragged expansion is smaller than the plan assumed.** In this layer a factor
whose hard gate is 0 has β = 0, an exact identity in the kernel
(`work/check_beta_identity.py`). The first factor is always on, so the decay
term (placed on the first sub-step) is always kept. Dropping closed sub-steps,
moving the query to the last kept sub-step, and packing sequences with
`cu_seqlens` (already accepted by `chunk_gated_delta_rule`) should give the same
output as Path A, which can be checked by test. With packed sequences the cost
is the sum of kept factors, not the maximum per position over the batch, so the
"batching dilutes the saving" argument in Part 7b (granularity constraint) may
not apply. Unverified until built and timed.

**Amendment, 11 October (decided before any code or run).** The main
deliverable changes from "a layer built at the gate's largest order" to
**"the per-token gate with ragged expansion at inference, with a measured
speedup at equal accuracy"**.

*Reason.* The per-layer route met its own abandon condition (Part 7b, Tier 3:
"learned order gives no accuracy or cost advantage over the best hand-chosen
n_h") on the S₅ mix, where the largest order needed is 4; on A₅ the gate does
no better than a sweep over n_h. The per-token gate is the part that works
(13/20 exact), and ragged expansion is what turns its allocation into time.
*What does not change.* The stopping rule's verdict stands: 13/20 is the
reported per-token reliability, and no further runs aim at raising it on the
S₅ cell except the restart rule (step 3 below), which is reported as a training
procedure with its cost. Per-layer results already obtained stay in the record.

**Plan under the amendment:**
1. *Ragged expansion* — built 11 October, inference only:
   `src/ragged_expansion.py` (packing, float64 self-test R1–R11 with four
   mutants), the layer switch `ragged` in `gated_deltaproduct.py`
   (PATCH(ragged-expansion); previous file kept as `.orig.ragged`), and
   `work/check_ragged.py` (real-kernel equality with Path A, mutants, timing
   grid). Pass criteria and the speedup reading are written in that file's
   header before its first run: speedup claimed only where ragged at the
   learned S₅ allocation is ≥ 10% faster than fixed n_h = 4.
2. *Accuracy through Path B on a trained model* — needs a checkpoint (none has
   ever been saved): one arm-B run with saving, then evaluate with ragged on.
3. *Restart rule* — failure is visible by step 500; restart failing runs and
   report reliability per attempt and per procedure.
4. *Real task* — Boxes order sweep (n_h ∈ {1, 2, 3}); if order matters, the gate
   on Boxes; otherwise chess.
5. *A₅* — written up as it stands; no further gate tuning now.

**Ragged expansion, first measurement (11 October; `results/ragged_bench_v1.json`).**
RTX 4050 laptop, 1-layer model at the experiment size, forward pass only,
median of 30 after warm-up; synthetic allocation matching the learned one
(order 4 for 10% of tokens, else 1; mean 1.23–1.30); random weights; peak
memory ≤ 3.3 GB, so no spill.

*Correctness (real kernel):* all pass. Ragged vs Path A relative L2 7.6e-3; both
judged against a float64 reference of the recurrence, ragged 7.05e-3 and Path A
6.57e-3 — the same bf16 noise. All gates open: identical (0.0). Three mutants
detected (0.26–0.78). An earlier version of the check failed on an
argmax-agreement criterion (0.9907) that was unsuitable for random-weight
logits; it was replaced by the stricter reference comparison, not loosened
(header of `work/check_ragged.py`).

| batch | length | fixed 1 | fixed 4 | Path A | ragged | ragged / fixed 4 |
|---|---|---|---|---|---|---|
| 1 | 128–2048 | 3.1 | 4.7 | 4.9–5.0 | 7.1–7.3 | 1.49–1.56 |
| 8 | 128, 512 | 3.2 | 4.7, 5.7 | 4.9, 5.8 | 7.3, 7.8 | 1.55, 1.37 |
| 8 | 2048 | 4.7 | 16.0 | 16.1 | 12.1 | **0.76** |
| 32 | 128 | 3.1 | 5.4 | 5.6 | 13.7 | 2.56 |
| 32 | 512 | 4.6 | 15.6 | 15.8 | 12.4 | **0.79** |
| 32 | 2048 | 18.3 | 62.2 | 62.9 | 42.9 | **0.69** |

(ms per forward pass)

1. **By the rule fixed before the run, a speedup is claimed in 3 of 9 cells** —
   the three large ones: 0.69–0.79 of the fixed-4 time. This is the first
   measured wall-clock saving from the adaptive layer. It is inference, one
   GPU, one small model, a synthetic allocation, and one run of the grid.
2. **Small sizes are slower** (1.4–2.6×). There the GPU is mostly idle: fixed 1
   and fixed 4 differ by only 1.6 ms, and ragged adds a roughly fixed ~2.3 ms
   of packing and launch overhead. Batch 1 — the case Part 7b's target
   statement named — shows no saving at any length tested.
3. **The large-size saving is well short of what the arithmetic allows.** At
   batch 32, length 2048, fixed orders cost about 15 ms per factor
   (18.3 / 35.7 / 48.3 / 62.2), so 1.30 factors per token should land near
   23 ms; ragged took 42.9. Ragged at order 4 everywhere took 78.3 against
   Path A's 62.9: about 15 ms of packing overhead. Version 1 packed by stacking
   all four factors and selecting with boolean masks (several full copies and a
   host synchronisation per mask).
4. **One cell is unexplained:** batch 32, length 128, ragged took 13.7 ms at
   the mixed allocation but 9.7 ms with every factor kept. Not investigated;
   a second run of the grid will show whether it repeats.

**Version 2 of the packing** (same day): index_copy per factor into
preallocated buffers, one host synchronisation, no stacked copy. Same CPU
self-test (R1–R11, all pass). To be re-checked and re-timed with the same
command; the version-1 numbers above stay as the record.

**Version 2, two runs of the grid (12 October; `results/ragged_bench_v2a.json`,
`_v2b.json`).** Correctness unchanged (same C1–C4 values). Ragged / fixed 4,
run a / run b:

| batch × length | v1 | v2a | v2b |
|---|---|---|---|
| 8 × 2048 | 0.76 | 0.67 | 0.69 |
| 32 × 512 | 0.79 | 0.71 | 0.70 |
| 32 × 2048 | 0.69 | 0.67 | 0.65 |
| small cells (6) | 1.37–2.56 | 1.35–1.62 | 1.38–1.63 |

1. **The claim holds in the same 3 of 9 cells, now 0.65–0.71 of the fixed-4
   time**, and the two runs agree to within 0.02. Fixed-order times also repeat
   within ~3%.
2. **My prediction was wrong.** I expected the new packing to bring the large
   cells to 0.4–0.5; it moved them by 0.02–0.09. With every factor kept, ragged
   is still 12–14 ms slower than Path A at 32 × 2048 (74.0–75.9 vs 62.1–62.7),
   so most of the overhead is not where I assumed. Not guessing again:
   `work/profile_ragged.py` splits each forward into GPU kernel time by
   category before the next change.
3. The version-1 anomaly at 32 × 128 (ragged slower at the mixed allocation
   than at all-4) did not repeat (7.7–7.8 vs 9.0 ms).
4. Small sizes stay ~2.5 ms slower than Path A in both runs: a fixed cost.

**Where the time goes (12 October; `results/ragged_profile.json`,
`work/profile_ragged.py`).** GPU kernel time per forward, ms, batch 32 × 2048:

| | wall | recurrence | packing | matmul | conv | copies/elementwise | GPU idle | launches |
|---|---|---|---|---|---|---|---|---|
| fixed 4 | 60.9 | 35.4 | 0.3 | 6.0 | 5.5 | 11.7 | 0.6 | 62 |
| ragged, learned allocation | 41.0 | 13.2 | 6.8 | 6.0 | 5.5 | 2.7 | 5.4 | 163 |
| ragged, all factors kept | 74.6 | 40.9 | 6.9 | 6.0 | 5.5 | 4.8 | 8.8 | 163 |

1. **The recurrence does scale with the kept factors:** 13.2 against 35.4 ms
   (0.37; the allocation alone predicts 0.33). That part of the mechanism works.
2. **The rest of the gap is overhead, in three places.** Packing 6.8 ms (one
   index_copy kernel alone is 5.6 ms, because version 2 writes every factor of
   every token, the closed ones into scratch rows); GPU idle 5.4 ms (host
   synchronisation and 163 kernel launches against 62); and per-factor
   projections and convolutions, 11.5 ms, which are computed for all four
   factors regardless.
3. **The fixed-4 baseline itself carries ~9 ms of copies** — upstream's
   interleaving stacks four tensors to build the expanded sequence. Part of
   ragged's measured advantage is therefore just not paying that copy, which a
   better-written fixed layer would not pay either. **The 0.65–0.71 figure
   overstates what adaptivity buys against a well-written fixed layer**, and is
   not to be quoted without this caveat.
4. Running the packed sequences through the kernel costs ~15% more than the
   batched layout for the same work (40.9 vs 35.4 ms with every factor kept).

**Fused factors (built 12 October).** The four factors' projections run as one
matmul, and their convolutions as one depthwise convolution, on concatenated
weights. The result is already interleaved, so Path A needs no copy and ragged
expansion needs one gather of the kept rows only. It is offered to the fixed
layer as well, and **the claim rule was revised before its first run**:
fused ragged *plus the learned gate's own cost* (previously left out, because
the timed runs used external gates) against the *faster* of the per-factor and
fused 4-factor baselines, at least 10% faster. Correctness checks C5–C8 and
CPU self-tests R12–R14 added; R12–R14 pass.

**Fused factors, two runs (12 October; `results/ragged_bench_v3a.json`,
`_v3b.json`).** Correctness: all checks pass; fused and per-factor paths are
bitwise identical (C5, C8: 0.0), fused ragged matches the float64 reference as
closely as Path A (7.05e-3 vs 6.57e-3). Times in ms, run a / run b:

| batch × length | fixed 4 (original) | fixed 4 (fused) | fused ragged | gate | (ragged + gate) / best 4 |
|---|---|---|---|---|---|
| 32 × 2048 | 63.8 / 63.3 | 56.2 / 56.2 | 39.0 / 39.6 | 3.1 / 3.2 | **0.75 / 0.76** |
| 32 × 512 | 14.9 / 16.4 | 14.1 / 13.9 | 10.3 / 10.0 | 0.8 / 0.7 | **0.79 / 0.77** |
| 8 × 2048 | 17.0 / 16.2 | 14.0 / 14.1 | 12.9 / 9.7 | 0.7 / 0.7 | 0.98 / 0.74 |
| 6 small cells | | | | | 1.19–2.68 |

1. **The fair figure: 0.75–0.79 of the best 4-factor time, gate cost included,
   at batch 32 (lengths 512 and 2048), in both runs** — about 21–25% faster.
   This replaces the 0.65–0.71 figure, which compared against the original
   code's copy-heavy layer and left out the gate.
2. **Batch 8 × 2048 is not claimed:** it met the rule in one run (0.74) and not
   the other (0.98). Small sizes remain slower and very noisy run to run.
3. Removing the copies made the fixed layer 7.6 ms faster (63.8 → 56.2) but the
   ragged path only ~2.5 ms faster (41.8 → 39.0), so most of the earlier
   advantage over the original code was indeed the copies.
4. **Overhead is still large.** Fixed fused orders 1–4 at 32 × 2048 cost 20.0 /
   31.6 / 44.5 / 56.2 ms, so 1.30 factors per token would be ~23.5 ms with no
   overhead; fused ragged takes 39.0. With every factor kept it takes 80.4 against
   56.2, about 24 ms of packing and kernel overhead at full length. The learned
   gate itself costs 3.1 ms (about 5% of the baseline).
5. ~~Not yet measured: accuracy of a trained model through this path.~~
   Measured 13 October, below.

**Trained models through the ragged path (12–13 October;
`results/gate_B_saved.json`, `results/ragged_trained.json`,
`results/ragged_trained_check2.json`; `work/check_ragged_trained.py`).** Best
recipe, seeds 11–13, models saved with `--save_dir`: seeds 12 and 13 exact
(1.2985, token 0.9998 and 1.0000), seed 11 failed (1.199, token 0.42) — 2/3.

| model | Path A token / seq | ragged token / seq | prediction agreement | error vs float64 ref, ragged / Path A | margin at disagreements (median, all tokens) |
|---|---|---|---|---|---|
| seed 12 (trained) | 0.9998 / 0.9795 | 0.9996 / 0.9595 | 0.99951 | 1.88e-2 / 1.81e-2 | 2.31 (7.81) |
| seed 13 (trained) | 1.0000 / 0.9965 | 0.9999 / 0.9940 | 0.99997 | 2.32e-2 / 2.14e-2 | 0.56 (8.08) |
| seed 11 (not learned) | 0.4218 / 0 | 0.4210 / 0 | 0.90032 | 2.65e-2 / 2.07e-2 | 0.0625 (0.44) |

Speed with the trained gate inside the forward pass, ragged / best 4-factor
layer: 32 × 512: 0.80, 0.80; 32 × 2048: 0.73, 0.74 (seeds 12, 13).

1. **On both trained models the ragged path passes every check**: reload (T0),
   same token accuracy within 0.0002 and ≥ 99.95% identical predictions (T1),
   and its recurrence output is as close to a float64 reference as Path A's
   (T3). The speedup with the real gate matches the synthetic figure.
2. **Sequence accuracy is a little lower on the ragged path** (0.9795 → 0.9595
   and 0.9965 → 0.9940): a handful of borderline tokens flip, and one flip
   spoils a sequence. Token accuracy is lower in all three models (by 0.00002, 0.0002 and 0.0008).
   Likely cause, not tested: the model was trained under Path A's exact bf16
   rounding, and any other rounding is a small perturbation of it. To be stated
   with the result, not hidden.
3. **T1 failed as written on the untrained model (seed 11): 90% agreement.**
   Recorded as failed. The checks added before the re-run show why: its
   ragged output is as close to the float64 reference as Path A's (T3 pass),
   and the disagreeing tokens sit at near-ties (median margin 0.0625, one bf16
   step at that scale, against 0.44 overall). A model that has not learned the
   task has near-flat scores, and rounding decides between them. This is the
   second time an argmax-agreement criterion misled us on a non-confident
   model; such criteria are only used on trained models from now on.
4. **T2 was a test-design error, corrected 13 Oct**: the broken variant changes
   only multi-factor tokens (~10%), so its agreement sits near 0.90 regardless;
   T2 now asks whether T1 catches it, which it does on all three models.

### Boxes order sweep — pre-registered 13 October, before any run

*Question.* Does the number of factors per token matter on real text? If it
does not, a learned per-token order has nothing to save on Boxes and the next
real task is chess board state.

*Setup.* `work/exp_boxes_order.py`, using `work/boxes_lib.py`: a verbatim copy
of the code cells of Shashwat's notebook (`experiments/hybrid_delta_attn.ipynb`,
branch `nlp_experiment`, commit abd1349), whose own self-test still passes.
Pure-PyTorch float32 DeltaProduct (no decay gate, β ∈ (0, 2)); his settings: 2
layers, d 128, 4 heads × 32, 8 000 steps, batch 64, train on ≤ 2 operations,
exact match on 0…8 (≥ 3 = extrapolation). DeltaProduct only, `n_h` ∈ {1, 2, 3},
5 runs each (seeds 0–4, interleaved). **Same parameter count at every order**
(469,120, his `n_h = 2` model): the MLP width is 589 / 455 / 321, so more
factors never means more parameters. Each order has its own storage key (the
notebook's key has no `n_h` and would overwrite one order with the next).
Self-test W1–W6, every check confirmed to fail on a broken version (key
without `n_h`, no size matching, wrong buckets in E, no count criterion).

*Decision rule.* E(run) = unweighted mean exact match over ops = 3, 4, ≥ 5;
m1 = median E at `n_h = 1`; for k ∈ {2, 3}: gain_k = median E(k) − m1,
above_k = runs at k with E > m1.
- **ORDER MATTERS**: some k has gain_k ≥ 0.05 and above_k ≥ 80% of its runs →
  the learned gate goes on Boxes next.
- **NO GAIN**: every k has gain_k < 0.03 → one factor is enough here; chess next.
- **UNINFORMATIVE**: no run of any order reaches E = 0.10 → fix the setup.
- **INCONCLUSIVE**: anything else → 5 more runs per order (seeds 5–9), once,
  same rule on all 10; still INCONCLUSIVE counts as NO GAIN.

*Amendment, 13 October, after the smoke run and before the sweep*
(`results/boxes_order_smoke.json`, 500 steps, one run per order). The smoke
run confirmed the pipeline (vocabulary 123, 78,402 training examples, no
unknown words, all three orders at 469,120 parameters) and the time per order
(0.5 / 1.15 / 2.3 min per 500 steps for 1 / 2 / 3 factors). At 500 steps E was
0.32 / 0.07 / 0.01: higher orders learn more slowly at the start. One run each,
at 6% of training: not evidence about the final answer, but it means a fixed
8 000-step budget could rank the orders by speed rather than by capability.
Changes: **16 000 steps** (not 8 000); quick evaluation on 500 examples per
bucket every 2 000 steps; and a convergence condition, checked after
UNINFORMATIVE and before the rest of the rule: **NOT CONVERGED** if for any order
the median quick-eval E rose by more than 0.03 over the last quarter of
training (step 12 000 → 16 000) → no decision, rerun at twice the steps.
Self-test W5b, confirmed to fail without the override and with the rise
measured from the start. Expected cost ≈ 2.1 h per seed, ≈ 10.5 h in all.

*Prediction (weakly held).* NO GAIN is plausible: a "move" needs about two
state changes, but the sentence gives the model several tokens to make them.
Shashwat's three `n_h = 2` runs (E ≈ 0.88, 0.86, 0.75) show the run-to-run
spread this rule has to see through.

**Result (13–14 October; `results/boxes_order.json`, `.log`): ORDER MATTERS.**
15 of 15 runs completed (16 000 steps, none diverged), 469,120 parameters each.
E = mean exact match on 3, 4 and ≥ 5 operations, sorted per run:

| factors | E per run, sorted | median E | ops = 1 / 2 (median) | minutes per run |
|---|---|---|---|---|
| 1 | 0.595 0.721 0.810 0.842 0.888 | 0.810 | 0.952 / 0.890 | 14 |
| 2 | 0.833 0.844 0.915 0.916 0.924 | 0.915 | 0.971 / 0.945 | 33 |
| 3 | 0.810 0.884 0.889 0.909 0.909 | 0.889 | 0.978 / 0.944 | 75 |

Rule: 2 factors gain +0.105 with 5/5 runs above the 1-factor median (0.810);
3 factors gain +0.079 with 4/5 (the fifth, 0.8096, sits just below 0.8103).
Convergence: rise over the last quarter −0.005 / +0.029 / −0.005 — none above
0.03, so the verdict stands; the 2-factor curve is the one still edging up,
which could only widen its lead over 1 factor, whose curve is flat.

1. **On real text, at equal parameter count, two factors per token beat one.**
   Every 2-factor run (lowest 0.833) is above the 1-factor median; the
   1-factor runs are spread widely (0.595–0.888), so its best run matches
   the 2-factor runs but its typical run does not.
2. **Three factors add nothing over two** here (median 0.889 vs 0.915, ranges
   overlapping), with the MLP at 321 instead of 455. The useful order on
   this task and size is 2.
3. The gain is largest where the state changes most (≥ 5 operations: 0.761 →
   0.873) and present in distribution too (2 operations: 0.890 → 0.945).
4. Training cost in this pure-PyTorch implementation: 14 / 33 / 75 min per
   run. Not an inference measurement and not the fla kernel.
5. Scope: one task, one model size, 5 runs per order, float32 pure-PyTorch
   DeltaProduct without the decay gate. Shashwat's 8 000-step 2-factor runs
   (E 0.745–0.877) were below these, so the longer budget mattered.

Per the rule, **the learned gate goes on Boxes next.**

### Restart rule — pre-registered 14 October, before any run

*Question.* The best recipe reaches the exact allocation in 13 of 20 runs, and
every failure is visible at step 500. Does restarting the visibly failing runs
turn it into a training procedure that reliably delivers the allocation? This
measures a *procedure*, not the mechanism: the 13/20 stays the per-run figure.

*Rule.* A learned run whose mean order (training batch, hard gates) at step 500
is below **1.20** is stopped and started again from seed base + 1000 per
attempt; at most **5 attempts**, the fifth runs to the end without the check,
so every base seed ends in a trained model. Threshold from the 20-run study
(`results/gate_early_B20.json`): at step 500 the 7 failures sat at 1.00–1.17,
the successes at 1.28–1.31 (one at 2.56) except seed 18 at 1.167. So 1.20
restarts all 7 failures and 1 of 13 successes there — chosen on those runs,
so the test is on new ones.

*Run.* `work/run_gate_restart.sh`: the best recipe unchanged (open start, hard
straight-through gates and the penalty from step 1, ramp 4 000, γ 0.1, first
factor always on, 20 000 steps), **new base seeds 31–50**, models saved. Code:
`--restart_below / --restart_at / --max_attempts` in `exp_gate_train.py`;
self-tests T22–T22g (the threshold on the 20-run study, seeds per attempt,
the unchecked last attempt, the summary), each confirmed to fail on a broken
version (check at every step after 500, threshold flipped or at 1.25, the
same seed every attempt, last attempt still checked, missed failures counted
wrongly). About 6 h.

*Reported.* Exact k/20 per base seed with a 95% interval; restarts; first
attempts that passed the check (expected about 12/20 from the study); runs that
passed the check and still failed ("missed"); seeds where every attempt was
below the threshold; restarted steps against completed steps.

*Decision.* **≥ 18/20 exact**: the restart procedure becomes the standard way
to train the gate from here on (Boxes included), always reported as a
procedure with its restart count, never as the gate's per-run reliability.
**< 18/20**: the step-500 signal is not enough; 13/20 remains the figure and
gate runs on Boxes are made without restarts, with enough runs to report a
fraction.

**Result (14 October; `results/gate_restart.json`, `.log`; 6.0 h): 18 of 20
exact** [0.70, 0.97] — the rule's bar, met exactly. **Applied: the restart
procedure is the standard way to train the gate from here on**, reported as
a procedure with its restart count.

| | count |
|---|---|
| base seeds ending exact | 18 / 20 |
| first attempts that passed the check | 11 / 20 (expected about 12) |
| restarts | 24 (12 000 steps against 400 000 completed: 3% extra) |
| attempts per seed | 1 ×10, 2 ×2, 3 ×4, 5 ×4 |
| passed the check and still failed ("missed") | 1 (seed 36, attempt 3) |
| all four checked attempts below 1.20 | 4 seeds (33, 39, 42, 44); the unchecked 5th attempt succeeded in 3 |

1. **Attempts that passed the check succeeded 15 of 16 times**; counting the
   two unchecked fifth attempts that were also above 1.20, 17 of 18. The one
   miss (attempt 3 of seed 36) sat just above the bar (1.211) and failed in a
   new way: it learned the task only partly (token 0.848, loss stuck near 0.4–0.6)
   with 3.75 factors on 5-cycles and 1.10 on transpositions — not the
   under-allocate-and-learn-nothing failure seen before.
2. **The check also restarts runs that would have succeeded.** Seed 39's fifth
   attempt was at 1.129 at step 500 (below the bar), ran unchecked, and reached
   the exact allocation — as seed 18 did in the 20-run study (1.167). Seed 44's
   fifth attempt (1.147) failed. How many of the 24 restarted attempts would
   have succeeded is unknown: they were stopped.
3. **Checked attempts passed 16 of 40 times** [0.26, 0.55] — 11/20 first attempts,
   5/20 later ones. Small numbers; no trend is read from the split.
4. **Against the plain recipe** (13/20, `gate_early_B20`), 18/20 is higher but not
   separated by these sample sizes (Fisher exact, two-sided p = 0.13; intervals
   [0.43, 0.82] and [0.70, 0.97] overlap). The claim is "the procedure reached
   18/20 at 3% extra compute", not "restarts are proven better".

### Learned gate on Boxes — pre-registered 22 October, before any run

*Question.* On Boxes, can the learned gate keep the accuracy of 2 factors per
token while using fewer, and does it give the second factor to the tokens that
change the state? The gate gets no labels; token kinds are used only to read
its allocation afterwards.

*Setup.* `work/exp_boxes_gate.py`. Identical to the order sweep (Shashwat's
model and data, 2 layers, 16 000 steps, batch 64, same optimiser, schedule,
seed scheme and quick evaluation) except: maximum order **K = 2** (the sweep
found a third factor adds nothing); the gate is `src/gating.py`'s HaltingGate
with the S₅ recipe (open start, bias 4; hard straight-through gates from step 1;
first factor always on; penalty γ × mean order over non-padding tokens,
ramped linearly from step 1 to γ over 4 000 steps). Model size held at
469,120 parameters: the gate's 16.8k parameters come out of the MLP width
(455 → 422). Float32 throughout. Self-tests G1–G7: an open gate reproduces
the original branch bit for bit; a closed second factor equals a
one-factor recurrence (float64, 4e-16); per-token closing equals an explicit
loop; the training loop reproduces `run_one`'s losses exactly; padding is
excluded from the order; the γ choice and decisions on known answers. Each
new check confirmed to fail on a broken version (gate on v instead of β,
rule giving query tokens 2, padding counted, first factor allowed to close,
γ chosen by best dev score alone).

*Arms.*
- **Reference, not re-run:** fixed 1 (median E 0.810) and fixed 2 (0.915),
  the 5 + 5 runs of `results/boxes_order.json`, same code path.
- **Hand rule:** the second factor only for tokens inside the operation
  sentences (boxes_lib's 'operation' kind), one elsewhere; 469,120
  parameters; seeds 0–4. Tells whether an uneven allocation is enough here.
- **Learned gate, probe:** γ ∈ {0.01, 0.03, 0.1}, seeds 0–1. γ is chosen on
  the **dev split**, never the test split: the largest γ whose median dev E
  is within 0.02 of the best γ's median dev E.
- **Learned gate, final:** 5 new runs (seeds 10–14) at the chosen γ, reported
  on the test split.

*Restarts are not used,* although the restart procedure was adopted on
14 October: its threshold (1.20 at step 500) is the S₅ allocation's, and Boxes
has no known target allocation, so the rule cannot be applied as written.
Every run logs its order and loss at step 500, so a Boxes signal can be
defined afterwards if outcomes split.

*Decision (final stage, 5 runs).* Bar E ≥ 0.885 (fixed-2 median − 0.03).
- **NOT CONVERGED** (checked first, as in the sweep): no decision; rerun longer.
- **GATE WORKS:** median E ≥ 0.885 and median order ≤ 1.5 → the gate on Boxes
  goes into the faster path next (timing).
- **ACCURACY, NO SAVING:** median E ≥ 0.885, order > 1.5 → reported; a larger γ
  is tried only if the hand rule shows a cheaper allocation works.
- **LOSES ACCURACY:** median E < 0.885 → read against the hand rule: if the
  rule reaches the bar, the structure exists and the gate misses it (look
  for our setup's fault first); if not, the second factor's value is not
  concentrated in operation tokens.
- **Mechanism, reported either way:** operation tokens get a higher mean
  order than description tokens in at least 4 of 5 runs.
- **Hand rule:** median E ≥ 0.885 → an uneven allocation is enough here.

*Prediction (weakly held).* The hand rule comes close to fixed 2 at about
1.1–1.3 factors per token; the gate settles between 1.1 and 1.5 at γ 0.01–0.03
and collapses towards 1 at γ 0.1.

*Cost.* Probe: 11 runs × ~33–35 min ≈ 6.3 h (one night). Final: 5 runs ≈ 3 h.

*Amendment, 22 October, after the 300-step smoke test and before any full run*
(`results/boxes_gate_smoke.json`; no accuracy is readable at 300 steps — every
E ≤ 0.12). **The order bar is raised from 1.5 to 1.6.** Reason: the hand rule's
order is fixed by the data, not by training, and on the test split it is
**1.508** — the test split spreads examples evenly over 0–8 operations, so
operation tokens are about half of all tokens. The 1.5 bar was set expecting
1.1–1.3 without measuring this; it would have called the reference allocation
itself "no saving". 1.6 = at least 40% of second factors skipped. Our error,
corrected before results. Also added: the order on test examples with 0–2
operations (like training data) is reported beside the overall order, and
every trained model is saved (`checkpoints/boxes_gate/`) for timing later.
Self-tests updated (bar boundary; per-bucket order; save and reload).
Smoke observations, not evidence: in 300 steps the gate had already dropped
to 1.71–1.92 at every γ (penalty still ≤ 0.0075 then), and gave operation
tokens fewer factors than description tokens. Adam moves the gate at full
speed under any consistent push, which is what made the A₅ gate collapse;
whether the task pushes back here is what the probe measures.

*Probe result and an added read-out, 22 October, after the probe and before the
final stage* (`results/boxes_gate.json`, `results/boxes_gate_probe.log`).
- **Hand rule (5 runs; this arm is complete):** E [0.621 0.696 0.793 0.796 0.859],
  median **0.793** at 1.508 factors per token. Below the bar, and not above
  fixed 1 (0.810): giving the second factor to the operation sentences does not
  recover fixed 2's accuracy.
- **Learned gate, probe (2 runs per γ; not a decision):** γ 0.01: E 0.909 / 0.689
  at 1.31; γ 0.03: 0.898 / 0.657 at 1.09 / 1.13; γ 0.1: 0.926 / 0.888 at 1.089
  in both. γ chosen on dev by the pre-registered rule: **0.1**.
- **Why three runs report the identical order 1.089.** Read from the saved models
  (40 test examples per bucket; a diagnostic, not a new run). In layer 1 the gate
  closes the second factor on every token. In layer 0 it opens it on exactly the
  100 item words (the words that follow "the": glass, fig, ...) at every
  occurrence, and on nothing else: 17.6% of tokens in one of two layers gives
  1.088. Layer 0's gate reads only the token embedding, so an allocation by token
  type is all it can express there. Open logits are 0.1–4.6 (still trainable);
  closed logits are −6 to −70 (gradient effectively zero: a closed factor cannot
  reopen). The pre-registered mechanism check (operation > description) is
  therefore expected to fail — item words occur in descriptions as well as
  operations. The check stays as written and is reported.
- **Added read-out for the final stage; prediction written before it runs.** In
  at least 4 of 5 final runs: (a) layer 1 gives the second factor to fewer than
  1% of tokens, and (b) at least 90% of layer 0's second factors fall on item
  words. If both hold, the next step is to rebuild layer 1 with one factor (a
  saving with existing kernels, timed) and to send layer 0 through the faster
  path. No decision rule is changed.

### Learned gate on Boxes — result, 23 October (final stage, applied as pre-registered)

`results/boxes_gate.json`, `results/boxes_gate_final.log`. γ 0.1 (chosen on dev),
seeds 10–14, 16 000 steps.
- **Test E** (sorted): [0.720 0.769 0.835 0.855 0.856], median **0.835**; order
  [1.029 1.029 1.032 1.082 1.088], median **1.032**. Late rise −0.018 (converged).
- **Decision: LOSES ACCURACY** (bar 0.885). Read against the hand rule, which also
  missed the bar (0.793): by the pre-registered reading, the second factor's
  value on Boxes is not concentrated in the operation sentences.
- **Mechanism check:** operation > description in 1 of 5 runs → no.
- **Added read-out (prediction of 22 Oct):** (a) layer 1 (the second layer) gives the second factor
  to < 1% of tokens — **held, 5/5** (0.0000 in every run). (b) ≥ 90% of layer 0's (the first
  layer's) second factors on item words — **failed, 2/5** (needed 4/5). Seeds 11 and 13
  keep the item words (93 and 99 of 100); seed 10 keeps only "."; seeds 12 and
  14 keep only "contains" and "is". In those three the remaining open logits are
  0.06–0.3, on the edge of closing. Across all seven γ-0.1 runs (2 probe +
  5 final) layer 1 is fully closed in 7/7, and the item-word allocation appears
  in 4/7 (E 0.926, 0.888, 0.856, 0.769).
- **What the numbers say, narrowly:** at γ 0.1 the gate ends at about one factor
  per token, and its accuracy is that of fixed 1 (median 0.810), not fixed 2
  (0.915). The order at step 500 (1.44–1.64) does not separate outcomes.
- **Our setup first.** The gate's order keeps falling late in training (e.g.
  seed 12: 1.096 → 1.029 after step 12 000) and rises by at most 0.002 between
  evaluations: closed logits sit at −6 to −70 in the models inspected, where the gradient is effectively zero, so a factor closed by the
  penalty cannot be reopened by the task. This is the same one-way pattern as the
  A₅ collapse, and it comes from our training choices (an unbounded push under
  Adam), not from DeltaProduct. Layer 0's gate also reads only the word, so it can
  allocate by word type and nothing finer. Both are fixable; next experiment to be
  pre-registered before it runs.

### Learned gate on Boxes — follow-up, pre-registered 23 October, before any run

*Correction to the diagnosis above, first.* The result entry blamed mainly the
one-way closing (closed logits at −6 to −70). Checking the order sweep's training
losses points to a larger cause, also ours: **the penalty was mis-scaled for this
task.** On the training data (0–2 operations) fixed 1 and fixed 2 end with task
losses of 0.0042 and 0.0021 (medians, `results/boxes_order.json`) — a gap of about
0.002 — while closing every second factor saves γ itself, 0.01 to 0.1, i.e. 5 to
50 times the gap. The training objective therefore prefers one factor, and the
gate did what it was asked; the second factor's value shows mostly on 3+
operations, which training never sees. The γ grid was copied from S₅, where
under-allocation makes the task unlearnable, without measuring this gap. The
logit floor (the S₅ wall, which on 2 October removed saturation but did not
change closure) is held back as the fallback: it can slow the closing but cannot
change which allocation the objective prefers. One change at a time.

*Arms* (`work/exp_boxes_gate.py --stage layers21 | probe2`; driver
`work/run_boxes_followup.sh`; same data, model, optimiser, 16 000 steps).
- **layers21 — fixed orders [2, 1]:** 2 factors in the first layer, 1 in the
  second (the second layer really built with one factor's projections, not
  multiplied by zero), no gate, MLP width 522 → 469,120 parameters. Seeds 0–4.
  Tests the gate's one consistent finding (second layer closed in 7/7 runs).
- **probe2 — the learned gate at γ 0.001 and 0.003** (below and above the 0.002
  gap), seeds 0–2, otherwise the 22 October recipe.

*Decisions, written before the runs.*
- **layers21** (5 runs): median E ≥ 0.885 → **[2,1] HOLDS**: time [2, 1] against
  fixed 2 (training step and inference, same GPU) next — the first measured
  saving on a real task, with the order taken from the gate. Below → **[2,1]
  LOSES ACCURACY**: the second layer's second factor matters, and the gate closed
  it because of the penalty, not because it was unneeded.
- **probe2:** γ chosen on dev among {0.001, 0.003} by the existing rule (largest γ
  whose median dev E is within 0.02 of the best). The final stage (5 runs, seeds
  10–14, decided by the 22 October rule: E ≥ 0.885 and order ≤ 1.6) runs only if
  the chosen γ's median dev E is at least 0.855 (bar − 0.03); below that, the
  probe already rules it out and the logit floor is next.
- **Read-out:** median change in order over the last quarter of training;
  "settles" = falls by at most 0.02.

*Prediction (weakly held).* At γ 0.001 the order ends at 1.5 or above and
settles; at γ 0.003 it ends between 1.1 and 1.5 and settles. **The scale
explanation fails** if at γ 0.001 the order still ends below 1.2 or is still
falling (late drop > 0.02): then the one-way closing is the cause and the logit
floor is next. No prediction for [2, 1].

*Self-tests* G8–G9 added (layer orders as built, the second layer's projections
really one factor's, order 1.5 reported, a one-factor branch with open gates
equals the plain branch exactly, 469,120 parameters, save and reload, decisions
and read-outs on known answers); G1–G7 unchanged and passing. Each new check
confirmed to fail on a broken version (layers built [1, 2]; second layer not
rebuilt; bar exclusive; late change from the first evaluation; probe read with
2 seeds; earlier γs allowed in the follow-up choice; quick-eval orders not
recorded; settle threshold strict): 8/8 caught.

*Cost.* Smoke (300 steps, both stages) ~20 min; layers21 ~2 h; probe2 ~3.4 h;
one night. The 22 October decision (LOSES ACCURACY at γ 0.1) stands.

*Amendment to the follow-up, 23 October, after a review and before any follow-up
run.* Reason: Boxes scores are too noisy for the bars we set. With a constant
learning rate, E swings by about 0.03 between evaluations within one run (e.g.
fixed 2, seed 2, steps 8k–16k: 0.845, 0.803, 0.902, 0.893, 0.826), so final-step E
depends on where training stops. The **late average** — E averaged over the last 4
quick evaluations (steps 10k–16k, already logged, 500 examples per bucket) — is
steadier. Recomputed from existing logs (post hoc; no decision is changed by it):

| arm | median final E | median late average |
|---|---|---|
| fixed 1 | 0.810 | 0.799 |
| fixed 2 | 0.915 | 0.872 |
| fixed 3 | 0.889 | 0.897 |
| gate γ 0.1, final | 0.835 | 0.842 |
| hand rule | 0.793 | 0.785 |

The 0.885 bar was fixed 2's final-E median − 0.03, and that median was the lucky end
of its runs: resampling fixed 2's own runs, a 5-run median reaches 0.885 only 68% of
the time on final E and 32% on the late average. Changes, all before running:
- **All follow-up decisions use late averages.** Bar = median late average of the
  fixed-2 reference − 0.03 (0.842 with the 5 sweep runs).
- **layers21: 8 runs** of [2, 1] (seeds 0–7), **plus 3 fixed-2 runs** in this code
  (seeds 5–7; self-test G10 shows the build is identical to the sweep's fixed 2), so
  the reference has 8. [2,1] HOLDS if its median late average ≥ the bar. The exact
  Mann–Whitney p against fixed 1 and fixed 2 is reported beside it, not used.
- **probe2:** γ chosen on the dev late average (dev now evaluated at the same 4
  late points); the final stage runs only if that median ≥ bar − 0.03, and is
  decided with late averages (median ≥ bar and order ≤ 1.6 → GATE WORKS; ≥ bar and
  order > 1.6 → ACCURACY, NO SAVING; else LOSES ACCURACY).
- **The γ-scale explanation is a hypothesis, not a finding.** Against it: at γ 0.1
  the gate kept the item words in 4 of 7 runs with logits still trainable (locally
  the task valued them above the penalty), and γ 0.01 was not more accurate than
  γ 0.1. The 0.002 gap is between separately trained models, not the value of a
  factor inside the gated model. The prediction and its failure condition stand.

*Corrections to earlier entries* (kept as written above; corrected here):
- The 23 October result said the γ-0.1 gate's accuracy "is that of fixed 1". On
  late averages it is **below fixed 2** (one-sided Mann–Whitney p = 0.014) and **not
  distinguishable from fixed 1** (two-sided p = 0.69). The LOSES ACCURACY decision
  stands, more firmly.
- The order sweep's ORDER MATTERS rests on 5 runs per arm: fixed 2 above fixed 1 at
  one-sided p = 0.028 (two-sided 0.056), on final E and on late averages alike.
  Real but modest evidence.
- The restart rule's 18/20 is not significantly better than 13/20 without restarts
  (Fisher p = 0.13), and is on S₅ only.

*Self-tests* G9–G10 extended (late average, bar, decisions, Mann–Whitney exact p
against a known value, references, the fixed-2 build identical to the sweep's, dev
evaluated only at the 4 late points). 17 deliberately broken versions, all caught.
*Cost* ≈ 8.5 h (layers21 ≈ 5 h, probe2 ≈ 3.6 h).

### Learned gate on Boxes — follow-up — result, 24 October (applied as pre-registered)

`results/boxes_gate.json`, `results/boxes_followup_{layers21,probe2,driver}.log`.
Scores are late averages (mean E over the last 4 quick evaluations).

**[2, 1] fixed orders — [2,1] HOLDS.**
- [2, 1] (8 runs): [0.716 0.851 0.876 0.877 0.877 0.879 0.881 0.908], median **0.877**.
- Fixed 2 (8 runs: 5 sweep + 3 new): [0.675 0.792 0.836 0.853 0.856 0.872 0.895
  0.902], median **0.855** → bar 0.825. The three new fixed-2 runs were weak (0.792,
  0.675, 0.836), which lowered the bar; [2, 1] also passes the 5-run bar (0.842) and
  the old final-E bar (its final-E median is 0.898 ≥ 0.885), so the decision does not
  depend on that.
- Reported, not used: Mann–Whitney two-sided p = 0.33 against fixed 2, 0.13 against
  fixed 1 (one-sided [2,1] > fixed 1: 0.064). Post hoc, runs with a late average
  ≥ 0.85: fixed 1 1/5, fixed 2 5/8, [2, 1] 7/8.
- In-distribution (0–2 operations) exact match, 2 operations: [2, 1] 0.932–0.971,
  new fixed-2 runs 0.920–0.934.
- **Time, measured on whole runs** (same GPU, same 16 000 steps, including the quick
  evaluations): [2, 1] **23.6–23.7 min** per run (8 runs), fixed 2 **33.4–33.5 min**
  (3 runs) — 29% less. Not yet a controlled benchmark; that is the next step.
- **Caveat on the order sweep's ORDER MATTERS:** with the 3 new fixed-2 runs, fixed 2
  above fixed 1 is one-sided p = 0.11 (was 0.028 with 5 runs). The effect of the
  second factor on Boxes is real in direction but noisy.

**Gate at γ 0.001 / 0.003 (probe, 3 runs each).**
- γ 0.001: late E 0.871 / 0.784 / 0.890 at order 1.516 / 1.410 / 1.472; order change
  over the last quarter, median −0.033 → **still falling**.
- γ 0.003: late E 0.876 / 0.767 / 0.858 at order 1.432 / 1.339 / 1.404; median
  change −0.003 → **settles**.
- **Prediction:** γ 0.003 between 1.1 and 1.5 and settling — held. γ 0.001 at 1.5
  or above and settling — **failed** (1 of 3 at ≥ 1.5, still falling). By the
  pre-registered failure condition ("still falling at γ 0.001"), **the γ-scale
  explanation fails as stated.** Noted, not used to rescue it: at γ 0.001 the order
  moves both ways between evaluations (e.g. 1.614 → 1.438 → 1.540 → 1.472 → 1.409),
  unlike the monotone fall at γ 0.1.
- **γ chosen on the dev late average: 0.003** (median 0.855 ≥ bar − 0.03 = 0.795)
  → **the final stage runs** (seeds 10–14, decided with late averages: median
  ≥ 0.825 and order ≤ 1.6 → GATE WORKS).
- **Where the gate puts the factors** (read from the 6 saved models, 40 test examples
  per bucket; diagnostic): the second layer gives the second factor to 0.04–6.6% of
  tokens; the first layer to 67–100% of tokens, always including all 100 item words.
  At small γ the gate's own allocation is therefore approximately [2, 1] — in 6 of 6
  runs — the order the fixed [2, 1] model was built at (chosen from the γ-0.1 runs).

**What this is, narrowly:** on Boxes, a layer built at the order the gate chose —
two factors in the first layer, one in the second — matches fixed 2 under the
pre-registered rule and trained in 29% less time per run. The 8 October main
deliverable (order learned by the gate, layer built at that size, measured saving at
equal accuracy) has its first instance on a real task, pending a controlled timing
benchmark (training step and inference) and with the noise caveats above.

### Timing [2, 1] against fixed 2 — pre-registered 24 October, before any run

*Question.* The whole training runs of [2, 1] took 23.6 min against 33.4 min, but whole
runs include evaluation and logging. How much faster is the model itself, at training
and at prediction time?

*Setup.* `work/time_boxes_orders.py`. Models at 469,120 parameters: fixed 2 [2, 2]
(d_ff 455, trained checkpoint `fixed22_g0.0_seed5.pt`), [2, 1] (d_ff 522,
`fixed21_g0.0_seed0.pt`), fixed 1 [1, 1] (d_ff 589, untrained: the recurrence has no
data-dependent control flow, so weights do not change its cost), and the gated model
at γ 0.003 (`learned_g0.003_seed0.pt`) as a control. Workloads on real Boxes data, the
same batches for every model (fingerprinted): **infer64** — inference, 12 test batches
of 64, 2 per bucket; **infer1** — single-example latency, 24 test examples, 4 per
bucket; **train64** — one full training step (forward, loss, backward, clipping,
AdamW) on 8 training batches of 64. 3 warm-up passes, then 30 rounds with the models
in a seeded random order each round. Ratio per round = time([2, 1]) / time(fixed 2);
reported as the median with a bootstrap 95% interval of the median (2 000 resamples).
The GPU must be idle (the script refuses to start while a training script runs).

*Decision (per workload).* **MEASURED SAVING** if the interval lies entirely below
0.95 — then the median saving is stated; **NO CLAIM** otherwise (a difference of a
few percent can come from the harness). The gated control's ratio is reported: near 1
shows its per-token saving is notional without the faster path.

*Scope, stated in any claim.* The pure-PyTorch recurrence used in every Boxes run
(`boxes_lib.deltaproduct`, a Python loop over chunks of T × n_h micro-steps), float32,
RTX 4050 laptop GPU. Not the Triton kernels used on S₅; the ratio there may differ.

*Prediction (weakly held).* infer64 and train64: ratio 0.65–0.85 (the second layer's
recurrence halves; embeddings, MLPs and the head do not). infer1: no prediction — at
batch 1 the cost is dominated by launching operations, not arithmetic. Gated control
on infer64: 0.95–1.10.

*Self-tests* B1–B5: widths 455 / 522 / 589 and 469,120 parameters each (fixed 1's width
equals the sweep's); checkpoints loaded when present and a mismatched one refused;
the harness on sleeps of known length (4 ms vs 8 ms → ratio 0.5 and a claim; 8 vs 8 →
no claim); the round order varies and is reproducible; the interval is of the median
(not of single rounds); the 0.95 threshold; inference changes no weights, a training
step does. 9 deliberately broken versions, all caught. End-to-end smoke on CPU
(2 rounds, not evidence) ran every workload and loaded all three checkpoints (exact
match on the timed batches 0.884 / 0.947 / 0.941).

*Cost.* About 5–10 minutes of GPU time, after the γ-0.003 final stage finishes.

### Learned gate on Boxes, γ 0.003 final stage — result, 24 October (as pre-registered)

`results/boxes_gate_final_g0.003.log`, `results/boxes_gate.json`. Seeds 10–14,
late averages.
- Late E (sorted): [0.697 0.850 0.851 0.862 0.876], median **0.851** (bar 0.825);
  order [1.309 1.354 1.395 1.398 1.461], median **1.395** (≤ 1.6). Late rise +0.005
  (converged); order settles (median change −0.003).
- **Decision: GATE WORKS.** It also passes the 5-run bar (0.842). It would not pass
  the old final-E bar (final-E median 0.871 < 0.885), which was replaced before these
  runs because fixed 2 itself fails it in about 2 of 3 repeats.
- Reported, not used: Mann–Whitney two-sided p = 0.83 against fixed 2, 0.42 against
  fixed 1 — with 5 runs and this noise, not distinguishable from either.
- Mechanism check (operation > description): 1 of 5 → no, as expected from 22 Oct.
- **Notional, not measured:** the order 1.395 is factors per token with closed factors
  multiplied by zero. Measured below: the gated model is *slower* than fixed 2. The
  real saving comes from building the layer at the gate's order ([2, 1]).

### Timing [2, 1] against fixed 2 — result, 24 October (as pre-registered)

`results/boxes_timing.{log,json}`. RTX 4050 laptop GPU, float32, pure-PyTorch
recurrence, 30 rounds, GPU idle (checked by the script).

| workload | fixed 2 | [2, 1] | ratio [2, 1] / fixed 2 (95% interval) | decision |
|---|---|---|---|---|
| inference, batch 64 | 20.66 ms/batch | 16.44 | **0.793** (0.790–0.796) | MEASURED SAVING |
| inference, batch 1 | 8.18 ms/example | 7.16 | **0.895** (0.859–0.936) | MEASURED SAVING |
| training step, batch 64 | 118.64 ms/step | 86.83 | **0.725** (0.714–0.755) | MEASURED SAVING |

- Floor, fixed 1: 0.584 / 0.794 / 0.423. Control, the gated model: **1.046 / 1.090 /
  1.112** — 5–11% slower than fixed 2 (the gate's own cost, with no factor skipped).
- Predictions: batch-64 inference and training in 0.65–0.85 — held (0.793, 0.725);
  gated control 0.95–1.10 on batch-64 inference — held (1.046). Batch 1 had no
  prediction; the saving there is smaller (launch-bound).
- The training-step ratio (0.725) agrees with the whole-run ratio (23.6 / 33.4 = 0.71).

**What is now established on Boxes, narrowly.** A layer built at the order the gate
chose — two factors in the first layer, one in the second — keeps fixed 2's accuracy
under the pre-registered rule (late averages, 8 runs each) and is **21% faster at
prediction (batch 64), 10% at batch 1, and 27% faster per training step**, measured.
Scope: this implementation (pure PyTorch, float32) on one laptop GPU; the ratios with
the Triton kernels may differ. Accuracy comparisons rest on 5–8 noisy runs per arm.
This is the 8 October main deliverable's first instance on a real task.

### Sequence accuracy on the faster path — pre-registered 25 October, before any run

*Question* (queue item 2b). On trained S₅ models the faster path keeps token accuracy
(seed 12: 0.99979 → 0.99959) but whole-sequence accuracy drops (0.9795 → 0.9595). The
paths compute the same mathematics and differ only in bf16 rounding inside the kernel.
Is the drop (a) a flaw of the faster path — ours, to fix — or (b) sensitivity of the
model's sequence accuracy to any change of recurrence rounding, with Path A looking
better only because the model was trained through its rounding? Earlier evidence points
both ways: equal distance of the two paths from a float64 recurrence (0.0188 vs 0.0181),
but disagreeing tokens are not near-ties (median logit margin 2.3 vs 7.8 overall).

*Method.* `work/check_seq_accuracy.py`. A third path X: the same model and weights with
only the recurrence exact — fla's `chunk_gated_delta_rule` / `chunk_delta_rule` swapped,
for the call, for a float64 sequential recurrence with fla's convention, on the same bf16
inputs, output rounded once to bf16. Paths scored on each checkpoint's full test set:
A (Path A, per-factor, the training path), R (fused + ragged, the timed faster path), X.
Models: every saved S₅ checkpoint — `checkpoints/gate_B/*` (seeds 11–13) and
`checkpoints/gate_restart/*` (the 20 restart-procedure runs).

*Checks per model, on the GPU, before scoring.* G0 the checkpoint reloads (Path A token
accuracy within 0.002 of the training record); G1 the swap is active and exact (on 8 test
sequences, X's recurrence output within 5e-3 relative L2 of the validated float64
reference, and at most half of Path A's error); G2 G1 can fail (Path A's own error
exceeds 5e-3). A model failing a check is excluded from the decision and reported.

*Decision* (pooled over models that learned the task — Path A token accuracy ≥ 0.99 —
weighted by sequences):
- **NO GENERAL DROP:** seq(A) − seq(R) ≤ 0.005 — the seed-12 drop does not generalise;
  the per-model range is stated with the speed claim.
- **FASTER-PATH FAULT:** seq(X) ≥ seq(R) + 0.01 and |seq(X) − seq(A)| ≤ 0.005 — fix the
  faster path before the speed claim is used.
- **ROUNDING SENSITIVITY:** seq(X) ≤ seq(A) − 0.01 — exact arithmetic also loses
  sequences; the faster path is not at fault; the claim states how much sequence
  accuracy moves between numerically equivalent paths.
- **UNCLEAR:** anything else.
Reported either way: per-model accuracies, discordant sequence counts for A/R, A/X, R/X,
and Path A's logit margin where paths disagree.

*Prediction (weakly held).* ROUNDING SENSITIVITY: X lands near R, not near A.

*Self-tests* X1–X4 (CPU, float64): the exact recurrence equals the validated reference to
0.0 with and without decay; the drop-in kernel returns the input dtype, equals the exact
recurrence on the bf16 inputs rounded once, and refuses initial state, final state,
packing and the un-normalised convention; the swap is always undone, also after an
error; scoring, discordance, pooling and every decision branch on known answers. 10
deliberately broken versions, all caught. G1–G2 run on the GPU with the real model.

*Cost.* ~20–30 min of GPU time for 23 checkpoints (the exact path runs at batch 32).

### Sequence accuracy on the faster path — result, 25 October (applied as pre-registered)

`results/seq_accuracy.{log,json}`. 23 checkpoints; every per-model check passed (G0
reload, G1 swap exact: X's recurrence error 1.5–1.7e-3 against Path A's 1.0–8.4e-2;
G2). 20 learned the task (Path A token accuracy ≥ 0.99); seeds 11, 2036 and 4044 did not
and are reported only. 2 000 test sequences per model.

| pooled over 20 models | Path A (trained path) | R (faster path) | X (exact recurrence) |
|---|---|---|---|
| sequence accuracy | 0.9891 | 0.9706 | **0.9956** |

- The drop is general: pooled A − R = 0.0185; per model, sorted: −0.0010 +0.0000 +0.0005
  +0.0010 +0.0025 +0.0025 +0.0035 +0.0045 +0.0095 +0.0125 +0.0200 +0.0200 +0.0255 +0.0280
  +0.0295 +0.0300 +0.0365 +0.0380 +0.0415 +0.0655.
- **The exact recurrence beats both bf16 paths.** X > A in 19 of 20 models (pooled
  +0.0065); X ≥ R in 20 of 20 (pooled +0.025). Discordant sequences, summed over the 20
  models: A right / X wrong 35 vs X right / A wrong 294; R right / X wrong 37 vs X right /
  R wrong 1 036; A right / R wrong 953 vs R right / A wrong 213.
- Where A and X disagree the model was near a tie (median logit margin 0.0–0.9); where A
  and R disagree it was not (median 0.4–5.6, typically 2–4).
- **Decision: UNCLEAR.** FASTER-PATH FAULT needed |X − A| ≤ 0.005 (it is 0.0065, X above
  A); ROUNDING SENSITIVITY needed X ≤ A − 0.01 (X is above A). **The prediction (rounding
  sensitivity) failed:** exact arithmetic does not lose sequences — it gains them. The
  rule did not anticipate the exact path being better than the training path.
- **What the numbers say, narrowly (not a decision):** both bf16 paths lose sequences to
  rounding, and the faster path loses about four times as many as Path A (−0.025 vs
  −0.0065 against X). The faster path's mathematics is proven in float64; its larger loss
  is numerical, in the bf16 kernel on packed sequences — so it is ours to fix, not a
  property of the model. The earlier output-error check (8 sequences, first layer, mean
  relative error) was too coarse to see it.
- **Consequence for the S₅ speed claim:** "0.73–0.80 of the 4-factor time at equal token
  accuracy" stands; at the sequence level the faster path is currently 1.85 points worse
  (pooled; up to 6.6 on one model). The claim may not say "equal accuracy" without this.
- **Next, to be pre-registered before running:** localise where the faster path's extra
  error enters (per layer, per position, chunk boundaries of the packed sequences) and
  try a more accurate kernel for the packed recurrence (fla's fused-recurrent form keeps
  the state in float32), scored the same way against X.

### Fixing the faster path's sequence accuracy — pre-registered 25 October, before any run

*Question.* Why does the faster path (fused factors + ragged packing, bf16 chunk kernel)
lose ~4x more sequences to rounding than Path A, and does a different kernel fix it?

*Suspects on our side, each tested on the real trained models* (`work/check_ragged_fix.py`):
1. **Packing / indexing** — proven in float64 only on small CPU cases. Path R64 runs the
   real packed recurrence with an exact float64 kernel that honours the sequence
   boundaries; it must reproduce X (Path A, exact).
2. **Fused projections** (our concatenated short convolution) — path F (fused Path A) must
   reproduce Path A.
3. **Gate decisions flipping** between paths — a discrete change: fraction of tokens whose
   number of factors differs from Path A's, per layer, every path.
4. **Chunk density** — fla's chunk kernel solves a 64x64 triangular system per chunk and
   stores the inverse in bf16 (`solve_tril`, output dtype = input dtype). In Path A about
   two thirds of a chunk's micro-steps are closed factors (beta 0); after packing every
   micro-step is a real update, often near a reflection (beta ~ 2). Measured as the error
   of each path's recurrence output against a float64 recurrence on the same inputs, per
   layer and per quarter of the sequence.
*Candidate kernels for the packed recurrence:* **R16** — the same chunk kernel with
float16 inputs (10-bit mantissa instead of 7); **Rrec** — fla's
`fused_recurrent_gated_delta_rule` (sequential, state in float32, accepts packed
sequences). Paths scored on each learned model's full test set: A, F, X, R, R64, R16, Rrec.

*Checks per model:* G0 reload (Path A token accuracy within 0.002 of the record); G1 both
exact paths are exact (X's and R64's recurrence output within 5e-3 of float64 in every
layer and position block — without this, a swap that failed to apply would make R64 equal
R and read as a packing bug); G2 G1 can fail (Path A's error exceeds 5e-3 somewhere).

*Decision* (pooled over learned models passing G0–G2):
- **Step 1, our side, first.** PACKING BUG if agreement(R64, X) < 0.9999 or
  |seq(R64) − seq(X)| > 0.002; FUSION BUG if agreement(F, A) < 0.9999 or
  |seq(F) − seq(A)| > 0.002. Either → stop and fix our code; candidates are not judged.
- **Step 2.** A candidate is ACCURATE if seq ≥ seq(A) − 0.002 and token ≥ token(A) − 0.0001.
- **Step 3.** Timed on one model (seed 12) as in the 13 October claim (test sequences
  joined to 32 x 512 and 32 x 2048, learned gate inside the forward, median of 30 after 5
  warm-up): ADOPTED if ACCURATE and time / best fixed-4-factor time ≤ 0.90 at both sizes
  (the original "at least 10% faster" rule); if several, the fastest. None → the S₅ speed
  claim keeps its sequence-level caveat.

*Prediction (weakly held).* Step 1 clear; the faster path's extra error grows along the
sequence (chunk density); Rrec ACCURATE but slower than the bf16 chunk kernel, R16 in
between. Whether either is adopted: no prediction.

*Self-tests* P1–P4 (CPU, float64): the packed exact recurrence equals the validated
reference with sequence boundaries (0.0 error, with and without decay) and differs if the
boundaries are ignored; the swapped kernels' plumbing (fp16 receives float16 q, k, v, beta
and the same g and boundaries; recurrent gets g = 0 for an ungated layer; refusals); the
swap always undone; the exact reference from captured inputs equals Path A's maths via
the sequential reference; flips, position errors, every decision branch on known answers.
11 deliberately broken versions, all caught.

*Cost.* ~30–40 min of GPU time (20 models x 7 paths, two of them float64), GPU idle.

### Fixing the faster path's sequence accuracy — result, 25 October (applied as pre-registered)

`results/ragged_fix.{log,json}`. 20 learned models (seeds 11, 2036, 4044 skipped as
pre-registered); G0, G1, G2 passed on all 20.

**Step 1, our side: CLEAR.**
- Packing: R64 (the real packed path with an exact kernel) agrees with X on **100%** of
  predictions in every model (pooled 1.000000); same sequence accuracy (0.9956).
- Fusion: F agrees with Path A on **100%** of predictions (1.000000).
- Gate flips: **0.0** in every layer, every path, every model.
- So the faster path's sequence loss is not a bug in our packing, fusion or gating: it is
  the bf16 chunk kernel's arithmetic on the packed sequences.

**Where the error enters** (recurrence output against an exact recurrence on the same
inputs, 16 sequences, by quarter of the sequence): R starts with *less* error than Path A
(fewer chunk boundaries) but grows faster, and ends higher in the last quarter in 17 of 20
models (e.g. seed 2038: Path A 3.5e-2 → 9.0e-2, R 2.1e-2 → 1.3e-1) — consistent with the
chunk-density suspect. R16 is about ten times smaller (2–11e-3); **Rrec equals the exact
path** (1.5–1.8e-3, the bf16 output rounding alone).

**Accuracy, pooled over 20 models:**

| | A | F | X | R | R64 | R16 | Rrec |
|---|---|---|---|---|---|---|---|
| sequence | 0.9891 | 0.9891 | 0.9956 | 0.9706 | 0.9956 | 0.9957 | **0.9956** |
| token | 0.99984 | 0.99984 | 0.99993 | 0.99958 | 0.99993 | 0.99993 | **0.99993** |

Step 2: R16 ACCURATE, Rrec ACCURATE (both above Path A).

**Step 3, timing** (seed 12; time / best fixed-4-factor time):

| | 32 x 512 | 32 x 2048 |
|---|---|---|
| R (bf16 chunk, as before) | 0.79 | 0.76 |
| R16 | 0.87 | 0.85 |
| **Rrec** | **0.64** | **0.63** |

**ADOPTED: Rrec** (fla's `fused_recurrent_gated_delta_rule` for the packed recurrence).
Predictions: step 1 clear — held; error growing along the sequence — held in 17/20;
"Rrec accurate but slower" — **wrong: it is the fastest**; R16 in between — accurate, but
the slowest.

**What this changes, narrowly.** With the float32-state kernel, the faster S₅ path keeps
the training path's accuracy — in fact exceeds it (sequence 0.9956 vs 0.9891; token
0.99993 vs 0.99984), because Path A itself loses sequences to bf16 rounding — and runs at
0.63–0.64 of the best fixed-4-factor time. **Not yet checked, before this enters any
document:** (i) the baseline was the chunk kernel; a fixed-4-factor layer given the same
recurrent kernel must be timed too, or the speed-up may partly be the kernel's, not the
gate's; (ii) batch-1 latency and other batch sizes; (iii) timing on more than one model.

### Fair-baseline timing on S5 — pre-registered 25 October, before any run

*Question.* The faster path with the float32-state recurrent kernel ran at 0.63–0.64 of
the best fixed-4-factor time — but that baseline only had the bf16 chunk kernel. How much
of the speed-up is the gate's skipping, and how much the kernel's?

*Setup.* `work/time_s5_kernels.py`. Fixed 4 gets every option the faster path has:
per-factor or fused projections x chunk or recurrent kernel (4 configurations); its
fastest at each size is the baseline. Also timed: fixed 1 (both kernels, the floor), the
gated model with every factor computed (fused Path A, recurrent kernel: the gate's cost
without skipping), and the faster path with each kernel. Sizes batch {1, 8, 32} x length
{512, 2048}, test sequences joined end to end (timing only). Per size: 3 warm-up passes,
then 20 rounds with the 9 configurations in a seeded random order; a pass = 3 forward
calls; median and bootstrap 95% interval of the per-round ratio. Three trained models
(seeds 12, 13, 31). GPU idle (the script refuses otherwise).

*Decision* (per model and size). best4 = the fixed-4 configuration with the lowest
median; ratio = time(faster path, recurrent kernel) / time(best4). **GATE SAVING** if the
whole interval is at or below 0.90 (the original "at least 10% faster" rule); else NO GATE
SAVING. The claim lists the sizes with GATE SAVING on all three models, with their
ratios. Reported either way: the kernel's own effect on fixed 4 (best recurrent / best
chunk), the gate's cost without skipping, the fixed-1 floor, and the 13 October path
(chunk kernel) against the fair baseline.

*Checks.* K1 every configuration labelled "recurrent" called the swapped kernel and
every "chunk" one did not (a call counter) — otherwise a swap that silently failed would
time the chunk kernel under the recurrent label; any K1 failure means no claim from the
run. K2 the gate's mean factors per token on each timed batch (reported).

*Prediction (weakly held).* The recurrent kernel also speeds up fixed 4 at some sizes, so
the fair ratio is above 0.63; at batch 32 it is still GATE SAVING (0.55–0.80), because the
recurrent kernel's work grows with the number of micro-steps (4 per token for fixed 4,
~1.3 for the gate). Batch 1: no prediction (12 heads give the recurrent kernel little
parallel work).

*Self-tests* T1–T3 (CPU): the counted swap counts, reaches the right kernel, leaves the
kernel alone for "chunk" and is always undone; on sleeps of known length, best4 is the
fastest fixed-4 configuration (not a faster non-fixed-4 one), the ratio and its interval,
the kernel effect and the gate's no-skip cost come out right, a 0.95 ratio is NO GATE
SAVING, the 0.90 boundary, the varying and reproducible round order; joined inputs and
their refusals. 10 deliberately broken versions, all caught.

*Cost.* ~10–15 min of GPU time.

### Fair-baseline timing on S5 — result, 25 October (applied as pre-registered)

`results/s5_kernel_timing.{log,json}`. K1 passed at every size on every model (each
"recurrent" configuration called the swapped kernel, each "chunk" one did not). Gate
order on the timed batches 1.25–1.31.

Ratio = faster path with the recurrent kernel / the best fixed-4 configuration (median;
95% interval), seeds 12 / 13 / 31:

| batch x length | seed 12 | seed 13 | seed 31 | best fixed 4 | decision |
|---|---|---|---|---|---|
| 1 x 512 | 1.55 | 1.53 | 1.56 | fused, recurrent | NO GATE SAVING (slower) |
| 8 x 512 | 1.38 | 1.34 | 1.32 | fused, recurrent | NO GATE SAVING (slower) |
| **32 x 512** | **0.74** (0.74–0.75) | **0.77** (0.73–0.81) | **0.76** (0.75–0.81) | fused, recurrent | **GATE SAVING** |
| 1 x 2048 | 1.20 | 1.26 | 1.18 | fused, chunk | NO GATE SAVING (slower) |
| **8 x 2048** | **0.75** (0.75–0.77) | **0.75** (0.74–0.76) | **0.76** (0.75–0.79) | fused, recurrent | **GATE SAVING** |
| **32 x 2048** | **0.71** (0.70–0.72) | **0.72** (0.71–0.73) | **0.70** (0.69–0.71) | fused, recurrent | **GATE SAVING** |

**Claim: GATE SAVING on all three models at 3 of 6 sizes** — the three with at least
16 384 tokens per batch — at **0.70–0.77 of the best fixed-4 time (23–30% faster)**.
- **The kernel's own share.** The recurrent kernel also speeds up fixed 4 (best recurrent
  / best chunk 0.87–0.89 at these sizes), so the earlier 0.63 against the chunk-only
  baseline was partly the kernel's: 0.63 ≈ 0.88 (kernel) × 0.72 (gate).
- **Small batches are slower, by 18–56%.** There, even fixed 1 is about as slow as fixed
  4 (floor 0.73–1.01 of best4): the forward pass is bound by overheads (kernel launches,
  Python), not by the recurrence, so skipping factors cannot pay; and the faster path adds
  its own fixed cost (packing, one host synchronisation, the gate: the gated model with no
  skipping already costs 1.05–1.31x fixed 4). At batch 1 x 2048 the recurrent kernel is
  slow (1.46–1.54x the chunk kernel on fixed 4: 12 heads give it little parallel work).
- The 13 October path (chunk kernel) against the fair baseline: medians 0.86–1.02 at the
  three large sizes (below 0.90 only at 32 x 2048) — the old kernel's speed-up was mostly
  not the gate's against a fair baseline.
- Prediction: fair ratio above 0.63 — held (0.70–0.77); batch 32 GATE SAVING in 0.55–0.80
  — held.

**Accuracy beside it** (results/ragged_fix.json; matched_compute_p0.1.json): the faster
path with this kernel, pooled over 20 gated models, token 0.99993, sequence 0.9956. The
trained fixed-4 model on the same task (one run, seed 666, evaluated with the bf16 chunk
kernel): token 0.99992, sequence 0.9915. Equal at the token level; the sequence-level
comparison is not like for like (fixed 4 was not evaluated with the float32-state kernel,
and is a single run).

**S₅ speed claim, as it may now be stated:** with the float32-state recurrent kernel, the
learned gate's per-token skipping makes inference 23–30% faster than the best fixed-4
layer given the same kernels, at 16k–65k tokens per batch, on three trained models, with
token accuracy equal to fixed 4's; at 2k–4k tokens per batch it is 18–56% slower. RTX
4050 laptop GPU, inference only.

### The float32-state kernel as the default for the faster path — pre-registered 25 October

*Change.* `flash-linear-attention/fla/layers/gated_deltaproduct.py` (previous version kept as
`gated_deltaproduct.py.orig.recurrent`): a layer switch `ragged_kernel`, default
**"recurrent"** — the packed (ragged) recurrence calls fla's
`fused_recurrent_gated_delta_rule` (state in float32), exactly as path Rrec did by swapping;
**"chunk"** keeps the 13 October behaviour. Path A (training, and the non-ragged inference
path) is unchanged. `work/check_ragged_fix.py` and `work/time_s5_kernels.py` now pin
"chunk", so their already-run, pre-registered paths keep their meaning (each also contains a
check that would fail if the pin were missing: G1 and K1).

*Checks* (`python work/check_ragged.py --selftest`, real kernels, random-weight model):
- **C9** each setting calls only its kernel (a call counter on the layer module's three
  kernels), per-factor and fused; Path A never calls the recurrent kernel; the default is
  "recurrent"; an unknown name is refused.
- **C1r / C2r / C6r** with the recurrent kernel, the packed recurrence output is within
  **5e-3** (relative L2) of the float64 reference — random orders 0–4, all gates open, and
  the fused path. Judged against float64, not Path A, because Path A carries its own bf16
  error (1e-2 to 9e-2 on trained models); 5e-3 sits above bf16 output rounding (1.5–1.8e-3
  measured on 20 trained models).
- **C3r / C7r** every indexing mutant is still detected (relative difference > 0.1).
- The chunk setting keeps C1, C1c, C2, C6, C6b, C3, C7 as before; C1b, C4, C5, C8 unchanged.

*End-to-end* (`work/check_seq_accuracy.py` on seeds 12, 13, 1040; its path R is now the
default): R's sequence accuracy must equal `results/ragged_fix.json`'s Rrec within 0.001
(0.9925, 0.9960, 0.9850) and be at least Path A − 0.002 on each model.

*Decision.* All pass → the recurrent kernel is the faster path's default. Any failure → the
previous file is restored and the cause found before anything uses the faster path.

### The float32-state kernel as the default for the faster path — result, 25 October

**Adopted: the faster path's packed recurrence now uses the float32-state recurrent kernel
by default** (`ragged_kernel = "recurrent"`). Every pre-registered check passed.
- `work/check_ragged.py --selftest` (`results/check_ragged_default.log`, copied from the
  terminal): **PART 1: ALL PASS**, 35 checks. C9: each setting called only its kernel
  (per-factor and fused); Path A still calls only the chunk kernel; an unknown name is
  refused. C1r / C2r / C6r: the recurrent kernel's packed recurrence is **1.66e-3** from the
  float64 reference (bf16 output rounding), against Path A's 6.57e-3 / 7.29e-3. C3r / C7r:
  every mutant detected (0.26–0.78). The chunk setting reproduces the 13 October numbers
  exactly (C1c 7.05e-3 vs 6.57e-3). This random-weight model has no forget gate, so the
  zero-decay branch of the new code was exercised and passed.
- End-to-end (`results/seq_accuracy_default.{log,json}`; path R is the new default):

| model | Path A | R (new default) | target (Rrec, 25 Oct) | X (exact) | R vs X discordant |
|---|---|---|---|---|---|
| seed 12 | 0.9795 | **0.9925** | 0.9925 | 0.9925 | 0 / 0 |
| seed 13 | 0.9965 | **0.9960** | 0.9960 | 0.9960 | 0 / 0 |
| seed 1040 | 0.9665 | **0.9850** | 0.9850 | 0.9850 | 0 / 0 |

  R equals the pre-registered targets exactly, is at least Path A − 0.002 on every model,
  and agrees with the exact path on every sequence.
- Unchanged by this: training, Path A, and every earlier result (they were produced with
  the kernel they state). Scripts that time or score "the faster path" without pinning a
  kernel now get the recurrent one.

### Plan, 26–27 October — architecture first, medical data in parallel

*Where things stand* (measured unless marked; details in the dated entries above).
- **S₅:** gate exact allocation in 13/20 runs; 18/20 with the restart procedure
  [0.70, 0.97]. Faster path (fused + ragged, float32-state recurrent kernel, the
  default since 25 Oct): sequence accuracy equal to the exact path (0.9956 pooled
  over 20 models); 0.70–0.77 of the best fixed-4 time at ≥ 16k tokens per batch
  (3 models); 18–56% slower at 0.5k–4k tokens. Inference only.
- **Boxes:** gate at γ 0.003 — GATE WORKS (late E 0.851 at 1.395 factors per
  token; notional, the gated model itself is 5–11% slower). Layer built at the
  gate's order, [2, 1] — HOLDS (0.877 vs 0.855, 8 runs each) and 0.793 / 0.895 /
  0.725 of fixed 2's time (batch-64 inference / batch 1 / training step), pure
  PyTorch float32, RTX 4050.
- **A₅:** the gate stops at 3; the predicted 2 is not confirmed.
- **Documents:** progress deck `presentation/Progress_Review_Oct2026.pptx` (+ .pdf,
  committed 26 Oct) and the Claude Docs progress review, both up to 25 Oct.

*Decision, 26 October.* The learned gate is not run on any new task until the
architecture items below have met their finish lines or had their fallbacks
recorded. A gate result on a new task must be attributable to the task, not to a
known defect of our training setup. The medical task's data pipeline and its
fixed-order sweep do not use the gate and go ahead in parallel; GPU nights go to
the architecture items first.

*Architecture finish lines.* Each gets its own full pre-registration (thresholds,
runs, cost) before its first run; what is written here is the target.
1. **Penalty strength without a search.** A rule, fixed before the medical gate
   run, that sets γ from quantities available during training. It passes if
   (a) applied to existing logs it would have chosen a working γ on both S₅
   (γ 0.1, the recipe) and Boxes (0.003 worked, 0.1 did not), and would not have
   chosen a setting that collapsed A₅ — retrospective, so only a screen; and
   (b) run once, with no search, on the medical task it gives GATE WORKS under
   that task's pre-registered rule. The penalty-scale explanation of 23 October
   failed its own test on 24 October; no rule may rest on it. Fallback if no rule
   passes: γ chosen on a development split from a fixed grid (the Boxes
   procedure), stated as a limitation.
2. **Cut-and-fine-tune on Boxes.** Build [2, 1] from the trained γ-0.003 gated
   models (remove the second layer's second factor, open on 0.04–6.6% of its
   tokens, and the gate) and fine-tune briefly. Target: median late E at or above
   the [2, 1] bar (fixed-2 median − 0.03) at clearly lower total training cost than
   a gate run plus [2, 1] from scratch. Fine-tune length and the cost threshold are
   written before the run.
3. **Closed factors reopening.** A closed factor's logit sits at −6 to −70 with
   effectively zero gradient (Boxes γ 0.1); on A₅ the gate trims greedily and keeps
   one spare factor. The logit floor is the prepared fix, held back. Worked on only
   if item 1's analysis implicates it; one change at a time.
- *Watch items, not fixes:* the first layer's gate reads only the token, so it can
  allocate by word type and nothing finer; Boxes timings use the pure-PyTorch
  recurrence, not the fla kernels; at batch 1 only the built-layer route saves
  time.

*Medical application* (chosen 23 Oct; data work started 26 Oct). Task: per patient,
a time-ordered stream of visits written as short sentences; query: "which
medications is the patient on after visit k?" — the Boxes structure, with
medications as the contents and starts and stops as the operations. Train on short
histories, test on longer ones.
- **Synthea** (synthetic, Apache 2.0, no permission needed): main training data,
  generated by us with a fixed seed (needs Java 17+; CSV export is off by default).
  The 100-patient sample CSV ("latest") is in `synthea_sample_data_csv_latest/`
  (git-ignored), for design only. First look, computed 27 Oct from
  `medications.csv` and `encounters.csv` (111 patients): 152 distinct drugs; per
  patient, median 6 distinct drugs over the history and median 2 active at a random
  prescription time (p90 5, max 15); median 33 encounters, 28% of them with a
  prescription; **65% of prescription rows renew a drug already being taken**
  (START equals the previous STOP), i.e. medication events that do not change the
  list; one patient has 1 302 prescription rows, so histories need windows.
- **MIMIC-IV 3.1** (PhysioNet, credentialed): the real-data test, hosp module
  (prescriptions with starttime/stoptime, pharmacy, emar, admissions, patients).
  Status 27 Oct: Utkarsh's CITI training ("Data or Specimens Only Research" +
  "Conflicts of Interest", via MIT Affiliates) done, credentialing submitted with
  Anand Kumar M as reference (informed); Shashwat applying separately; approval
  expected in 1–2 weeks, then sign the DUA.
- **n2c2 2022 Track 1 (CMED):** registration closed in 2022 and no post-challenge
  access route was found; treated as unavailable unless the organisers' discussion
  group says otherwise. Not needed for the plan.
- **Data rules (PhysioNet DUA and its guidance on online services):** credentialed
  data never inside the repo folder, never in a cloud-synced folder, never shared
  (each person has their own access), and never sent to an online service —
  Claude included. Code is written in the session, run locally, and only aggregate
  numbers come back. Synthea has no such restriction. If results are published,
  the code goes to an open repository (DUA item 9). Results that use MIMIC-IV cite
  the dataset (v3.1), the 2023 Scientific Data paper and PhysioNet.
- **First medical experiment:** a fixed-order sweep (1, 2, 3 factors at equal
  parameter count), designed like the Boxes sweep and pre-registered before it
  runs. If one factor matches two, the gate has nothing to save on this task.

*Order of work (27 Oct):* (i) penalty-strength analysis on existing logs (no GPU);
(ii) cut-and-fine-tune: pre-register, smoke, run (one night); (iii) medical data
pipeline and Synthea generation, in parallel; (iv) medical fixed-order sweep;
(v) the gate on the medical task only after (i) and (ii) pass or their fallbacks
are recorded. Postponed: revising the mid-semester report; the faster path's
small-batch overhead; A₅.

### Penalty strength without a search (finish line 1) — amendment and screen, pre-registered 27 October, before any analysis

*Recorded before anything was computed from the logs. While the log formats were
being checked, the S₅ sweep log's late fixed-3 and fixed-4 losses were seen
(`results/sweep_p0.1.log`); predictions below that use them are marked.*

**Amendment to finish line 1(a), three changes.**

1. **A₅ leaves the screen for size rules.** Finish line 1(a) asked that a rule
   "would not have chosen a setting that collapsed A₅". On present evidence a rule
   that sets only the size of γ cannot be relied on to meet this. Under the current
   recipe (penalty from step 1, 4 000-step ramp) A₅ fell to 1 factor by step 250,
   when the effective γ was about 0.006 (3/3 runs at γ 0.1), and a gate 10× slower
   only moved the collapse to step 500 (Part 3e, "The A₅ experiment, first
   attempt"): the outcome is decided by when the penalty acts relative to the task
   starting to learn, not by its final size. Not proven: no A₅ run under this
   recipe used a final γ below 0.1. Size rules are therefore judged on Boxes and S₅
   only. **Penalty timing becomes a separate architecture item (1b)** and is not
   part of this round (one change at a time). The A₅ timing measurement under R2
   below is reported as information only.
2. **S₅ range narrowed.** A rule's S₅ value is a PASS only within a factor of 2 of
   the recipe's γ 0.1, i.e. **[0.05, 0.2)**. Anything else is UNTESTED and leads to
   a separate pre-registered S₅ check run, not to a verdict.
3. **Boxes labels: one rule for every γ, fixed now — and defined after the fact,**
   since every Boxes result at these γ is already known. The 24 October rule alone
   (median late E ≥ 0.825 and order ≤ 1.6) would label γ 0.1 WORKS (final stage:
   late median 0.842, order 1.03), which would remove the Boxes test. Label used:
   **WORKS** = median late E ≥ 0.825 **and** not significantly below fixed 2
   (one-sided exact Mann–Whitney p ≥ 0.05 against all 8 fixed-2 runs: 5 sweep +
   3 follow-up); otherwise **LOSES**. A γ with ≤ 3 runs is marked probe-only. All
   runs of the 22 October gate recipe at a γ are pooled (probe and final: 0.001 → 3
   runs, 0.003 → 8, 0.01 → 2, 0.03 → 2, 0.1 → 7); the final-stage-only label and the
   plain 24 October label are reported beside it. The label has no order condition;
   every tested γ ended at ≤ 1.52 factors per token, so this changes no label.

**How a rule's γ is scored** (late E = mean E over the last 4 quick evaluations on
the test split).
- **Boxes ranges:** each tested γ covers up to the geometric midpoint with its
  neighbours, and half a decade beyond the end values: 0.001 → [0.00032, 0.0017),
  0.003 → [0.0017, 0.0055), 0.01 → [0.0055, 0.017), 0.03 → [0.017, 0.055),
  0.1 → [0.055, 0.32). A rule landing in a WORKS range passes Boxes, in a LOSES
  range fails it; outside all ranges, UNTESTED.
- **S₅:** [0.05, 0.2) PASS; elsewhere UNTESTED.
- **Verdict per rule:** PASS = Boxes passes and S₅ PASS. FAIL = Boxes fails.
  INCONCLUSIVE otherwise (an S₅ UNTESTED goes to the S₅ check run).
- If no rule passes and none is INCONCLUSIVE, the fallback of finish line 1 is
  recorded (γ from a development split over a fixed grid, stated as a limitation).

**Candidate rules.** "Reference" = the full-order model on the same task (fixed 4
on S₅, fixed 2 on Boxes); "late" = logged points after 75% of training; task loss
only, penalty excluded.
- **R1, loss scale:** γ = κ × the reference's late training loss. κ is fitted once on
  Boxes (Boxes gets exactly 0.003) and frozen, so Boxes is not a test of R1. S₅ PASS
  iff L_ref(S₅) / L_ref(Boxes) ∈ [16.7, 66.7).
- **R2, tolerance controller (no fitted constant):** γ rises while the gated run's
  late task loss ≤ (1 + τ) × the reference's, and falls otherwise; **τ = 0.5**.
  Scored open-loop: r(γ) = median late task loss of the gated runs at γ / median
  late loss of the reference. Boxes: R2 lands in the range of the largest tested γ
  with r ≤ 1.5, provided every smaller tested γ also has r ≤ 1.5 (else
  INCONCLUSIVE); if no γ has r ≤ 1.5, UNTESTED (below 0.001). Robust only if the
  Boxes result is the same at τ = 0.25 and τ = 1.0. **S₅ cannot reach PASS from
  existing logs** (only γ 0.1 has been run, so whether the controller would stay
  below 0.2 is unknown): reported as consistent (r ≤ 1.5 for the exact runs) or
  not, and in either case S₅ is UNTESTED. Information only: r for the exact and the
  failed runs separately, and, for each failed S₅ run and each collapsed A₅ run, the
  first logged step with r > 1.5 against the step at which the order fell to its
  final value (A₅ reference: the two γ-0 runs of `gate_a5_smoke_gamma`; S₅
  reference: the fixed-4 sweep run, logged every 1 000 steps, too coarse to resolve
  a collapse by step 500 — stated with the result).
- **C0, loss gap (control, not adoptable — it rests on the 23 October explanation):**
  γ = late L(fixed max − 1) − late L(fixed max), κ = 1 as hypothesised. If C0
  passes, the screen cannot tell a rule whose explanation failed from a sound one,
  and the medical run carries the weight. No robustness check (a multiplier on γ
  cannot stay inside a range only 4× wide unless it is centred on it).

**Data.** Boxes: fixed 2 = 8 runs (`boxes_order.json` n_h 2, seeds 0–4;
`boxes_gate.json` fixed22, seeds 5–7); fixed 1 = 5 sweep runs; gated runs from
`boxes_gate.json`; losses are 500-step averages. S₅: fixed 3 and fixed 4 from
`sweep_p0.1.log` (one run each, single-batch losses every 1 000 steps); gated runs at
γ 0.1 = `gate_early_probe_B` (3), `gate_early_B20` (20), `gate_B_saved` (3),
`gate_restart` (20 final attempts), single-batch losses every 2 000 steps late in
training; exact = corr ≥ 0.99 and token ≥ 0.99. S₅ late losses are therefore
noisier than Boxes'; stated with every S₅ number.

**Predictions (weakly held).** R1 fails on S₅ (the two references' late losses are
of similar size, not 17–67× apart; informed by the S₅ log lines seen). R2 lands in a
WORKS range on Boxes; S₅ UNTESTED by construction. C0 lands in the 0.003 range on
Boxes and inside [0.05, 0.2) on S₅ (S₅ part informed by the log lines seen), i.e.
the control passes — which would make a pass by any rule weak evidence.

**Code.** `work/analyse_penalty_rules.py` (CPU only), `--selftest` with known-answer
checks for the ranges, labels, the one-sided exact Mann–Whitney p, late averages,
r(γ) and the controller's landing range, R1's ratio test, C0, and the timing
read-out — each confirmed to fail against a deliberately broken version. Results to
`results/penalty_rules.{json,log}`. Self-test results are shown before the analysis
is run.

*Self-test, 27 October (`results/penalty_rules_selftest.log`):* 32 synthetic checks
and 14 anchors (earlier recorded numbers reproduced from the real files) pass; 14 of
14 deliberately broken versions caught. **Correction found by an anchor:** the
23 October entry's "one-sided Mann–Whitney p = 0.014" (γ 0.1 final stage against the
5 sweep fixed-2 runs) was the normal approximation without continuity correction,
not the exact value. Exact: **4/252 = 0.016** (U = 2 of 25 pairs; scipy's exact
method agrees). The conclusion (below fixed 2) is unchanged. The two-sided 0.69
against fixed 1 reproduces exactly.

*Second amendment, 27 October (20:30), after the self-test and before the analysis.*
Two changes; nothing has been computed from the screen yet.

**1. Predictions restated in the verdict categories** (they replace the predictions
above, which said "fails" where the rule's own categories say UNTESTED):
- **R1:** Boxes PASS by construction (κ is fitted there), provided γ 0.003 is labelled
  WORKS; S₅ value ≈ 0.003 × 1.4 ≈ 0.004 (the loss ratio informed by the S₅ log lines
  already seen) → **UNTESTED → INCONCLUSIVE**. Wrong if the S₅ value lands in
  [0.05, 0.2), or if γ 0.003 is labelled LOSES (then R1 is FAIL).
- **R2:** lands in the 0.001 or 0.003 range on Boxes, labelled WORKS, the same at
  τ 0.25 and 1.0 → Boxes PASS; S₅ UNTESTED by construction → **INCONCLUSIVE**. Wrong if
  it lands in a LOSES range, is not monotone, or is not robust.
- **C0 (control):** Boxes ≈ 0.002 → 0.003 range → PASS; S₅ ≈ 0.11 (informed) → PASS →
  **PASS**, i.e. the control passes the screen.
- **Labels (weakly):** 0.001 WORKS (probe-only), 0.003 WORKS, 0.01 LOSES (probe-only),
  0.03 LOSES (probe-only), 0.1 LOSES.

**2. What follows each outcome — S₅ check runs, pre-registered now.**

*Who enters.* A rule enters the S₅ check if its Boxes status is PASS (for R2: PASS
and robust) and its S₅ status in the screen is UNTESTED. **C0** enters if its Boxes
status is PASS, whatever its S₅ screen status, as a candidate labelled *an empirical
rule whose original explanation (23 October) failed*; in the screen itself it stays
a control. A rule with Boxes FAIL or INCONCLUSIVE does not enter, and is not
adopted.

*Arms.* Each arm: the S₅ recipe of `gate_early_B20` unchanged except for the
penalty — p = 0.1, 20 000 steps, batch 128, lr 1e-3, 1 layer 12 × 32, maximum order
4, open start (bias 4), hard straight-through gates from step 1, first factor always
on, `--arms learned` — **20 runs, seeds 11–30** (the seeds of the 13/20 reference).
Before any arm, the step-1 fingerprint must MATCH `gate_early_B20` for all 20 seeds.
**No restarts:** the restart threshold (order 1.20 at step 500) was calibrated on
γ 0.1's ramp and means nothing at another penalty.
- **R1 arm:** γ fixed at R1's S₅ value as computed by the analysis (rounded to 3
  significant figures), ramped over 4 000 steps from step 1 as in the recipe.
- **C0 arm:** γ fixed at C0's S₅ value, same ramp. (It will be close to 0.1, so this
  arm is largely a replication of the 13/20; that is accepted.)
- **R2 arm — a real controller, replacing the ramp.** γ starts at 1e-4. Every 250
  steps, L̄ = mean training task loss over those 250 steps is compared with the
  reference loss at that step, interpolated log-linearly in step between the
  reference's logged points; if L̄ ≤ (1 + τ) × reference, γ ← γ × √2, otherwise
  γ ← γ / √2; γ kept within [1e-5, 1]. τ = 0.5. The doubling time (500 steps)
  takes γ from 1e-4 to 0.1 in about 5 000 steps, comparable to the recipe's ramp.
  These constants are fixed now, for every task. S₅ reference: the fixed-4 sweep
  run (`sweep_p0.1.log`, single-batch losses at steps 1 and every 1 000; one run),
  stated as a limitation. γ is logged at every update. Because a controller moves γ
  over time, the R2 arm is not a pure size rule: its result cannot separate size
  from timing (item 1b), and is stated so. Code (`exp_gate_train.py
  --gamma_controller`) gets its own self-tests, each confirmed to fail on a broken
  version, and a smoke run before the arm.
- **R2 on Boxes, closed loop** (recommended, since the screen scored R2 open-loop
  from fixed-γ runs): the same controller in `exp_boxes_gate.py`, reference = the
  median curve of the 8 fixed-2 runs, 5 runs (seeds 10–14), 16 000 steps; passes if
  labelled WORKS by the Boxes label and median order ≤ 1.6.

*Pass rule per S₅ arm.* A run is **exact** if, under hard gates on the test set,
transpositions (D = 1) receive a mean order in [0.99, 1.01], 5-cycles (D = 4) a mean
order in [3.99, 4.01], and token accuracy ≥ 0.99. (Stricter than the corr ≥ 0.99
used before, which a run at 2.199 also satisfies.) Reported: k/20 with a Wilson 95%
interval, the sorted mean orders, and failures by kind (5-cycles under-allocated;
transpositions over-allocated; task not learned). **PASS:** k ≥ 13 (at least the
recipe's own rate at γ 0.1). **FAIL:** k ≤ 6 (one-sided Fisher exact p < 0.05 against
13/20). **INCONCLUSIVE:** 7–12, treated as not passing; no further runs.

*Decision after the check runs.* A rule is **adopted** for the medical gate run if
its Boxes status is PASS and its S₅ check (or its S₅ screen status, for a rule that
did not need the check) is PASS; R2 additionally needs its Boxes closed-loop check.
If several qualify: R2 (no fitted constant) before R1 (one constant fitted on Boxes)
before C0 (explanation failed). If none qualifies: the finish-line fallback (γ on a
development split from a fixed grid), stated as a limitation. Penalty timing (item
1b) is not affected by this decision.

*Predictions (weakly held).* R1 arm (γ ≈ 0.004): k < 13, mostly transpositions
over-allocated; wrong if k ≥ 13. C0 arm: k in 7–17, consistent with 13/20. R2 arms:
no prediction.

*Cost.* ~5.8 h per S₅ arm (B20: ~17.5 min per run); R2 adds code, self-test and a
~20-min smoke; R2 on Boxes ~3 h. Two to three GPU nights, after the cut-and-fine-tune
night.

### Penalty strength without a search — screen result, 27 October (applied as pre-registered)

`results/penalty_rules.{json,log}`, `work/analyse_penalty_rules.py --run` (it re-runs the
self-test first and refuses to continue if it fails). CPU only, existing files only.

**Boxes labels** (all runs of the 22 October recipe pooled; late E = mean of the last 4
quick evaluations; one-sided exact Mann–Whitney against the 8 fixed-2 runs, median 0.855):

| γ | runs | late E, sorted | median | p (below fixed 2) | label | 24 Oct rule | order |
|---|---|---|---|---|---|---|---|
| 0.001 | 3 | 0.784 0.871 0.890 | 0.871 | 0.54 | WORKS (probe-only) | WORKS | 1.41–1.52 |
| 0.003 | 8 | 0.697 0.767 0.850 0.851 0.858 0.862 0.876 0.876 | 0.854 | 0.44 | WORKS | WORKS | 1.31–1.46 |
| 0.01 | 2 | 0.753 0.842 | 0.797 | 0.20 | LOSES (probe-only) | not met | 1.31–1.32 |
| 0.03 | 2 | 0.719 0.883 | 0.801 | 0.44 | LOSES (probe-only) | not met | 1.09–1.13 |
| 0.1 | 7 | 0.683 0.788 0.842 0.852 0.855 0.856 0.889 | 0.852 | 0.31 | **WORKS** | WORKS | 1.03–1.09 |

(Final-stage runs only: 0.003 WORKS, 0.1 WORKS. Fixed 1 for comparison: median 0.799,
p = 0.11 — LOSES by the bar only.)

- **The label did not do what it was added for.** γ 0.1 is labelled WORKS: against all
  8 fixed-2 runs it is not significantly below (p = 0.31); against the 5 sweep runs alone
  it was (exact p = 0.016). The three later fixed-2 runs (0.675, 0.792, 0.836) widen the
  reference. Prediction "0.1 LOSES" — **failed**.
- **The labels are not monotone in γ** (WORKS, WORKS, LOSES, LOSES, WORKS). The two LOSES
  rest on 2 runs each, and on the bar, not on significance (p 0.20 and 0.44). At these run
  counts Boxes accuracy does not rank γ between 0.001 and 0.1; what does separate them is
  the order (1.4 at 0.003, 1.03 at 0.1) and the training loss (below). So the Boxes half
  of this screen is weak: it can fail a rule only in the 0.01 and 0.03 ranges.
- Not re-litigated: the 23 October decision (LOSES ACCURACY at γ 0.1) was made under the
  rule then registered and stands as the record of that decision.

**Rules.**
- **R1 — INCONCLUSIVE** (as predicted). Late training loss of the references: Boxes fixed 2
  0.00293 (8 runs), S₅ fixed 4 0.00288 (1 run, single-batch values); ratio 0.98 → S₅ γ
  0.00295 → UNTESTED. (The predicted 0.004 used Boxes' final rather than late losses.)
- **R2 — INCONCLUSIVE; prediction failed.** r = 1.14 / 1.18 / 1.61 / 1.37 / 3.07 at γ
  0.001 / 0.003 / 0.01 / 0.03 / 0.1: not monotone at τ 0.5 (0.01 above 1.5, 0.03 below);
  τ 0.25 → 0.003 range, τ 1.0 → 0.03 range — not robust. The break is at the two 2-run
  cells. On S₅, R2 is consistent (exact runs at γ 0.1: median r 1.22; failed runs
  r 165–1 212).
- **C0 (control) — PASS** (as predicted). Boxes 0.00178 (0.003 range, just above the
  0.0017 edge; the 0.001 range is also WORKS); S₅ 0.113 → PASS. The control passes, so a
  pass in this screen is weak evidence for any rule.

**Timing read-out (information only).**
- S₅, 10 failed runs at γ 0.1: the order settled by step 500–750 in 8 (1 250 and 2 000 in
  the others); r first exceeds 1.5 at step 1 000 — the first step after step 1 at which
  the fixed-4 reference was logged. The reference is too coarse to say whether a
  controller would have acted in time.
- A₅, 3 collapsed runs: settled at 1 factor by step 250; r first exceeds 1.5 at step
  2 000, when the γ-0 references learn the task — about 1 750 steps after the collapse.
  A controller that watches the task loss sees an A₅ collapse only after the factors have
  closed; recovering would need closed factors to reopen (item 3) or a different start
  (item 1b).

**What follows, as pre-registered (second amendment).** R1 (Boxes PASS, S₅ UNTESTED) and
C0 (Boxes PASS; labelled *an empirical rule whose original explanation failed*) enter the
S₅ check: 20 runs each, seeds 11–30, γ fixed at **0.00295** (R1) and **0.113** (C0), no
restarts, PASS k ≥ 13 / FAIL k ≤ 6 exact. R2 does not enter (Boxes INCONCLUSIVE, not
robust), and its Boxes closed-loop check does not run. Item 3 is not started on this
evidence alone: the timing read-out bears on controllers, and the controller rule is out
of this round.

*Clarifications before the S₅ check runs (27 October, 21:10).* (i) The step-1 fingerprint
is judged on the step-1 task loss and order, which the initial weights and first batch fix;
the gate's |W| is logged after the first update, which includes the penalty, so a
difference in |W| alone is reported, not counted as a mismatch. (ii) The stricter "exact"
criterion reproduces the references: 13/20 (`gate_early_B20`) and 18/20 (`gate_restart`),
the same counts as before. (iii) Commands, as `gate_early_B20` (arm B of
`work/run_gate_early_penalty.sh`) with only γ changed: `--arms learned --gammas <γ>
--budget_warmup 0 --budget_ramp 4000 --min_order 1 --gate_init repaired --hard_froms 1
--log_dense_until 4000 --seeds 11..30`, preceded by the same command with `--steps 1
--fingerprint results/gate_early_B20.json`.

### Cut-and-fine-tune on Boxes (finish line 2) — pre-registered 27 October, before any run

*Question.* The gate at γ 0.003 points to [2, 1] (second layer's second factor open on
0.04–6.6% of tokens). Can a gated model be turned into [2, 1] by cutting it and
fine-tuning briefly — at [2, 1]-level accuracy and clearly lower total cost than a gate
run (34.7 min) plus [2, 1] from scratch (23.6 min)?

*Setup.* `work/exp_boxes_cut.py` (imports `exp_boxes_gate.py`; Boxes label and exact
Mann–Whitney from `analyse_penalty_rules.py`). Parents: the 8 saved γ-0.003 gated models
(`checkpoints/boxes_gate/learned_g0.003_seed{0,1,2,10..14}.pt`), each refused unless it
is a γ-0.003 gated model of this build.
- **Cut.** First layer: gate removed, both factors always on. Second layer: gate
  removed and the branch rebuilt with one factor — factor 0's rows of the k, v and β
  projections and its channels of the k and v short convolutions kept, factor 1's
  dropped (the layout is factor-major: `reshape(B, T, n_h, H, dh)`). Everything else
  copied. MLP width stays the parents' (422), so the cut model has fewer parameters
  than [2, 1] from scratch (width 522) — stated with the result.
- **Fine-tune.** The settings of every Boxes run (batch 64, AdamW lr 1e-3 constant,
  betas 0.9/0.95, weight decay 0.01, warm-up 200, clipping 1.0), a fresh optimiser
  (none was saved), and a data order different from the parent's
  (generator seed (seed + 500 009) × 7 919 + 1).
- **Arms, 8 runs each:** **cut0** — no fine-tune, scored by one quick evaluation;
  **cut2000** — 2 000 steps, quick evaluation every 250; **cut4000** — 4 000 steps, every
  500; **scratch4000** (control) — the same cut architecture from random weights, seeds
  0–7, 4 000 steps, every 500. Late E = mean of the last 4 quick evaluations (the same
  500 examples per bucket as every Boxes run); for cut0, the single evaluation.
- **Reported beside the decision:** each parent's own quick-evaluation E (learned
  gates) next to its cut0 E (the size of the cut's shock); full-test E; Mann–Whitney
  against the 8 [2, 1] runs from scratch (median 0.877); training and evaluation
  minutes separately; sorted paired differences. Cut models are saved
  (`checkpoints/boxes_cut/`) for timing later.

*Decision, per arm.* **Passes** = the Boxes label is WORKS (median late E ≥ 0.825 and
one-sided exact Mann–Whitney p ≥ 0.05 against the 8 fixed-2 runs) **and** it keeps the
parent's accuracy: the median over the 8 pairs of (arm late E − parent late E) is at least
−0.03. (The label alone is weak — the screen showed it cannot reject γ 0.1 — so the
paired condition is the real test.) For scratch4000, which has no parents: median late
E − median parent late E ≥ −0.03.
- **CUT WORKS** at L* = the shortest of 0 / 2 000 / 4 000 steps that passes, provided
  scratch4000 does not pass. The standard procedure becomes gate run → cut → L*
  fine-tune; total cost reported against gate run + [2, 1] from scratch.
- **NOT ATTRIBUTABLE** if scratch4000 also passes: 4 000 steps from scratch would be
  enough, and the gate run's weights are not shown to matter.
- **CUT LOSES** if no cut arm passes: our setup first (fresh-optimiser shock, learning
  rate), then [2, 1] from scratch stays the procedure.
- *Cost criterion* is met by construction (≤ 4 000 steps = 25% of a from-scratch run);
  measured minutes are reported.

*Prediction (weakly held).* cut0 fails the paired test (the first layer is forced
open on the 0–33% of tokens where its gate was closed); cut2000 passes → CUT WORKS at
2 000; scratch4000 well below the bar.

*Self-tests* (`--selftest`, CPU; the script runs them before any training and refuses
on failure). C1: the cut model equals its parent with the first layer's gates forced
open and the second layer's factor 2 forced closed, in float64 (< 1e-9); C1b/C1c:
controls that differ (factor 2 open; the wrong layer closed). C2: layer orders [2, 1],
no gate modules; C2b: parameters = parent − gates − the cut layer's factor 1; C2c: a
parent missing a tensor is refused. C3: a γ-0.003 checkpoint reloads exactly; another γ
or build is refused. C4: the fine-tune's late E is the mean of the last 4 evaluations
(known values); C4b: its data order differs from the parent's; C4c/C4d: cut0 trains
nothing and evaluation changes no weight. C5: every decision branch on known answers.
Deliberately broken versions, each must be caught: the cut applied to the first layer,
factor 1 kept instead of factor 0, interleaved rows, the convolution's other half, the
parent's data order, late E from the first evaluations, a zero paired tolerance, the
longest passing length chosen, the control ignored. Smoke: `--smoke` (parent seed 10,
100 steps per arm, evaluation every 25).

*Cost.* About 2.5 h of GPU time (8 × [~0.5 + ~3.5 + ~7 + ~7] min).

*Order of GPU work (decided 27 October).* Tonight: cut-and-fine-tune if its self-test
and smoke pass, then the S₅ check for R1 (`work/run_s5_check.sh`, `ARMS=R1`, ~5.8 h);
otherwise the S₅ checks alone. The C0 arm follows on the next free night.

*Amendment, 27 October (22:20), after a CPU smoke and before any GPU run.* Smoke in
Claude's workspace (CPU PyTorch from conda-forge; real Boxes data; parent seed 10; 100
steps per arm; `results/boxes_cut_smoke_cpu.log`): self-test 18 checks pass, 10 of 10
broken versions caught; the real checkpoint reloads and passes the build check; the cut
model equals its parent with the gates forced, to float32 rounding (relative 1.4e-7);
**417 920 parameters** against 469 120 for [2, 1] from scratch; every arm ran, saved and
was summarised. One fix: the control read its MLP width from parent seed 0's checkpoint,
which the smoke copy lacked; it now reads it from the first parent the run loads (same
value, 422). **Change to the decision:** cut0's paired baseline is now the parent's own
quick-evaluation E under its learned gates — the same weights and the same examples —
instead of its late average. Reason: cut0 is one evaluation of the parent's final
weights, while the late average mixes four earlier states; on the smoke seed they differ
(final weights 0.895, late average 0.862), so the registered comparison would have read a
change of −0.023 as +0.010. Like-for-like, and stricter here. The fine-tuned arms keep the
late-average pairing. Smoke numbers are not evidence (one seed, 100 steps); the
prediction is unchanged.

### S₅ check for R1 — result, 28 October (applied as pre-registered)

`results/s5check_R1.{json,log}`, read-out `results/s5check_R1_readout.txt`
(`analyse_penalty_rules.py --s5check`, self-test passed first). Driver
`work/run_s5_check.sh`; step-1 fingerprint against `gate_early_B20`: **MATCH on all 20
seeds** (task loss and order identical; |W| within 0.8%, as expected from the penalty in
the first update). γ 0.00295, the `gate_early_B20` recipe otherwise, seeds 11–30, 20 000
steps, 17.7 min per run (B20: 16.2).

- **0 of 20 exact** [0.00, 0.16] (Wilson 95%); one-sided Fisher p = 6.4e-6 against 13/20.
  **Decision: FAIL** (k ≤ 6). R1 is not adopted.
- Every run learned the task (token accuracy 0.9972–0.99997, sequence 0.908–0.998) and
  every failure is the same kind: **transpositions over-allocated**. Final mean order 4.000
  in 18 runs, 3.82 and 3.73 in two (seeds 12, 24: transpositions at 3.80 and 3.70);
  5-cycles at 4.000 in all 20.
- **Why — measured, and ours.** Largest halting logit and saturated fraction (λ exactly 1),
  medians over the 20 runs, against `gate_early_B20` (γ 0.1, same seeds):

  | step | γ 0.1: zmax | γ 0.1: saturated | γ 0.00295: zmax | γ 0.00295: saturated |
  |---|---|---|---|---|
  | 250 | 4.0 | 0 | 6.7 | 0 |
  | 500 | 4.1 | 0 | 20.2 | 0.47 |
  | 1 000 | 7.0 | 0 | 22.0 | 0.72 |
  | 4 000 | 7.6 | 0 (max 0.02) | 21.8 | 0.74 |

  With the weak penalty the task gradient drives the logits past the float32 saturation
  point (17.33) within 500 steps; about three of the four factors are then pinned open with
  zero gradient for the rest of training (0.75 = every optional factor). At γ 0.1 the
  penalty holds the logits near 4–8 while the allocation forms. The same lock as the
  September warm-up (bf16) and the A₅ γ-0 runs (float32): a property of our unbounded gate
  under Adam, not of DeltaProduct.
- **What it says about the rules.** On S₅ the penalty's size matters mainly early, to keep
  the gate out of saturation while the task is learned; a rule that sets a small γ needs the
  gate bounded (the logit wall, Part 3e) or a different start (item 1b). Not tested here;
  one change at a time.
- **Prediction** (k < 13, mostly transpositions over-allocated): held — more strongly than
  predicted (0/20, all over-allocated).

### Cut-and-fine-tune on Boxes — result, 28–29 October (applied as pre-registered; one deviation, ours)

`results/boxes_cut.{json,log}`; `work/exp_boxes_cut.py`. Recomputed independently from the
JSON on 29 October; it matches the run's own summary.

| arm | late E (sorted) | median | p (below fixed 2) | label | paired change, sorted | median | within −0.03 |
|---|---|---|---|---|---|---|---|
| cut0 | 0.551 0.615 0.778 0.853 0.872 0.878 0.889 0.920 | 0.863 | 0.48 | WORKS | −0.250 −0.169 −0.044 −0.023 −0.019 −0.004 −0.001 +0.010 | **−0.021** | 5/8 |
| cut2000 | 0.674 0.750 0.853 0.879 0.889 0.891 0.898 0.915 | 0.884 | 0.71 | WORKS | −0.023 −0.017 −0.009 +0.014 +0.015 +0.029 +0.047 +0.057 | +0.014 | 8/8 |
| cut4000 | 0.676 0.784 0.860 0.867 0.870 0.886 0.906 0.921 | 0.869 | 0.78 | WORKS | −0.021 −0.005 −0.002 +0.009 +0.017 +0.017 +0.056 +0.064 | +0.013 | 8/8 |
| scratch4000 | 0.593 0.653 0.675 0.695 0.716 0.716 0.727 0.806 | 0.705 | 0.003 | LOSES | (unpaired) | −0.149 | 0/8 |

(cut0 paired with the parent's own quick-evaluation E under its learned gates, as amended
27 Oct before the run; the fine-tuned arms with the parent's late average. Against the 8
[2, 1] runs from scratch, median 0.877, reported only: p = 0.25 / 0.75 / 0.40 / 0.001.)

- **Decision: CUT WORKS at 0 fine-tune steps** — cut0 is the shortest arm that passes, and
  the scratch control does not pass. Attribution holds: the same architecture trained from
  random weights for 4 000 steps reaches only 0.705, so the accuracy is carried by the gate
  run's weights. Cost of the chosen procedure: one evaluation (the gate run already exists).
- **Prediction** (cut0 fails the paired test; CUT WORKS at 2 000): **failed** — cut0 passes.
- **But narrowly, and not uniformly.** cut0's median paired change (−0.021) clears the −0.03
  bar by 0.009, and two of eight parents lose heavily: seed 12 0.865 → 0.615, seed 13
  0.721 → 0.551. A 2 000-step fine-tune repairs both (all 8 within −0.03, worst −0.023).
  The verdict stands as registered; the spread is reported with it.
- **Deviation, ours: the run trained and evaluated in float64.** The self-test sets torch's
  default dtype to float64 for its exactness check and restored it only if nothing raised;
  one deliberately broken version raises inside that block, so the default stayed float64
  for the whole run (confirmed: the leak reproduces; every saved cut model is float64, the
  parents float32; the CPU and GPU smokes gave bit-identical scores). Every other Boxes run
  is float32. Consequences:
  - *Decision unaffected.* cut0 is evaluation only; re-scored in float32 on 29 Oct
    (`work/diagnose_boxes_cut.py`, CPU, `results/boxes_cut_diagnostic.{json,log}`), each
    parent's score and each cut0 score is identical to 4 decimals in float32 and float64,
    and to the run's record.
  - *Minutes are not the method's cost.* float64 made the training 5× slower (0.42 s per
    step against ~0.085 for [2, 1] in float32): 9 h 54 min instead of ~2.5 h. The measured
    fine-tune minutes (13.9 / 27.7 per run) are not reported as cost.
  - *The fine-tuned arms and the control are float64 records.* To be re-run in float32 with
    the fixed code; the decision rule is re-applied to the float32 run unchanged, and that run
    becomes the record of those arms. cut0's float32 scores are already known (above).
  - *Fix* (`work/exp_boxes_cut.py`, 29 Oct): the float64 block restores the default in a
    `finally`; the self-test checks the default after every broken version (C7, and a new
    broken version `dtype_leak` that must be caught); training refuses unless the default is
    float32; each run records its dtype. Self-test: 19 checks pass, 11/11 broken versions
    caught (`results/boxes_cut_selftest_fixed.log`).
- **Where cut0's loss comes from** (diagnostic, the same re-score; 3 000 test examples per
  model): the two halves of the cut scored separately.
  - Removing the second layer's second factor alone leaves the score unchanged in 7 of 8
    parents (the gate opened it on 0–1.6% of tokens); seed 1 is the exception (0.822 →
    0.783, at 0.5% use).
  - Forcing the first layer open alone accounts for the large drops: seed 12 0.865 → 0.615,
    seed 13 0.721 → 0.553. These parents relied on the gate closing the first layer's second
    factor on 22–38% of tokens (first-layer use 62–91% across the 8; seed 12 lowest).
  - So the gate's "[2, 1]" is right about the second layer, but the first layer is an
    adaptive layer in these models, not "always 2". Recorded as an observation, not a claim.

### Cut-and-fine-tune on Boxes — float32 record, 29–30 October (decision re-applied as stated beforehand)

`results/boxes_cut_f32.{json,log}`, `work/run_boxes_cut_f32.sh` then `work/run_control_then_c0.sh`;
the fixed `exp_boxes_cut.py` (self-test 19 checks, 11/11 broken versions caught, before each
start). All 32 runs record dtype float32.

| arm | median late E | label (p below fixed 2) | paired change, median | within −0.03 |
|---|---|---|---|---|
| cut0 | 0.863 | WORKS (0.48) | −0.021 | 5/8 |
| cut2000 | 0.882 | WORKS (0.78) | +0.017 | 7/8 |
| cut4000 | 0.875 | WORKS (0.81) | +0.015 | 8/8 |
| scratch4000 | 0.714 (0.655–0.796) | LOSES (0.005) | −0.140 (unpaired) | — |

- **Decision on the float32 record: CUT WORKS at 0 fine-tune steps** — the same as on the
  float64 run. cut0 is identical to 3 decimals in both precisions; the fine-tuned arms moved
  by at most 0.033 per run, inside Boxes' run-to-run noise.
- **Cost, now measured correctly:** 2 000 fine-tune steps take 3.1 min, 4 000 take 6.1 min
  (0.09 s per step, as every float32 Boxes run), against 23.6 min for [2, 1] from scratch.
  The float64 run's 13.9 / 27.7 min were the precision bug, not the method.
- **Incidents, ours.** (i) The first float32 attempt stopped at the start of the control with
  `CUDA error: unknown error` (29 Oct, 09:26 UTC; the same error as 9 Oct, most likely a
  WSL/driver fault); the control was re-run alone on 29 Oct, completed runs skipped. (ii) The
  drivers printed `exit $?` inside an `echo` that also ran `$(date)`, so they reported
  `exit 0` even after the crash; fixed 29 Oct in all four drivers (the code is saved before
  the echo; checked: the old pattern prints 0 after a failure, the fix prints 1).

### S₅ check for C0 — result, 29–30 October (applied as pre-registered)

`results/s5check_C0.{json,log}`, read-out `results/s5check_C0_readout.txt`. Step-1 fingerprint:
MATCH on all 20 seeds. γ 0.113, the `gate_early_B20` recipe otherwise, seeds 11–30,
18.6 min per run.

- **13 of 20 exact** [0.43, 0.82]; one-sided Fisher p = 0.63 against 13/20. **Decision: PASS**
  (k ≥ 13) — exactly at the bar, and the same count as the γ 0.1 recipe.
- Exact runs: token accuracy ≥ 0.9976. All 7 failures are the known failure of this recipe:
  the 5-cycles get too few factors and the task is not learned (five end at order 1.000, one
  at 1.116, one at 1.282 with token accuracy 0.936). 10 of the 13 exact seeds are exact in
  `gate_early_B20` as well; seed is again not decisive.
- **Prediction** (k in 7–17, consistent with 13/20; largely a replication of γ 0.1): held.

### Architecture finish lines 1 and 2 — closed, 30 October

- **Finish line 1 (penalty strength without a search), part (a): met by C0.** R1 FAIL (0/20),
  R2 out of the screen (Boxes INCONCLUSIVE), C0 Boxes PASS and S₅ check PASS. C0 is adopted
  for the medical gate run, labelled *an empirical rule whose original explanation (23 October)
  failed*: γ = late training loss of the fixed (K − 1)-factor model minus that of the fixed
  K-factor model, both from the task's own fixed-order sweep. Part (b), the real test: the
  medical gate run, once, with no search; K and its pre-registered rule are fixed in that
  run's pre-registration. Caveat carried forward: on S₅, C0's value (0.113) sits next to the
  recipe's 0.1, so the S₅ check says little about C0 at other scales; and R1 showed that a
  small γ lets the gate lock open (next item).
- **Finish line 2 (cut-and-fine-tune on Boxes): met.** CUT WORKS at 0 fine-tune steps, on the
  float32 record; narrow, with 2 of 8 parents needing a short fine-tune.
- By the 26 October decision, the learned gate may now go on the medical task.
- **Item 3 (bounding the gate) is implicated** by R1's failure (the gate saturating open at
  small γ), which is the condition the plan set for working on it; pre-registered below.

### Bounding the gate under the current recipe (item 3) — pre-registered 30 October, before any run

**Why now.** R1 failed (0/20, transpositions over-allocated), and the cause is measured: at
γ 0.00295 the task gradient drives the halting logits past the float32 saturation point
(17.33) by step 500, pinning about three of the four factors open with zero gradient
(saturated fraction 0.74 at step 4 000; 0 at γ 0.1). That meets the condition set for item
3. The logit wall (Part 3e) is symmetric: it bounds the ceiling R1 hit and the floor item 3
named (closed logits at −6 to −70). One change only: the wall.

**The question.** Is R1's failure the saturation lock, or is γ 0.00295 too small to close a
gate that has already learned the task on all four factors? This decides whether a wall can
be insurance for the medical gate run, in case C0 sets a small γ there.

**What is already known.** On 2 October, under the older recipe (pre-repair start, soft
gates, 4 000 penalty-free steps, γ 0.1), the wall removed saturation (20/20 → 0/20), did
not improve closure (10/20 → 8/20 closed with the class structure), and slowed task learning
(5/20 vs 1/20 slow; one seed never learned); 11 of 20 unsaturated runs kept every factor
open. The γ-0 control closed 0/3. The current recipe has no penalty-free warmup, but its γ
here is about 1/34 of the working value.

**Arms.** Driver `work/run_wall_check.sh`: the `gate_early_B20` recipe plus `--logit_walls 5`
(weight 1, from step 1), only γ changed, 20 000 steps, no restarts. Read-outs from
`work/analyse_penalty_rules.py` (self-test before the start: 48 checks, 17 anchors, 24/24
broken versions caught).
- **Smoke** — γ 0.00295, seed 11, 600 steps. Passes if the largest halting logit is ≤ 7
  with no saturated probability at step 500 (2 October wall runs: ≤ 6.00; this seed without
  the wall: 21.04). If it fails, the driver stops and nothing else runs.
- **Step-1 fingerprint** per arm against `gate_early_B20` (task loss and order). The wall
  is inactive at step 1, since every logit starts at 4.0.
- **W0, control** — γ 0, seeds 11–15. **WALL CLOSES ON ITS OWN** if ≥ 3 of 5 runs end at
  mean order ≤ 3.5; otherwise it does not.
- **WS** — γ 0.00295, seeds 11–30. The S₅ check's criterion: exact allocation, **PASS k ≥
  13, FAIL k ≤ 6**, otherwise INCONCLUSIVE; saturation reported at steps 500 / 4 000 / end.
- **W-C0** — γ 0.113 + wall, seeds 11–30, a later night, only if WS passes and W0 does not
  close.

**What follows.**
- WS PASS and W0 does not close → run W-C0. If W-C0 also passes (k ≥ 13), the wall joins
  the medical gate recipe. If W-C0 is below 13, the wall stays out (it would cost the
  working recipe).
- WS PASS and W0 closes → the closure cannot be credited to the penalty; the wall stays out.
- WS INCONCLUSIVE → the wall stays out; recorded as unresolved.
- WS FAIL, read by the saturation summary and the failure kinds:
  (a) median saturation 0 at the end and transpositions over-allocated → the lock was
  removed and the gate still does not close: R1's failure is not only the lock, and a small
  γ is too weak under this recipe; the wall stays out;
  (b) failures mostly "task not learned" → the wall harms learning under this recipe; stays out;
  (c) saturation still present → the wall did not act in full training — our fault, to be
  fixed before anything is concluded.
- In every outcome except the full pass, the medical gate run uses C0 as registered, without
  the wall, and its pre-registration states the risk: if C0 sets a small γ, the gate may keep
  every factor open (R1's failure). The recorded fallback stands (γ from a development-split
  grid).

**Prediction** (stated before the run, weakly held). Smoke passes; W0 does not close (0–1 of
5); WS is **FAIL (k ≤ 6), case (a)**: saturation removed, transpositions still
over-allocated, because the 2 October record shows unsaturated gates staying open and the
penalty here is about 1/34 of the working value. The prediction fails if k ≥ 7, or if
saturation remains. A FAIL in case (a) is still worth the night (~8 h, GPU otherwise idle):
it attributes R1's failure and settles whether the wall can serve as insurance.

### Medical fixed-order sweep on Synthea — pre-registered 30 October, before any data is generated

**Question.** Does the number of factors per token matter on the medication task? The same
question and the same rule as the Boxes sweep (14 October). The sweep also fixes the gate
run's K and supplies C0's γ (finish line 1(b)).

**Task design, decided 30 October** (`work/med_synthea.py`; self-test 10 checks, 7/7 broken
versions caught). Per patient, a window of 8 consecutive visits, written as sentences after a
description of the starting list; the query asks for the list after the last visit:

> At the start the patient takes vitamin_b12. Visit 1 (wellness): started hydrochlorothiazide,
> started lisinopril. Visit 2 (ambulatory): no medication changes. … Medications now: →
> *hydrochlorothiazide and lisinopril and vitamin_b12*

- The list after a visit = drugs with a medication row active at the visit's end (STOP
  exclusive). Each visit sentence is generated from the change of that list, so every answer
  follows from the text; the generator refuses to write data unless an independent replay of
  the text reproduces every answer.
- Drugs by ingredient (strength, form and brand dropped): a dose change is not a change.
- "renewed X" (a new row for a drug already on the list) and "given X" (given and finished
  within the visit: 17% of medication rows in the sample, 47% in our Synthea version) are
  written but do not change the list.
- numops = starts + stops in the window, as Boxes' operations. Answers in alphabetical
  order, as Boxes. Long lists kept; accuracy also reported by final list length.
- At most 20 windows per patient (random, fixed seed); split by patient 80/10/10.
- Loader `work/med_lib.py` (subclass of Shashwat's Boxes task, `boxes_lib.py` unedited; each
  drug name one token; self-test 8 checks, 3/3 broken versions caught).

**Data, generated once.** Synthea `synthea-with-dependencies.jar` (sha256 recorded with the
data), `-p 15000 -s 20261030 -cs 20261030`, CSV export of patients, encounters and
medications only, other settings default. Then `work/med_synthea.py --window 8 --stride 4
--max_windows 20 --seed 20261030` → `med_data/v1/` (git-ignored); its `summary.json` is kept
as `results/med_data_v1_summary.json`. Train on numops ≤ 2. **Decisions use the dev split;
the test split is not evaluated until the medical gate run's final result.**

**Runs.** `work/exp_med_order.py` (self-test before training: the loader's checks plus 5, 4/4
broken versions caught). Exactly the Boxes sweep: Shashwat's model (pure PyTorch, float32,
d 128, 2 layers, 4 heads × 32), 16 000 steps, batch 64, learning rate 1e-3 constant after 200
warm-up steps, quick evaluation (500 per group) every 2 000 steps; every order matched to the
parameter count of the Boxes n_h = 2 reference model at this vocabulary. n_h ∈ {1, 2, 3}, 5
runs each (seeds 0–4), interleaved by seed. About 6.5 h. A 500-step GPU smoke, seed 0, per
order before the sweep (time per step and memory).

**Decision** — the Boxes sweep rule, on late averages (standing rule since 23 October):
- E(run) = mean over the run's last 4 quick evaluations (steps 10 000–16 000) of the mean
  exact match on ops=3, ops=4, ops≥5. The final full evaluation and the list-length groups
  are reported, not decided on.
- m1 = median E at n_h = 1. **ORDER MATTERS:** some k ∈ {2, 3} has median gain ≥ 0.05 over m1
  and ≥ 4 of 5 runs above m1. **NO GAIN:** every gain < 0.03. **UNINFORMATIVE:** no run
  reaches E 0.10. **NOT CONVERGED** (checked first after UNINFORMATIVE): the median quick-eval E
  of some order rose by more than 0.03 over the last quarter. **INCONCLUSIVE:** anything else
  → seeds 5–9 once, the same rule on all 10; still INCONCLUSIVE counts as NO GAIN.

**What follows.**
- ORDER MATTERS → the gate goes on this task. **K** = the order in {2, 3} with the higher
  median E (tie → 2). **γ by C0**: median late training loss (logged points after step
  12 000) of the fixed (K − 1) runs minus that of the fixed K runs, from this sweep. If that
  γ ≤ 0, C0 gives no penalty and the recorded fallback applies (γ from a dev-split grid, a
  stated limitation). The gate run is pre-registered separately before it runs.
- NO GAIN → one factor is enough on this task as built; the gate has nothing to save here
  and is not run on it. Next, one change, pre-registered then: events that change two entries
  at once (Boxes' "move"), e.g. a written switch from one drug to another where the record
  supports it.
- UNINFORMATIVE → fix the setup; decide nothing. NOT CONVERGED → rerun at twice the steps.

**Prediction** (before the data exists; weakly held): **NO GAIN, or a gain below 0.05.** Every
event adds or removes one drug — the update one factor makes — while Boxes also has moves,
which change two boxes at once, and Boxes' gain was itself modest (fixed 1 → 2: 0.81 → 0.92).
The prediction fails if the sweep gives ORDER MATTERS. Run as designed regardless: it is the
test of the task as agreed, and a NO GAIN costs one night and says what the task lacks.

### Bounding the gate (item 3) — result, 31 October (applied as pre-registered)

`results/wallcheck_{smoke,W0,WS}.{json,log}`, read-outs `results/wallcheck_{W0,WS}_readout.txt`;
driver `work/run_wall_check.sh` (analysis self-test passed first). Smoke: largest halting logit
5.19 at step 500, nothing saturated. Step-1 fingerprints MATCH for both arms. 19.6 min per
run in WS, 21.4 in W0 (17.7–18.6 without the wall).

- **W0 (γ 0 + wall, seeds 11–15): WALL DOES NOT CLOSE ON ITS OWN.** 0 of 5 closed; all at
  order 4.000, token accuracy ≥ 0.9994.
- **WS (γ 0.00295 + wall, seeds 11–30): FAIL, 0 of 20 exact** [0.00, 0.16]; one-sided Fisher
  p = 6.4e-6 against 13/20.
- **The wall worked as built:** no probability saturated in any run at any logged step; median
  largest logit 5.02 at step 500 and 5.01 at the end (R1 without the wall: 20.2 and 21.7).
- Failures: 19 transpositions over-allocated (17 at order 4.000; seeds 12 and 18 at 3.910);
  1 task not learned (seed 11: token accuracy 0.681, task loss 1.26 at the end; the same seed
  learned without the wall, 0.9998). R1 without the wall: 20 over-allocated, all learned.
- **Reading, as pre-registered: case (a).** The lock was removed and the gate still did not
  close. R1's failure is not only the saturation lock: at γ 0.00295 the penalty is too weak to
  close factors in a model that learns the task on all four, bounded or not. The wall stays out
  of the medical recipe; W-C0 does not run.
- Cost, as on 2 October: with the wall, 1 run of 20 never learned the task.
- **Prediction** (FAIL in case (a); W0 0–1 of 5 closing): held.
- **Consequence, as registered:** the medical gate run uses C0 without the wall; its
  pre-registration states the risk that a small C0 γ leaves the gate open, with the recorded
  fallback (γ from a development-split grid).
- Untested, not proposed now: a wall nearer zero. Open logits held near 5 sit where the
  sigmoid's slope is 0.0066, so the penalty's push through it is small there.

**Extended analysis, after the read-out (31 October; per-run traces, nothing decided on it).**
Medians over runs of the hard order and the largest halting logit at logged steps:

| step | 250 | 500 | 1 000 | 4 000 | 20 000 |
|---|---|---|---|---|---|
| R1, γ 0.00295: order / zmax | 4.000 / 6.7 | 4.000 / 20.2 | 4.000 / 22.0 | 4.000 / 21.8 | 4.000 / 21.7 |
| WS, γ 0.00295 + wall | 4.000 / 4.9 | 4.000 / 5.0 | 4.000 / 5.1 | 4.000 / 5.0 | 4.000 / 5.0 |
| W0, γ 0 + wall | 4.000 / 4.9 | 4.000 / 5.0 | 4.000 / 5.1 | 4.000 / 5.0 | 4.000 / 5.0 |
| C0, γ 0.113 | 1.187 / 4.0 | 1.275 / 4.0 | 1.292 / 6.7 | 1.289 / 8.3 | 1.296 / 14.0 |
| task loss, median (R1 / WS / C0) | 4.68 / 4.68 / 4.69 | 3.93 / 3.93 / 3.98 | 0.059 / 0.050 / 0.70 | 0.005 / 0.005 / 0.018 | 0.003 / 0.003 / 0.008 |

1. **Where the allocation is decided.** (For γ 0.1 this was recorded on 7 October: the outcome
   is visible by step 500, before the task is learned.) In C0, every one of the 20 runs had closed most
   factors by step 250 (order 1.07–1.36), while the task loss was still at chance (4.67–4.70;
   ln 120 = 4.79) and the ramped penalty was at 1/16 of full strength (effective γ ≈ 0.007). The 7
   C0 failures closed the 5-cycles' factors too by step 500–1 000 and never learned the task. At
   γ 0.00295 the effective penalty at step 250 is 0.0002; nothing closed in any run, the task was
   learned on all four factors by step ~1 000–1 500, and from then on the order stayed at 4.000 at
   every logged step for the remaining 16 000 steps at full penalty — with the wall, unsaturated,
   as without it. New here: at small γ nothing closes in that window, and nothing closes later. Consistent with the timing question of item 1b (the penalty's strength in the
   first few hundred steps, before the task is learned); not tested here, since γ and its early
   strength were scaled together.
2. **With the wall the largest logit sits on it** (5.0–5.1 from step 500 to the end, every
   run): the task gradient pushes the open logits up for the whole run and the wall holds them.
   The lock is gone, but the push still favours keeping the factors open.
3. **Learning speed:** no systematic cost of the wall in this recipe — task loss at step 1 000
   higher than the same seed without the wall in 9 of 20, at step 4 000 in 10 of 20 (2 October,
   older recipe: 5/20 slow).
4. **Seed 11 (wall):** task loss fell to ~1.5 by step 1 500 and stayed between 1.0 and 1.6 for
   the remaining 18 500 steps — stuck, not slow; the same seed learned without the wall (by step
   1 250) and with the wall at γ 0 (W0). Across both wall experiments, 2 of 45 walled runs never
   learned the task (2 October seed 17, this seed 11) against 1 of 40 unwalled (2 October seed
   16): no evidence of a difference.

### Medical sweep — data generated, and amendment (31 October, before any run)

**Data, as registered.** Synthea jar sha256 `20098ec7…a644`, `-p 15000 -s 20261030 -cs 20261030`,
Massachusetts: **17 176 records** (Synthea's `-p` counts living patients and also keeps the 2 176
who died during the simulation; their histories are used like any other). 844 545 medication
rows, 999 076 encounters. `work/med_synthea.py` (self-test passed; every example passed the
replay check): `med_data/v1/`, train 116 633 windows (87 898 with ≤ 2 changes are used), dev
13 683, test 15 069; 13 306 / 1 588 / 1 716 patients, none in two splits; 229 drugs. Records:
`results/med_data_v1_synthea.txt`, `results/med_data_v1_summary.json`, `results/med_data_v1.log`.

**Checks of the data** (`work/med_baselines.py --analyse`, self-test 7 checks, 4/4 broken
versions caught; `results/med_data_v1_analysis.json`; the test split was not read):
- Unseen tokens: 21 of 13 683 dev examples (5 of 3 399 with ≥ 3 changes). Tokens per training
  example: median 73, max 288. Dev prompts found verbatim in train: 7 / 38 / 4 in the buckets
  3 / 4 / ≥ 5 (917 of 5 586 with no change).
- Events per training example: 4.7 no-change visits, 3.8 renewals, 1.3 "given", 0.44 starts,
  0.26 stops.
- **Shortcuts** (no tracking across visits), E over ops=3, 4, ≥ 5 on dev: copy the starting
  list 0.186; the drugs renewed or started at the last visit with any event 0.388; "none"
  0.178; **any of the three (an oracle's pick) 0.451**. 1 876 of the 3 399 extrapolation
  examples are answered by none of them. On Boxes, copying the box's initial contents gives
  0.039. Causes: renewals name drugs that are on the list; acute courses start and stop inside
  one window, so copying is right for 42% of the 4-change examples.
- **Order-blind answer** (start + started − stopped, order ignored): 0.949 on dev — and 0.951 on
  the Boxes test set, where order did matter (fixed 1: 0.81, fixed 2: 0.92). So order-blindness
  says nothing about whether factors help; the first reading of it (that NO GAIN was nearly
  certain) was withdrawn before it reached this file. (The first Boxes figure, 0.327, was a
  parsing error — operations can name several items; the module's test now guards it.)

**Amendment (dated 31 October, before any run; reason: the shortcuts above).**
1. **UNINFORMATIVE** when no run's E reaches the eval split's shortcut floor plus 0.10:
   0.451 + 0.10 = **0.551** on dev (computed by the loader from the data; it reproduces the
   analysis exactly). The registered "no run reaches 0.10" was a margin of 0.10 above a Boxes
   copy baseline of 0.04; here every order would pass it with shortcuts alone, and a sweep in
   which no order learns to track could have been read as NO GAIN.
2. A report-only evaluation group **hard>=3**: the 1 876 dev examples with ≥ 3 changes that no
   shortcut answers. It does not enter E or the decision.
3. The prediction stands (NO GAIN, or a gain below 0.05; weakly held). Its reason is the event
   rank argument only — each event adds or removes one drug, while Boxes also has moves; the
   order-blindness argument is dropped (Boxes is equally order-blind).
4. Unchanged: data, model, runs, E, the late average, the other thresholds, K and γ rules, test
   held back.
5. Smoke gate (written into the driver): `work/run_med_order.sh` runs 500 steps of each order
   first and starts the sweep only if all finish without divergence in ≤ 4 min each (a RAM
   spill in WSL is ~8× slower).

Code: `work/med_lib.py` (hard group and floor; self-test 9 checks, 4/4), `work/exp_med_order.py`
(floor in the decision, smoke gate; 7 checks, 7/7, plus the loader's), `work/run_med_order.sh`
(dry-run with a stand-in trainer: proceeds on a good smoke, stops on a slow one, refuses to
overwrite). CPU smoke on the real train and dev files: loads 87 898 training examples,
vocabulary 258, every order at 503 680 parameters, floor 0.451 → 0.551, hard>=3 1 876.

### Medical fixed-order sweep — result, 1 November (applied as pre-registered)

`results/med_order.{json,log}`, read-out `results/med_order_summary.txt`, driver log
`results/med_order_driver.log`, smoke `results/med_order_smoke*`. Self-test passed before
training; smoke gate OK (0.72 / 1.22 / 2.52 min per 500 steps). 15 runs, none diverged or
truncated; 503 680 parameters at every order; 14.9 / 31.9 / 68.2 min per run for n_h 1 / 2 / 3
(pure PyTorch, so the cost grows with the order); 9.7 h in all.

| n_h | E late (decides), median [range] | E final | hard>=3 late / final | ops=3 / 4 / ≥5 final | late training loss |
|---|---|---|---|---|---|
| 1 | 0.825 [0.782–0.846] | 0.823 | 0.743 / 0.743 | 0.926 / 0.890 / 0.667 | 0.00211 |
| 2 | 0.803 [0.746–0.840] | 0.820 | 0.739 / 0.781 | 0.942 / 0.896 / 0.662 | 0.00189 |
| 3 | 0.807 [0.788–0.846] | 0.849 | 0.760 / 0.819 | 0.950 / 0.897 / 0.680 | 0.00162 |

- **Decision: NOT CONVERGED.** The median quick-eval E of n_h = 3 rose by 0.067 over the last
  quarter (0.785 at step 12 000 → 0.851 at 16 000). As registered: no decision; rerun at twice
  the steps. For reference only: the rest of the rule on these late averages would give NO GAIN
  (gains −0.022 and −0.018; 1 of 5 runs above m1 at each order).
- **Not UNINFORMATIVE:** every run's E (0.746–0.846) is far above the shortcut floor 0.551, and
  on hard>=3 — examples no shortcut answers — every order reaches 0.70–0.81 (late averages):
  the models track the medication list. In distribution (≤ 2 changes) exact match is
  0.98–0.99; it falls with more changes (ops ≥ 5 ≈ 0.67 at every order).

**Extended analysis (report only; nothing decided on it).**
1. **Checkpoint swings.** Per run, E moves by 0.03–0.15 between consecutive quick evaluations
   after step 8 000, far above the sampling noise of 500 examples per bucket (~0.01): the
   model's extrapolation itself fluctuates under the constant learning rate. The median curve
   of n_h = 1 rose 0.070 between steps 12 000 and 14 000 and then fell 0.051; the trigger for
   n_h = 3 (+0.067) is the size of these swings. The rule fired as written; whether n_h = 3 is
   still improving is what the rerun answers.
2. **Single checkpoints mislead.** On hard>=3 at the final checkpoint, n_h = 3 > n_h = 1 with
   exact one-sided Mann–Whitney p = 0.048 (21/25 pairs); on late averages the same comparison
   gives p = 0.50 (13/25). At step 14 000 the medians were in the reverse order (n_h = 1 0.810,
   n_h = 3 0.744). No order effect is claimed.
3. **More factors fit the training data better.** Late training loss is lower than n_h = 1 in
   25/25 pairs for n_h = 3 (p = 0.004) and 23/25 for n_h = 2 (p = 0.016); at 16 000 steps this
   does not carry over to extrapolation.
4. **C0 preview (not a decision).** γ = 0.00022 (K = 2) or 0.00027 (K = 3), about 7× below
   C0's Boxes value (0.00178). In the light of 31 October (the allocation is settled in the
   first few hundred steps, and a small γ closes nothing), a gate run on this task would need
   its early check and its fallback written down before it runs.

### Medical sweep at 32 000 steps — pre-registered 1 November, before the rerun

The 16 000-step sweep gave **NOT CONVERGED**; as registered, it is rerun at twice the steps.
Driver `work/run_med_order_32k.sh` → `results/med_order_32k.{json,log}`, read-out
`results/med_order_32k_summary.txt` (the 16 000-step record stays as it is). Everything else
unchanged: data `med_data/v1`, dev split, n_h 1, 2, 3 × seeds 0–4 interleaved by seed, the
model and parameter matching, quick evaluation every 2 000 steps, E as the late average of the
last 4 quick evaluations (steps 26 000–32 000), the Boxes rule with the 31 October floor
(UNINFORMATIVE below 0.551). About 19 h (30 / 64 / 136 min per run); resumable.

**Added now:** if the rerun is NOT CONVERGED again, there is **no third rerun**. The rest of the
rule decides on the 32 000-step late averages (the read-out prints it), and the non-convergence
is stated with the result. Reason: per-run E swings by 0.03–0.15 between checkpoints at 16 000
steps (constant learning rate), so the convergence check can fire on a swing; doubling the
steps again would not remove that.

**What follows:** as registered on 30 October — ORDER MATTERS → the gate on this task (K and γ
by the C0 rule from this rerun's late training losses; the gate run's pre-registration must
include an early check of the order at steps 250–500 and the fallback, since C0's value here is
~0.0002–0.0003); NO GAIN → the two-drug-event version of the data (designed on CPU meanwhile,
checked with `work/med_baselines.py` before any GPU time); INCONCLUSIVE → seeds 5–9 once.

**Prediction** (weakly held): **NO GAIN.** At 16 000 steps the late averages put n_h = 1 first
(0.825 against 0.803 and 0.807); ORDER MATTERS would need a gain of ≥ 0.05 with 4 of 5 runs
above m1. More factors do fit the training data better (lower late training loss), which could
carry over with more steps. The prediction fails if the rerun gives ORDER MATTERS.

*Incident, 1–2 November (environment, not code).* The rerun stopped at 10:38 UTC on 1 November
with `CUDA error: unknown error` during n_h = 2, seed 1, after 4 of 15 runs (the third time:
9 October, 29 October, 1 November). Finished runs are saved; the partial read-out of 1 November
decides nothing. The driver now resumes by itself after a CUDA fault (up to 3 retries, 2 min
apart, judged only on the current attempt's log lines; never after any other failure), tested
on a stand-in trainer: transient fault, code error, persistent fault, and a code error with an
old CUDA error left in the log. Relaunched 2 November, resuming. Design and rule unchanged.

### Screen of medical tracking tasks — 1 November (exploratory; decides nothing)

**Why.** The 16 000-step sweep and our rank theory both point to the medication list being a
one-factor task: every event adds or removes one *named* drug, a single-entry change. Before any
design work, the registered NO GAIN follow-up ("events that change two entries at once, e.g. a
written switch where the record supports it") and other candidates were checked against the data.
`work/screen_medical_tasks.py` (self-test 6 checks, 4/4 broken versions caught) on the Synthea
export `synthea_out/v1` (synthetic) → `results/medical_task_screen.json`. MIMIC-IV from its public
documentation only.

| candidate | what one event does | factors per event (rank theory) | in our Synthea data | in MIMIC-IV |
|---|---|---|---|---|
| medication list (built) | adds or removes one named drug | 1 | the task; 93 135 new starts | prescriptions: same structure |
| switch, A → B for one condition | still names both drugs | 1 per named drug | 311 = 0.3% of new starts | — |
| group start (regimen) | ≥ 2 drugs for one condition start | 1 per named drug | 3 869 events | order sets: common |
| condition-level stop ("Y resolved; its drugs stopped") | removes every drug for Y without naming them | up to the number removed if the state is kept per drug; not settled (depends on the representation) | 287 (≥ 2 drugs, none left for Y) | discharge ends inpatient orders: plausible, not measured |
| facility or ward census with transfers | a transfer changes two units (Boxes' "move") | ≥ 2 for transfers (the Boxes analogue, where order mattered) | 310 transfers among 26 256 stays; at the busiest organisation median 2, max 7 patients present | `transfers` table exists, but dates are shifted independently per patient, so real co-occurrence across patients cannot be recovered |
| step therapy or relative titration ("stepped up", "+2 units") | a counter: a rotation | 2 for step events (cyclic group, n ≥ 3: D = 2) | not simulated: respiratory regimens change a median of 0 times (p90 0, max 4; 1 391 patients) | doses recorded as absolute values (an overwrite) |

**Conclusions.**
1. The registered NO GAIN follow-up is **not viable on Synthea**: switches are 0.3% of new starts,
   and a written switch names both drugs anyway.
2. **No candidate has both** a structure predicted to need more than one factor on some events
   **and** frequent natural occurrence in data available to us. The structurally closest (a census
   with transfers) is nearly absent from Synthea, and MIMIC's per-patient date shifting rules out a
   real multi-patient census.
3. **Proposal for discussion with the guide (not adopted):** keep the medication task as the
   realistic demonstration. If the 32 000-step rerun gives NO GAIN, run the gate on it anyway as
   the test of whether it settles at about one factor with equal accuracy — which would also be C0's
   prospective test (finish line 1(b)); this changes the NO GAIN branch and needs its own
   pre-registration. Revisit a second medical task when MIMIC-IV access arrives.
4. **Defect found (ours).** `med_synthea.drug_name` names "Breath-Actuated … beclomethasone …" as
   `breath-actuated` (487 rows), keeps "(usp)" in two names (protamine sulfate, vasopressin), and
   keeps `oral_tablet` in one description without doses (9 rows). Names are only labels to the
   model, so `med_data/v1` and both sweeps are unaffected; to be fixed, with tests, before any new
   data version.

### Medical sweep at 32 000 steps — result, 3 November (applied as pre-registered)

`results/med_order_32k.{json,log}`, read-out `results/med_order_32k_summary.txt`, driver log
`results/med_order_32k_driver.log`. 15 runs (4 before the 1 November CUDA fault, 11 after the
resume), none diverged; 503 680 parameters at every order; 32 / 67 / 138 min per run for n_h 1 / 2 / 3.

| n_h | E late (decides), median [range] | hard>=3 late | ops=3 / ops≥5 late | late training loss |
|---|---|---|---|---|
| 1 | 0.852 [0.822–0.884] | 0.806 | 0.940 / 0.715 | 0.00104 |
| 2 | 0.843 [0.816–0.890] | 0.817 | 0.951 / 0.662 | 0.00089 |
| 3 | 0.856 [0.825–0.882] | 0.788 | 0.961 / 0.718 | 0.00077 |

- **Decision: NO GAIN.** Gains −0.009 (2 of 5 runs above m1) and +0.005 (3 of 5); every order
  converged (rise over the last quarter −0.007 / +0.025 / +0.009). The convergence check passed,
  so the "no third rerun" clause was not needed. Not UNINFORMATIVE (every run ≥ 0.816 against the
  floor 0.551).
- **Prediction** (NO GAIN): held. It is also what the rank theory predicts for this task: every
  event adds or removes one named drug.

**Extended analysis (report only; nothing decided on it).**
1. No order effect on late averages: E (one-sided exact Mann–Whitney against n_h = 1: p 0.66 and
   0.58), hard>=3 (0.58 and 0.73), ops ≥ 5 (0.81 and 0.66). On ops = 3 alone, n_h = 3 > n_h = 1
   with p = 0.048 (21/25) — one of eight such comparisons, opposite in direction to ops ≥ 5; not
   claimed (at 16 000 steps a single-group p = 0.048 on hard>=3 also vanished on inspection).
2. More factors fit the training data better: late training loss lower than n_h = 1 in 25/25
   pairs at n_h = 3 (p = 0.004) and 21/25 at n_h = 2 (p = 0.048), without better generalisation.
3. Training length mattered more than order: late E rose from 16 000 to 32 000 steps at every
   order (median +0.027 / +0.040 / +0.049; n_h = 1: 22/25 pairs, p = 0.028). The 16 000-step
   NOT CONVERGED flag was borne out.
4. Checkpoint-to-checkpoint swings remain after step 16 000 (0.03–0.12 per run, constant learning
   rate), so late averages remain necessary on this task.
5. Cost, measured, pure PyTorch: n_h = 2 and 3 take 2.1× and 4.3× the training time of n_h = 1
   for no gain.
6. C0's value on this task (not used for any decision): 0.00015 (K = 2), 0.00013 (K = 3).

**What follows.** As registered, NO GAIN means the gate is not run on this task and the next step
was the two-drug-event version of the data. The 1 November screen found that version not viable
on Synthea (switches 0.3% of new starts; a written switch names both drugs). A new decision is
needed; the options are set out in the screen (above) and for the guide in
`claude/MEDICAL_TASK_SCREEN.md`.

### The gate on the medication task — pre-registered 3 November, before any run

**Decided 3 November** (replacing the registered NO GAIN branch, which the 1 November screen
found not viable): on a task where one factor is enough, does the gate find that by itself at
equal accuracy, with the penalty strength set by C0? This is also C0's prospective test
(finish line 1(b): "run once, with no search, on the medical task").

**Setup.** `work/exp_med_gate.py`, driver `work/run_med_gate.sh`. Everything as the 32 000-step
fixed sweep (data `med_data/v1`, dev split, Shashwat's model in pure PyTorch, optimiser, constant
learning rate, seed scheme, 32 000 steps, quick evaluation every 2 000 steps). The gate is the
Boxes one, unchanged (`work/exp_boxes_gate.py`): open start (bias 4), hard straight-through gates
from step 1, first factor always on, penalty γ × mean order over non-padding tokens (averaged
over the 2 layers), ramped over 4 000 steps; its parameters come out of the MLP width.
- **K = 3**, by the sweep's rule (the order in {2, 3} with the higher median late E: 0.856 > 0.843).
- **γ = 0.000126** (0.000125819): C0, the median late training loss of fixed 2 minus that of
  fixed 3 in `results/med_order_32k.json`, computed by the script (not typed in).
- Seeds 0–4; 503 686 parameters (target 503 680, within one MLP unit); models saved to
  `checkpoints/med_gate/`. Order and largest halting logit logged every 250 steps to step 4 000.
- Self-test before training: 9 checks (including the 32 000-step anchors: γ, fixed-1 median
  0.852), 6/6 broken versions caught; with every gate open the wrapped model's output equals the
  plain 3-factor model's, bit for bit. CPU smoke on the real data (300 steps): γ computed as
  0.000125819, every evaluation group scored, order 2.967 at step 300 (decides nothing), read-out
  works; only the time limit failed, as expected on CPU (11.6 min). GPU smoke gate in the driver
  (300 steps, ≤ 6 min). Driver dry-run with a stand-in trainer: fresh launch, relaunch (smoke not
  repeated, runs resumed), failed smoke (stops), CUDA fault (resumes and completes).

**Decision** (5 runs; reference: the 5 fixed n_h = 1 runs at 32 000 steps, median late E 0.852).
- **UNINFORMATIVE:** no run reaches the shortcut floor + 0.10 (0.551).
- **LOSES ACCURACY:** median late E < 0.852 − 0.03 = 0.822, or the gate's runs lie below fixed 1
  at one-sided exact Mann–Whitney p < 0.05.
- Otherwise by the median order (mean factors per non-padding token, hard gates, full dev
  evaluation): **GATE FINDS THE ORDER** ≤ 1.25 · **PARTIAL SAVING** between · **ACCURACY, NO SAVING**
  ≥ 2.75. Runs at order ≤ 1.25 reported as k/5 with a Wilson interval.
- **C0 passes its prospective test only with GATE FINDS THE ORDER.**
- Convergence is reported, not acted on: no rerun.

**What follows.**
- GATE FINDS THE ORDER → finish line 1(b) met: C0 set the penalty on a new task with no search,
  and the gate found the order the 9.7 h + 19 h of fixed sweeps found. Timing on this task is a
  separate, pre-registered step.
- PARTIAL SAVING, ACCURACY NO SAVING, or LOSES ACCURACY → C0 does not pass. As recorded, the γ
  claim falls back to γ chosen on a development split, stated as a limitation. The next attempt
  to fix it is the penalty timing (item 1b), which the 31 October analysis points to; it is
  pre-registered separately before it runs.
- UNINFORMATIVE → a setup fault; fixed before anything is concluded.

**Test split.** Still held back: the fixed baselines saved no models, so a fair test comparison
needs retraining. The test split is evaluated once, at the end of the medical work. (Amends the
30 October clause "not evaluated until the medical gate run's final result"; dated 3 November;
reason: no saved fixed baselines.)

**Prediction** (stated before the run): **ACCURACY, NO SAVING** — median order ≥ 2.75, accuracy
kept. Reason: γ is 0.000126, so during the 4 000-step ramp its strength at step 250 is about
8 × 10⁻⁶; on 31 October nothing closed at a small γ in the first few hundred steps, and once the
task was learned on all factors the order did not move. Extra factors also lower the training
loss here (25/25 pairs), which pushes the gate to keep them. The prediction fails if the median
order is below 2.75.

**Cost.** About 12–13 h (≈ 140 min per run).

### The gate on the medication task — result, 3 November (applied as pre-registered)

`results/med_gate.{json,log}`, read-out `results/med_gate_summary.txt`, driver log
`results/med_gate_driver.log` (COMPLETE, exit 0, no CUDA fault), models `checkpoints/med_gate/`.
Self-test passed before training; smoke gate OK (2.05 min for 300 steps). 5 runs, none diverged;
157–160 min each.

| seed | late E | factors per token | hard>=3 (final) | order at step 250 / 4 000 |
|---|---|---|---|---|
| 0 | 0.883 | 1.867 | 0.844 | 2.91 / 2.34 |
| 1 | 0.893 | 1.834 | 0.822 | 2.91 / 2.66 |
| 2 | 0.884 | 1.628 | 0.893 | 2.86 / 2.38 |
| 3 | 0.873 | 1.699 | 0.866 | 2.81 / 2.15 |
| 4 | 0.858 | 1.761 | 0.847 | 2.85 / 2.67 |

- **Decision: PARTIAL SAVING.** Median late E 0.883 (bar 0.822; fixed 1 median 0.852; the gate's
  runs are not below fixed 1, one-sided exact Mann–Whitney p = 0.95). Median order **1.761**, between
  1.25 and 2.75; runs at order ≤ 1.25: **0/5** [0.00, 0.43].
- **C0 does not pass its prospective test** (it needed GATE FINDS THE ORDER). As registered, the
  γ claim falls back to γ chosen on a development split from a fixed grid, stated as a limitation;
  finish line 1(b) is not met. C0 stays what it was: a rule that passed on S₅ (13/20) and here set a
  γ that kept accuracy with no search, without finding the order the fixed sweeps found.
- **Prediction (ACCURACY, NO SAVING; median order ≥ 2.75): failed.** Every run ended at 1.63–1.87.
- Convergence (reported, not acted on): median quick-eval E rose +0.020 over the last quarter.

**Extended analysis (report only; nothing decided on it).**
1. **The order fell late, unlike S₅.** At step 250 the order was 2.81–2.91 in every run (nothing
   closed while the task was being learned, as the prediction assumed), but it kept falling for
   tens of thousands of steps after the task was learned (seed 0: 2.99 at the 2 000-step evaluation,
   2.38 at 4 000, ~2.1 at 8 000, 1.85–1.97 from 20 000). On S₅ (31 October) a learned model at a
   small γ never moved. So "the allocation is decided in the first few hundred steps" is a property
   of the S₅ runs, not of the gate; the reason for the difference is not tested. The prediction's
   reasoning carried the S₅ finding over without checking it.
2. **Where the factors go** (final evaluation, mean factors per token by kind): visit sentences get
   the fewest in 5/5 runs (1.42–1.72), against 2.01–2.23 for the starting list, 2.17–2.59 for the
   query and 2.39–2.64 for the answer. The visit sentences are where the list changes; the gate
   gives them fewer factors, not more. Per layer not logged; readable from the saved models.
3. **Accuracy is at the top of the fixed range.** Post hoc, not registered: the gate's late E is
   above fixed 1 at one-sided exact p = 0.052, above fixed 2 at 0.075 and above fixed 3 at 0.028
   (5 runs against 5). Not claimed as a gain: three post-hoc comparisons, and the fixed runs also
   spread 0.816–0.890.
4. **No time is saved yet.** In this pure-PyTorch implementation a closed factor is multiplied by
   zero; each gate run took 157–160 min against 138 for fixed 3. A saving needs the layer built at
   the gate's order (Boxes route) or per-token skipping; neither is run on this task.

**What follows.** As registered: the next attempt on the γ question is penalty timing (item 1b),
pre-registered separately before it runs; finding 1 above bears on its design (on this task the
early window is not where the allocation was set). Per-medicine scores of the five models: below.

**Per layer (4 November; `work/med_gate_layers.py`, 3 checks, 1/1 broken version caught;
`results/med_gate_layers.json`; dev quick-evaluation set, hard gates).** First layer 1.94–2.45
factors per token (share using all 3: 0.43–0.73); second layer 1.22–1.43 (share using 2 or more:
0.13–0.22). The Boxes pattern (second layer near one factor), less sharp. A layer built at the
gate's order would be about [2, 1] or [3, 1]; on this task fixed 1 is as accurate and cheaper, so
timing such a layer against fixed 3 would only show a saving over an order nobody needs.

**Scorer defect found and fixed (4 November, ours).** On run 0's full dev set the cross-check
between greedy and teacher-forced exact match reported 56 disagreements (0 on the first 400). All
were answers with the right medicines in the wrong order or one repeated: greedy exact was a set
comparison, teacher-forced a token comparison. Fixed: exact match is now reported both ways
(sequence, as training scores it, and right set), the cross-check compares sequence with sequence,
and a repeated medicine makes an answer malformed. Self-test 7 checks, 7/7 broken versions caught
(new: a set-based cross-check; repeats allowed). Precision, recall and F1 were unaffected.

**Per-medicine scores of the five models (4 November; GPU; `results/med_gate_drugs_seed{0..4}.{json,log}`;
all 13 683 dev examples; greedy decoding; cross-check 0 disagreements in 5/5).**

| seed | exact (sequence) | precision | recall | F1 | hard>=3 exact | 5+ changes exact / F1 |
|---|---|---|---|---|---|---|
| 0 | 0.961 | 0.988 | 0.993 | 0.991 | 0.844 | 0.711 / 0.936 |
| 1 | 0.961 | 0.987 | 0.993 | 0.990 | 0.822 | 0.746 / 0.935 |
| 2 | 0.975 | 0.995 | 0.992 | 0.994 | 0.893 | 0.846 / 0.959 |
| 3 | 0.968 | 0.994 | 0.987 | 0.990 | 0.866 | 0.767 / 0.931 |
| 4 | 0.965 | 0.992 | 0.993 | 0.993 | 0.847 | 0.781 / 0.949 |

- Consistency check: the mean of the decoded exact match over ops = 3, 4, 5+ reproduces each run's
  final training-time E (0.868 / 0.876 / 0.928 / 0.897 vs 0.868 / 0.876 / 0.928 / 0.896).
- 0.2–0.4% of answers name the right medicines in the wrong order or with one repeated; malformed
  0.4–1.0%. With 5+ changes, a quarter of lists are not exactly right but the F1 stays 0.93–0.96:
  errors are mostly one medicine.
- Post hoc, 5 runs, not claimed: the runs with fewer factors scored higher on the hard group and on
  5+ changes (Spearman −0.9 for both; exact permutation p = 0.083). At least, closing factors did
  not cost accuracy here.

### MIMIC-IV 3.1 screen — built 4 November (exploratory; decides nothing)

Access granted; `hosp/admissions, patients, prescriptions, pharmacy, emar` (1.8 GB) downloaded by
Utkarsh to `~/mimic/3.1` (WSL home: outside the repository and outside any synced folder), SHA-256
checked against PhysioNet's SHA256SUMS (all OK). `work/mimic_screen.py` (standard library only)
reads them locally and prints aggregates only: no rows, identifiers, timestamps or free text other
than medicine names and coded category values with their counts; counts below 10 shown as "<10";
distributions as p10/p50/p90/p99, never maxima; the report is scanned for anything shaped like an
identifier or a date before it is printed or written, and the script stops if it finds one; it
refuses to run if the data directory is inside the repository. Column names from the public
MIMIC-IV documentation. Measures: length of stay; prescription rows per admission, drug_type mix,
missing or reversed times, distinct medicines raw and normalised, the 30 most common, prescribed
duration, renewals and overlaps; on a fixed 5% sample of admissions (hadm_id % 20 == 0), the list
of MAIN medicines at the end of each full day, changes per day, 8-day windows (stride 4) with their
changes, list length, and the no-tracking shortcuts' score on windows with 3+ changes; pharmacy
status and order types; emar event types and administrations per admission. Self-test: 9 checks
on stand-in tables with MIMIC's column names and known answers, 6/6 broken versions caught (no
suppression; stop time counted as active; BASE rows listed; days counted from the first
prescription; renewals across admissions; an identifier in the report). Timed on a made-up
1.7-million-row table: 5 s, so a few minutes on the real files. Its output decides nothing by
itself; the MIMIC task design is written and pre-registered after it.

**Result, 4 November** (run locally by Utkarsh; self-test passed first; `results/mimic_screen.json`,
aggregates only). 546,028 admissions; 463,328 with prescriptions; 20.3 M prescription rows (MAIN
16.8 M, BASE 3.5 M), 6,229 distinct normalised MAIN medicines. Day-timeline sample: 27,354 admissions.
- **Stays are short and busy.** Length of stay median 2.8 days (p90 10.1); only 14.6% have 8 full
  days. Changes per day median 3 (p90 13); 71% of days with a start have 2 or more starts (order
  sets). Of 10,804 eight-day windows in the sample, **93% have 5 or more changes and 4% have 2 or
  fewer** (Synthea: training used the windows with ≤ 2 changes).
- **Lists are long.** Medicines active at a window's end: median 20 (p10 11, p90 30); Synthea's
  answers were a few drugs. 1,235 distinct medicines appear in the sample's answers.
- **Shortcuts are weak**, unlike Synthea: on windows with 3+ changes, copying the starting list is
  right 4.7% of the time and "none" never (Synthea: 0.451 for the best shortcut).
- **Background orders dominate the most common names**: insulin, potassium chloride, sodium chloride,
  heparin (and heparin flush), magnesium sulfate, dextrose — fluids, flushes, electrolyte
  replacement and sliding scales, which a medication-list task would likely filter.
- Data quirks: 4.0% of rows stop before they start; among MAIN rows with an earlier row of the same
  medicine in the admission, 24% are renewals and 45% overlap it (concurrent orders of one medicine).
- pharmacy: 44% of orders end "Discontinued via patient discharge", 10.5% "Inactive (due to a change
  order)". emar: 42.8 M events (Administered 66%, Not Given 7%).

**Reading (not a decision).** The Synthea design does not transfer as it stands: day-level 8-day
windows almost never have ≤ 2 changes, and full-list answers would be ~20 medicines long. A MIMIC
version needs a finer unit than a day, a smaller tracked set of medicines, or a narrower question;
the options are to be decided and pre-registered before any data is built. Each event still adds
or removes one named medicine, so the rank argument predicts one factor is enough here too.

### MIMIC-IV screen 2 — result, 4 November (exploratory; decides nothing)

`work/mimic_screen2.py` (5 checks, 5/5 broken versions caught), run locally; `results/mimic_screen2.json`.
One update per order time; MAIN and ADDITIVE rows kept (BASE = IV carrier left out); 5% sample of
admissions (27,345; 23,213 with updates). Updates per admission median 13 (p10 3, p90 51). Changes per
update: none 17%, one 53%, two or more 30% (order sets). 6,232 normalised names; 661 cover 99% of rows;
names with < 100 rows hold 0.28% of rows. Four-update windows: 30,078 with 0–2 changes in the sample
(~600 k overall), 56% with 5+; list at the end median 17 (p90 28); ~70–190 tokens. Shortcuts on 3+
changes: copy the starting list 2.5–5%, "none" ~0. Set aside in the sample: 34,853 rows stopping before
they start, 3,618 after discharge, 1,145 without a start; 19,955 moved to the admission time.

### MIMIC-IV medication task — data design, agreed 4 November (before any data is built)

Agreed with Utkarsh after both screens. Generator `work/mimic_task.py` (self-test 11 checks, 5/5
broken versions caught: renewals written as starts, the answer taken one update early, an identifier in
the text, reversed orders kept, a split by admission instead of patient). Runs locally; writes to
`~/mimic_task/v1` (WSL home: outside the repository, not synced; it refuses the repository and Windows
drives). The examples are credentialed data and never leave that machine; only the aggregate summary
(`results/mimic_task_v1_summary.json`) is shared.
- **Every medicine kept** (MAIN and ADDITIVE; BASE, the IV carrier, left out); names by ingredient, one
  token each; no frequency cut (rare names are counted as unknown tokens at evaluation, not removed).
- **One update per order time**, written as "Visit i (day d): started X, stopped Y, renewed Z, adjusted
  W." — renewed (a new order of a medicine already on the list) and adjusted (one order stops while
  another continues) change nothing; times whose orders change nothing are written too.
- **Examples:** a window of W updates after the list before it; answer = the list after the last update,
  alphabetical. **Train: all four-update windows** (at most 2 per admission), whatever their number of
  changes — changed from the Synthea design (train on 0–2 changes) because quiet windows are a small and
  unrepresentative part of real stays. **Dev and test: W = 4, 8 and 12** (at most 1 per admission per W),
  so the test is longer histories than training, reported by changes (0–2, 3–4, 5–9, 10–19, 20+).
- Split by patient 80 / 10 / 10, fixed seed; test held back.
- Every example is replayed from its text before it is written and scanned for identifiers and dates;
  any failure stops the build.
- Timed on a made-up 1.7-million-row table: 42 s, 81 MB; the real build is expected to take ~10–15 min
  and produce ~0.6 M training examples.
- **Metrics on MIMIC: all of them** (exact match, per-medicine precision, recall and F1, by group); the
  per-medicine scorer gets an option to write its example answers to a private file in the data folder
  instead of the results file. Built before the first MIMIC run.
- **The fixed-order sweep and its decision rule are pre-registered separately, before any run** (factors
  1, 2, 3 at equal parameter count; extended to 4 only if accuracy still rises at 3 by the rule written
  then). Prediction for that sweep, stated now: each change names one medicine, so one factor is enough.

### MIMIC-IV medication task — data built, and smoke test, 4–5 November

**Data** (`work/mimic_task.py`, run locally; aggregate summary `results/mimic_task_v1_summary.json`;
the examples stay in `~/mimic_task/v1` on the laptop). Every example was replayed from its text.
- Train: 627 423 four-update windows (at most 2 per admission). Dev: W4 41 382, W8 31 949, W12 24 789
  (at most 1 per admission per W). Test: 41 358 / 32 014 / 24 761, held back.
- Patients 143 048 / 17 851 / 17 950; 0 in two splits. 462 960 admissions with updates.
- Changes per window: most W8 and W12 windows have 10 or more (dev W12: 22 794 of 24 789); W4 training
  windows are spread 0–2 8%, 3–4 25%, 5–9 42%, 10–19 22%, 20+ 3%.
- Set aside: 690 815 orders that stop before they start, 3 470 253 BASE (IV carrier) rows, 75 570 after
  discharge, 21 885 without a start time.
- Defect found in the summary, ours: the settings `train_per_adm` (2) and `eval_per_adm` (1) were
  suppressed as small counts ("<10"); fixed in `mimic_screen._exempt` for later builds. Data unaffected.

**Smoke** (`work/exp_mimic_order.py --steps 500 --seeds 0`, `results/mimic_order_smoke.{json,log}`).
Vocabulary 5 043; 331 unknown tokens in the dev evaluation; shortcut floor 0.007, so UNINFORMATIVE below
0.107; 1 728 640 parameters at n_h 1, 2, 3 (d_ff 589 / 455 / 321).
- First attempt, 4 November: training ran (500 steps of n_h = 1 in 1.0 min), then **CUDA out of memory in
  the final evaluation**. Our setup: the MIMIC task inherited the Boxes evaluation batch of 128; with
  histories up to ~280 tokens and a 5 043-word output layer one batch's logits alone are ~0.7 GB. Fixed
  5 November: MIMIC evaluation batches of 32 (`mimic_lib.EVAL_BS`; new check, caught against a copy that
  keeps 128; self-test 6 checks, 3/3), and the same cap for MIMIC decoding in `score_med_drugs.py`.
- Second attempt, 5 November: **SMOKE OK.** n_h 1 / 2 / 3: 1.5 / 1.8 / 3.0 min per run (training
  1.0 / 1.4 / 2.7 min for 500 steps), none diverged. E 0.002 / 0.008 / 0.003 after 500 steps
  (meaningless this early; loss 2.06 / 2.08 / 2.12).

### MIMIC-IV fixed-order sweep — pre-registered 5 November, before any run

**Question.** On real medication histories, does a fixed order above 1 track the list better?

**Design.** `work/run_mimic_order.sh` (driver; refuses to start unless the smoke passed and the data is
present; resumes after a CUDA fault, up to 3 times, and never after any other failure; tested against a
stub trainer, 6 checks, 4/4 broken versions caught) → `work/exp_mimic_order.py`, output
`results/mimic_order.{json,log}`, read-out `results/mimic_order_summary.txt`.
- n_h 1, 2, 3 at equal parameter count (1 728 640) × seeds 0–4 = 15 runs, interleaved by seed.
- 32 000 steps (about 3.3 passes over the training windows), batch 64, constant learning rate 1e-3,
  2 layers, d 128, 4 heads × 32: the Synthea configuration, unchanged except for the data.
- Quick evaluation every 2 000 steps on 500 examples per group; final evaluation on 2 000 per group; dev
  split only. Models saved to `~/mimic_task/v1/models` (outside the repository).
- Cost, estimated from the smoke: ~65 / 90 / 175 min per run, ~5.5 h per seed, **~28 h in all**.

**Decides: late E** = mean over the last 4 quick evaluations of the mean exact match on W8 and W12
(histories two and three times as long as training). The rule is the Synthea one (`decide` in
`exp_mimic_order.py`), on 5 runs per order:
- m1 = median late E at n_h = 1. For each K in {2, 3}: gain = median late E at K − m1, and the number of
  its runs above m1.
- **UNINFORMATIVE** if no run's late E reaches 0.107 (shortcut floor + 0.10).
- **ORDER MATTERS** if some K has gain ≥ 0.05 with ≥ 4 of 5 runs above m1.
- **NO GAIN** if every gain < 0.03.
- **INCONCLUSIVE** otherwise.
- **NOT CONVERGED** replaces any verdict but UNINFORMATIVE if some order's median quick-evaluation E rose
  by more than 0.03 over the last quarter of training.
- The read-out after 9 runs (3 per order) prints a decision line; **it is not the decision.** The sweep
  runs to 5 per order whatever it shows.

**Extension to n_h = 4** (the 4 November design): only if the verdict is ORDER MATTERS **and** n_h = 3's
median late E exceeds n_h = 2's by ≥ 0.03 with ≥ 4 of 5 n_h = 3 runs above n_h = 2's median. Then
n_h = 4 at the same parameter count, smoke first, 5 runs, the same rule over n_h 1–4. Otherwise no K = 4
runs: if 3 adds nothing over 2, 4 is not expected to.

**What follows.**
- ORDER MATTERS → (the K = 4 check above), then the gate on MIMIC with K = the highest order that helped;
  penalty strength and schedule pre-registered separately, before any gate run.
- NO GAIN → the gate on MIMIC with K = 3 as the prospective test of whether it finds the cheap order on
  real data (on Synthea it stopped at 1.76 factors per token: PARTIAL SAVING); pre-registered separately.
- INCONCLUSIVE → 3 more runs per order (seeds 5–7, ~17 h), the same rule applied once on 8 per order; if
  still INCONCLUSIVE, recorded as such, and the next step is planned as for NO GAIN, with that stated.
- NOT CONVERGED → one rerun at 64 000 steps, 5 runs per order (~56 h). If NOT CONVERGED again, no third
  rerun: the rest of the rule decides on the 64 000-step late averages, with the non-convergence stated.
- UNINFORMATIVE → nothing is concluded about order. Attribution first: exact match and per-medicine F1 on
  a sample of training windows (does the model fit what it was trained on?), the scorer on a few checked
  examples, then model size and training length. Fix, smoke, and rerun; not written up as a finding.

**Reported, deciding nothing.**
- Every group (W4, W8, W12; changes 0–2 … 20+; list length 0–9 … 30+), late training loss, minutes per
  run, as for Synthea.
- Per-medicine precision, recall and F1 and sequence exact match on dev for all 15 saved models
  (`score_med_drugs.py --task mimic`; example answers go only to the private data folder).
- The test split is scored once, for all 15 models, after the verdict above is final.

**Prediction: NO GAIN** (moderately held). Each medicine is one token, and each change adds or removes
one medicine from the list: a rank-1 change per token, so one factor is enough. Updates that change
several medicines at once (30% in screen 2) are written as several tokens, one medicine each, so the
argument still holds per token. **Fails if** the verdict is ORDER MATTERS.
Second prediction (weakly held): the task is learnable at this size, so the verdict is **not**
UNINFORMATIVE; late E will be well below Synthea's 0.85, because most W8 and W12 windows have 10 or more
changes. **Fails if** UNINFORMATIVE.

### MIMIC-IV fixed-order sweep — result, 7 November (applied as pre-registered)

`results/mimic_order.{json,log}`, read-out `results/mimic_order_summary.txt`, driver log
`results/mimic_order_driver.log`. 15 runs, none diverged; 1 728 640 parameters at every order;
65 / 104 / 189 min per run for n_h 1 / 2 / 3 (1.6× and 2.9× the time of n_h = 1, pure PyTorch).
- GPU faults: five "CUDA error: unknown error", all during the last run (n_h = 3, seed 4): four on
  6 November (after step 4 000, after 1 000, twice before 500; the driver stopped after 3 retries),
  one more on relaunch. Different steps each time, so not reproducible: the WSL fault seen before
  (9 Oct, 29 Oct, 1 Nov). Each attempt restarted that run from step 0; only the completed attempt is
  recorded. Finished 7 November 00:27 UTC.

Late averages (mean of the last 4 quick evaluations), median over 5 runs:

| n_h | E late (decides): sorted runs | W4 | W8 | W12 | 20+ changes | 30+ medicines | late training loss |
|---|---|---|---|---|---|---|---|
| 1 | **0.827**: 0.372, 0.801, 0.827, 0.840, 0.856 | 0.921 | 0.864 | 0.791 | 0.785 | 0.582 | 0.01487 |
| 2 | **0.854**: 0.823, 0.846, 0.854, 0.873, 0.895 | 0.931 | 0.891 | 0.810 | 0.825 | 0.647 | 0.01367 |
| 3 | **0.869**: 0.812, 0.866, 0.869, 0.879, 0.892 | 0.934 | 0.904 | 0.834 | 0.825 | 0.669 | 0.01327 |

- **Decision: NOT CONVERGED.** Rise over the last quarter (median E at the last evaluation minus at
  step 24 000): −0.010 / **+0.035** / +0.009; n_h = 2 is above 0.03. For reference only, the rest of
  the rule: gains +0.027 (4 of 5 runs above m1 = 0.827) and +0.041 (4 of 5) → INCONCLUSIVE (the n_h = 3
  gain lies between 0.03 and 0.05). Not UNINFORMATIVE: every run ≥ 0.372 against 0.107; 14 of 15 ≥ 0.80.
- **Prediction NO GAIN: not decided** (the verdict is NOT CONVERGED). It has not failed by its stated
  condition (ORDER MATTERS), but the evidence leans against it (items 1–3 below).
- **Second prediction (not UNINFORMATIVE): held.** The level I gave with it ("well below Synthea's
  0.85") was wrong: the medians, 0.83–0.87, are Synthea's level, on lists of median ~17 medicines.
- Against the shortcut (copy the starting list): 0.007.

**Extended analysis (report only; post hoc; nothing decided on it).**
1. Late E, exact one-sided Mann–Whitney against n_h = 1: n_h = 2 20/25 (p 0.075); n_h = 3 22/25
   (p 0.028); n_h = 3 against n_h = 2 14/25 (p 0.42). By group, n_h = 3 above n_h = 1 with p ≤ 0.05 in
   9 of 12 groups (W4, W8, changes 3–4, 5–9, 10–19, 20+, lists 0–9, 20–29, 30+); the groups overlap and
   twelve comparisons were made, so not claimed.
2. More factors fit the training data better: late training loss below n_h = 1 in 25/25 pairs at both
   n_h = 2 and 3 (p 0.004 each); n_h = 3 below n_h = 2 in 23/25 (p 0.016). On Synthea the better fit did
   not carry over to the longer histories; here it seems to, most on the hardest groups (20+ changes
   +0.040, 30+ medicines +0.065 to +0.087).
3. One n_h = 1 run (seed 4) failed to extrapolate: W4 0.91–0.94 throughout and the lowest training loss
   of its order (0.01474), but its W8/W12 mean swung between 0.17 and 0.70 (late 0.372). 1 of 5 runs at
   n_h = 1, 0 of 10 at n_h ≥ 2 (chance of that split for one failure: 5/15 = 0.33). The medians hardly
   depend on it: without it m1 = 0.834 and the gains are +0.020 and +0.035. Cause not yet examined
   (first question: is it our setup?).
4. Smoothed convergence (median over runs of the mean E at 26–32 k minus the mean at 18–24 k):
   +0.018 / +0.020 / +0.009, all under 0.03; single checkpoints swing by 0.02–0.14 in the last quarter.
   This suggests the runs are near convergence; it does not replace the registered check.

**What follows.** As registered, NOT CONVERGED → one rerun at 64 000 steps, 5 runs per order (measured
cost ~60 h); if NOT CONVERGED again, no third rerun. **Deferred, decided 7 November with Utkarsh, before
any further run:** the end-semester review comes first; the rerun remains the registered next step for
this question and runs after the review. Until then nothing is claimed about order on MIMIC beyond the
numbers above. Before the review: per-medicine scores of the 15 models.

**Amendment, 7 November, before any scoring:** per-medicine scores on one fixed random sample of 2 000
dev examples per history length (6 000 in all; the same rows for every model; seed 1234) instead of the
whole dev split (98 120), which is expected to take hours per model with the uncached greedy decoder.
`score_med_drugs.py --per_w` (self-test 9 checks, 10/10 broken versions caught; new: a sampler that takes
the first rows of the file, one without a fixed seed). An end-to-end test on made-up data found that the
made-up MIMIC rows lacked the `prompt` field the real rows have; the made-up rows were fixed
(`mimic_lib._toy_dir`), the scorer and the real data needed no change. Driver `work/run_mimic_scores.sh`
(resumable; a failed model leaves no partial file; 5 checks, 4/4 broken versions caught). Aggregates in
`results/mimic_scores/`; example answers only in `~/mimic_task/v1/scores/`.

### MIMIC-IV fixed-order sweep — per-medicine scores, 7 November

`work/run_mimic_scores.sh` → `results/mimic_scores/fixed_nh{1,2,3}_seed{0-4}.{json,log}`. All 15 models
(final checkpoints, 32 000 steps), on the fixed sample of 2 000 dev examples per history length
(amendment of 7 November); 5–8 min per model, COMPLETE, no failures. Greedy and teacher-forced exact
match agree on every example of every model (0 disagreements in 15/15). Example answers only in
`~/mimic_task/v1/scores/`. Reported, deciding nothing; p values are exact one-sided Mann–Whitney,
post hoc, over many overlapping comparisons, and are not claimed.

Medians over 5 models (n_h 1 / 2 / 3):

| | exact (sequence) | exact (set) | precision | recall | F1 | wrong medicines per answer |
|---|---|---|---|---|---|---|
| all 6 000 | 0.855 / 0.890 / 0.896 | 0.879 / 0.914 / 0.922 | 0.988 / 0.987 / 0.991 | 0.986 / 0.989 / 0.989 | 0.987 / 0.989 / 0.989 | 0.40 / 0.36 / 0.35 |
| 4 updates | 0.929 / 0.938 / 0.939 | | | | 0.991 / 0.991 / 0.992 | 0.27 / 0.27 / 0.23 |
| 8 updates | 0.864 / 0.900 / 0.902 | | | | 0.986 / 0.989 / 0.990 | 0.43 / 0.35 / 0.32 |
| 12 updates | 0.785 / 0.834 / 0.843 | | | | 0.983 / 0.987 / 0.987 | 0.58 / 0.42 / 0.44 |
| 20+ changes (n 1 450) | 0.756 / 0.845 / 0.847 | | | | 0.983 / 0.989 / 0.988 | 0.57 / 0.38 / 0.40 |
| 30+ medicines (n 157) | 0.541 / 0.650 / 0.631 | | | | 0.975 / 0.980 / 0.982 | 1.61 / 1.30 / 1.17 |

- Per medicine the models are right about 99% of the time; whole-list errors are one or two medicines in
  a long list. The set-versus-sequence gap (right medicines, wrong order or repeated) is 2.2–2.4%.
- More factors help where histories are long or change a lot (8 and 12 updates, 20+ changes, 20+
  medicines: n_h ≥ 2 above n_h = 1 with p 0.004–0.048 on most of these), and not on short or
  quiet histories (4 updates, 0–4 changes: p 0.09–0.7). **Almost all of it is bought by the second
  factor:** n_h = 2 and 3 are within ±0.02 of each other in exact match and F1 in every group.
- The 1-factor run that failed to extrapolate (seed 4): exact 0.939 at 4 updates, 0.166 at 8, 0.461 at
  12; at 12 updates precision 0.947 (others 0.978–0.993) and recall 0.960, 1.58 wrong medicines per
  answer, 5% malformed: it mostly lists medicines that are no longer given.

### The gate on the MIMIC-IV medication task — pre-registered 7 November, before any run

**Question.** On MIMIC, more fixed factors seem to help (late E 0.827 / 0.854 / 0.869 for n_h 1 / 2 / 3
at 32 000 steps; not decided, the sweep is NOT CONVERGED). Given up to K = 3 factors, does the gate
keep the 3-factor accuracy while using fewer factors per token?

**Order of work, decided 7 November with Utkarsh:** per-medicine scores of the 15 fixed models (running),
then this gate experiment, then the end-semester review, then the 64 000-step rerun of the fixed sweep.

**Setup.** `work/exp_mimic_gate.py`, driver `work/run_mimic_gate.sh`. Everything as the MIMIC fixed sweep at
32 000 steps (data `~/mimic_task/v1`, dev split, Shashwat's model in pure PyTorch, optimiser, constant
learning rate, seed scheme, batch 64, quick evaluation every 2 000 steps on 500 per group, 1 728 640
parameters; the gate's parameters come out of the MLP width). The gate is the Synthea one, unchanged
(open start, bias 4; hard straight-through gates from step 1; first factor always on; penalty γ × mean
order over non-padding tokens, averaged over the 2 layers, ramped over 4 000 steps). K = 3. Models saved
to `~/mimic_task/v1/models` (outside the repository).

**Penalty strength: chosen on the dev split** — the fallback recorded when C0 failed its prospective
test on Synthea (3 November). For reference, C0 would give γ = 0.0004 here (late training loss of fixed 2
minus fixed 3: 0.01367 − 0.01327); it is not used.
- **Stage 1 (probe):** γ ∈ {0.001, 0.003, 0.01} × seeds 0, 1 (6 runs, interleaved by seed).
- **Choice:** the **largest** γ whose mean late E over its 2 runs is ≥ the fixed-3 median late E − 0.03
  (0.869 − 0.03 = **0.839**). Computed by the script once all 6 runs are finished. If no γ qualifies,
  stage 2 is not run (the script exits with code 3).
- **Stage 2 (final):** the chosen γ × seeds 2, 3, 4. The decision uses all 5 runs at that γ (seeds 0–4).
  Two of them were used to choose γ, so the 3 new runs are also reported on their own.

**Measured.** Late E as in the sweep (mean of the last 4 quick evaluations of the W8/W12 mean). **Order** =
mean factors per non-padding token, hard gates, final evaluation, pooled over the W4, W8 and W12 groups
(2 000 examples each, each example once); also per layer, by token kind and by group, and the late order
(mean over the last 4 quick evaluations).

**Decision** (5 runs at the chosen γ; reference: the 5 fixed n_h = 3 runs at 32 000 steps):
- **UNINFORMATIVE** if no run reaches 0.107 (shortcut floor + 0.10).
- **LOSES ACCURACY** if the median late E < 0.839, or the gate's runs lie below fixed 3 at one-sided exact
  Mann–Whitney p < 0.05.
- Otherwise by the median order: **ACCURACY WITH SAVING** ≤ 2.0 (at least half of the two optional
  factors closed) · **ACCURACY, SMALL SAVING** between · **ACCURACY, NO SAVING** ≥ 2.75.
- Runs at order ≤ 2.0 reported as k/5 with a Wilson interval. One-sided Mann–Whitney p against fixed 1, 2
  and 3 reported. Convergence reported, not acted on: no rerun.
- The comparison is at the same training length as the fixed references (32 000 steps), which were not
  converged; both may change with longer training.
- The order is a factor count, not a speedup. Timing (for example the layer built at the gate's per-layer
  order, as on Boxes) is a separate step, pre-registered before it runs.

**What follows.**
- ACCURACY WITH SAVING → after the review: the layer built at the gate's per-layer order (rounded up),
  trained and timed against fixed 3, pre-registered separately.
- ACCURACY, SMALL SAVING or NO SAVING → reported as such; the next attempt on the penalty is its timing
  (item 1b), pre-registered separately.
- LOSES ACCURACY → reported; first question: is it the 3 new seeds alone (seed variation) or the γ?
- No γ qualifies → stage 2 not run; the probe is reported; what follows is decided and pre-registered then.
- UNINFORMATIVE → a setup fault; fixed before anything is concluded.

**Test split.** Still held back. At the end of the medical work, every saved model (fixed and gated) is
evaluated once on it.

**Prediction** (weakly held): γ 0.01 does not qualify, 0.001 does; the chosen γ is 0.001 or 0.003, and
the verdict is **ACCURACY WITH SAVING** with a median order between 1.2 and 2.0. Reason: the loss bought by
the two optional factors in the fixed sweep (0.01487 − 0.01327 = 0.0016) is of the order of the penalty for
keeping them at γ 0.001 (2γ = 0.002) and well below it at 0.01; on Synthea, a γ 8× smaller than 0.001
already took the order to 1.76. Why weakly: the bar (0.839) is only 0.012 above the fixed-1 median, so a
gate that settles near one factor with fixed-1 accuracy fails it. **Fails if** the verdict is anything
other than ACCURACY WITH SAVING, or no γ qualifies.

**Tests.** `exp_mimic_gate.py --selftest`: 7 checks, 7/7 broken versions caught. They cover the γ choice
(a version that takes the smallest qualifying γ) and the reference (one that compares with fixed 1).
They also cover a decision that ignores the Mann–Whitney test, a strict ≤ 2.0, a choice made before all
6 probe runs finish, order pooled over every group instead of W only, and a checkpoint without its
vocabulary. The evaluation equals `exp_boxes_gate.evaluate` exactly. The W-pooled, per-layer order matches
a one-example-at-a-time recount (the first version of the recount fed whole examples rather than the
model's input and failed: the recount was wrong, not the code). A short run's checkpoint loads in the
per-medicine scorer. End to end on made-up data: a probe run, a saved model, stage 2 refused while the
probe was incomplete, exit 3 when no γ qualifies, γ 0.003 chosen when only it qualifies, the read-out.
Driver: 6 checks, 4/4 broken versions caught (fresh launch, relaunch without a second smoke, no γ, CUDA
faults, code error, failed smoke). The GPU smoke runs inside the driver.

**Cost.** About 3.6 h per run (Synthea: a gate run took 1.15× fixed 3; fixed 3 takes 189 min here):
stage 1 ≈ 22 h, stage 2 ≈ 11 h, **≈ 33 h** in all.

### The gate on the MIMIC-IV medication task — result, 8 November (applied as pre-registered)

`results/mimic_gate.json`, `results/mimic_gate.log`, `results/mimic_gate_summary.txt`; COMPLETE 8 November,
no CUDA faults, 9 trained runs (6 probe + 3 final; the 2 probe runs at the chosen γ are reused in the five), 205–223 min per run, 31.5 h in all. (Corrected 11 November: this line first said "11 runs" and "205–213 min"; both were wrong.)

**Probe (seeds 0, 1).** Mean late E: γ 0.001 → 0.858 (order 2.09, 2.26), γ 0.003 → 0.844 (1.71, 1.65),
γ 0.01 → 0.815 (1.21, 1.16). Bar 0.839: 0.001 and 0.003 qualify, 0.01 does not. **Chosen γ = 0.003**
(largest qualifying), by the script.

**Final, γ 0.003, seeds 0–4.**

| seed | late E | order | layer 1 | layer 2 |
|---|---|---|---|---|
| 0 | 0.843 | 1.707 | 2.20 | 1.21 |
| 1 | 0.845 | 1.645 | 2.03 | 1.26 |
| 2 | 0.877 | 1.614 | 2.04 | 1.19 |
| 3 | 0.840 | 1.654 | 2.01 | 1.30 |
| 4 | 0.770 | 1.730 | 2.14 | 1.32 |

Late E sorted [0.770, 0.840, 0.843, 0.845, 0.877], **median 0.843** (bar 0.8385; fixed-3 median 0.8685).
Order sorted [1.614, 1.645, 1.654, 1.707, 1.730], **median 1.654**; runs ≤ 2.0: **5/5** (Wilson 95%
[0.57, 1.00]). One-sided exact Mann–Whitney, gate below fixed 3: p = 0.111 (below fixed 2: 0.155; below
fixed 1: 0.857). Convergence (reported, not acted on): median quick-eval E changed −0.014 over the last
quarter.

**Decision: ACCURACY WITH SAVING.** **Prediction held** (0.01 did not qualify, 0.001 did; chosen γ 0.003;
verdict ACCURACY WITH SAVING with median order 1.65, inside the predicted 1.2–2.0).

**Qualifications — what this result does not say.**
- **The margin is thin.** The median clears the bar by 0.005. The 3 runs not used to choose γ have a
  median of 0.840 on their own ([0.770, 0.840, 0.877]), at the bar. With 5 runs against 5, p = 0.111 is
  not evidence that the gate matches fixed 3 — only that the rule's loss test did not fire.
- **Seed 4 (0.770) is weak on long histories** (W12 0.708 at the end; at training length it matches the
  others, 0.932). The fixed n_h = 1 run at seed 4 also failed to extrapolate (0.372); fixed 2 and 3 at
  seed 4 did not. Not diagnosed; not claimed as a gate effect or ruled out as one.
- **Accuracy per factor is not better than choosing a fixed order.** The straight line between the fixed-1
  and fixed-2 medians (0.827 at 1, 0.854 at 2) gives 0.845 at 1.65 factors; the gate's median is 0.843.
  The gate reaches about the fixed-2 accuracy at fewer notional factors, but no more than a fixed model
  of that size would be expected to. Post hoc, not part of the rule.
- **The order is a factor count, not a speedup.** Nothing has been timed on MIMIC.
- Same training length as the fixed references (32 000 steps), which were NOT CONVERGED; both may change.
- The gate's late training loss (0.0145–0.0161) is near the fixed-1 level (0.01487), above fixed 3
  (0.01327): the penalty is buying factors with loss, as designed.

**Per-layer pattern.** Layer 1 keeps 2.01–2.20 factors, layer 2 1.19–1.32, in every run — the same shape
as Boxes and Synthea. By token kind the visit tokens get the fewest (1.49–1.60).

**What follows (as pre-registered).** After the review: the layer built at the gate's per-layer order,
trained and timed against fixed 3, pre-registered separately. **The rounding needs settling first:**
"rounded up" as written gives **[3, 2]** (layer 1 at 2.01–2.20, layer 2 at 1.19–1.32), barely smaller than
fixed 3 ([3, 3]); rounding to nearest gives **[2, 1]**, the shape built on Boxes. Decided, with the reason,
in that pre-registration before any run; the honest candidate comparison is probably both against fixed 3. Then the 64 000-step fixed rerun and the test-split
evaluation of every saved model.

**Reported in the end-semester report and presentation (v3, 8 November)** with the five runs, these
qualifications and the factor count stated as notional.

### Re-scoring the saved MIMIC models on unused validation examples — registered 11 November, before it is run

**Why.** Audit of 11 November (`claude/AUDIT_2026-11-11.md`, item 2): every MIMIC decision so far —
the fixed sweep's verdict, the choice of γ, the gate's verdict — rests on the same 1 000 validation
examples (the first 500 of the W8 and of the W12 evaluation set, scored at the last four quick
evaluations). One example is 0.001 of E; the gate cleared its bar by 0.005. The late average smooths
checkpoints, not examples. All 15 fixed and 9 gated models are saved.

**What.** `work/rescore_mimic_full.py` (self-test 7 checks, 8/8 broken versions caught; end-to-end run
on made-up data with saved toy models, including resume). For each saved model: (1) VERIFY — rebuild
the training run's own W4/W8/W12 evaluation sets and reproduce the stored final scores within 0.002;
(2) FRESH — teacher-forced exact match on a fixed random sample of 20 000 validation examples per
history length taken from rows in none of the training-time evaluation sets (any group). E = mean of
W8 and W12. Gated models: factors per token per layer on the same examples. No training. Aggregates only.

**Status: report only.** The verdicts of 4 and 8 November stand as registered. This states how far they
depend on the 1 000 examples; it is not a second attempt at the decision. Note the fresh score is of
the final checkpoint, not a late average, so it carries the last step's swing (on MIMIC the quick-eval
E moves by up to a few hundredths between evaluations); it is compared between configurations, all
scored the same way.

**Reading, fixed now.**
- Any model whose VERIFY is a MISMATCH is listed and left out of every statement until explained.
- "Gate within 0.03 of fixed 3": **supported on fresh examples** if the median E of the five γ 0.003
  runs is at or above the fixed-3 median − 0.03; otherwise **not supported on fresh examples**, and the
  report and slides say "close to two-factor accuracy" without the 0.03 claim.
- "Extra factors help": reported as the three medians, the sorted runs, and the exact one-sided
  Mann–Whitney p values; no threshold.
- Per-layer orders: reported; expected to reproduce 2.0–2.2 / 1.2–1.3.

**Prediction.** The 0.03 claim holds, narrowly: fixed-3 median minus gate median between 0.015 and
0.03. Weakly held (the three runs not used to choose γ sat at the bar). It fails if the gap exceeds
0.03. Second prediction: the order of the three fixed medians (1 < 2 < 3) is reproduced; fails if not.

**Cost.** Forward passes only: 66 000 examples per model, 24 models; estimated 2–3 h in all on the
laptop. A one-model smoke run (`--limit_models 1 --per_w 500`) first.

**Also corrected on 11 November (report and slides v7, no new runs):** the first Boxes figure and its
text used final-evaluation scores (0.810 / 0.915 / 0.889); they now use late averages like everything
else: 0.799 [0.614–0.881] / 0.872 [0.853–0.902] / 0.897 [0.825–0.911]; one below two p = 0.028 (5 v 5),
0.111 with all eight two-factor runs (median 0.855); three against two p = 0.21 (5 v 5), 0.064 against
the eight. With 5+ operations 0.764 / 0.807 / 0.858. **"A third factor adds nothing" was a statement of
the final-step scores and is withdrawn**: on late averages three is at least as good as two and the gain
is not established. Consequence to carry forward: the Boxes gate was capped at two factors on the
strength of that statement. Training settings in the report now state the 200-step warm-up, weight
decay 0.01, betas (0.9, 0.95) and gradient clipping at 1.0.

### Re-scoring on unused validation examples — result, 11 November (read as registered)

`results/mimic_rescore.json`, `.log`, `_summary.txt`; 24 models, about 16 minutes in all. **Correction to
the registration above:** the validation split has 98 120 examples in total (not "about 98 000 per
length"); 22 093 are in a training-time evaluation set; the fresh sample is 59 235 (W4 20 000, W8 20 000,
W12 19 235 — all there were). One model's E is known to ± 0.003–0.004 (95%) from the examples.

**VERIFY: 24/24 MATCH**, every stored W4/W8/W12 score reproduced to four decimals. The saved models are
the models the runs scored.

**Fresh E (final checkpoint, mean of W8 and W12), sorted, median:**

| configuration | runs | median |
|---|---|---|
| fixed 1 | [0.324, 0.818, 0.824, 0.835, 0.868] | 0.824 |
| fixed 2 | [0.801, 0.871, 0.879, 0.893, 0.908] | 0.879 |
| fixed 3 | [0.786, 0.881, 0.885, 0.887, 0.898] | 0.885 |
| gate γ 0.001 | [0.829, 0.878] | 0.854 |
| gate γ 0.003 | [0.795, 0.851, 0.859, 0.875, 0.888] | 0.859 |
| gate γ 0.01 | [0.760, 0.818] | 0.789 |

Gate γ 0.003, factors per token [1.608, 1.639, 1.646, 1.701, 1.723]; layer 1 2.00–2.19, layer 2 1.19–1.31.

**Registered readings.**
- "Gate within 0.03 of fixed 3": **supported on fresh examples** — gate median 0.8587, bar 0.8850 − 0.03 =
  0.8550, above by 0.0037. **Prediction held** (gap 0.026, inside 0.015–0.03).
- Order of the fixed medians 1 < 2 < 3: **reproduced** (second prediction held) — but see below.
- Per-layer orders: reproduced.

**What the fresh examples change (not registered readings; stated so they are not lost).**
- **Two and three factors are indistinguishable**: 0.879 against 0.885, p = 0.50. One below two p = 0.048,
  one below three p = 0.048 (exact, one-sided, 5 v 5). The earlier "three above two" (0.869 against 0.854)
  was the late average of two-factor runs that were still rising plus 1 000 examples. **On MIMIC the
  second factor helps and the third is not shown to.**
- **The gate is below fixed 2**: 0.859 at 1.65 factors against 0.879 at 2 (p = 0.155). The straight line
  between the fixed-1 and fixed-2 medians gives 0.860 at 1.65: the gate sits on it, as on the 1 000
  examples. No efficiency gain over choosing a fixed order.
- **The choice of γ is a knife edge.** On fresh examples the two probe runs average 0.85354 (γ 0.001),
  0.85501 (γ 0.003), 0.78926 (γ 0.01) against a bar of 0.85502: by the selection rule as written, no γ
  qualifies (0.003 misses by 0.00001). The selection of 8 November is not robust to the examples used.
- **Variation between runs is the limit, not the number of examples.** Every configuration has one run
  0.06–0.5 below its median (fixed 1 seed 4: 0.324; fixed 2 seed 1: 0.801; fixed 3 seed 0: 0.786; gate
  seed 4: 0.795), against ± 0.004 from the examples. Five runs cannot separate differences of 0.02.
- By list length and number of changes the same picture: 30+ medicines 0.54 / 0.67 / 0.62 / gate 0.61;
  20+ changes 0.76 / 0.85 / 0.85 / gate 0.82.

**Caveat.** Final checkpoints, not late averages; all configurations scored alike.

**Consequences.** (1) Report wording — done 12 November (v8), on Utkarsh's decision; it was to read: MIMIC — "the second
factor helps; a third is not shown to"; the gate "reaches accuracy between one and two factors at 1.65
factors per token", with the 0.03 statement kept as it passed. (2) The 64 000-step rerun matters less for
"2 v 3" than more seeds do. (3) Any future MIMIC decision is scored on the fresh sample, not on 1 000
examples.

### Plan change, 12 November: the audit's Phase 1 is adopted

Utkarsh, 12 November: go with the recommendation. So (a) the MIMIC wording in the report and slides now
includes the re-scoring (v8: a paragraph and table in Chapter 4, one sentence each in the abstract and
conclusion, one limitation, one slide); (b) Phase 1 of `claude/AUDIT_2026-11-11.md` replaces the open
items of Part 7 as the working plan, one experiment at a time, each registered here before it runs.
This sets aside, with reasons recorded in the audit, "penalty strength without a search" and the layer
at the gate's order on MIMIC as the next steps: neither can change the finding that at two layers the
gate does not improve on a fixed order. The 64 000-step rerun stays registered and deferred.
Order: 1 per-layer grid on Boxes (below) → 2 pruning baseline → 3 gate with context → 4 depth →
5 A₅ at two factors. Later items may be re-ordered by what 1 shows; any re-ordering is recorded here.

### Boxes: every fixed order per layer — registered 12 November, before any run

**Why.** The gate's Boxes result is a per-layer shape, [2, 1]. There are nine such shapes for two
layers and up to three factors; only [1,1], [2,2], [3,3] and [2,1] have been trained, and no model with
more factors in the second layer than in the first, on any task. Two questions that do not need the gate:
is a factor worth more in the first layer, and would training the nine shapes have found [2, 1]?

**What.** `work/exp_boxes_grid.py` (self-test 9 checks, 9/9 broken versions caught; three
configurations trained 150 steps on the real Boxes data on CPU). New runs: [1,2], [1,3], [2,3], [3,1],
[3,2] and the width check ([2,1] at MLP width 455 instead of the matched 522), seeds 0–4: **30 runs**,
16 000 steps, the settings and the training loop of the fixed sweep and of [2,1] (`exp_boxes_gate.run`,
unchanged). Matched MLP widths 522 / 455 / 388 / 455 / 388, all exactly 469 120 parameters.
**Reused, not re-run:** [1,1], [2,2], [3,3] seeds 0–4 (`results/boxes_order.json`) and [2,1] seeds 0–4
(`results/boxes_gate.json`); the builder used here gives the same network (same output from the same
weights; the initial draw differs, as between seeds). Score: late average of E, seeds 0–4, every shape.

**Readings, fixed now (coded in the script; none before all 30 runs are in).**
- **Q1, first layer or second.** Three swaps at equal total: [2,1] v [1,2], [3,1] v [1,3], [3,2] v [2,3].
  FIRST LAYER if the first-heavy median is higher in all three and the pooled exact one-sided
  Mann–Whitney (15 v 15 runs) gives p < 0.05; SECOND LAYER for the mirror image; otherwise NO
  DIFFERENCE SHOWN. FIRST LAYER → "more factors early" is stated for Boxes and becomes the hypothesis
  tested at depth (item 4). Otherwise it is not claimed, and the gate's [2, 1] is "one of several
  equivalent shapes".
- **Q2, would a grid have found it.** The cheapest shape (fewest total factors; ties to the higher
  median) whose median is within 0.03 of the best median. THE GATE SHAPE if it is [2, 1]: then on two
  layers a nine-shape grid finds the gate's answer, and the report says so, with both costs. NOT THE
  GATE SHAPE: the shape is named, and whether [2, 1] is among the shapes not beaten on cost and
  accuracy is reported.
- **Q3, the wider MLP.** KEEPS ACCURACY if [2,1] at width 455 has a median no more than 0.03 below
  [2,1] at 522; otherwise NEEDS THE WIDER MLP, and "equal accuracy with fewer factors" on Boxes is
  restated as "with fewer factors and a wider MLP".

**Predictions.** Q1: FIRST LAYER (moderately held; the gate chose it on three tasks). Fails on any other
verdict. Q2: THE GATE SHAPE (weakly held: it needs the best median to be at most 0.907; [3,3] is at
0.897). Fails if another shape is named. Q3: KEEPS ACCURACY. Fails otherwise.

**Known weakness, stated in advance.** Runs of one shape differ by 0.05–0.25 and about one in five to
eight is far below the rest (audit item 15). Five runs per shape cannot separate differences of 0.02;
Q1 pools 15 against 15 for that reason, and Q2's 0.03 tolerance is the project's standing one.

**Cost.** From the earlier runs' times (14 / 33 / 75 min for [1,1] / [2,2] / [3,3]; [2,1] 24 min):
about 244 min per seed, **about 20 h** in all. Resumable; seeds are the outer loop, so a stopped run
leaves the shapes balanced. Checkpoints kept (`checkpoints/boxes_grid/`) for the pruning baseline.

### Boxes: every fixed order per layer — result, 13 November (read as registered)

`results/boxes_grid.json`, `.log`, `_summary.txt`; 30 runs, 20.8 h, none diverged, no faults. Minutes per
run 24 / 46 / 54 / 46 / 55 for [1,2] / [1,3] / [2,3] / [3,1] / [3,2] (the cost adds up layer by layer).

Late averages, seeds 0–4, sorted; median (rows: layer 1; columns: layer 2):

| layer 1 \ layer 2 | 1 | 2 | 3 |
|---|---|---|---|
| **1** | 0.799 [0.614, 0.713, 0.799, 0.833, 0.881] | 0.805 [0.618, 0.731, 0.805, 0.834, 0.863] | 0.744 [0.681, 0.681, 0.744, 0.745, 0.750] |
| **2** | 0.877 [0.851, 0.877, 0.877, 0.881, 0.908] | 0.872 [0.853, 0.856, 0.872, 0.895, 0.902] | 0.889 [0.833, 0.870, 0.889, 0.896, 0.897] |
| **3** | 0.863 [0.806, 0.848, 0.863, 0.889, 0.906] | 0.892 [0.875, 0.883, 0.892, 0.901, 0.922] | 0.897 [0.825, 0.882, 0.897, 0.905, 0.911] |

**Q1: FIRST LAYER. Prediction held.** [2,1] 0.877 v [1,2] 0.805 (p 0.008); [3,1] 0.863 v [1,3] 0.744
(p 0.004); [3,2] 0.892 v [2,3] 0.889 (p 0.21); pooled 15 v 15 p = 0.001. Note the third swap shows
nothing: once the first layer has two factors, where the rest go does not matter.

**Q2: THE GATE SHAPE. Prediction held.** Best median [3,3] 0.897; cheapest within 0.03: [2,1] (three
factors, 0.877). Not beaten on cost and accuracy: [1,1], [2,1], [3,2], [3,3]. So on two layers,
training the nine shapes finds the gate's answer.

**Q3: KEEPS ACCURACY. Prediction held.** [2,1] at MLP width 455: 0.854 [0.727, 0.836, 0.854, 0.867,
0.930] against 0.877 at 522 (difference 0.023, inside the 0.03 tolerance, with a wider spread).

**Beyond the registered readings (post hoc, labelled as such).**
- **What decides accuracy is whether the first layer has at least two factors.** Pooling the 15 runs of
  each row: first layer 1 → 0.745, 2 → 0.877, 3 → 0.889 (1 below 2: p < 0.001; 2 below 3: p 0.22).
  Pooling columns: second layer 1 → 0.863, 2 → 0.872, 3 → 0.870 (no difference, p 0.28–0.64).
- Extra factors in the second layer with one in the first do not help and may hurt: [1,3] 0.744 is below
  [1,1] 0.799 (p 0.21), at a narrower MLP (455 against 589).
- A possible further gain from five or more factors ([3,2], [3,3], [2,3] at 0.889–0.897 against [2,1]
  0.877) is not separable: p 0.16–0.21.
- **The gate's allocation was right.** Without any of these runs it put the second factor in the first
  layer (67–100% of tokens) and not in the second (0.04–6.6%). This is the first independent
  confirmation that what the gate reports is a property of the task and layer, not of the gate.

**Correction to the audit (item 9), 13 November.** It said the gate "costs more than the search it
replaces". That compared the gate search with the three uniform models. Against the nine-shape grid
this experiment shows is the real alternative, one seed costs: Boxes, grid 6.2 h (371 min) against one
gated run of about 0.6 h per penalty value at a maximum of two factors; MIMIC, grid about 18 h
(estimated from the per-layer additivity seen here) against 10.5 h for three penalty values plus 3.2 h
for the reference. **The gate is cheaper than the grid, by a small factor at two layers; the grid grows
as 3^layers and the gate does not.** What the grid result does show is that at two layers the gate
finds nothing a short grid would not.

**Consequence.** The claim to test next is no longer "the gate saves factors" but **"in DeltaProduct the
higher order is needed only in the first layer"**, which the gate pointed to on three tasks and the grid
confirms on one. If it holds in deeper models it is a design rule that needs no gate at inference and
gives a measured saving (a 4-layer model at [2,1,1,1] does 5 micro-steps per token against 8).
Proposed order, each to be registered before running: (a) depth screen on Boxes — 4 layers, uniform one
against uniform two, 5 runs each, about 8 h: does order matter at all once there is depth? (b) if yes,
placement at depth (second factor in layer 1, 2, 3 or 4) with the gate run alongside as the predictor;
(c) the swap on MIMIC, [2,1] against [1,2], 5 runs each, about 14 h, which also builds and can time the
[2,1] layer on clinical records. Items 2 (pruning) and 3 (gate with context) wait on (a) and (b).

### Boxes at four layers, stage A: does order still matter with depth? — registered 13 November, before any run

**Why.** The grid (above) says the second factor is needed in the first layer only. The value of that
rule is in deeper models, where a per-layer grid is no longer cheap. First the cheap question: at four
layers, does a second factor help at all? Each layer edits its memory once per token and factor, so
four one-factor layers make as many edits as two two-factor layers; depth may replace order.

**What.** `work/exp_boxes_depth.py` (self-test 7 checks, 6/6 broken versions caught). Two models, seeds
0–4: **[1,1,1,1]** at MLP width 589 and **[2,2,2,2]** at width 455 — each layer exactly a layer of the
two-layer models, both 906 624 parameters; 16 000 steps, all settings and the training loop as the
grid. 10 runs. Score: late average of E. The two-layer [1,1] (0.799) and [2,2] (0.872) are quoted
beside them, not re-run.

**Readings, fixed now (coded; none before all 10 runs).**
- **DEPTH SETUP SUSPECT** if both four-layer medians are more than 0.03 below the two-layer [1,1]
  median (0.799): a deeper model doing worse than the shallow one-factor model is a training problem
  of ours until shown otherwise (learning rate, warm-up, steps); it is investigated and nothing else is
  read.
- **ORDER MATTERS AT DEPTH** if the [2,2,2,2] median exceeds the [1,1,1,1] median by at least 0.03 and
  the exact one-sided Mann–Whitney p (one-factor runs lower, 5 v 5) is below 0.10. → stage B on Boxes:
  where the second factor has to sit ([2,1,1,1], [1,2,1,1], [1,1,2,1], [1,1,1,2]), with the gate run
  alongside as the predictor; registered separately.
- **NOT SHOWN AT DEPTH** otherwise. → no stage B on Boxes; Boxes at four layers cannot test the
  first-layer rule. Next is the swap on MIMIC ([2,1] v [1,2]) and the choice of a task where order
  survives depth.
- Reported with either: whether four one-factor layers reach the two-layer two-factor model (within
  0.03 of 0.872), i.e. whether depth replaces the second factor.

**Prediction.** NOT SHOWN AT DEPTH, with the four-layer one-factor median at 0.85 or above (depth
replaces the second factor on this task). Weakly held. Fails on ORDER MATTERS AT DEPTH — which would be
the better outcome for the first-layer rule.

**Cost.** From the two-layer times: about 28 and 66 min per run, **about 8 h**. Resumable; checkpoints
kept in `checkpoints/boxes_depth/`.

### Boxes at four layers, stage A — result, 14 November (read as registered)

`results/boxes_depth.json`, `.log`, `_summary.txt`; 10 runs, 7.8 h, none diverged, no faults; 29 and 65
min per run.

| model | late E, sorted | median |
|---|---|---|
| [1,1,1,1] | [0.670, 0.738, 0.753, 0.791, 0.887] | 0.753 |
| [2,2,2,2] | [0.728, 0.872, 0.890, 0.898, 0.901] | 0.890 |
| two layers [1,1] (reference) | [0.614, 0.713, 0.799, 0.833, 0.881] | 0.799 |
| two layers [2,2] (reference) | [0.853, 0.856, 0.872, 0.895, 0.902] | 0.872 |

**ORDER MATTERS AT DEPTH**: two factors above one by 0.137, p (one-factor runs lower) = 0.075.
**My prediction failed**: I predicted NOT SHOWN with the one-factor model at 0.85 or above. It is at
0.753. Setup guard not triggered (the two-factor model is at 0.890).

**What it shows.**
- **Depth does not replace the second factor.** Four one-factor layers (0.753) are no better than two
  (0.799); the note "depth replaces the second factor" did not fire. Doubling the depth of the
  two-factor model adds little (0.890 against 0.872).
- The gap is on every extrapolation bucket: 3 operations 0.824 / 0.928, 4 operations 0.752 / 0.896,
  5+ operations 0.684 / 0.844 (medians of late averages, one / two factors).
- Limits: five runs each; p = 0.075; one weak two-factor run (0.728) and one strong one-factor run
  (0.887); by seed, two factors are ahead in 4 of 5.

**Consequence (as registered): stage B on Boxes.** Where must the second factor sit at four layers —
[2,1,1,1], [1,2,1,1], [1,1,2,1], [1,1,1,2] — with the gate (maximum two factors) run alongside as the
predictor of that answer. To be registered separately before any run. Expected cost from the additive
run times: about 38 min per placement run (≈ 13 h for 4 × 5) and about 70 min per gated run.

### Boxes at four layers, stage B: where the second factor must sit, and whether the gate says so — registered 14 November, before any run

**Why.** Stage A: at four layers the second factor matters (0.890 against 0.753) and depth does not
replace it. On two layers it was needed in the first layer only, and the gate had said so. At four
layers there are 16 ways to give layers a second factor: the first setting where a grid is not the
obviously cheaper tool, so the first real test of the gate as a predictor.

**What.** `work/exp_boxes_place.py` (self-test 8 checks, 7/7 broken versions caught).
- **Part 1, placement:** [2,1,1,1], [1,2,1,1], [1,1,2,1], [1,1,1,2], seeds 0–4, MLP width 556 (906 624
  parameters, as stage A). 20 runs.
- **Part 2, the gate:** the gated four-layer model, maximum two factors per layer, MLP width 422
  (906 624 parameters with the gates), seeds 0–4, **γ = 0.006, fixed in advance, no search.** Reason for
  the value: the penalty is γ × the order averaged over layers, so one factor in one layer costs γ / layers
  per token; 0.006 / 4 = 0.0015 is its price on two-layer Boxes (0.003 / 2). After training, the share of
  tokens on which each layer keeps its second factor is measured on the validation split from the saved
  model. 5 runs.
- 16 000 steps, settings and training loop as stages A and the grid; late averages. [1,1,1,1] and
  [2,2,2,2] are read from stage A.

**Readings, fixed now (coded; part 1 when its 20 runs are in, part 2 when all 25 are).**
- A placement **recovers** if its median is within 0.03 of [2,2,2,2]'s (0.890, so 0.860 or above).
- **Part 1:** FIRST LAYER ONLY (layer 1 recovers, no other does) · FIRST LAYER, AND OTHERS · NOT THE
  FIRST LAYER (another recovers, layer 1 does not: the two-layer rule does not carry to depth) · ONE
  LAYER IS NOT ENOUGH (none recovers: more than one two-factor layer is needed; the follow-up builds
  the shape the gate selects and the pairs).
- **Part 2:** a layer is **selected** if the median share of tokens keeping its second factor, over the
  five runs, is at least one half. GATE LOSES ACCURACY if the gated median is more than 0.03 below
  [2,2,2,2] (then the allocation is not read; no second γ is tried under this registration) · GATE
  PREDICTS (exactly one layer selected, and it recovers) · GATE PREDICTS, NOT THE CHEAPEST (a recovering
  layer is selected together with others) · GATE MISSES (no selected layer recovers, or none selected)
  · DEFERRED if part 1 is ONE LAYER IS NOT ENOUGH. Also reported: in how many of the five runs the
  layer with the largest share is a recovering one.

**What each outcome means for the project.** FIRST LAYER ONLY + GATE PREDICTS: the first-layer rule
holds at depth and the gate finds it in one run where a grid needs sixteen shapes — the claim the
paper would rest on, to be repeated on a second task. FIRST LAYER ONLY + GATE MISSES (or loses
accuracy): the rule is the result; the gate is not a reliable guide and is reported as such.
NOT THE FIRST LAYER: the two-layer finding does not generalise; the gate's reading decides whether it
is still useful.

**Predictions.** Part 1: FIRST LAYER ONLY (moderately held). Fails on any other verdict. Part 2: GATE
PREDICTS with layer 1 selected (weakly held: γ was not searched, and at 0.0015 per factor the gate may
keep more than one layer — GATE PREDICTS, NOT THE CHEAPEST is the likeliest way to fail).

**Cost.** Placements about 38 min per run (≈ 13 h); gated runs about 70 min (≈ 6 h); **about 19 h**.
Resumable; seeds are the outer loop, each seed's gated run after its four placements.

### Boxes at four layers, stage B — result, 15 November (read as registered)

`results/boxes_place.json`, `.log`, `_summary.txt`; 25 runs, about 18 h (37 min per placement run, 66 min per
gated run), none diverged, no faults. Placement models 907 136 parameters, gated 906 376 (reference 906 624).

| model | late E, sorted | median |
|---|---|---|
| [1,1,1,1] (stage A) | [0.670, 0.738, 0.753, 0.791, 0.887] | 0.753 |
| **[2,1,1,1]** | [0.834, 0.869, 0.881, 0.901, 0.937] | **0.881** |
| [1,2,1,1] | [0.733, 0.736, 0.785, 0.823, 0.835] | 0.785 |
| [1,1,2,1] | [0.697, 0.755, 0.772, 0.811, 0.823] | 0.772 |
| [1,1,1,2] | [0.615, 0.729, 0.764, 0.787, 0.828] | 0.764 |
| [2,2,2,2] (stage A) | [0.728, 0.872, 0.890, 0.898, 0.901] | 0.890 |
| **gate, γ 0.006** | [0.844, 0.877, 0.896, 0.912, 0.917] | **0.896** at 1.18 factors per token |

Gate, share of tokens keeping the second factor per layer (validation), by seed: [0.596, 0.002, 0, 0],
[0.936, 0, 0.001, 0], [0.926, 0.001, 0, 0], [0.680, 0, 0, 0], [0.703, 0, 0, 0].

**Part 1: FIRST LAYER ONLY. Prediction held.** Only [2,1,1,1] recovers (0.881 ≥ 0.860); the other three
placements are lower than it (pooled p < 0.001; [1,2,1,1] alone p 0.008).
**Part 2: GATE PREDICTS. Prediction held.** Layer 1 selected (median share 0.70), layers 2–4 at 0.002 or
less in every run; the most-used layer recovers in 5/5 runs; gate accuracy kept (0.896).

**Post hoc (labelled).**
- A second factor anywhere but layer 1 is worth nothing measurable: [1,2,1,1], [1,1,2,1], [1,1,1,2] pooled
  against [1,1,1,1], p 0.47–0.57.
- [2,1,1,1] cannot be told from [2,2,2,2] (0.881 against 0.890; p 0.42 and 0.66 either way), with 5 micro-
  steps per token against 8. The gate cannot be told from either (p 0.66, 0.79).
- On 5+ operations: [2,1,1,1] 0.834, gate 0.862, [1,2,1,1] 0.731.
- **Inside layer 1 the gate's choice is not systematic per token**: it keeps the second factor on 60–94%
  of tokens depending on the run, and by token kind (description / operation / query / answer) the shares
  move between runs with no kind consistently near zero. The useful output is the per-layer answer,
  as on two layers. The 1.18 factors per token is notional; the realisable saving is [2,1,1,1] at 1.25.
- **γ was not searched.** 0.006 came from keeping the per-layer price of a factor equal to two-layer
  Boxes (γ / layers = 0.0015). It transferred across depth on this task in 5/5 runs.

**Where this leaves the project.** The strongest result so far, and the first where both the rule and the
gate were predicted in advance and held. Limits: one task (Boxes), which is also where the first-layer
pattern was first seen; d = 128; five runs; [2,1,1,1] not yet timed; no test of whether a trained
[2,2,2,2] already reveals the same answer without the gate (an ablation baseline).

**Proposed next (not yet registered).** (1) No training, about an hour: (a) ablation baseline — on the five
saved [2,2,2,2] models, switch off the second factor in one layer at a time and score; if this alone
points to layer 1, the gate's advantage over "train full, then ablate" must be stated as cost only;
(b) time [2,1,1,1] against [2,2,2,2] and the gated model, as for [2,1] on two layers. (2) The first-layer
rule on MIMIC: [2,1] against [1,2] at two layers, five runs each (~14 h); the MIMIC gate already chose
layer 1, so this tests that choice and builds and times [2,1] on clinical records. (3) A structurally
different task where the answer could differ (a group word problem at four layers), with the gate at a
γ set by the same per-layer price: decides whether the paper is "a placement rule for DeltaProduct" or
"a gate that finds task-dependent placements".

### Boxes at four layers: ablation baseline and timing — registered 15 November, before running

**Why.** Stage B: only layer 1 needs the second factor, and the gate found it in 5/5 runs with no search.
Two things are missing before that is claimed. (A) A baseline the gate has not faced: train the full
[2,2,2,2] once, then switch off the second factor in one layer at a time and see which layer the model
relies on. One [2,2,2,2] run costs 65 min, one gated run 66 min; if ablation points to layer 1 as
clearly, the gate has no advantage on Boxes beyond giving a usable model directly. (B) 5 micro-steps
per token against 8 is a count, not a speedup.

**What.** `work/depth_ablate_time.py`, no training (self-test 7 checks, 5/5 broken versions caught;
end-to-end on the real Boxes data with stand-in checkpoints).
- **A:** the five saved [2,2,2,2] models (seeds 0–4). E on the full test evaluation sets (final
  checkpoint; the sets the late averages use) with every factor on and with the second factor of layer
  j switched off (j = 1..4); the same on the validation sets; and the mean β of the second factor per
  layer. Switching off sets the strength to zero, exactly the identity; the self-test shows it equals a
  model built with one factor in that layer and the other weights copied.
- **B:** [2,1,1,1] (seed 0) against [2,2,2,2] (seed 0), with [1,1,1,1] and the gated model as references;
  the two-layer protocol of 24 October unchanged (`time_boxes_orders.py`: same batches, 3 warm-up
  passes, 30 rounds in a seeded random order, per-round ratio, bootstrap 95% interval of the median).
  Pure-PyTorch recurrence, float32, the laptop GPU.

**Readings, fixed now (coded).**
- **A, ablation (test sets; validation reported beside it):** POINTS TO LAYER 1 if layer 1's drop is the
  largest in at least 4 of 5 models, its median drop is at least 0.03, and every other layer's median
  drop is below 0.03 · LAYER 1, OTHERS ALSO USED if the first two hold but another layer's median drop
  is 0.03 or more · DOES NOT POINT TO LAYER 1 otherwise.
  **A, strength:** STRENGTH POINTS TO LAYER 1 if the second factor's mean β is largest in layer 1 in at
  least 4 of 5 models; otherwise not.
  **Consequence.** POINTS TO LAYER 1 → "train full, then ablate" finds the gate's answer at the same
  cost; the gate is reported as one of two equally cheap ways, and its case rests on settings where
  ablation fails. LAYER 1, OTHERS ALSO USED or DOES NOT POINT → ablation of a trained model is not a
  reliable guide to what a model needs when trained without the factor, and the gate is the only one of
  the two that found it here.
- **B, per workload (batch-64 inference, batch-1 inference, training step):** MEASURED SAVING if the
  95% interval of time([2,1,1,1]) / time([2,2,2,2]) lies entirely below 0.95; NO CLAIM otherwise.

**Predictions.** A: LAYER 1, OTHERS ALSO USED (weakly held: a model trained with a second factor in every
layer will lean on all of them; removing an untrained-for factor should hurt anywhere, most in layer 1).
Fails on either other verdict. Strength: no prediction. B: MEASURED SAVING on batch-64 inference and on
the training step with median ratio 0.80 or below (whole training runs took 37 against 65 min); batch 1
MEASURED SAVING with ratio 0.95 or below, weakly held (on two layers it was 0.895). The gated model's
ratio to [2,2,2,2] is 1.0 or above (it computes every factor).

**Cost.** A few minutes for A; B about the length of the two-layer timing. The GPU must be idle.

**Note, 15 November, after registration and before the full run.** While testing the script (CPU, the
real seed-0 checkpoints, 40 examples per bucket, so 120 scored for E), one real reading was seen:
[2,2,2,2] seed 0 scored 0.900; with the second factor off in layer 1, 0.017; off in layer 2, 3 or 4,
0.900 each. This points against the registered prediction (LAYER 1, OTHERS ALSO USED). The readings,
thresholds and predictions above are unchanged; the full run decides. Two checks made on that
checkpoint: switching off a layer's second factor does change the model in every layer (mean absolute
logit change 0.45–0.70 in layers 2–4, 3.6 in layer 1; the predicted token changes at 4–5% of positions
in layers 2–4, 38% in layer 1), so a zero drop is not a switch that failed to act; and all four real
checkpoints load with the expected parameter counts (906,624 / 906,624 / 907,136 / 906,376).
**A limit on what A can show, stated before the result:** switching a factor off in a trained model
measures what that model relies on, not what a model trained without the factor can do (layer 1 off
gives 0.017, far below the 0.753 of [1,1,1,1] trained from scratch). A verdict of POINTS TO LAYER 1
supports "ablation finds the placement"; the accuracy of the placement still rests on the trained
[2,1,1,1] runs of stage B.

### Boxes at four layers: ablation baseline and timing — result, 15 November

`results/boxes_depth_ablate_time.json`, `.log`, `_summary.txt` (laptop GPU, RTX 4050, torch 2.6.0; run as registered).

**A — POINTS TO LAYER 1** (test sets; validation sets give the same verdict). Drop in E when the second
factor of one layer is switched off in a trained [2,2,2,2] model, 5 models (seeds 0–4), final checkpoint:
- layer 1: 0.666, 0.791, 0.849, 0.915, 0.920 (sorted); largest in 5/5; median 0.849 (validation 0.835)
- layers 2–4: every drop between −0.010 and +0.013; medians 0.001, 0.001, 0.000
- full-model E of the five: 0.795, 0.875, 0.919, 0.925, 0.926 (sorted)
- **strength: DOES NOT POINT** — the second factor's mean β is largest in layer 1 in only 3/5 models
  (layers 2–4 carry mean β 0.26–0.81 and can be removed at no cost), so β is not a guide to need.
**Prediction failed:** I predicted LAYER 1, OTHERS ALSO USED; the other layers are not used at all.
**Consequence, as registered:** "train the full model, then switch off one layer at a time" finds the
gate's answer at the same cost (one 65-min run against one 66-min gated run). The gate is one of two
equally cheap ways to find the placement on Boxes; its case now rests on settings where ablation fails,
and none has been shown. What stands more firmly is the finding itself: three methods agree that only
layer 1 needs the second factor (trained placements, the gate, ablation).
Limit, stated before the result: ablation measures reliance (layer 1 off gives 0.004–0.129, below the
0.753 of [1,1,1,1] trained from scratch). Not tested: switching off layers 2–4 together.

**B — MEASURED SAVING on all three workloads**, [2,1,1,1] against [2,2,2,2], seed 0 of each, 30 rounds,
pure-PyTorch recurrence, float32. Median ratio of times (95% interval):
- batch-64 inference 0.688 (0.686–0.690): 31% less time (44.5 → 30.7 ms per batch)
- batch-1 inference 0.841 (0.812–0.856): 16% less (15.5 → 13.1 ms per example)
- training step, batch 64: 0.557 (0.554–0.562): 44% less (227 → 126 ms)
- references: [1,1,1,1] 0.586 / 0.773 / 0.413; gated model 1.048 / 1.101 / 1.030 (no faster, as it computes every factor)
**Predictions held:** batch 64 and training ≤ 0.80; batch 1 ≤ 0.95; gated ≥ 1.0.
Scope: one model per shape; inference and training step on this GPU; widths parameter-matched (455 against
556). Exact match on the timed batches 0.949 against 0.922 is one model each on those batches; equal
accuracy rests on stage B (0.881 against 0.890, 5 runs each, p 0.42).

### Switching factors off together (Boxes) and on the saved MIMIC models — registered 15 November, before running

**Why.** The ablation of 15 November switched off one layer at a time. Two things follow and neither is tested.
(1) If layers 2–4 can be switched off *together* at no cost, a trained [2,2,2,2] already contains a working
[2,1,1,1] and no second training run is needed to get it. (2) Whether "only the first layer needs the factors"
holds on a second task is the open question; the 5 fixed-2 and 5 fixed-3 MIMIC models are saved, so the same
switch-off can be read on them with no training, before the 14-hour trained comparison ([2,1] against [1,2]).

**What.** `work/factor_ablation.py`, no training (self-test 11 checks, 8/8 broken versions caught; a mask is shown
equal to a model built without the factor, for two and for three factors; run end to end on made-up records).
- **Boxes** (`--task boxes`): the five saved [2,2,2,2] models, test and validation sets, final checkpoint. E in
  full, and with the second factor off in layers 2, 3 and 4 together. Report only: the first factor off in
  layers 2–4 instead; the first factor off in one layer at a time; the trained [2,1,1,1] models on the same sets.
- **MIMIC** (`--task mimic`, run locally; only fractions and counts come back): the fixed-2 and fixed-3 models,
  on the 59,235 fresh validation examples of the re-score (same sample), split once into two halves by history
  length. For each layer and each smaller number of factors, every choice of which factors to keep is scored on
  the first half; the best choice is scored on the second half; drop = E(full) − E(choice), second half. Choosing
  and reporting on different examples keeps "best of several" from flattering the result. Check: each model's E
  on the two halves together must equal the E the re-score stored (within 0.002).

**Readings, fixed now (coded).**
- **Boxes:** CUT KEEPS ACCURACY if the drop is below 0.03 in at least 4 of 5 models and its median is below 0.03
  (test sets; validation beside it); CUT LOSES ACCURACY otherwise.
- **MIMIC, fixed-2 models, a layer reduced to one factor:** FIRST LAYER if layer 1's median drop is 0.03 or more,
  layer 2's is below 0.03, and layer 1's drop is the larger in at least 4 of 5 models · SECOND LAYER the mirror
  image · BOTH LAYERS if both medians are 0.03 or more · NEITHER LAYER if both are below · UNCLEAR otherwise.
  All five models count, including the weak one (E 0.80). The fixed-3 models are reported, not read.
- **Consequences.** Boxes KEEPS → "train once at full order, switch off layer by layer, keep what is needed" gives
  the smaller model with no search and no second run; the cut model (MLP width 455) is not timed here and no speed
  is claimed for it. Boxes LOSES → one-at-a-time ablation overstates what can be removed; the trained [2,1,1,1]
  stays the evidence. MIMIC FIRST LAYER → the first-layer pattern shows on a second task by ablation, as it does in
  the gate's use (layer 1 2.0–2.2, layer 2 1.2–1.3 of 3 at γ 0.003); the trained comparison is then registered as
  a test with the prediction [2,1] ≥ [1,2]. Any other verdict → the pattern is not shown on MIMIC by ablation; the
  trained comparison is still what decides, and the Boxes claim is stated for Boxes only.
- **Limit, as before:** switching off measures what a trained model relies on, not what a model trained without
  the factor can do.

**Predictions.** Boxes: CUT KEEPS ACCURACY (single-layer drops were at most 0.013; fails on LOSES). MIMIC:
FIRST LAYER, weakly held (the gate still used 0.2–0.3 extra factors in layer 2, so BOTH LAYERS is the likeliest
way to fail). My last ablation prediction failed, and this one is recorded with that in mind.

**Cost.** Boxes about 5 min; MIMIC about 1 h (135 scorings of half the sample). The GPU must be idle.

### Switching factors off together (Boxes) and on the saved MIMIC models — result, 15 November

`results/boxes_cut_joint.json`, `.log`, `_summary.txt`; `results/mimic_ablation.json`, `.log`, `_summary.txt` (run as registered).

**Boxes — CUT KEEPS ACCURACY (prediction held).** Second factor off in layers 2, 3 and 4 together, five trained
[2,2,2,2] models, final checkpoint:
- drop on the test sets, sorted: 0.002, 0.004, 0.012, 0.015, 0.029; median 0.012; below 0.03 in 5/5
- validation sets: −0.006, 0.001, 0.008, 0.019, 0.037; median 0.008; below 0.03 in 4/5 (same verdict)
- E sorted: full 0.795, 0.875, 0.919, 0.925, 0.926 · cut to [2,1,1,1] 0.766, 0.863, 0.909, 0.914, 0.924 ·
  trained [2,1,1,1] (final checkpoint) 0.820, 0.833, 0.871, 0.897, 0.956
- report only: the FIRST factor off in layers 2–4 instead costs as little (−0.004 to 0.014); the first factor off in
  layer 1 alone collapses the model (median drop 0.908). Layer 1 needs both of its factors; layers 2–4 need one,
  either one.
So a trained [2,2,2,2] contains a working [2,1,1,1]. The cost is small but not zero (every test drop is positive).
The cut model is not timed and no speed is claimed for it.

**MIMIC — BOTH LAYERS (prediction FIRST LAYER failed; BOTH was named as the likeliest failure).** Every model's E
on the two halves equals the E the re-score stored (10/10 MATCH). Drop on the report half (29,618 examples) when
one layer is reduced, kept factors chosen on the other half:
- fixed-2, layer 1 to one factor: 0.801, 0.869, 0.878, 0.894, 0.907 (median 0.878: the model's whole score)
- fixed-2, layer 2 to one factor: 0.277, 0.283, 0.429, 0.478, 0.883 (median 0.429); layer 1's drop larger in 5/5
- fixed-3, layer 1 to two factors: 0.772, 0.860, 0.879, 0.880, 0.900; layer 2 to two: 0.054, 0.142, 0.453, 0.554, 0.636
- fixed-3, to one factor: layer 1 median 0.884, layer 2 median 0.760
**What this does and does not show.** Layer 1 is relied on more than layer 2 in 10/10 models: the same ordering as
on Boxes and as in the gate's use. But "only layer 1" is not shown on MIMIC. And the fixed-3 rows show that
switch-off overstates need here: removing one of three factors from layer 1 destroys a fixed-3 model, yet fixed-2
models trained from scratch score as well as fixed-3 (0.879 against 0.885). On MIMIC a trained model spreads its
work over every factor it was given, and exact match on a long list collapses under any disturbance. So on this
task "train full, then switch off" is not a guide to what a smaller model needs. Whether the gate's reading
(about 2 in layer 1, about 1.25 in layer 2) is a better guide is untested: no [2,1] model has been trained.

### MIMIC [2,1] against [1,2] — registered 15 November, before running

**Why.** The two no-training readings disagree: the gate says [2,1] should match [2,2]; switch-off says [2,1]
should lose (layer 2 median drop 0.43). Training the shapes tests both, and tests on a second task whether the
first layer is where the second factor is needed.

**What.** `work/exp_mimic_swap.py` (self-test 8 checks, 5/5 broken versions caught; run end to end on made-up
records). [2,1] and [1,2], seeds 0–4, alternating; the task, training loop, 32,000 steps, batch 64 and parameter
budget (1,728,640) of the fixed-order sweep; the one-factor layer is really built with one factor. Each model is
scored at once on the 59,235 fresh validation examples of the re-score, so E is comparable with the stored
fixed-1 (median 0.8235) and fixed-2 (median 0.8793) models. Models are saved under the data folder.

**Readings, fixed now (coded).**
- **PLACEMENT:** FIRST LAYER if median E of [2,1] exceeds [1,2]'s by 0.03 or more and at least 4 of 5 [2,1] runs are
  above the [1,2] median · SECOND LAYER the mirror image · NO CLEAR DIFFERENCE otherwise.
- **KEEPS, each shape:** KEEPS [2,2]'s ACCURACY if its median E is within 0.03 of the stored fixed-2 median
  (0.8793, so 0.8493 or more) · LOSES otherwise. Exact Mann–Whitney p-values are reported, not used to decide.
- All five runs of each shape count; a weak or diverged run is reported and not replaced.
- **Consequences.** [2,1] KEEPS → the gate's reading was right where switch-off was wrong: a setting in which
  "train full, then switch off" fails and the gate does not; with FIRST LAYER, the first-layer pattern holds on a
  second task. [2,1] LOSES → switch-off was right that layer 2 needs its factor, the gate's allocation was too
  lean, and the first-layer claim is stated for Boxes only. Both shapes KEEP with NO CLEAR DIFFERENCE → one extra
  factor is enough on MIMIC but its layer does not matter; the placement claim is not supported there.

**Predictions.** [2,1] KEEPS (moderately held). PLACEMENT: FIRST LAYER, weakly held; the likeliest failure is NO CLEAR
DIFFERENCE, because the whole gain from one to two factors is about 0.055 and single runs differ by 0.03 or more
(fixed-2 runs: 0.801–0.908). Two of my last three predictions about these models failed.

**Cost.** 10 runs of about 85 min (fixed-1 took 65, fixed-2 104): about 14 h. Smoke first (500 steps, both shapes).

### MIMIC [2,1] against [1,2] — result, 16 November

`results/mimic_swap.json`, `.log`, `_summary.txt` (10 runs, as registered; none diverged or truncated; 53–57 min each).
E on the 59,235 fresh validation examples, final checkpoint, sorted:
- [2,1]: 0.8420, 0.8627, 0.8655, 0.8660, 0.8726 — median 0.8655
- [1,2]: 0.6359, 0.7093, 0.8422, 0.8660, 0.8908 — median 0.8422
- stored: fixed 1 0.3242, 0.8177, 0.8235, 0.8350, 0.8682 (0.8235) · fixed 2 0.8007, 0.8705, 0.8793, 0.8933, 0.9080 (0.8793)

**Registered verdicts.**
- **PLACEMENT: NO CLEAR DIFFERENCE.** [2,1] − [1,2] = +0.023, under the 0.03 margin (4/5 [2,1] runs above the [1,2]
  median; p([1,2] below [2,1]) 0.345). **My FIRST LAYER prediction failed**, in the way named beforehand.
- **[2,1]: KEEPS [2,2]'s ACCURACY** (−0.014; p(below fixed 2) 0.111). **Prediction held.** Stated with its limit: all
  five [2,1] runs are below the fixed-2 median, so a small loss of about 0.01 is likely; it is inside the margin and
  not shown.
- **[1,2]: LOSES** (−0.037; p(below fixed 2) 0.075).

**What it settles.** Of the two no-training readings, the gate's was the better guide on MIMIC: it used about 2
factors in layer 1 and 1.25 in layer 2, and the [2,1] model built that way keeps accuracy within 0.014. Switch-off
said layer 2 could not lose its factor (median drop 0.43); trained that way the loss is at most about 0.01. So
MIMIC is a setting where "train full, then switch off" misleads and the gate's allocation does not. Limits: the
gate's penalty on MIMIC was chosen on two seeds, not by rule; and [2,1] was not shown better than [1,2].

**What it does not settle.** The first-layer claim is **not established on MIMIC**: the direction agrees (+0.023,
4/5) but the registered rule says no clear difference. It stands for Boxes only.

**Observed after the fact — not registered, not a finding.** [1,2] is not uniformly worse; it is two-sided: three
runs at 0.842–0.891 (the best single run of all 25 is a [1,2]) and two that lost one history length (0.636: W8
0.497; 0.709: W12 0.529; both also low on late averages, so not a last-step dip). Counting runs below 0.75 by what
layer 1 has: one factor (fixed 1 and [1,2]) 3/10; two or more (fixed 2, fixed 3, [2,1]) 0/15; exact one-sided
p 0.052, on a threshold chosen after seeing the data. If it were real it would say the second factor in layer 1
buys reliable training more than a higher ceiling. It would need new seeds and a rule written first.

**Not a timing.** [2,1] took 55 min per run against 104 for fixed 2 on 7 November; different nights and machine
state, so no speed is claimed from it.

### Timing [2,1] against [2,2] on MIMIC — registered 16 November, before running

**Why.** [2,1] kept fixed-2's accuracy on MIMIC (0.8655 against 0.8793, inside the registered margin). Whether it
is faster has not been measured: 55 against 104 minutes per run were different nights. No training is needed.

**What.** `work/time_mimic_shapes.py` (self-test 8 checks, 3/3 broken versions caught; run end to end on made-up
records). Seed 0 of [2,2], [2,1], [1,2] and [1,1], all at 1,728,640 parameters; the protocol and decision of the
Boxes timing, imported unchanged (same batches for every model, warm-up, 30 rounds in seeded random order,
bootstrap 95% interval of the per-round ratio). Workloads: inference at batch 32 (the batch the scoring used; 4
batches from each of the 4-, 8- and 12-update histories), single-example latency (8 per history length), one
training step at batch 64. Only times, parameter counts and one accuracy fraction per model are written.

**Reading, fixed now.** Per workload, [2,1]/[2,2]: MEASURED SAVING if the whole 95% interval is below 0.95; NO CLAIM
otherwise. [1,2] and [1,1] are reported beside it. Scope: pure-PyTorch recurrence, float32, this GPU, one model per
shape. Any saving is stated with the accuracy it comes with: [2,1] is within the margin but likely about 0.01 below.

**Predictions** (from the two-layer Boxes timing: 21% batch 64, 10% batch 1, 27% training step): MEASURED SAVING on
batch-32 inference with ratio 0.85 or below, and on the training step with ratio 0.80 or below; batch 1 MEASURED
SAVING, weakly held; [1,2] within 0.05 of [2,1] on every workload. The larger output layer here (5,043 words) could
dilute the saving; that is the likeliest way to miss.

**Cost.** A few minutes. The GPU must be idle.

### Timing [2,1] against [2,2] on MIMIC — result, 16 November

`results/mimic_timing.json`, `.log`, `_summary.txt` (RTX 4050, torch 2.6.0; run as registered; seed 0 of each shape;
30 rounds). Ratio of times [2,1]/[2,2], median (95% interval):
- **batch-32 inference: 0.836 (0.814–0.888) — MEASURED SAVING**, 16% less time (14.1 → 11.8 ms per batch)
- **training step, batch 64: 0.759 (0.737–0.771) — MEASURED SAVING**, 24% less (123.6 → 92.8 ms)
- **batch-1 inference: 0.888 (0.801–0.951) — NO CLAIM**: the interval's upper end is just above 0.95
- references: [1,2] 0.830 / 0.859 / 0.739 (within 0.05 of [2,1] on every workload); [1,1] 0.662 / 0.776 / 0.502
**Predictions:** batch 32 (≤ 0.85) held; training step (≤ 0.80) held; [1,2] ≈ [2,1] held; batch 1 MEASURED SAVING
(weakly held) **failed**.
**Statement that can be made.** On MIMIC, the [2,1] model built at the shape the gate pointed to keeps fixed-2's
accuracy within the registered margin (median E 0.8655 against 0.8793, 5 runs each; likely about 0.01 lower) and
costs 16% less time at batch-32 inference and 24% less per training step, measured on this GPU with the
pure-PyTorch recurrence. No saving is claimed for single-example latency. Smaller than on Boxes (21% / 27% at two
layers), as expected with a 5,043-word output layer.

### A group task at four layers, stage A (S₃) — registered 16 November, before running

**Why.** "Only the first layer needs the second factor" is established on Boxes and not on MIMIC; both are text.
A group word problem is the structurally different third task: pure state tracking, nothing to copy, and where the
factors were first shown to matter (at one layer). Before asking *which* layer needs the factors, this stage asks
whether there is anything to place: at four layers one factor per layer may already be enough (S₃ is solvable, so
depth could in principle stand in for order), or the full model may not train.

**What.** `work/exp_group_depth.py` (self-test 7 checks, 4/4 broken versions caught; smoke run end to end on CPU).
`boxes_lib.PermGroupTask("S3")` as in the shared notebook: input a sequence of group elements, target the running
product; trained at length 128, evaluated at 512 (1,000 sequences), token accuracy by position block. The
pure-PyTorch model of the Boxes and MIMIC runs (width 128, 4 heads × 32), 12,000 steps, batch 64, constant
learning rate 1e-3. Shapes: four layers [1,1,1,1] and [2,2,2,2], seeds 0–4 (876,672 parameters each, MLP width
589 / 455); one-layer controls [1] and [2], seeds 0–2 (220,416 each). Models saved to `checkpoints/group_depth/`.

**Readings, fixed now (coded).** A run is SOLVED if its final token accuracy on the trained length (positions
0–127, 128,000 tokens) is 0.99 or more; outcomes on group tasks are two-sided, so the reading is on counts.
- BASELINE FAILS: fewer than 4 of 5 [2,2,2,2] runs solve → not a finding; the setup is fixed (more steps) and rerun.
- ORDER MATTERS AT DEPTH: at least 4 of 5 [2,2,2,2] solve and at most 1 of 5 [1,1,1,1].
- DEPTH SUFFICES: at least 4 of 5 of each solve.
- UNCLEAR: otherwise → 5 more seeds of each, once, same rule on 10.
- CONTROLS: AS PUBLISHED if [1] solves 0 of 3 and [2] at least 2 of 3; otherwise NOT AS PUBLISHED, and the stage-A
  reading is void until the cause is found in our setup (the published one-layer pattern is one factor fails, two solve).
- **What follows.** ORDER MATTERS AT DEPTH → stage B, registered separately: the four placements [2,1,1,1] …
  [1,1,1,2] and the gate. On S₃ any single two-factor layer can represent the whole group, so placement cannot matter
  for what the model can express; a first-layer effect there would be about what training finds. DEPTH SUFFICES →
  S₃ has nothing to place; the test moves to a group that depth cannot break up (A₅ or S₅), at higher cost.

**Seen before registering (CPU, not the run).** A 300-step smoke of all four shapes (nothing learned, as expected),
and a one-layer [2] model, seed 0, which reached 0.998 on the trained length by step 1,500 and 1.000 after: the full
order does train in this code. No one-factor result had been seen.

**Predictions.** Controls AS PUBLISHED (moderately held). [2,2,2,2] solves at least 4 of 5 (moderately held).
Stage A: ORDER MATTERS AT DEPTH, weakly held: a one-factor transition is symmetric with real eigenvalues, and
counting modulo 3, which S₃ contains, is reported to need more (Grazzi et al., ICLR 2025; I have not checked the
exact statement for stacked layers with MLPs between them). DEPTH SUFFICES is the likeliest way to fail.

**Cost.** Unknown until the smoke on the GPU, which prints an estimate; expected 2–4 h.

### A group task at four layers, stage A (S₃) — result, 17 November

`results/group_depth.json`, `.log`, `_summary.txt` (16 runs, as registered; none diverged; 13 min per [1,1,1,1]
run, 24 per [2,2,2,2]). Token accuracy on the trained length (positions 0–127), final checkpoint, sorted; solved
counts with exact 95% intervals:
- [1,1,1,1]: 0.997, 0.998, 1.000, 1.000, 1.000 — **solved 5/5** [0.48–1.00]
- [2,2,2,2]: 0.983, 0.984, 1.000, 1.000, 1.000 — **solved 3/5** [0.15–0.95]
- one layer [1]: 0.391, 0.403, 0.406 — solved 0/3 [0–0.71] · [2]: 0.451, 1.000, 1.000 — solved 2/3 [0.09–0.99]

**Registered verdicts.** STAGE A: **BASELINE FAILS** (3/5 below the 4/5 needed). CONTROLS: **AS PUBLISHED** (prediction
held): in this code one factor in one layer does not learn S₃ (all three stall at about 0.40) and two factors do.

**The baseline failure is ours, and it is a last-step dip.** The two unsolved [2,2,2,2] runs (seeds 0 and 2) were at
1.000 on the trained length at most quick evaluations from step 3,000 on and dipped at the end (seed 0: 1.0, 1.0,
0.989, 0.986 over the last four; seed 2: 1.0, 1.0, 1.0, 0.984). Mean of the last four: 0.994 and 0.996. I registered
the final checkpoint for this task although the project rule (Boxes, MIMIC) is late averages under a constant learning
rate; that was my design error.

**What is decided regardless of the baseline.** [1,1,1,1] solved 5/5 by the final checkpoint and by late average
(0.999–1.000). With 5 one-factor runs solved, ORDER MATTERS AT DEPTH cannot be read whatever the baseline does: fixing
it can only give DEPTH SUFFICES. **My prediction (ORDER MATTERS AT DEPTH) failed**, in the way named as likeliest, and
its stated reason was weak: one factor gives each token a symmetric transition, but the product over tokens is not
symmetric. Post hoc, not registered: deciding on late averages (mean of the last four quick evaluations, 200
sequences each), both shapes solve 5/5 → DEPTH SUFFICES.

**What it means.** On S₃, four stacked one-factor layers do what one layer needs two factors for: the order a layer
needs depends on the depth around it. There is nothing to place on S₃ at four layers, so the first-layer pattern is
not tested here. It also says the [K,…] shape a hand-tuner would choose at one layer is wrong at four, which bears
on the project's motivation (n_h cannot be set by hand) and is not yet a claim: one group, one depth, five runs.
Whether this is already published for DeltaNet with several layers is not checked.

**Report only.** Beyond the trained length (positions 384–511), [1,1,1,1] ends at 0.60–0.98; [2,2,2,2] three runs at
0.94–0.98 and the two dipped runs at 0.004–0.005 — far below chance (1/6). Across checkpoints those two swing between
about 0.99 and 0.01 beyond the trained length (seed 2: 0.997, 0.326, 0.987, 0.055, 0.986, 0.193, 0.005). A systematic
wrong answer, not noise; not investigated.

**Rule for every later stage, recorded before any:** group-task readings use the mean of the last four quick
evaluations on the trained length, not the final checkpoint.

### A₅ at four layers, stage A — registered 17 November, before running

**Why.** On S₃ four one-factor layers solved the task (5/5) although one layer needs two factors: depth replaced
order, and there was nothing to place. S₃ is solvable: it breaks into a 2-element and a 3-element part, which stacked
layers can take one each. A₅ is the smallest group that cannot be broken up that way: by the Krohn–Rhodes theorem any
stack of layers that tracks A₅ must contain a layer that itself carries A₅. In one layer one factor per token cannot
represent A₅ exactly (every non-identity element needs a transition that differs from the identity in rank 2 or more;
one factor differs in rank 1). Whether a stack of one-factor layers finds a way round this is the question.

**Correction to what I said on 17 November.** I wrote that the one-layer controls would "close" the open A₅ item (the
gate stopped at 3 where 2 was predicted; our setup was never ruled out). They do not settle it: that item was in the
Triton setting, with 12 heads and an alphabet of 5-cycles; this is the pure-PyTorch model, 4 heads, all 60 elements.
The one-layer [2] count is evidence on whether A₅ at two factors in one layer is learnable at all in related code;
it is reported, not read.

**What.** `work/exp_a5_depth.py` (self-test 8 checks, 4/4 broken versions caught; smoke path run end to end on CPU).
Running product in A₅ (the 60 even permutations of 5; every input drawn uniformly from all 60); otherwise as the S₃
stage (`work/exp_group_depth.py`, imported unchanged): trained at length 128, evaluated at 512 (1,000 sequences),
the pure-PyTorch model, width 128, 4 heads × 32, batch 64, constant learning rate 1e-3, **24,000 steps** (twice the
S₃ budget; at one layer A₅ took 5–20 thousand steps to leave its plateau in October). Shapes: four layers [1,1,1,1]
and [2,2,2,2], seeds 0–4 (890,496 parameters, MLP width 589 / 455); one-layer controls [1], [2], [3], seeds 0–2
(268,544 parameters, width 723 / 589 / 455). Models saved to `checkpoints/a5_depth/`.

**Readings, fixed now (coded).** A run is SOLVED if its **late average** on the trained length (mean of the last four
quick evaluations, 200 sequences each, positions 0–127) is 0.99 or more (the rule recorded after the S₃ stage).
- **DEPTH SUFFICES** if at least 4 of 5 [1,1,1,1] solve: a one-factor model that solves needs no baseline (the S₃
  lesson; checked first).
- **ORDER MATTERS AT DEPTH** otherwise, if at least 4 of 5 [2,2,2,2] solve and at most 1 of 5 [1,1,1,1].
- **BASELINE FAILS** otherwise, if fewer than 4 of 5 [2,2,2,2] solve. **UNCLEAR** otherwise.
- **CONTROLS:** TASK SUSPECT if any one-layer [1] run solves (impossible exactly; voids the stage until the fault in
  task or scoring is found); AS EXPECTED if [1] solves 0 of 3 and [3] at least 2 of 3; ONE LAYER NOT LEARNED otherwise.
- **What follows.** DEPTH SUFFICES → on group tasks at four layers one factor per layer is enough; the placement
  question belongs to the text tasks only, and the claim is stated that way; no further group stage. ORDER MATTERS AT
  DEPTH → stage B (the four placements [2,1,1,1] … [1,1,1,2] and the gate), registered separately. BASELINE FAILS →
  [2,2,2,2] once more at 48,000 steps; if it still fails, the group line stops and is reported as such. UNCLEAR → 5
  more seeds of each four-layer shape, once.

**Predictions.** Controls AS EXPECTED (moderately held). [2,2,2,2] solves at least 4 of 5 in 24,000 steps (weakly
held; BASELINE FAILS is plausible given A₅'s one-layer plateau). Stage A: **ORDER MATTERS AT DEPTH, weakly held**, by
the Krohn–Rhodes argument above. The same per-token rank argument failed on S₃ (3-cycles also need rank 2, and four
one-factor layers solved it anyway, by a mechanism not identified), so DEPTH SUFFICES is the likeliest way to fail;
it would say that mechanism is not specific to solvable groups.

**Cost.** Estimated from the S₃ times at twice the steps: about 8 h. The GPU smoke prints its own estimate.

### Medical application, decided 17 November: drug-driven lab prediction — and its first screen, registered before running

**Decision (17 November, with Utkarsh).** The application is predicting drug-driven lab values from the hospital event
stream, with state tracking as the step in between (analysis: `claude/MEDICAL_APPLICATIONS.md`). Not a pipeline that
hands a predicted medication list to another model: in MIMIC's structured tables the list is recorded exactly, so that
step would add nothing. The group-task line is paused after the A₅ stage (run in the background); its follow-ups wait
until the medical work has reached step 3 below.

**Recommended steps** (each registered before it runs):
1. **Lab-signal screen** (this entry; CPU, no neural model): is there signal, and does it need *state*?
2. Build the event-stream task: medication starts and stops, lab values (binned), time tokens; labels at lab draws;
   auxiliary labels "is drug X active now?" (exact by construction). Patient split as before; test split untouched.
3. Sequence models on GPU at equal size: GRU, Transformer, DeltaNet, DeltaProduct [2,2] and [2,1]; each with and
   without the auxiliary state head; compared with step 1's trees on the exact state.
4. Analysis by history length (and by how long ago the relevant drug started); timing of [2,1].
5. The test split, once; writing.

**Step 1 — what.** `work/lab_signal_screen.py` (self-test 8 checks, 7/7 broken versions caught: label taken from the
current instead of the next value; onset filter off; active computed as ever started; drugs from the next 24 h leaking
in; split by admission; test split used; no size threshold. A made-up dataset with a planted delayed drug effect is
found as GO, and the planted drug carries the largest weight; run end to end on made-up tables). At each measurement of
a target lab whose next measurement follows within 72 h, and whose current value is not abnormal (onset points only),
predict whether the next value is abnormal: potassium ≥ 5.5, glucose < 70, sodium < 130, platelets < 100, creatinine ≥
(lowest in the last 48 h) + 0.3. Features: F1 = the target's current value and trend, time since admission, age, sex,
the latest of 8 common labs; F2 = F1 + which of the 200 most frequent medicines are **active now** (the exact replayed
state, the medication task's rules); F3 = F1 + which were **ever started** in the admission so far. Gradient-boosted
trees decide; logistic regression is reported. Up to 50,000 train and 25,000 dev admissions (patient split, the task's
seed), at most 4 points per admission and lab; AUROC on dev; differences with a 95% interval from 1,000 bootstrap
resamples of dev patients. The test split is not read.

**Readings, fixed now (coded; trees).** Per lab: SIGNAL if AUROC(F2) − AUROC(F1) ≥ 0.01 with the interval's lower end
above 0; STATE MATTERS if AUROC(F2) − AUROC(F3) ≥ 0.005 with the lower end above 0. Overall: **GO** if SIGNAL in at
least 2 of 5 labs and STATE MATTERS in at least 1 of them → step 2. **SIGNAL, NOT STATE** if SIGNAL in at least 2 and
STATE MATTERS in none → medication *exposure* predicts labs but tracking its current state adds nothing; the application
loses its link to our model; we reconsider (the care-unit / active-orders benchmark, or the EHR-backbone option) before
building anything. **NO SIGNAL** if SIGNAL in fewer than 2 → this application is dropped.

**Predictions.** SIGNAL in at least 2 labs (moderately held: insulin and glucose, potassium supplements and potassium).
GO, weakly held. The likeliest failure is SIGNAL, NOT STATE: most orders started in an admission are still active
later, so "active now" and "ever started" differ at few points, and a stopped drug's effect may already show in the
current lab. Associations here are predictive, not causal (drugs are ordered in response to labs).

**Cost.** CPU only, about 1 h; smoke first (`--limit_adm 2000`). It can run beside the A₅ run, which it will slow down
somewhat (A₅'s batch generation also uses the CPU); A₅'s results are not timings, so that does not affect them.

### A₅ at four layers, stage A — result, 18 November

`results/a5_depth.json`, `.log`, `_summary.txt` (19 runs, as registered; none diverged; 25 min per [1,1,1,1] run, 47 per
[2,2,2,2]). Late average on the trained length, sorted; chance is 1/60 ≈ 0.017, and about 0.032 is what knowing the
first position alone gives:
- [1,1,1,1]: 0.032, 0.032, 0.032, 0.033, 0.034 — solved 0/5 [0–0.52]
- [2,2,2,2]: 0.032, 0.032, 0.032, 0.032, 0.032 — solved 0/5 [0–0.52]
- one layer [1]: 0.032, 0.033, 0.033 — 0/3 · [2]: 0.040, 0.047, **0.964** — 0/3 · [3]: 0.051, 0.171, **0.998** — 1/3

**Registered verdicts:** STAGE A **BASELINE FAILS**; CONTROLS **ONE LAYER NOT LEARNED** ([1] 0/3, [3] 1/3, below the 2
needed). Predictions: [2,2,2,2] solving (weakly held) **failed**; controls AS EXPECTED **failed**; the stage-A prediction
cannot be read. Every four-layer run stayed on the plateau for all 24,000 steps (training loss about 4.02 against 4.09
for guessing).

**Is this our setup?** Almost certainly a budget and optimisation problem in our setup, not a property of the
architecture: A₅ is learnable here at one layer (one [3] run solved; one [2] run reached 0.964 and was still rising; a
second [3] run was leaving the plateau at 0.171), so the task and scoring work and the one-layer [1] runs fail as they
must. Nothing about depth against order can be read from this run.

**Observed after the fact — not registered, not a finding.** Runs that left the plateau: one layer with 2 or 3 factors,
3 of 6 (counting the [3] run at 0.171); four layers, 0 of 10. At equal parameters and steps the four-layer models were
slower to start learning A₅, the opposite of S₃, where four layers learned easily. Not tested: more steps, a smaller
learning rate for the deeper model, a length curriculum. For the old open A₅ item, the [2] run at 0.964 is weak
evidence that this code can learn A₅ with two factors in one layer (a different setup from the October one: pure
PyTorch, 4 heads, all 60 elements).

**Amendment to the registered follow-up, recorded 18 November before any rerun.** The registration said BASELINE FAILS
→ [2,2,2,2] once more at 48,000 steps. That retry is **deferred, not run**: on 17 November the group line was paused for
the medical application (PLAN.md, "Medical application, decided 17 November"), and the run above suggests 48,000 steps
alone may not be the right fix (one-layer runs escape at 13–24 thousand steps; four-layer runs show no movement at 24
thousand). If the group line resumes, its first step is the deferred retry, redesigned only with a new dated entry.

### Lab-signal screen — result, 18 November

`results/lab_signal.json`, `.log`, `_summary.txt` (run as registered: 50,000 train / 25,000 dev admissions, 200 medicines,
no patient in two splits, no test admission used; 9 min). Dev AUROC, trees; F1 labs, F2 + drugs active now, F3 + drugs
ever started; differences with 95% patient-bootstrap intervals:

| lab | dev points / positives | F1 | F2 | F3 | F2 − F1 | F2 − F3 |
|---|---|---|---|---|---|---|
| potassium ≥ 5.5 | 42,152 / 545 | 0.841 | 0.837 | 0.839 | −0.004 [−0.011, +0.004] | −0.002 [−0.009, +0.004] |
| glucose < 70 | 41,000 / 708 | 0.747 | 0.762 | 0.771 | **+0.015 [+0.005, +0.027]** | −0.009 [−0.018, +0.000] |
| sodium < 130 | 41,643 / 583 | 0.925 | 0.924 | 0.921 | −0.001 [−0.005, +0.002] | +0.003 [−0.001, +0.007] |
| platelets < 100 | 39,073 / 752 | 0.956 | 0.957 | 0.957 | +0.001 [−0.002, +0.003] | +0.000 [−0.002, +0.002] |
| creatinine +0.3 | 41,612 / 2,970 | 0.831 | 0.835 | 0.836 | +0.004 [+0.000, +0.007] | −0.001 [−0.004, +0.001] |

**Registered verdict: NO SIGNAL** (SIGNAL in 1 of 5 labs, glucose; STATE MATTERS in 0 of 5). Predictions: SIGNAL in at
least 2 labs **failed**; GO **failed**. The logistic regression agrees (F2 − F1 between −0.004 and +0.019 on every lab).

**Is it our setup?** Checked as far as the numbers allow: the drug features are wired to the right labs — insulin has
the largest weight for low glucose (+0.42), the clinically expected link, and it is also the one lab that shows signal;
the splits are clean; the sample is large enough that the intervals are ±0.003–0.011. One design choice could hide
signal and is recorded as such: the features say which drugs are active, not how recently they started or stopped, and
a drug that has been running for days has already shown its effect in the current lab value. That is a limit of this
screen, not a reason to reverse its verdict.

**What it means.** For predicting the next value of these five labs in MIMIC-IV, the current lab values carry almost
everything; the medication list adds little (glucose +0.015) and **knowing which drugs are active now adds nothing over
knowing which were ever started** (0 of 5; for glucose, ever-started is slightly better). So this task does not need
state tracking, and it is not an application for our model. As registered, **this application is dropped.**

### Anticoagulation (INR) screen — registered 18 November, before running

**Why, and why this is not fishing after a failure.** Utkarsh asked whether PT/INR can be used. It is the one common lab
where pharmacology predicts that the current value does *not* already contain the drugs' effect: warfarin's "peak
anticoagulant effect may be delayed 72 to 96 hours" and "the duration of action of a single dose … is 2 to 5 days"
(Coumadin label, FDA); several common drugs raise the INR with it (trimethoprim-sulfamethoxazole, metronidazole,
ciprofloxacin — StatPearls, *Warfarin Drug Interactions*); in hospital 7.4% of warfarin patients had a
warfarin-associated adverse event, INR ≥ 4 is a standard trigger, and that study could not capture interacting drugs
(Metersky et al., J Hosp Med 2016). The reason was stated before any INR number was seen. It is still a second
hypothesis after a failed screen, so it gets a **stricter bar (0.02 instead of 0.01)** and is reported together with
the first screen whatever it shows.

**What.** `work/lab_inr_screen.py` (self-test 6 checks, 5/5 broken versions caught: label from the current INR; points
before warfarin started; doses from the next 24 h leaking into the history; a verdict that ignores the signal bar; test
split used. A made-up dataset whose INR follows the doses of 2–4 days earlier is found as GO, HISTORY; run end to end on
made-up tables). Admissions with a warfarin order (MAIN/ADDITIVE prescriptions; warfarin, Coumadin, Jantoven); points at
each INR (itemid 51237) from the first warfarin order on, current INR < 4.0, next INR within 72 h; label next INR ≥ 4.0
(≥ 5.0 reported only). F1 labs (INR now and trend; PT, PTT, platelets, creatinine, urea nitrogen, bilirubin, albumin;
age, sex, time since admission); F2 + 200 medicines active now; F3 + the same ever started; **F4 = F2 + medication
history**: warfarin orders in the last 24 / 48 / 96 h and milligrams in the last 96 h, hours since the last and first
warfarin order, INR-raising drugs active now and for how long, vitamin K in the last 48 h, enzyme inducers active now. Up
to 40,000 train / 10,000 dev warfarin admissions (patient split, the task's seed; test not read), at most 6 points each;
trees decide, logistic reported; dev AUROC, 95% interval from 1,000 patient bootstrap resamples. Item ids are checked
against `d_labitems` before anything is read.

**Readings, fixed now (coded; trees; INR ≥ 4.0).** SIGNAL: AUROC(F4) − AUROC(F1) ≥ 0.02, lower end > 0. HISTORY:
AUROC(F4) − AUROC(F2) ≥ 0.005, lower end > 0. STATE MATTERS: AUROC(F2) − AUROC(F3) ≥ 0.005, lower end > 0 (reported
beside). Verdict: **GO, HISTORY** (SIGNAL and HISTORY) · **GO, STATE ONLY** (SIGNAL without HISTORY) · **NO SIGNAL**.
- **What follows.** Either GO → the next-INR risk becomes the clinical outcome of the application (an anticoagulation-
  safety task built on the event stream, with state questions alongside). NO SIGNAL → INR is reported as a second
  negative screen and the application is the state-tracking benchmark without a lab outcome.
- **Limits stated now.** Prescriptions are orders, not administrations (eMAR would be closer to doses given); doses taken
  at home before admission are invisible; predictive, not causal (warfarin is held when the INR rises). A HISTORY result
  says a sequence model must integrate days of dose history; it does not by itself favour DeltaProduct over other
  recurrent models.

**Predictions.** SIGNAL, moderately held (the lag is large and well documented). HISTORY, moderately held. STATE MATTERS,
weakly held. The likeliest way to fail: the INR trend in F1 (a one-day rise of 0.9 or more already had a likelihood ratio
of 4.2 for INR ≥ 6 in Metersky et al.) carries most of what the doses would add.

**Cost.** CPU, about 10–20 minutes; smoke first (`--limit_adm 1500`).

### Anticoagulation (INR) screen — result, 19 November

`results/lab_inr.json`, `.log`, `_summary.txt` (run as registered: 35,862 train / 4,712 dev warfarin admissions — all the
dev split has — 90,277 / 11,741 points; no patient in two splits, test not used; 5 min). Next INR ≥ 4.0 from a current
INR below 4, 333 dev positives (prevalence 0.028). Dev AUROC, trees / logistic:
F1 labs 0.909 / 0.890 · F2 + active now 0.910 / 0.894 · F3 + ever started 0.911 / 0.892 · F4 + medication history 0.914 / 0.893.
- F4 − F1 **+0.0045 [−0.0008, +0.0100] → no signal** (bar 0.02) · F4 − F2 +0.0041 [−0.0017, +0.0099] → history not shown ·
  F2 − F3 −0.0012 [−0.0080, +0.0044] → state not shown. INR ≥ 5.0 (81 positives, report only): F1 0.906, F4 0.900.
- **Registered verdict: NO SIGNAL.** Predictions SIGNAL and HISTORY (both moderately held) **failed**.
- Report only, not registered: average precision 0.268 (F1) → 0.289 (F4).

**Is it our setup?** Possible contributors, none able to close a 0.02 gap from a base of 0.909: prescriptions are orders,
not doses given (eMAR would be closer); doses taken at home before admission are invisible. The main reason is visible in
F1 itself: the labs alone already reach 0.909, because the INR's own recent rise carries the delayed effect of the doses
already given, and doses are adjusted in response to the INR.

**What the two screens together say (6 labs, 0 usable).** In hospital, labs are measured often and treatment is adjusted
in response to them, so the recent lab trajectory already summarises what the medications have done; the medication
state adds little to predicting the next value. Downstream lab prediction is therefore not where a state-tracking model is
needed in MIMIC, and it is closed as an application. This is stated in the report as the reason for the application's
design, not as a headline result.

**Not run: the heparin–PTT screen proposed on 19 November.** It was proposed, not registered, and is dropped before any
data was read, for two reasons found on review: the drip rate is changed *in response to* the last PTT by a nomogram, the
same feedback loop that defeated the INR screen; and even a positive result would rest on the most recent rate change,
which any sequence model sees without tracking state over a long history. It would not test our model.

### Clinical state-tracking benchmark: census — registered 19 November, before running

**Why.** The application is now the state-tracking benchmark (T1 "is drug X active now?", T2 "is warfarin active with an
interacting drug?", T3 "what rate is ICU drip X running at now?"; `claude/MEDICAL_APPLICATIONS.md` section 8). Before
building any of them, count whether each has enough *changing* state to be worth building. The ICU files (icustays,
d_items, inputevents) were downloaded on 19 November and pass PhysioNet's checksums.

**What.** `work/state_bench_census.py` (self-test 7 checks, 3/3 broken versions caught: "ever started" counted as active;
rows counted as rate changes; test split included; run end to end on made-up tables). Train and dev splits only (patient
split, the task's seed). T1 on a fixed random sample of 20,000 admissions: share of (medicine, hour) pairs after a medicine's
first start at which it is stopped. T2 on all warfarin admissions: alert episodes (runs of hours with warfarin and an
interacting drug both active — amiodarone, fluconazole, miconazole from the FDA CYP table; co-trimoxazole, metronidazole
from the warfarin label; the inducer rifampin from the FDA table), episodes ending by a stop before discharge, false-alarm
hours of a list that ignores stops. T3 on ICU stays: drips with a rate, rate changes (a new row of the same order), drips
running at once, drugs, stay length; the 25 most frequent drips by name. Aggregates only; counts under 10 shown as <10.

**Viability, fixed now (coded).** T1 VIABLE if at least 20% of (medicine, hour) pairs after first start are stopped ones.
T2 VIABLE if at least 500 alert episodes end by a stop before discharge. T3 VIABLE if at least 2,000 stays have 2 or more
drips at once and 20 or more rate changes. A task that is NOT VIABLE is dropped from the benchmark, not redesigned to pass.

**Predictions.** T1 VIABLE (moderately held: many orders are short). T2 VIABLE, weakly held (amiodarone with warfarin is
common in atrial fibrillation, but episodes may mostly run to discharge). T3 VIABLE, strongly held (vasopressor, sedative
and insulin drips are titrated many times a day).

**Cost.** CPU, about 5–15 min.

### Clinical state-tracking benchmark: census — result, 19 November

`results/state_bench_census.json`, `.log`, `_summary.txt` (run as registered; train and dev only; 4 min). Quantiles are
10th / 50th / 90th / max.
- **T1 VIABLE** (16,938 of the 20,000 sampled admissions have prescriptions): medicines per admission 9 / 18 / 35 / 108;
  order starts 10 / 23 / 69 / 564; stops before discharge 0 / 7 / 47 / 518; **31.5%** of (medicine, hour) pairs after a
  medicine's first start are stopped ones (bar 20%).
- **T2 VIABLE**: 39,162 warfarin admissions, 13,651 (35%) with an interacting drug; 24,195 alert episodes, **16,300 ending by
  a stop before discharge** (bar 500); 1,035,798 hours with both active and 1,024,796 false-alarm hours for a list that
  ignores stops — such a list would be wrong about as often as right. Episode length 9.5 / 30 / 94 / 1,123 h.
- **T3 VIABLE**: 71,983 ICU stays with a drip; rate changes per stay 0 / 10 / 123 / 3,780; drips at once 1 / 4 / 11 / 37;
  **29,258 stays** with 2 or more at once and 20 or more rate changes (bar 2,000).
- Predictions: T1 (moderately held), T2 (weakly held), T3 (strongly held) — **all held**.

**Two corrections for the builder, found in these numbers (not changes to the census verdicts).**
1. *T3 counted fluids.* The most frequent "drips" are carriers and fluids (NaCl 0.9%, dextrose 5%, "Solution",
   piggybacks, sterile water). T3 is about medication drips (norepinephrine 14,288 stays, propofol 25,339, phenylephrine
   12,939, insulin 12,010, fentanyl 12,474, dexmedetomidine 4,302, heparin 10,503, nitroglycerin 8,033). The builder keeps
   medication drips only and reports the viable-stay count again on that basis; if it falls below 2,000, T3 is reconsidered.
2. *T2 counted topical forms.* Miconazole and metronidazole are often topical or vaginal, with little systemic
   interaction. The builder uses the prescriptions route and keeps systemic routes only. The margin (16,300 against 500)
   makes it very unlikely this changes viability; the builder reports the count again.

### Clinical state-tracking benchmark: the builder — registered 20 November, before running

**What.** `work/state_bench_build.py` (self-test 11 checks, 6/6 broken versions caught: a stop that switches a drug off
while another of its orders still runs; local routes counted as interacting; an OFF written between two rates of the same
drip; the answer written into the stream; split by admission; rate bands from all splits. Medication labels are checked
against an independent replay at every query, over 20 query placements; run end to end on made-up tables). Streams are
written to `~/mimic_task/state_bench/v1/` (outside the repository); only aggregate counts come back.
- **med streams** (one per admission; 150,000 train, 20,000 dev, 20,000 test admissions sampled, patient split with the
  task's seed): events `+ drug` / `- drug` in time order with gap tokens (< 1 h, 1–4, 4–12, 12–24, 24–72, > 72 h). A drug
  is active while any of its orders runs (a count per drug). Orders given by a local route carry the suffix `_local`.
  Vocabulary: medicines seen in at least 20 training admissions, plus warfarin and the interacting drugs; others
  `drug_other`. **T1** `? drug` → YES/NO, kinds ACTIVE / STOPPED / NEVER; **T2** `?ALERT` in warfarin admissions → YES if
  warfarin and a *systemic* interacting drug are both active, kinds ON / ENDED / WARFARIN_ONLY.
- **icu streams** (one per ICU stay; medication drips only: order category "drip", items whose `d_items` category is not
  a fluid and whose name is not a carrier): one pair `drug value` per drug per time, value = rate band B1–B4 (quartiles of
  that drug's rates in the *training* split, its most common unit) or OFF; a rate change of the same order overwrites.
  **T3** `? drug` → B1–B4/OFF, kinds ON / OFF_AFTER / NEVER.
- Queries never put their answer into the stream; the label sits on the query's last token; positions random, seeded
  per stream. Up to 8 T1, 4 T2 and 8 T3 queries per stream.
- **Score for every later model, fixed now: STATE ACCURACY** = mean accuracy over the two kinds a list that ignores stops
  gets wrong and right (T1 ACTIVE and STOPPED; T2 ON and ENDED; T3 ON and OFF_AFTER). Such a list scores 0.5 by
  construction; the builder checks it on dev. Also reported later by length and by updates since the queried drug last
  changed. The test split is written but not scored until the end of the project.

**Checks on the real build, fixed now.** (1) The dev "ignore stops" score must be 0.5 on each task, else the builder is
wrong. (2) The census recounts with the builder's stricter rules: T2 is kept only if at least 500 alert episodes (systemic
routes only, train + dev) end by a stop; T3 is kept only if at least 2,000 stays (medication drips only, train + dev) have
2 or more drips at once and 20 or more rate changes. A task below its bar is dropped, not redesigned to pass. (3) The list
of kept drips must contain no fluid or carrier names.

**Predictions.** All three checks pass; T3's recount falls from 29,258 but stays far above 2,000 (strongly held); T2's
stays above 10,000 (moderately held).

**Cost.** CPU, about 15–30 min and a few GB of streams; smoke first (`--limit_adm 3000`, to a separate folder).

### Clinical state-tracking benchmark: the builder — result, 22 November

**Run.** Self-test ALL PASS (11 checks, 6/6 broken versions caught); smoke (3,000 admissions per split, 7 min); full
build 10 min → `results/state_bench_build.json`, `_summary.txt`, `.log`; streams in `~/mimic_task/state_bench/v1/`,
outside the repository. Patients in two splits: 0.

**Checks, all pass.** (1) A list that ignores stops scores 0.5 / 0.5 / 0.5 on dev (T1 / T2 / T3). (2) T2 recount
5,066 alert episodes ending by a stop (systemic routes, train + dev; bar 500) — **kept**; T3 recount 17,865 stays
(bar 2,000) — **kept**. (3) The 30 most frequent kept drips hold no fluid or carrier. They do hold short infusions that
nurses chart as drips (acetaminophen IV, levetiracetam) and electrolytes run through dialysis (calcium gluconate, KCl
in CRRT). These are medications, so they stay, as registered; the filter is not changed after seeing the data.

| split | med streams (warfarin) | T1 active / stopped / never | T2 on / ended / warfarin-only | icu streams | T3 on / off-after / never |
|---|---|---|---|---|---|
| train | 127,348 (12,329) | 514,662 / 229,836 / 131,817 | 4,475 / 2,320 / 5,443 | 44,806 | 168,972 / 96,125 / 46,985 |
| dev | 16,827 (1,735) | 68,294 / 30,407 / 17,269 | 723 / 315 / 796 | 5,589 | 20,898 / 12,050 / 5,920 |
| test | 16,947 (1,676) | 68,933 / 30,381 / 17,410 | 653 / 262 / 735 | 5,609 | 21,184 / 12,110 / 5,802 |

Vocabularies: 1,178 medicines, 64 drips. Tokens per stream (10th / 50th / 90th / max): train med 33 / 87 / 296 /
6,195, train icu 15 / 76 / 356 / 8,121; dev and test maxima are lower (2,968–2,988 med, 6,077–6,526 icu).

**Predictions.** All checks pass — held. T3 far above 2,000 — held. **T2 above 10,000 — failed** (5,066). The cause is
in the prediction, not the data: the census counted every warfarin admission in train + dev (39,162), the builder only
the admissions it samples (14,064 warfarin streams, 36%). Scaled by that share, the systemic-route rule keeps about 87%
of the census's 16,300 episodes; T3 likewise keeps about 87% after fluids are dropped (17,865 against 29,258 × 0.70).

**What the numbers mean for the sweep.** (a) T2 is thin: 315 dev and 262 test ENDED queries, so its per-kind accuracy
is known to about ±4–5 points; T2 is 1% of training queries and needs a higher weight in training. (b) No stream needs
cutting: the longest is 8,121 tokens, so batches by token budget can carry every stream whole. (c) A model that does
not track could still pass if the queries allow a shortcut (for example, "has `- drug` appeared at all"); the
shortcut floors are measured on dev before the sweep is registered.

### Builder correction and shortcut floors — registered 22 November, before running

**Correction to the builder (ours, found reading the code, before any model).** A prescription that *stopped before
the admission began* (for example an emergency-department order) had its start moved to the admission time and its
stop never written, so the drug read as active for the whole stay. The labels agreed with the stream, so no check
caught it; the clinical meaning was wrong. `work/state_bench_build.py` now sets such orders aside and counts them
(self-test: a new test order and a broken version that keeps the bug; 11 checks, 7/7 caught). The data is rebuilt as
**v2** (`~/mimic_task/state_bench/v2/`, `results/state_bench_build_v2.json`); v1's record above stays. v2 must pass the
same four checks; T2 and T3 recounts must stay above their bars. Prediction: few orders are affected (< 2% of the kept
orders; weakly held) and every check passes again (strongly held).

**Shortcut floors** (`work/state_bench_floors.py`; self-test 7 checks, 7/7 broken versions caught: a query read as a
start, the last-event rule using the first event, distance in events instead of tokens, a strict window edge, every
drug counted as interacting, the 0.95 bar as strict, the hard subset taken from the wrong rule). On dev only, CPU,
minutes; aggregates only; the hard subsets (stream and query numbers) are written next to the streams.
- *Shortcuts:* `bag` (order-blind: on if started and the stop token never appeared; T1, T2), `first` and `mode` (T3),
  `recent32` (only the last 32 tokens; otherwise the best fixed answer, chosen on dev itself, so generous).
- *Descriptions:* `last` (the drug's last event decides; tracking without counting overlapping orders), `window128`,
  `window512`, distances from the deciding event to the query, and the share beyond 32 / 128 / 512 / 2,048 tokens.
- *Sanity:* the replay from the stream must give 1.000 on T1 and T3 and at least 0.99 on T2 (alerts hidden by
  `drug_other` would fail it); a list that ignores stops must score 0.5.

**Verdict rule, per task, fixed now.** STOP if a sanity check fails (fix the reader or the builder first). SHORTCUT if
the best shortcut reaches 0.95 state accuracy: the sweep then judges that task on the dev state queries the best
shortcut gets wrong, if there are at least 1,000 of them; otherwise the task is report-only. Otherwise NEEDS TRACKING
(judged on all state queries). Separately, every model will also be reported on the queries more than 512 tokens from
their deciding event, and on T1's counting subset (where `last` is wrong).

**Predictions.** Sanity passes on T1 and T3 (strongly held) and on T2 (moderately held). T1: `bag` below 0.95, because a
dose change is a stop and a start at the same time (moderately held); `recent32` below 0.95; verdict NEEDS TRACKING
(moderately held). T2: NEEDS TRACKING (weakly held; thin). T3: `first` and `mode` below 0.95 (strongly held), verdict
NEEDS TRACKING (weakly held: titrated drips are rewritten often, so the last value may often be recent). Fewer than 5%
of T1 and fewer than 10% of T3 state queries lie beyond 512 tokens (moderately held).

### Builder v2 and shortcut floors — results, 23 November; one amendment

**Builder v2.** Self-test ALL PASS (11 checks, 7/7); 10 min. Orders set aside as ended before admission: 657 / 91 / 93
(train / dev / test). Effect: 8 fewer training streams (127,340); training T1 ACTIVE 514,590 (−72), STOPPED 229,843 (+7),
NEVER 131,837 (+20); dev T1 ACTIVE 68,289 (−5); T2 and T3 unchanged in every count that matters (T2 recount 5,066, T3
17,865). Ignore-stops 0.5 / 0.5 / 0.5. All four checks pass again. **Prediction held** (few orders; checks pass).

**Floors on dev (v2), as registered** (`results/state_bench_floors.json`, `_summary.txt`). Sanity passes on all three
(replay 1.000 on T1, T2 and T3; ignore-stops 0.5).

| task | bag / first | mode | recent32 | last | window128 | window512 | best shortcut | verdict (registered rule) |
|---|---|---|---|---|---|---|---|---|
| T1 | bag 0.9542 | – | 0.8292 | 0.9887 | 0.9672 | 0.9878 | bag 0.9542 | SHORTCUT, judged (6,260 wrong) |
| T2 | bag 0.7386 | – | 0.8423 | 0.9046 | 0.9032 | 0.9046 | recent32 0.8423 | NEEDS TRACKING |
| T3 | first 0.2594 | 0.3463 | 0.9846 | (exact) | 0.9997 | 1.000 | recent32 0.9846 | SHORTCUT, report only (644 wrong) |

Distances (tokens, 10th / 50th / 90th / max): T1 ACTIVE 2 / 20 / 81 / 1,686, STOPPED 2 / 18 / 92 / 1,537; T2 ON 1 / 11 /
39 / 298, ENDED 1 / 11 / 54 / 337; T3 ON 2 / 2 / 14 / 189, OFF_AFTER 2 / 13 / 110 / 2,492. Beyond 512 tokens: T1 0.24%
(236 queries), T3 0.48% (157). T1: the last event is wrong (overlapping orders, counting needed) on 1.6% (1,550);
order-blind `bag` is wrong on 6.3%. T2: counting needed on 13%, order on 36%. T3: an ON drip has changed band since it
started on 48% of queries.

**Predictions.** Sanity on T1 and T3 — held; on T2 — held (1.000; no alert hidden by `drug_other`). T1 `bag` below
0.95 — **failed** (0.9542, just above the bar); T1 `recent32` below 0.95 — held; T1 NEEDS TRACKING — **failed**. T2 NEEDS
TRACKING — held. T3 `first` and `mode` below 0.95 — held; T3 NEEDS TRACKING — **failed** (recent32 0.9846: a titrated
drip is rewritten often, so its band is usually in the last few tokens). Beyond 512: fewer than 5% (T1) and 10% (T3) —
held, by a wide margin.

**Amendment, 23 November, after the floors ran and before any model (my error in the rule).** The registered hard
subset — the state queries the best shortcut gets wrong — holds **one kind only**: `bag` never errs on a STOPPED query,
so T1's 6,260 are all ACTIVE; `recent32` with the default OFF never errs on OFF_AFTER, so T3's 644 are all ON. A model
that always answered YES would score 1.0 on T1's subset. **Amended rule:** a SHORTCUT task is judged by state accuracy
on the queries its best shortcut *cannot see* — for `bag`, the drug (T1) or a warfarin / interacting drug (T2) was
stopped at least once before the query; for `recentK` / `windowK`, the deciding event lies more than K tokens back;
for `first` / `mode`, the drip changed value at least once. Both kinds are in such a subset and the shortcut scores at
most 0.5 there (checked; else STOP). Judged if each kind has at least 500 dev queries, else report-only. This changes
which queries T1 and T3 are judged on, and it changes T3 from report-only (a count that was one-kind) to judged.
`work/state_bench_floors.py` amended: self-test 8 checks, 8/8 broken versions caught (new: the subset holds both kinds
and the shortcut scores at most 0.5; broken version: the one-kind subset). Predictions for the re-run (arithmetic from
the numbers above, strongly held): T1 judged on about 6,260 ACTIVE and 30,406 STOPPED queries, `bag` exactly 0.5 there;
T3 judged on about 644 ON and 3,780 OFF_AFTER queries (more than 32 tokens back), `recent32` 0.5 there; T2 unchanged.

**Considered, not taken:** rebuilding T3 with a pair only when the band changes, which would remove the recency
shortcut. A rate change inside a band is a real titration, and changing the stream after seeing its floors would tune
the benchmark to the result; the amended subset already makes T3 decidable.

**What the benchmark tests, read from these floors.** Not long memory: 98.8% of T1 and 100% of T3 is answerable from the
last 512 tokens. The hard parts are (i) restarts — a drug stopped and started again (T1's judged subset), where an
order-blind store fails; (ii) counting overlapping orders (T1's 1.6%, T2's 13%), where an overwrite-only store fails;
(iii) the conjunction in T2; (iv) the gaps after a drip settles (T3's judged subset). The sweep reports the long-memory
subsets (> 512 tokens: 236 and 157 dev queries) as report-only.

### Shortcut floors re-run with the amended rule — 23 November

As predicted (arithmetic): T1 judged on 6,260 ACTIVE / 30,406 STOPPED queries (drug stopped before), `bag` 0.5 there;
T3 judged on 644 ON / 3,783 OFF_AFTER (deciding event more than 32 tokens back), `recent32` 0.5 there; T2 NEEDS
TRACKING, judged on all 1,038 state queries (723 ON / 315 ENDED). Subsets in `~/mimic_task/state_bench/v2/floors_dev_subsets.json`.

### Model sweep on the clinical state-tracking benchmark — registered 23 November, before running

**What.** `work/state_bench_train.py` (self-test 10 checks, 8/8 broken versions caught: a decay recurrence that sees
the future, one that does not decay, non-causal attention, sizes not matched, the loss read one token early, T2 not
weighted, the judged subset shifted by one query, a late average over 3 evaluations). Two settings, trained separately:
**med** (T1 and T2, one model) and **icu** (T3). Six models, two layers, d 128, 4 heads × 32, each model's MLP width set
so its size matches [2,2] at width 256 (the MIMIC recipe): **transformer** (causal attention, rotary positions),
**lstm**, **decay** (decay-only linear recurrence, Mamba-2 style: one learned decay per head and token, additive update;
plain PyTorch, chunked form checked against a step-by-step reference), **deltanet** ([1,1]), **dp22** ([2,2]), **dp21**
([2,1]). Training as in every MIMIC run: AdamW (0.9, 0.95), lr 1e-3 constant after 200 warmup steps, weight decay 0.01,
clip 1.0, float32. New here: batches filled to 16,384 tokens from streams of similar length, every stream whole; the loss
only at query positions, cross-entropy over the task's answers; T2 queries weighted 10 (T2 is 1% of training queries).
5 runs per model and setting (runs, not seeds), run-major order so a partial sweep stays balanced. Evaluation on the
whole dev split 20 times per run. Models are saved next to the streams, outside the repository.

**Scores, fixed now.** Primary score per task, late average (mean of the last 4 evaluations): **T1** state accuracy on
the queries order-blind memory cannot see (6,260 ACTIVE / 30,406 STOPPED); **T2** state accuracy on all state queries
(723 ON / 315 ENDED); **T3** state accuracy on the queries more than 32 tokens from their deciding event (644 ON / 3,783
OFF_AFTER). The trainer refuses to run if its subsets do not match the floors' counts. Floors on the primary score: T1
0.5, T3 0.5 (by construction), T2 0.8423 (recent32). Also reported, not decided: full state accuracy, NEVER, beyond 512
tokens (T1 236, T3 157), T1 counting (1,550, one kind), by stream length and by distance.

**Decision rules, per task (coded in `decide`).**
- *Tracks:* median primary ≥ floor + 0.10.
- *Convergence:* a model whose median primary rose by more than 0.03 over the last quarter of training is NOT
  CONVERGED; no comparison involving it is decided. Remedy, registered now: one rerun of the affected models at twice the
  steps; no third.
- *ORDER* ([2,2] against [1,1]): ORDER MATTERS if the median is higher by 0.03 or more and at least 4 of 5 [2,2] runs
  lie above the [1,1] median; ORDER HURTS the mirror; otherwise NO CLEAR DIFFERENCE. Exact Mann–Whitney p beside it, not
  deciding.
- *[2,1]:* KEEPS if its median is within 0.03 of [2,2]'s, else LOSES.
- *[2,2] against each baseline* (transformer, lstm, decay): BETTER / WORSE / NO CLEAR DIFFERENCE by the ORDER rule.
- Caveat stated now: T2's 315 ENDED queries make one run's T2 score uncertain by about ±0.05, so a 0.03 difference on T2
  is weak evidence even when the rule calls it.

**What follows.** The learned gate goes on this benchmark only if ORDER MATTERS on at least one task (then registered
separately; γ from a dev grid, the recorded fallback). After the sweep, whatever its verdicts: a controlled timing of
[2,1] against [2,2] and of every model on these streams (batch and single-stream inference, training step), as
`work/time_mimic_shapes.py`. The test split stays unread until the end of the project.

**Steps.** Provisional: med 10,000, icu 5,000 (about 8 and 10 passes over the training streams). Fixed after the smoke's
timing, by this rule: the sweep (60 runs) must fit in about 45 h; if it does not, the steps shrink to fit, but not
below med 6,000 / icu 3,000; if it still does not fit, the LSTM and decay baselines drop to 3 runs. The chosen steps are
recorded here before the sweep starts.

**Predictions.** (1) Every model except the LSTM tracks T1 and T3 (moderately held); the LSTM tracks T1 (weakly).
(2) ORDER: NO CLEAR DIFFERENCE on T1, T2 and T3 (moderately held): the hard parts are restarts (an overwrite) and
counting, which one factor per token can express; nothing here needs the rotations of S₅. Fails if ORDER MATTERS on any
task. (3) [2,1] KEEPS on every task (moderately held). (4) Transformer against [2,2]: NO CLEAR DIFFERENCE, or [2,2]
WORSE, on T1 and T3 (weakly held). (5) Report-only: on T1's counting queries the decay model beats [1,1] (weakly held:
additive memory counts, an overwrite does not). (6) med converges at 10,000 steps (weakly held).

**Smoke 1 (23 November): FAILED, ours.** Self-test passed on the laptop. The transformer trained its 100 smoke steps
(0.1 min) and then ran out of memory on the worst batch (the two longest training streams, 6,195 tokens each): most likely
PyTorch's attention fell back to the kernel that stores the full T × T table (about 1.2 GB per table per layer, kept for
the backward pass). Fixed: on the GPU, attention is forced to the memory-efficient kernel (same maths, memory linear in
length; an error if that kernel is unavailable); the smoke now reports each model's failure and carries on; a run that
runs out of memory in the sweep stops, is flagged and is left out of every decision. No other model was reached. Smoke
to be repeated; nothing else changes.

**Smoke 2 (23 November): 10 of 12 OK; the transformer FAILED, cause found (ours).** PyTorch's warning names it: the value
tensor reached attention with last-dimension stride T (the short convolution in `boxes_lib` returns a transposed view),
and no fused kernel accepts that, so attention had fallen back to the full-table kernel; forcing the memory-efficient
kernel then gave "No available kernel". Earlier Boxes and MIMIC attention runs used the same fallback silently on short
windows: same maths, more memory, no effect on their results. Fixed in the trainer only (`boxes_lib` unchanged): q, k, v
are made contiguous before attention; new self-test check (11 checks, 9/9 broken versions caught; the broken version
without it fails on the CPU). Other models, worst batch: 0.43–1.01 GB. Minutes per 1,000 steps (med / icu): lstm 0.8 / 0.5,
decay 1.1 / 1.3, deltanet 1.5 / 1.7, dp22 4.6 / 7.9, dp21 3.4 / 4.9. Projected sweep without the transformer about 17 h.
**Steps fixed by the registered rule:** the sweep fits well inside 45 h, so the provisional steps stand — **med 10,000,
icu 5,000**. The sweep starts once a transformer-only smoke passes in both settings.

**Transformer smoke (23 November): OK** in both settings (worst batch 0.46 / 0.47 GB; 1.3 / 0.9 min per 1,000 steps; the
losses at steps 50 and 100 equal smoke 1's to four decimals, so the fix changed memory only). Sweep started about 14:30.

**Sweep interrupted (23 November, about 16:55).** Five runs done (round 1, med: transformer, lstm, decay, deltanet, dp22);
dp21 stopped at step 8,000 with `CUDA error: unknown error` — not memory (about 1 GB in use); under WSL this is usually
the GPU driver being reset underneath the process (sleep, lid, power mode, display or driver reset). Resumed with a
bounded restart loop; a crashed run restarts from its beginning. **Summary fix (ours):** with one run per model the
summary printed verdicts ("ORDER MATTERS" on T2 with 1 of 1 run above) — the registered rule needs 5 runs each. A
comparison now reads INCOMPLETE until both models have all their registered runs; self-test 12 checks, 10/10 broken
versions caught. Nothing is decided before the sweep ends.

### Model sweep on the clinical state-tracking benchmark — result, 24 November

**Run.** 60 of 60 runs (med 10,000 steps, icu 5,000); one interruption (laptop lid; resumed, the crashed run restarted);
no run diverged, was truncated or ran out of memory. `results/state_bench_sweep.json`, `_summary.txt`, `.log`.

**Primary scores, late averages, medians of 5 runs** (T1: queries order-blind memory cannot see; T2: all alert state
queries; T3: deciding event more than 32 tokens back).

| model | T1 | T2 | T3 |
|---|---|---|---|
| transformer | 0.980 | 0.922 | 0.977 |
| lstm | 0.868 (NOT CONVERGED, +0.038) | **0.978** | 0.929 |
| decay | 0.974 | 0.954 | 0.931 |
| deltanet [1,1] | 0.925 | 0.933 | **0.9955** |
| dp22 [2,2] | 0.951 | 0.937 | **0.9955** |
| dp21 [2,1] | 0.960 | 0.950 | 0.994 |

**Registered verdicts.** *Tracks:* every model on T1 and T3; on T2 (bar 0.942) lstm, decay and dp21 do, transformer,
deltanet and dp22 do not (T2 is the thin task). *Convergence:* the LSTM is NOT CONVERGED on T1; every other model
converged. *ORDER* ([2,2] v [1,1]): **NO CLEAR DIFFERENCE on all three** (T1 +0.026, below the 0.03 margin, p 0.028;
T2 +0.004; T3 0.000). *[2,1]:* **KEEPS on all three** (T1 0.960 v 0.951; T2 0.950 v 0.937; T3 0.994 v 0.9955).
*[2,2] against baselines:* T1 — transformer NO CLEAR DIFFERENCE (−0.029, one thousandth short of the margin; every
transformer run lies above every [2,2] run), decay NO CLEAR DIFFERENCE (−0.023), lstm NOT CONVERGED; T2 — transformer NO
CLEAR DIFFERENCE (+0.015), **lstm WORSE** (−0.041), decay NO CLEAR DIFFERENCE; T3 — transformer NO CLEAR DIFFERENCE
(+0.019; every [2,2] run above every transformer run), **lstm BETTER** (+0.067), **decay BETTER** (+0.065).

**Predictions.** (1) every model but the LSTM tracks T1 and T3, the LSTM tracks T1 — held. (2) ORDER NO CLEAR DIFFERENCE
on all three — held by the rule; T1 leans to [2,2] (p 0.028) and the lean sits in the counting queries (below), which my
reason for the prediction got wrong. (3) [2,1] KEEPS on every task — held, 3/3. (4) transformer v [2,2]: NO CLEAR
DIFFERENCE or [2,2] WORSE on T1 and T3 — held (NO CLEAR DIFFERENCE on both, opposite leans). (5) decay beats [1,1] on T1's
counting queries — held, strongly. (6) med converges at 10,000 steps — failed for the LSTM only.

**What follows, by the registration.** The gate does not go on this benchmark (no ORDER MATTERS). The LSTM's T1
comparisons wait for its registered remedy: one rerun of the LSTM (med) at 20,000 steps, 5 runs. The timing of [2,1]
against [2,2] on these streams follows, whatever the verdicts.

**Report-only (not decided).**
- *Counting* (T1: 1,550 ACTIVE queries where one order of the medicine stopped while another still runs; one kind):
  deltanet **0.495** (chance), lstm 0.674, dp22 0.707, dp21 0.783, transformer 0.940, decay 0.943. A memory that only
  overwrites cannot count overlapping orders; the second factor recovers part of it; additive memory and attention
  count. This accounts for T1's ORDER lean (about 0.027 of state accuracy). My reasoning for prediction (2) — that one
  factor per token can express counting — was wrong in practice.
- *Long gaps* (T1, deciding event > 512 tokens back, 236 queries, about ±0.04): dp21 0.891, dp22 0.882, decay 0.877,
  deltanet 0.848, transformer 0.845, lstm 0.768. *Long stays* (T1, streams > 2,048 tokens): dp22 0.919, decay 0.888,
  dp21 0.879, transformer 0.865, deltanet 0.861, lstm 0.811 — the transformer falls from 0.999 (≤ 128 tokens) to 0.865.
- *T3, deciding event 129–512 tokens back:* deltanet 0.999, dp22 1.000, dp21 0.999 against transformer 0.818, lstm
  0.858, decay 0.765. Drip rates are last-value-wins; the delta rule's overwrite is what they need.
- *Post hoc:* [2,1] is the only model within 0.03 of the best median on all three tasks (T1 −0.020, T2 −0.028, T3
  −0.001); every other model trails the best by more than 0.03 on at least one.
- *Training wall time* (same code, evaluation included; not a timing study): [2,1] 34.2 / 24.6 min per run against
  [2,2] 51.8 / 38.9 (0.66 / 0.63). DeltaProduct runs in plain PyTorch here and is the slowest model to train; no speed
  comparison with the other architectures is claimed.

### LSTM rerun at 20,000 steps (the registered remedy) — result, 25 November

**Run.** LSTM, med setting, 5 runs at 20,000 steps (twice every other model's), separate files
(`results/state_bench_sweep_lstm20k.json`, `.log`); about 9.4 min per run; no failure. **Converged:** median T1 rose
+0.008 over the last quarter (limit 0.03); the median by step flattens from 0.897 (15,000) to 0.908 (19,000).

**T1, now decided.** LSTM median **0.907** (runs 0.892, 0.894, 0.907, 0.910, 0.920; was 0.868 at 10,000 steps).
Registered comparison: **[2,2] against the LSTM: BETTER** (+0.044; 5/5 [2,2] runs above the LSTM median; p 0.004) — with
the LSTM given twice the training, so the comparison leans in the baseline's favour. Report-only: [2,1] +0.053, transformer
+0.073, decay +0.067 (all every run above), deltanet +0.018 (no clear difference). LSTM counting 0.754 (was 0.674).

**T2.** The LSTM was already converged at 10,000 steps, so the registered T2 verdict ([2,2] WORSE than the LSTM, −0.041)
stands; at 20,000 steps the LSTM gives 0.982 and the same verdict (−0.045).

### Clinical demonstration tool for the guide — built 24 November (local only)

**What.** A local tool, "MedState", that shows the benchmark's models in use as a clinician would see them: a ward list,
each stay's order and infusion events played over time, the medicines active now (with "restarted" and "check" flags),
the warfarin bleeding-risk alert, an ICU infusion board with dose levels, a handover summary, and a reliability page.
A verification switch shows the order and pump record beside every answer, with agreement counts.
`work/clinic_export.py` (self-test 5 checks, 3/3 broken versions caught) selects about 12 stays from the *validation*
patients only (never trained on), chosen to show a restart, overlapping orders, a warfarin interaction that ends and
titrated infusions; writes them outside the repository with no identifiers or dates (hours from admission).
`work/clinic_app.py` (self-test 6 checks, 4/4 broken versions caught: the model reads exactly the benchmark's stream;
the record's state equals an independent replay; batched answers equal single answers at the query token; served on
127.0.0.1 only) loads the [2,1] run with the median validation score for each setting — not the best run — and serves
`work/clinic_ui.html` at http://127.0.0.1:8765. Shown only to the guide, who is a credentialed PhysioNet user, on this
laptop.

**What its numbers are.** The reliability page shows the chosen runs' own validation scores from the sweep (dev split;
the test split stays unread), per kind, in plain words; "stopped and given again" is 2 × T1 primary − STOPPED accuracy
(exact, because every STOPPED query is in T1's judged subset). The update time shown is measured live on this laptop;
it is not the registered timing study and is not a claim of speed-up.

**Updated 25 November.** (i) Warfarin wording corrected (ours): rifampin *reduces* warfarin's effect (clot risk); the
other interacting medicines increase it (bleeding risk); the banner had said "bleeding risk" for all. (ii) Redesigned
(white rounded cards, a violet patient header, status rings, Plus Jakarta Sans served locally) with convenience features:
jump to the next warfarin-related order / infusion change / 08:00 and 20:00 handover; "New", "Just stopped", "Changed"
tags; medicine history on click; search and event filters; alert acknowledgement; printable handover; a known-limitation
card fed by the run's own counting score. (iii) **Adding to the record:** order a medicine, stop it (one order or all),
start, change or stop an infusion, on a recorded stay or on a test patient created from scratch; undo, reset, remove.
Each stay is its original record plus the actions, replayed through the benchmark's own stream builder, so the model
reads added events exactly as it was trained; the actions are kept in `added.json` beside the patients file (outside the
repository). Self-test 8 checks, 7/7 broken versions caught (new: stopping all overlapping orders, exact undo, saved and
reloaded; streams of edited and created stays equal the builder's).

### Guide meeting and the December plan — 28 November

**Meeting (28 November, Anand Kumar M, Utkarsh, Shashwat).** The guide asked us to research four points: (1) whether
tracking methods have been used on MIMIC; (2) where MIMIC is used and what the current dataset is; (3) a well-known,
labelled benchmark (in standing like SQuAD) on which our method can be compared directly with published results;
(4) published MIMIC work, its tasks, and whether our method applies to them. Minutes kept separately.

**First answers (from a literature search the same day; the full review is Week 1 work).** (1) Yes, for a hidden
physiological state (switching state-space models of vital signs, deep state-space models, KD-SSM 2025, patient
"world models" 2026); we found no benchmark of *medication* state, so our clinical benchmark fills a gap ("found none",
not "none exists"). (2) MIMIC-IV v3.1 (October 2024) with Note, ED and CXR; main uses: outcome prediction (MIMIC-III
Benchmark, YAIB), EHR foundation models (EHRMamba), medication recommendation (SafeDrug and successors), questions over
records (EHRSQL, EHRNoteQA). (3) SQuAD's answers rarely need tracking (one sentence holds the answer); benchmarks that do:
group word problems (ours already), the Chomsky hierarchy, bAbI / catbAbI, MultiWOZ. (4) Best fits: YAIB, EHRMamba.

**Decisions (taken by us, 28 November: no guide meeting in December).** The December plan is a shared document
(https://claude.ai/artifact/8XnYVuK1kRYZZ8hMw5swzZ). Three levels, each beside published numbers:
- *Mechanism:* group word problems (done) and the **Chomsky hierarchy** as in DeltaProduct's Appendix C.2 (which
  extends Grazzi et al.): parity, modular arithmetic without and with brackets; 3 layers, one head of 128 (12 x 32 with
  brackets); AdamW lr 5e-4, batch 1024; parity 20k steps, modular arithmetic 100k; train lengths 3-40, test 40-256;
  scaled accuracy; best of 3 runs as published (DeltaNet [-1,1] 0.982 / 0.915 / 0.281; DeltaProduct_2 0.896 / 0.887 /
  0.329). We add k/n and medians, and cycle navigation and even pairs as tests of our order predictions. About 40 GPU
  hours by a first estimate. Grazzi et al.'s code is AGPL-licensed: we write our own generators and check our labels on
  their samples. DeltaProduct's own repository has no Chomsky tasks (checked).
- *Language:* **catbAbI** (Schlag et al., ICLR 2021: Fast Weight Memory 96.75%, Transformer-XL 87.66%, LSTM 80.88%) and
  **MultiWOZ 2.1** (TRADE 45.6% joint goal accuracy; TRADE's GRU encoder replaced by our layer, everything else fixed;
  a controlled comparison, not a competition with pretrained models).
- *Clinical:* **YAIB** on MIMIC-IV (mortality at 24 h; acute kidney injury, hourly). EHRMamba dropped: its released code
  has become a different, larger model (Odyssey, with a concept bottleneck), so its paper's numbers cannot be reproduced
  from it.
- The SQuAD-based update-chain benchmark goes ahead in January. December results enter the final report once their
  verdicts are recorded; the report is edited only when asked. The guide gets the minutes and the plan by email, a
  progress note mid-December and a one-page summary in January.
- Rules for every new benchmark: reproduce one published baseline first (tolerance set at registration); register
  before running; smoke and self-tests with broken versions; fixed orders before the gate (gamma from a fixed grid on
  validation, a stated limitation); runs not seeds; our reruns labelled apart from numbers "as published"; official
  test splits once per registered comparison; no speed claim that has not been timed.
- Priority if time runs short: literature review > Chomsky hierarchy > MultiWOZ > clinical timing > catbAbI > YAIB.

### Timing on the clinical state-tracking benchmark — registered 28 November, before running

**Why.** [2,1] KEEPS [2,2]'s accuracy on all three tasks of the benchmark (sweep, 24 November). Whole training runs of
[2,1] took 0.63-0.66 of [2,2]'s, but with evaluation included and on different nights. This times the models alone.

**What.** `work/time_state_bench.py` (self-test 11 checks, 4/4 broken versions caught: single streams all of one
length, the ratio inverted, no layer-order check on loading, a training pass without the optimiser step). For each
setting (med, icu), run 0 of each saved sweep model: dp22 [2,2], dp21 [2,1], deltanet [1,1] (reference); transformer,
lstm, decay report only. Same batches for every model, from the dev streams: **batch** (12 batches at the sweep's
16,384-token budget, evenly spaced by length), **stream1** (12 whole streams at evenly spaced lengths, one at a time),
**train** (8 training batches at the budget; forward, loss, backward, clipping, AdamW). Harness of
`work/time_boxes_orders.py`, unchanged: 3 warm-up passes, 30 rounds in a seeded random model order, per-round ratio,
median and bootstrap 95% interval. Float32, pure-PyTorch recurrence, RTX 4050.

**Reading, fixed now.** Per setting and workload (6 verdicts), [2,1]/[2,2]: **MEASURED SAVING** if the whole 95% interval
lies below 0.95; **NO CLAIM** otherwise. [1,1]/[2,2] is reported as reference. Report only, no comparison claimed: the
transformer, LSTM and decay models over [2,2] (different kernels: fused memory-efficient attention, cuDNN LSTM, our
pure-PyTorch chunked recurrences). The script refuses to run if the loaded models answer fewer than 60% of the timed
queries correctly (trained weights not loaded).

**Predictions.** (1) batch: MEASURED SAVING in both settings (moderately held; MIMIC batch-32 0.836, Boxes 0.79).
(2) train: MEASURED SAVING in both, median ratio at most 0.80 (moderately held; MIMIC 0.759, Boxes 0.73). (3) stream1:
MEASURED SAVING in both (weakly held): these streams run to thousands of tokens, so a single stream should be compute-bound,
unlike MIMIC's short single examples, where my batch-1 prediction failed (0.888, 0.801-0.951). Failure of (3) = NO CLAIM
in either setting.

**Cost.** Under an hour with both settings (reading the med training file takes a few minutes). No training.

    python work/time_state_bench.py --selftest
    python -u work/time_state_bench.py > results/state_bench_timing.log 2>&1
    → results/state_bench_timing.json, results/state_bench_timing_summary.txt

### Timing on the clinical state-tracking benchmark — result, 28 November

`results/state_bench_timing.json`, `.log`, `_summary.txt` (RTX 4050, torch 2.6.0, float32; 30 rounds after 3 warm-up
passes, as registered; about 10 minutes; self-test 11 checks, 4/4 broken versions caught). The loaded models answered
0.95-1.00 of the timed queries correctly. Workloads: med batch 12 batches (181,338 tokens), single streams 12 (4,116
tokens), training 8 batches (129,028 tokens); icu 182,556 / 7,260 / 127,939 tokens.

Ratio of times [2,1]/[2,2], median (95% interval):

| Setting | Batch inference | Single stream | Training step |
| --- | --- | --- | --- |
| med | 0.782 (0.776-0.796) | 0.847 (0.825-0.862) | 0.646 (0.642-0.650) |
| icu | 0.789 (0.779-0.792) | 0.813 (0.803-0.840) | 0.614 (0.611-0.617) |

**Registered verdicts: MEASURED SAVING on all six.** Reference [1,1]/[2,2]: batch 0.573 / 0.560, single stream
0.698 / 0.636, training 0.255 / 0.218.

**Predictions.** (1) batch: held. (2) training step at most 0.80: held (0.646, 0.614). (3) single stream: held, but my
stated reason was wrong: the timed single streams average 343 (med) and 605 (icu) tokens, not thousands. The saving
appears at a few hundred tokens, unlike MIMIC's single examples (0.888, NO CLAIM). A possible reason, not tested: there
the 5,043-word output layer dominated a single example's time; here the output is a handful of answer tokens.

**Statement that can be made.** On the clinical state-tracking benchmark, [2,1] keeps [2,2]'s accuracy on all three
tasks and costs 21-22% less time for batch inference, 15-19% less for a single stream and 35-39% less per training step
(RTX 4050, float32, our pure-PyTorch recurrence).

**Report only, not a comparison.** With these implementations the Transformer (fused memory-efficient attention), the
LSTM (cuDNN) and the decay model are all faster than [2,2]: per training step 0.112 / 0.072 / 0.187 of [2,2] (med),
per batch 0.290 / 0.251 / 0.472. Our DeltaProduct runs a pure-PyTorch chunked recurrence whose cost grows faster than
its factor count ([1,1] trains at 0.22-0.26 of [2,2]'s time, not 0.5). No claim is made that our layer is faster than
another architecture; that needs a fused kernel (flash-linear-attention's), a candidate follow-up. The demonstration
tool quotes only [2,1] against [2,2].

### Chomsky-hierarchy benchmark: generators, trainer and smoke — registered 12 December, before any GPU run

**Status on 12 December.** Nothing ran between 28 November and 12 December; the December plan slipped by two weeks.
About 19 days remain, and from January GPU time is mostly overnight (Utkarsh's internship). The plan document is redrawn
to match.

**Generators** (`work/chomsky_tasks.py`, written 28 November from the task definitions; Grazzi et al.'s code is
AGPL-licensed and is only imported for checking). Parity, modular arithmetic without and with brackets, cycle navigation
(cycle of 5) and even pairs. Self-test 7 checks, 6/6 broken versions caught. Our label functions agree with Grazzi et
al.'s answers on 30,000 of their samples (6,000 per task, train and test lengths); the bracketed task's answer
distribution matches theirs (answer 0 at 0.315 theirs, 0.318 ours; total variation 0.01).

**Trainer** (`work/exp_chomsky.py`; self-test 9 checks, 6/6 broken versions caught: answer read one position early,
answer read from all outputs, no warm-up, clipping on every task, identical data workers, test at training lengths).
Protocol of DeltaProduct's Appendix C.2, quoted 12 December: 3 layers, 1 head of 128 (brackets: 12 of 32), convolution
width 4, eigenvalues [-1, 1], no forget gate; AdamW 5e-4, 10% warm-up, cosine to 1e-6, batch 1024, weight decay 0.1,
clipping 1.0 for modular arithmetic only; parity 20k steps, modular arithmetic 100k; train lengths 3-40, test 40-256;
three runs per model, the best reported. Chosen where the appendix is silent: bfloat16 autocast over float32 weights;
flash-linear-attention's default MLP and norms; 8,192 test examples; cycle navigation and even pairs at 20k steps
without clipping. Models dp1 (= DeltaNet [-1,1]), dp2, dp3, dp4 on the flash-linear-attention DeltaProduct layer.
Reported per model: best of three (as published), median, k/n solved (scaled accuracy >= 0.9), sorted list.

**Smoke** (`python work/exp_chomsky.py --smoke`): 60 timed training steps (after 10 warm-up) for parity, modular
arithmetic, brackets and cycle navigation x dp1-dp4, plus the time of one evaluation; projects hours per run.

**Budget rule, fixed before the smoke.** Chomsky has the GPU from the smoke until 19 December (about 140 hours at most,
less what the laptop is needed for); MultiWOZ then takes it. Parity runs in full (4 models x 3 runs). For the two
modular-arithmetic tasks, if 3 runs x 4 models x 2 tasks exceed 100 hours, cut in this order until they fit: (1) drop
dp3 from both; (2) on brackets keep only dp1 and dp4; (3) move what is left to January overnight runs. Never fewer than
three runs for a reported row, never fewer steps than the protocol: a shortened run is not comparable with the published
table and is not reported beside it. Cycle navigation and even pairs (20k steps) run after parity, for the order
predictions only.

**Prediction for the smoke, weakly held.** Parity under 1.5 h per run for every model; modular arithmetic between 3
and 10 h per run, rising with the number of factors. Fails if any run of modular arithmetic exceeds 10 h.

### Chomsky-hierarchy smoke — result, 12 December (budget rule applied as registered)
`results/chomsky_smoke.json`, `.log` (self-test passed first; RTX 4050; batch 1024; 60 timed steps after 10 warm-up).
Milliseconds per training step (peak memory):
| task | dp1 | dp2 | dp3 | dp4 |
|---|---|---|---|---|
| parity | 65.9 (1.24 GB) | 96.1 | 123.3 | 155.1 (2.30 GB) |
| modular arithmetic | 61.4 (1.09 GB) | 92.1 | 120.9 | 151.1 (2.28 GB) |
| with brackets | 209.3 (3.04 GB) | 299.1 (4.17 GB) | 743.7 (5.52 GB) | **2 522.4 (6.92 GB)** |
| cycle navigation | 92.9 | 97.0 | 126.9 | 158.4 |
Training hours per run from these (steps × ms/step): parity 0.37 / 0.53 / 0.69 / 0.86; modular arithmetic 1.7 / 2.6 /
3.4 / 4.2; brackets 5.8 / 8.3 / 20.7 / 70.1; cycle navigation 0.52 / 0.54 / 0.71 / 0.88. The script's own totals for
3 runs of every model (parity 13.8 h, modular arithmetic 35.6, brackets 388.9, cycle navigation 8.0; all 446.2) add an
evaluation estimate that includes Triton compilation and overstate short runs (parity dp1: 2.02 h printed, 0.37 h of
training). Defect ours; it changes no rule, but the evaluation cost is not yet known.
- **Brackets dp3 and dp4 do not fit the 6 GB card.** dp4 peaks at 6.92 GB and runs 2.5 s per step, about 5× what the
  trend of dp1–dp2 predicts; dp3 (5.52 GB, 2.5× dp2) is probably spilling too. This is our hardware, not the model:
  WSL moves the overflow into system memory silently.
- **Budget rule, applied.** The two modular-arithmetic tasks need far more than 100 h (36 + 389 h by the script;
  35 + 315 h of training alone). (1) dp3 dropped from both. (2) Brackets kept at dp1 and dp4 only. Still above
  100 h (brackets dp4 alone is about 210 h of training for 3 runs). (3) What does not fit moves to January. *Reading of
  step 3, recorded before any run:* the rule's steps are applied in order, and what fits in December runs in this
  order: parity (all four models) → modular arithmetic dp1, dp2, dp4 → brackets dp1, if the corrected evaluation
  estimate leaves it room by 19 December; brackets dp4 moves to January. Cycle navigation and even pairs run only if
  the budget leaves room, as registered.
- **Brackets dp4 cannot run as it stands** in January either (about 70 h per run, spilling). Any change that makes it fit
  (for example batch 1024 as accumulated halves of 512, which keeps the protocol's batch) is an amendment, to be
  registered with its reason and an equality check before any bracket run.
- **Prediction** (parity under 1.5 h per run; modular arithmetic 3–10 h per run; fails if any modular run exceeds 10 h):
  **failed.** Parity held (0.37–0.86 h of training); modular arithmetic without brackets came in below the range
  (1.7–4.2 h) and with brackets far above it (dp3 20.7 h, dp4 70.1 h). I did not foresee the memory limit at 12 × 32
  heads with three and four factors.

### Chomsky parity — result, 13 December (and the first modular-arithmetic run)
`results/chomsky_parity.json`, `chomsky_parity_summary.txt`, `chomsky_parity.log` and `chomsky_parity_resume.log`
(the job was stopped by hand during dp4 seed 3 on 12 Dec and relaunched; the resumable output skipped the 11 finished
runs and reran only that one). 4 models × 3 runs, 20 000 steps, protocol as registered. Test: scaled accuracy at
lengths 40–256, 8 192 examples, final checkpoint.

| model | runs, sorted | best (as published) | median | solved (≥ 0.9) | published best |
|---|---|---|---|---|---|
| dp1 | 0.627, 0.775, 0.824 | 0.824 | 0.775 | 0/3 | 0.982 |
| dp2 | 0.719, 0.919, 0.938 | 0.938 | 0.919 | 2/3 | 0.896 |
| dp3 | 0.824, 0.841, 0.886 | 0.886 | 0.841 | 0/3 | 0.932 |
| dp4 | 0.742, 0.799, 0.848 | 0.848 | 0.799 | 0/3 | 0.982 |

- Every run fits the training lengths exactly (in-distribution 1.000); all the gap is length generalisation, and it is
  unstable within a run: validation scaled accuracy swings by up to 0.3 between evaluations 2 000 steps apart with the
  training loss at 0.0000, so the final checkpoint is partly a draw.
- **Not reproduced for dp1, dp3, dp4** (0.158, 0.046 and 0.134 below the published best of three); dp2 is above its
  published number. No reproduction tolerance was registered for this table, so no verdict is applied; the rows are
  not reported beside the published table until the gap is attributed.
- **First modular-arithmetic run** (report only; the task is still running): dp1 seed 1, test scaled **0.117**,
  in-distribution 1.000, 104.6 min. Published best for this row 0.915. dp1 seed 2 sits near 0.2 at step 70 000.
- **Attribution, first look (no GPU).** Grazzi et al.'s published configuration files (their repository, read only)
  use the same bf16 autocast over float32 weights as ours, so precision — my first suspect on 12 Dec — is now an
  unlikely cause. Their data format matches ours (right padding; the answer read at one masked position after the
  expression; per-example lengths uniform in 3–40; test 40–256). What differs is the model and optimisation of their
  DeltaNet runs: 2 layers, d_model 128 with 4 heads, batch 256, learning rate 1e-3 with a 2 000-step (parity) or
  10 000-step (modular arithmetic) warm-up and decay to 1e-3 of the peak, and their own block structure; ours follow
  DeltaProduct's Appendix C.2 on fla's model class. Whether the published dp1 row came from that configuration or from
  C.2 is not settled. Open until checked: whether our pipeline (fla's model class, its MLP and norms, our trainer)
  generalises worse than theirs on the same configuration.

### Chomsky parity — review of our setup, 13 December (reading and logs only, no GPU)
Prompted by the parity gap. Every part of the pipeline was compared with Grazzi et al.'s code (read only) and with
the DeltaProduct authors' own training script in their repository.
- **Data: matches.** Length ranges, including modular arithmetic's odd lengths (3–39 training, 39–255 test, by their
  size formula), per-example uniform lengths, answer read at one position after the expression, right padding; labels
  already agreed on 30 000 of their samples. Scaled accuracy is their formula, (accuracy − chance)/(1 − chance), as in
  their evaluation code.
- **Optimisation: as the paper states** (AdamW 5e-4, batch 1024, weight decay 0.1, 10% warm-up, cosine to 1e-6,
  clipping for modular arithmetic only, 20k / 100k steps).
- **Precision: not the likely cause.** Grazzi et al. train under bf16 autocast and evaluate with the whole model cast to
  bf16; ours is no less precise.
- **The published DeltaNet row is the DeltaProduct authors' own run**, not copied: Grazzi et al.'s own DeltaNet [−1,1]
  numbers are 1.000 / 0.971 / 0.260 (best of 3; medians 0.999 / 0.826 / 0.227), the DeltaProduct table's 0.982 / 0.915 /
  0.281. So dp1 against 0.982 is a like-for-like comparison under Appendix C.2. (Corrects "not settled" in the entry above.)
- **Not final-checkpoint luck.** The highest validation score at any checkpoint (every 2 000 steps) of any run: dp1 0.838, dp2
  0.961, dp3 0.889, dp4 0.863; modular arithmetic dp1 0.157. dp1 and dp4 never came near their published 0.982.
- **Running correctly.** 12/12 parity runs completed; loss finite; training lengths fit exactly; time per step equals
  the smoke's (the logged "data" share of about a third is the host-to-GPU copy waiting for the GPU, not idle time).
- **Differences found between our model and the authors' code** (ours, until shown harmless):
  1. *Output gate.* Their training script builds DeltaProduct with `use_gate=False`; ours took fla's default
     `use_gate=True` (a swish-gated output normalisation). The paper does not mention it for the Chomsky runs.
  2. *Extra β bias.* Our fork adds a trainable per-factor β bias (zero at start, under weight decay) from the S₅ work;
     upstream has none. Same forward at initialisation, different training.
  3. *Library version.* Our fla fork is newer than theirs; kernels have changed since.
- **My error:** the run commands I gave did not pass `--save_dir`, so no parity model was saved and nothing can be
  re-evaluated (for example in float32) without retraining.
- Not checked yet: whether Grazzi et al.'s own code reproduces their numbers on this laptop.

### Chomsky parity with the authors' model — registered 13 December
**Where things stand.** Modular arithmetic dp1 (variant as run): seed 1 0.117, seed 2 0.219 (in-distribution 0.999);
seed 3 was lost at step 34 000 when the laptop restarted (13 Dec, about 07:20). The modular-arithmetic chain is not
resumed: it would run on the model whose parity gap is unexplained.

**Code change** (`work/exp_chomsky.py`): a model variant switch. `as_run` is what ran on 12–13 Dec (fla's default
output gate, our fork's trainable β bias); `authors` builds the model as the DeltaProduct authors' own training script
does (`use_gate=False`) and holds the β bias at 0, outside the optimiser, so the layer has upstream's parameters.
`authors` is the default from now on, for every further Chomsky run whatever this check finds, because it is the
closer match. Models are now saved by default (`checkpoints/chomsky/<variant>/`); `--reeval` scores saved models on the
same test set under bf16 autocast and in float32. Evaluation no longer records gradients (memory only; scores
unchanged). A results file refuses runs of another variant. Self-test: 10 checks, 8/8 broken versions caught, two new
(`gate_kept`, `bias_trainable`); checked here against a stand-in for fla, to be confirmed on the laptop.

**Runs.** Parity, dp1, seeds 1–3, variant `authors`, 20 000 steps, protocol otherwise unchanged (about 1 h), then
`--reeval` of the three saved models (minutes).

**Decision rule** (best of 3, test scaled accuracy, against the published 0.982 and our as-run dp1: best 0.824,
median 0.775):
- best ≥ 0.95 → **EXPLAINED**: the model differences account for the gap. Rerun parity dp1–dp4 and modular arithmetic
  with `authors` under the registered budget rule; the as-run rows stay in the record, not beside the published table.
- best < 0.95 and median ≥ 0.875 (0.1 above as run) → **PARTLY EXPLAINED**: keep `authors`; next, Grazzi et al.'s own
  code on this laptop, then decide.
- otherwise → **NOT EXPLAINED**: next, Grazzi et al.'s own code on this laptop (their DeltaNet parity setting) and our
  trainer on the same setting, side by side, registered separately.
- Report only: float32 against bf16 test scores of the saved models. If float32 is higher by 0.05 or more on the
  median, evaluation precision matters and gets its own registration.

**Prediction** (weakly held): NOT EXPLAINED. An output gate and a small trainable bias do not obviously change how a
model extends to longer inputs. Fails if the best run reaches 0.95.

### Chomsky parity with the authors' model — result, 13 December
`results/chomsky_parity_authors.json`, `.log`, `_summary.txt`; models in `checkpoints/chomsky/authors/`.
Parity dp1, variant `authors` (no output gate, β bias held at 0), 3 runs, 20 000 steps: test scaled **0.166, 0.763,
0.831** — best 0.831, median 0.763, solved 0/3 (as run on 12 Dec: 0.627, 0.775, 0.824). All three fit the training
lengths (0.999, 1.000, 1.000).
- **Verdict: NOT EXPLAINED** (best < 0.95, median < 0.875). The output gate and the β bias were not the cause.
  **Prediction held.** `authors` stays the default as the closer match.
- Run 1 reached 0.62 on long inputs at step 2 000, fell to 0.01 by step 6 000 and ended at 0.17 while fitting the
  training lengths exactly: the model can settle on a solution that does not extend to longer inputs at all.
- **Re-evaluation** (`results/chomsky_reeval_authors.json`): bf16 reproduces every logged score exactly (0.166, 0.831,
  0.763), so saving and reloading are sound. The float32 evaluation failed: fla's chunk kernel refuses float32 inputs
  ("does not support float32"). My error — I had not checked the kernel. Fixed (`work/exp_chomsky.py`): evaluation can
  swap the layer's recurrence for fla's fused recurrent kernel (float32 state, float32 inputs allowed), and `--reeval`
  now scores three ways: bf16 chunk (as trained), bf16 recurrent, float32 recurrent, each also on the training lengths
  as a check that the paths compute the same model. Self-test 11 checks, 9/9 broken versions caught (new:
  `kernel_not_swapped`), checked against a stand-in for fla, to be confirmed on the laptop. The registered report-only
  reading stands: a float32 median higher by 0.05 or more means evaluation precision matters.
- Consequence for the record: training with fla's chunk kernel is bf16 by construction; the DeltaProduct authors had
  the same constraint if they used it.
- **Next, by the rule:** Grazzi et al.'s own code on this laptop beside our trainer on their DeltaNet parity setting,
  in a separate virtual environment, registered before it runs.

### Chomsky parity — re-evaluation in float32, result, 13 December
`results/chomsky_reeval_authors.json` (self-test 11 checks, 9/9 on the laptop). The three saved `authors` dp1 models,
same 8 192 test examples, three ways:

| run | bf16 chunk (as trained) | bf16 recurrent | float32 recurrent | training lengths, all three |
|---|---|---|---|---|
| 1 | 0.166 | 0.166 | 0.165 | 0.999 |
| 2 | 0.831 | 0.849 | 0.851 | 1.000 |
| 3 | 0.763 | 0.769 | 0.770 | 1.000 |

- Every path computes the same model (identical training-length scores).
- **Evaluation precision is not the cause**: float32 raises the median by 0.007 (0.763 → 0.770), far below the
  registered 0.05. The recurrent kernel adds at most 0.02 on one run.
- Ruled out so far: data, scoring, optimisation settings, evaluation precision, the output gate, the β bias. What is left
  is what training produces in our pipeline (fla's model class with our trainer), or the published setting itself.

### Chomsky parity on Grazzi et al.'s repository setting (step A) — registered 13 December
**Question.** Does our pipeline (fla's DeltaProduct model class with one factor, `authors` variant, and our trainer)
learn parity that extends to long inputs when trained on the DeltaNet [−1,1] parity configuration that Grazzi et al.
ship in their repository (`xlstm/experiments/parity_delta_net_2.yaml`), for which their paper reports a median of
0.999 over 3 runs (Table 5)?

**Setting `grazzi_repo`** (new in `work/exp_chomsky.py`, `--setting grazzi_repo`, parity only): 2 layers, d_model 128
with 4 heads of 32, batch 256, learning rate 1e-3, linear warm-up over 2 000 steps then cosine to 1e-6, weight decay 0,
no clipping, 20 000 steps, bf16 autocast over float32 weights. Same data, lengths and scoring as before. Differences
that remain, stated: their training set is a fixed 5.12 million examples (each seen once in 20 000 × 256), ours is drawn
online from the same distribution; their model is their copy of fla's DeltaNet, ours is fla's DeltaProduct with one
factor — which is the point of the test. Note: their repository's configuration is not what their paper's appendix
describes (batch 1024, weight decay 0.1, 100 000 steps, learning rate from a sweep); which one produced their table is
not known. Self-test 12 checks, 10/10 broken versions caught (new: `setting_ignored`), checked against a stand-in
for fla, to be confirmed on the laptop. Models saved to `checkpoints/chomsky/authors_grazzi_repo/`.

**Runs.** dp1, seeds 1–3: `--task parity --models dp1 --variant authors --setting grazzi_repo` (about 10–15 min each).

**Decision rule** (test scaled accuracy, median of 3):
- median ≥ 0.95 → **PIPELINE SOUND**: our pipeline learns long-input parity on their setting; the gap is in the C.2
  setting (DeltaProduct's appendix), and we decide which protocol our Chomsky table follows, registered separately.
- median < 0.95 → **PIPELINE SUSPECT** → step B: Grazzi et al.'s own code on this laptop, in a separate environment.
- Report only: best, sorted list, highest validation score at any checkpoint.

**Prediction** (weakly held): PIPELINE SOUND. Fails if the median is below 0.95.

**Time limit (amendment to the December plan, recorded before running):** attribution of the Chomsky gap stops on
16 December whatever its state. MultiWOZ starts on 19 December as planned. If the gap is open then, Chomsky rows are
reported as our own reruns under a stated protocol, never beside the published table.

### Chomsky parity on Grazzi et al.'s repository setting (step A) — result, 13 December
`results/chomsky_parity_grazzi_repo.json`, `.log`, `_summary.txt`; models in `checkpoints/chomsky/authors_grazzi_repo/`.
dp1, `authors` variant, setting `grazzi_repo` (2 layers × 4 heads of 32, batch 256, lr 1e-3, weight decay 0, 20 000
steps; 530 112 parameters), 3 runs: test scaled **0.899, 0.906, 0.966** — median 0.906, best 0.966, solved 2/3;
training lengths 1.000 in all three; highest validation at any checkpoint 0.902 / 0.960 / 0.916. 7.6–17.2 min per run.
- **Verdict: PIPELINE SUSPECT** (median 0.906 < 0.95). **Prediction failed.** By the rule, step B follows.
- Report only: the setting matters a great deal. Against the C.2 setting with the same model (0.166, 0.763, 0.831),
  the median rises by 0.143, no run collapses, and the validation curves climb and settle (0.82 → 0.90, 0.66 → 0.96,
  0.60 → 0.90) instead of swinging by 0.3. Still about 0.09 below the median of 0.999 Grazzi et al. report.
- What this cannot tell apart: (a) our pipeline learns worse than theirs on the same setting, or (b) their 0.999 came from
  the configuration in their paper's appendix (batch 1024, weight decay 0.1, 100 000 steps, learning rate from a
  sweep), not from this repository file. Step B separates them.

### Chomsky parity: Grazzi et al.'s own code (step B) — registered 13 December
**What runs.** `work/run_grazzi_reference.sh` (new): clones their repository at commit 68f8e5f to
`~/ext/unlocking_state_tracking`, makes its own virtual environment `~/venvs/grazzi` (torch 2.6.0+cu126, their fla
copy installed without compiling, transformers 4.46.3, mambapy, torchmetrics, dacite, omegaconf, wandb disabled), and
runs their `experiments/main.py` on `parity_delta_net_2.yaml`, seeds 1–3, unchanged. Our `.venv` is not touched; none of
their code enters this repository. A 400-step smoke first. Their run prints validation accuracy (8 192 examples at
lengths 40–256, the same distribution as their test set) every 200 steps; the score is the last one, scaled
(accuracy − 0.5)/0.5. The summary parser was checked on made-up logs, including one with no accuracy (not counted).
Differences from our step A, stated: their validation set rather than a separate test set; their final model, as ours.

**Decision rule** (median of their 3 runs against our step-A median, 0.906):
- theirs higher by 0.05 or more → **PIPELINES DIFFER**: something in our pipeline costs accuracy; compare their DeltaNet
  layer and model with fla's DeltaProduct at one factor, part by part, registered separately.
- within 0.05 either way, or ours higher → **PIPELINES AGREE**: our pipeline is cleared on this setting; their table's
  0.999 came from another configuration or more steps. Then decide which protocol our Chomsky table uses, registered
  separately, before any further Chomsky run.
- Report only: their best, sorted list, highest validation at any point.

**Prediction** (weakly held): PIPELINES AGREE. Fails if their median exceeds 0.956.

**If their code does not install or run** under torch 2.6 (their fla copy is from 2024): one retry with their own era's
packages (torch 2.2, as in their environment file); if that also fails, step B is recorded as not run and the time limit
(16 December) decides.

### Step B — amendment, 13 December (before any training run)
Setup succeeded (separate environment; torch 2.6.0+cu126, Triton 3.2.0, their fla copy loads from their clone; our
`.venv` unchanged — its newest change is 28 Nov). The smoke stopped at import: their xLSTM package, imported by their
`main.py` even for a DeltaNet run, calls `torch.utils.cpp_extension.include_paths(cuda=True)`, an argument PyTorch 2.6
renamed to `device_type`. **Amendment:** instead of the registered fallback (their era's torch 2.2), their `main.py` is
started through `work/grazzi_launch.py`, which maps the old argument to the new one (and, without a CUDA toolkit, to
the CPU include paths, since the value only prepares compiling sLSTM kernels a DeltaNet run never uses). Their files
are not edited. Reason: it keeps their run on the same torch and Triton as ours, so kernel versions are not a second
difference between the pipelines. Self-test 3 checks, and a broken version (shim not installed) fails. The torch 2.2
fallback remains if a later incompatibility cannot be shimmed this narrowly; any further shim is recorded the same
way before training.
*Second stop, same day:* their fla copy refuses to build the short convolution without the `causal-conv1d` CUDA
package. Remedy: install `causal-conv1d==1.7.0` into their environment — the version already in our `.venv`, built for
the same torch, CUDA and Python — so both pipelines use the same convolution kernel. A dependency, not a code change;
added to the setup step of `work/run_grazzi_reference.sh`.

### Chomsky parity: Grazzi et al.'s own code (step B) — result, 13 December
`results/grazzi_ref_parity_seed{1,2,3}.log`, `results/grazzi_ref_run.log`; `bash work/run_grazzi_reference.sh summary`.
Their code (commit 68f8e5f, their fla copy, `causal-conv1d` 1.7.0, torch 2.6.0, Triton 3.2.0, launched through
`work/grazzi_launch.py`), their `parity_delta_net_2.yaml`, seeds 1–3, about 51 min each. Final validation (8 192
examples at lengths 40–256), scaled: **0.788, 0.984, 0.985** — median 0.984, best 0.985; highest at any of the 100
validations 0.792 / 0.997 / 0.990. Seeds 2 and 3 settle near 0.99 by a quarter of training; seed 1 plateaus at about 0.89
raw accuracy.
- **Verdict: PIPELINES DIFFER** (their median 0.984 against our 0.906 on the same setting: +0.078, above the 0.05
  margin). **Prediction failed.**
- Their code reproduces their reported median (0.999) to within 0.015 on this laptop, with the same torch and Triton as
  ours. So the published setting is reproducible here; the remaining gap is in our pipeline (fla's DeltaProduct model
  class with one factor and our trainer), not in the hardware or library versions.
- Caution: 3 runs against 3, and the lists overlap (ours 0.899 / 0.906 / 0.966; theirs 0.788 / 0.984 / 0.985); the
  verdict is the registered rule's, not a significance test. Their score is on their validation split, ours on a test set
  drawn from the same distribution.
- Differences between the pipelines found by reading (not yet tested): their model is fla's 2024 DeltaNet (L2
  normalisation outside the kernel, the 2024 chunk kernel, `fused_recurrent` below 64 tokens); ours is fla's current
  DeltaProduct with one factor. Their training sequences are padded to 256 tokens (four kernel chunks), ours to the
  longest in the batch (≤ 40, one chunk). Their loss is over the full vocabulary, ours over the answer classes. Their
  training set is a fixed 5.12 million examples. Weight initialisation is the same (normal 0.02 for linear and
  convolution weights in both libraries).
- Next, to be registered before it runs: a swap test inside the time limit (16 Dec) — their DeltaNet model inside our
  trainer, which says whether the difference is in the model and library or in the trainer and data.

### Swap test C — registered 14 December
**Question.** Where does our pipeline lose long-input parity accuracy against Grazzi et al.'s (step B: 0.906 against
0.984 on the same setting)? Both runs below use **our trainer and data**, their repository setting (`grazzi_repo`),
and every batch right-padded to 256 tokens as their runs are (`--pad_to 256`; their model switches to its recurrent
kernel below 64 tokens, so without the padding C1 would also change their kernel).
- **C1:** their DeltaNet (their fla copy, configured exactly as their `main.py` does), in their environment —
  `--backend grazzi_deltanet`. Built here against their source: 2 layers, 4 heads, sigmoid scale 2.0, no output gate,
  short convolutions, **530 112 parameters — the same count as our model**.
- **C2:** our DeltaProduct with one factor (`authors`), our environment, padded to 256.
`work/run_swap_c.sh` runs the full self-test in the project environment first (13 checks, 11/11 broken versions
caught; new `pad_ignored`), then C1 only for the file that passed it (checksum passed in an environment variable),
then C2. 3 runs each, about 4 h in all.

**Decision rule** (median of 3, test scaled accuracy; bar 0.95):
- C1 ≥ 0.95 and C2 < 0.95 → **MODEL OR LIBRARY**: their DeltaNet learns it in our trainer, ours does not; next, compare
  the two layers part by part (kernel version, where keys are normalised, projections), registered separately.
- C1 ≥ 0.95 and C2 ≥ 0.95 → **PADDING**: training on 256-token batches is what matters (it can only act through
  numerics, since tokens after the answer cannot affect it); adopt `--pad_to 256` and rerun.
- C1 < 0.95 → **TRAINER OR DATA**: the loss over all outputs, their fixed training set, or something else in our
  trainer; next swap registered separately. C2 then report only.
**Prediction** (weakly held): MODEL OR LIBRARY. Fails under either other verdict.
Within the time limit (16 Dec).

### Swap test C — partial result, 14 December (C1 to rerun)
`results/chomsky_swap_c.log`, `chomsky_swap_c1.log`, `chomsky_swap_c2.{json,log}`.
- **C1 did not run — my error.** `main` passed every option to the training call except `--backend`, so the run tried
  to build our model inside their environment and stopped at import. The self-test did not check that wiring. Fixed:
  all options now reach the training call through one function, checked by the self-test (14 checks, 12/12 broken
  versions caught; new `backend_dropped`). `work/run_swap_c.sh c1` reruns C1 alone. The registered rule is unchanged.
- **C2 (our model, our trainer, batches padded to 256 tokens):** **0.810, 0.887, 0.888** — median 0.887, best 0.888,
  solved 0/3; training lengths 1.000; highest validation 0.889 / 0.891 / 0.860; run 3 dipped to 0.40 mid-training and
  recovered to 0.82. Against step A without padding (median 0.906), padding does not help our model, so the
  **PADDING** verdict is excluded. The decision now rests on C1: ≥ 0.95 → MODEL OR LIBRARY, otherwise TRAINER OR DATA.

### Swap test C — amendment, 14 December (before the C1 rerun trains)
The C1 rerun (`results/chomsky_swap_c1.log`) built their model correctly in their environment and stopped at the first
backward pass: their fused MLP has a hand-written backward that multiplies in the forward pass's dtype, which works only
when the backward pass also runs inside bf16 autocast — as their `main.py` does (backward inside the autocast block);
our trainer leaves autocast first. **Amendment:** new option `--backward_in_autocast` (as their trainer). Because C1
now differs from our runs in two things (their model, and the backward placement), a matching control runs with it:
- **C1:** their DeltaNet, our trainer, padded to 256, backward in autocast (`results/chomsky_swap_c1b.*`).
- **C2b:** our DeltaProduct-1, our trainer, padded to 256, backward in autocast (`results/chomsky_swap_c2b.*`).
`bash work/run_swap_c.sh c1b` runs both after the full self-test (14 checks, 12/12; the wiring check now includes the
new option). About 2.5 h.

**Decision rule, amended** (medians of 3, bar 0.95):
- C1 ≥ 0.95 and C2b < 0.95 → **MODEL OR LIBRARY**.
- C1 ≥ 0.95 and C2b ≥ 0.95 → **BACKWARD PLACEMENT**: running the backward pass inside autocast is what matters
  (through fla's hand-written backward functions); adopt it and rerun.
- C1 < 0.95 → **TRAINER OR DATA** (other than padding and backward placement); C2b report only.
C2 (no autocast in backward, 0.887) stays as recorded. **Prediction** unchanged in spirit: MODEL OR LIBRARY (weakly).

### Swap test C — result, 14 December
`results/chomsky_swap_c1b.{json,log}`, `chomsky_swap_c2b.{json,log}`, `chomsky_swap_c1b_run.log`. Our trainer and data,
their repository setting, batches padded to 256, backward pass inside autocast (self-test 14 checks, 12/12):

| run | model | test scaled, 3 runs | median | best | solved |
|---|---|---|---|---|---|
| C1 | their DeltaNet (their fla, their environment) | 0.839, 0.870, 0.905 | 0.870 | 0.905 | 1/3 |
| C2b | our DeltaProduct-1 (our fla) | 0.896, 0.924, 0.971 | 0.924 | 0.971 | 2/3 |
| step B | their DeltaNet in **their** trainer | 0.788, 0.984, 0.985 | 0.984 | 0.985 | 2/3 |

Both models have 530 112 parameters; training lengths 1.000 in every run.
- **Verdict: TRAINER OR DATA** (C1 median 0.870 < 0.95). **Prediction failed** (it said MODEL OR LIBRARY).
- Their model does no better than ours inside our trainer (0.870 against 0.924). **Our model and library are cleared**:
  the gap lies in how our trainer and data differ from theirs, and it acts on both models alike. Consequence for the
  project: comparisons between models trained in our trainer (dp1–dp4, the gate) are not biased by it; only the match
  to published numbers is.
- Report only: backward placement — C2b (inside autocast, 0.924) against C2 (outside, 0.887): within run-to-run noise.
- Differences between the trainers still untested: (1) their answer slot is a PAD token, ours a dedicated QUERY token;
  (2) their loss and argmax run over every output, ours over the answer classes; (3) their training set is a fixed
  5.12 million examples in loader order, ours drawn online; (4) their generator code itself (labels already agree).

### Answer conventions (test D) — registered 14 December
**Change** (`work/exp_chomsky.py`, `--answer grazzi`, parity only): Grazzi et al.'s conventions — the answer slot is a
PAD token, the target is a symbol token (class + 2), and the loss and argmax run over every output. Self-test 15
checks, 13/13 broken versions caught (new `convention_ignored`). Otherwise as C1 / C2b.
- **D1:** their DeltaNet, their environment. **D2:** our DeltaProduct-1, our environment. `bash work/run_swap_c.sh d`,
  about 2.5 h.
**Decision rule** (medians of 3, bar 0.95):
- D1 ≥ 0.95 → **CONVENTIONS**: these conventions account for the gap. If D2 ≥ 0.95 as well, adopt them for every
  Chomsky parity run, registered before the rerun.
- D1 < 0.95 → **NOT FOUND**: what remains is their fixed training set and its order, or their generator. The time
  limit (16 Dec) is then reached: the gap is recorded as located in the trainer or data and not explained, and the
  protocol for our Chomsky table is decided on 16 Dec.
**Prediction** (weakly held): NOT FOUND. Fails if D1's median reaches 0.95.

### Answer conventions (test D) — result, 14 December
`results/chomsky_swap_d1.{json,log}`, `chomsky_swap_d2.{json,log}`, `chomsky_swap_d_run.log` (self-test 15 checks,
13/13). Their repository setting, padded to 256, backward in autocast, `--answer grazzi`:

| run | model | test scaled, 3 runs | median | best | solved |
|---|---|---|---|---|---|
| D1 | their DeltaNet | 0.815, 0.895, 0.983 | 0.895 | 0.983 | 1/3 |
| D2 | our DeltaProduct-1 | 0.927, 0.989, 0.997 | **0.989** | **0.997** | **3/3** |

- **Verdict: NOT FOUND** (D1 median 0.895 < 0.95). **Prediction held.** By the rule, the time limit applies.
- Report only, and the most useful number of the week: **our model under these conventions reaches 0.927 / 0.989 /
  0.997** — at the published DeltaNet best (0.982) and Grazzi et al.'s median (0.999), with all three runs solved.
- **How much 3 runs can carry** (stated before anything is built on it): D2 against C2b (same everything but the
  conventions, 0.896 / 0.924 / 0.971): exact rank test, one-sided p 0.10. Their trainer against ours on this setting,
  runs at 0.98 or above: 2/3 against 3/18 (D2's two, D1's one), Fisher one-sided p 0.13. So neither "the conventions
  fix our model" nor "their trainer beats ours" is established at n = 3; their model did not gain from the conventions
  (0.870 → 0.895). What is established: on Grazzi et al.'s setting our pipeline, with any of the variants tried, gives
  medians between 0.87 and 0.99 and can reach the published numbers; on the C2 setting it does not (dp1 best 0.831).
- **Time limit reached (16 Dec):** the attribution stops here. The remaining untested difference is their fixed training
  set and its order. Next: the protocol for our Chomsky table, registered before any further Chomsky run.

### Chomsky protocol v2 — registered 14 December (chosen by Utkarsh)
**Decision.** After the attribution tests, our Chomsky table uses the setup with which our pipeline reaches the published
level on this laptop: Grazzi et al.'s repository setting (`--setting grazzi_repo`: 2 layers, 4 heads of 32, batch 256,
lr 1e-3, 2 000 warm-up steps, cosine to 1e-6, weight decay 0, 20 000 steps), their answer conventions (`--answer
grazzi`), batches padded to 256 tokens (`--pad_to 256`), backward pass inside autocast (`--backward_in_autocast`), our
DeltaProduct (`--variant authors`). **5 runs per row**, because 3 proved too noisy this week.
- **Fresh runs only: seeds 11–15.** Test D's three runs are excluded from the table: their result chose this protocol,
  so counting them would flatter it.
- **Reported per row:** best of 5, best of the first 3 (for comparison with published best-of-3), median, k/5 solved
  (≥ 0.9) and the sorted list. Published numbers are shown for reference with the setting difference stated (the
  DeltaProduct table used its Appendix C.2; Grazzi et al.'s DeltaNet median 0.999). Our rows are labelled "our reruns,
  protocol v2", never as a reproduction of the DeltaProduct table.
- **Parity, dp1–dp4**, 20 runs. Smoke first under the protocol (`--smoke` now applies the setting, padding, conventions
  and backward placement, and times evaluation after a warm-up, fixing the 12 Dec estimate defect). If the smoke projects
  more than 14 h, the run is split over two nights in model order (resumable output).
- **Modular arithmetic and the bracket task** need the protocol extended (their repository configuration for modular
  arithmetic; answer conventions for 5 classes; the bracket-task memory amendment). Registered separately before any run.
- **Prediction** (weakly held): dp1 median ≥ 0.95; dp2–dp4 medians ≥ 0.90. Fails if dp1's median is below 0.95.
- Code: `work/exp_chomsky.py` (self-test 15 checks, 13/13 broken versions caught).

### Chomsky protocol v2 — smoke, 14 December
`results/chomsky_smoke_v2.{json,log}` (self-test 15 checks, 13/13 on the laptop). Parity, protocol v2, batch 256 × 256
tokens: dp1 530 112 parameters, 68.6 ms/step, peak 1.30 GB; dp2 599 744, 102.8 ms, 1.60 GB; dp3 669 376, 133.3 ms,
2.09 GB; dp4 739 008, 161.6 ms, 2.65 GB — all well inside 6 GB. Projected hours per run (evaluation now timed after a
warm-up): 0.38 / 0.57 / 0.74 / 0.90, matching test D's measured dp1 runs (21–23 min). 5 runs of four models ≈ 13.0 h,
under the registered 14 h, so the parity table runs as one job.

### Chomsky protocol v2 — parity result, 15 December
`results/chomsky_parity_v2.{json,log}`; models in `checkpoints/chomsky/authors_grazzi_repo_pad256_bwdamp_answergrazzi/`.
20 runs, seeds 11–15, about 13 h, all fit the training lengths (≥ 0.999). Test scaled accuracy, lengths 40–256:

| model | 5 runs, sorted | best of 5 | best of first 3 | median | solved | published best of 3 (C.2) |
|---|---|---|---|---|---|---|
| dp1 | 0.866, 0.921, 0.928, 0.936, 0.941 | 0.941 | 0.941 | 0.928 | 4/5 | 0.982 |
| dp2 | 0.551, 0.610, 0.680, 0.875, 0.906 | 0.906 | 0.875 | 0.680 | 1/5 | 0.896 |
| dp3 | 0.503, 0.547, 0.791, 0.983, 0.997 | 0.997 | 0.983 | 0.791 | 2/5 | 0.932 |
| dp4 | 0.127, 0.696, 0.796, 0.865, 0.981 | 0.981 | 0.981 | 0.796 | 1/5 | 0.982 |

- **Prediction failed** on both counts: dp1 median 0.928 (< 0.95); dp2–dp4 medians 0.680 / 0.791 / 0.796 (< 0.90).
- **Best of 3, the published statistic:** dp2 0.875 (published 0.896), dp3 0.983 (0.932), dp4 0.981 (0.982) — at the
  published level; dp1 0.941 below its 0.982. Different setting from the published table (stated in protocol v2).
- **The medians tell a different story from the best runs.** Length generalisation on parity is fragile: 8 of 20 runs
  solve it; with two or more factors most runs do not, and one dp4 run collapses to 0.127 while fitting training lengths
  (0.999). A best-of-3 table hides this.
- **Test D was lucky, as feared:** with fresh seeds, dp1 under the same protocol gives median 0.928, not 0.989. Excluding
  test D's runs from the table was right.
- **Hypothesis, not a finding:** the factor count parity needs is 1 (one reflection), and dp1 is the most reliable (4/5
  solved) while dp2–dp4 together solve 4/15 (Fisher one-sided p 0.058). If unneeded factors hurt length generalisation,
  a gate that picks one factor here would help accuracy as well as cost. Worth a registered test with more runs, after
  MultiWOZ; not claimed.
- Cosmetic: the log prints the last two summary lines twice.

### Chomsky protocol v2 — modular arithmetic, registered 15 December
**Setting `grazzi_repo_mod`** (new; Grazzi et al.'s `mod_arithmetic_delta_net_2.yaml`): 2 layers, 4 heads of 32, batch
256, learning rate 1e-3 with 10 000 warm-up steps of 100 000 and cosine to 1e-6, weight decay 0.1, **no gradient
clipping** (our C.2 setting clips at 1.0). With `--answer grazzi` the answer slot after "=" is a PAD token and the target
is the number token itself; padded to 256; backward in autocast; `authors` variant. Self-test 16 checks, 14/14 broken
versions caught (new `clip_kept`; the setting check now covers both settings).
- **Runs:** dp1, dp2, dp4 × 5 fresh seeds (11–15). dp3 is dropped, as the 12 Dec budget rule already decided for
  modular arithmetic. Projected about 47 h (1.9 / 2.9 / 4.5 h per run at the parity smoke's speed), to end before
  MultiWOZ starts on 19 Dec. Smoke first; if it projects more than 55 h, seeds 14–15 move to January.
- **Reported** as for parity: best of 5, best of the first 3, median, k/5 solved (≥ 0.9), sorted list; published
  references shown with the setting difference: DeltaProduct table (C.2) DeltaNet 0.915, DP₂ 0.887, DP₄ 0.893; Grazzi
  et al.'s DeltaNet [−1,1] best 0.971, median 0.826. Our C.2 runs for the record: dp1 0.117, 0.219.
- **Prediction** (weakly held): dp1's best of the first 3 within 0.10 of 0.915 (≥ 0.815); every model's median at least
  0.10 below its best of 5 (fragile, as parity was). Fails if dp1's best of 3 is below 0.815, or if any median is within
  0.10 of its best.
- **The bracket task** stays for January (memory amendment for dp4 still needed).

### Chomsky protocol v2 — modular arithmetic, smoke, 15 December
`results/chomsky_smoke_v2_mod.{json,log}`; self-test on the laptop 16 checks, 14/14 broken versions caught. Modular
arithmetic, protocol v2, batch 256 × 256 tokens: dp1 531 904 parameters, 70.1 ms/step, peak 1.30 GB; dp2 601 536,
103.5 ms, 1.60 GB; dp4 740 800, 164.4 ms, 2.65 GB — the same speed and memory as parity. Projected hours per run of
100 000 steps: 1.95 / 2.88 / 4.58; 3 runs 28.2 h, so 5 runs ≈ 47.0 h, under the registered 55 h. **Rule applied:**
all five seeds run now as one job (nothing moves to January). Launched 15 Dec afternoon; expected end about 17 Dec
afternoon.

### Modular arithmetic under protocol v2 — partial result and stop, 16 December
`results/chomsky_mod_arith_v2.{json,log}`. dp1 5/5 and dp2 3/5 done by 08:55 (each fits the training lengths, 0.999–1.000).
dp1: 0.347, 0.382, 0.413, 0.426, 0.485 (median 0.413); dp2 so far 0.591, 0.813, 0.906.
- **Prediction failed** (final for dp1): best of the first 3 is 0.485 (< 0.815), and the median is within 0.10 of the
  best. The highest validation point of any dp1 run is 0.77 and most peak at 0.40–0.52, so checkpoint choice does not
  explain it.
- Grazzi et al. report a median of 0.826 for DeltaNet [−1,1] on this setting, and our two C.2 dp1 runs were also low
  (0.117, 0.219). Attribution before mechanism: suspect our pipeline first.
- **Decision (Utkarsh, 16 Dec 09:51):** let dp2 finish (seeds 14, 15; about 14:00), then stop the job before dp4 and
  run test E below. The job resumes later from its results file (finished runs are skipped).

### Modular-arithmetic attribution (test E) — registered 16 December
**Found while preparing it (reading their code at commit 68f8e5f; no GPU):**
- Their data are generated online, one seeded example per index; 102.4M training examples, more than the 25.6M a run
  uses, so nothing repeats, as in our stream. Their lengths equal ours exactly (total length odd, 3–39 in training and
  39–255 at test, uniform over the number of operands). Our labels already agree with their generator (`grazzi_check`).
- **Our error:** their dataset shifts targets by one (`shift = 1`), so the answer is predicted **at the token before
  their PAD slot** — at '=' for modular arithmetic, at the last bit for parity. Our `--answer grazzi` reads at the PAD
  slot, one token later. Test D and protocol v2 therefore used "their conventions" with one extra input token. New
  `--answer at_last` reads where they do; `grazzi` is left unchanged so that the recorded runs keep their meaning.
  Self-test 17 checks, 15/15 broken versions caught (new `slot_kept`).
- Also fixed: `--reeval` ignored a saved model's answer convention and padding. No protocol v2 model had been
  re-evaluated, so no recorded number changes.

**Runs** (one GPU job, after dp2; dp4 waits):
- **E1, their code**, `mod_arithmetic_delta_net_2.yaml` unchanged, seeds 1–3, via `work/run_grazzi_reference.sh run mod`.
  Score: the final validation (lengths 40–256), scaled with chance 1/5.
- **E2, our pipeline**, dp1, protocol v2 with `--answer at_last`, seeds 11–13 (the same seeds as v2, so the same examples
  apart from the dropped slot); about 5.4 h.
- Smokes first. **Budget:** if E1's smoke projects more than 4 h per run, E1 runs seeds 1–2 only, and DIFFER below needs
  both runs above 0.485 (chance 1/21 = 0.048 if exchangeable with ours).

**Decision rule** (reference: our 5 protocol v2 dp1 runs, best 0.485, median 0.413):
- E1: **DIFFER** if all 3 of their runs exceed 0.485 (chance 1/56 = 0.018 if their runs and ours were exchangeable);
  **SAME** if their median is at most 0.55; otherwise **UNCLEAR**.
- E2: **OFFSET MATTERS** if all 3 runs exceed 0.485 (1/56); **NOT THE OFFSET** if the median is at most 0.55; otherwise
  **UNCLEAR**.
- E1 SAME → our pipeline matches their code on this laptop; dp4 resumes as registered.
- E1 DIFFER and E2 OFFSET MATTERS → amend protocol v2 to read at the last symbol (dated amendment); the modular
  arithmetic and parity tables are rerun under it in January; dp4 under the old reading is not run.
- E1 DIFFER and E2 not OFFSET MATTERS → dp4 waits; a swap test on modular arithmetic (their model in our trainer, as
  C1b) is registered next.
- E1 UNCLEAR → dp4 resumes; two more E1 runs in January.

**Prediction:** E1 DIFFER (their median ≥ 0.70), because they report 0.826 on this configuration. E2 NOT THE OFFSET
(weakly held): one extra token at the end should not decide generalisation over 40–256 tokens. Fails if E1 is SAME or
UNCLEAR, or if E2 is OFFSET MATTERS.

### Test E — dp2 complete, smokes, budget rule applied, 16 December
- **Modular arithmetic v2, dp2 complete** (the job stopped by the watcher at 14:05 after dp2 seed 15, as decided; dp4
  not started): dp2 0.402, 0.591, 0.592, 0.813, 0.906 — median 0.592, solved 1/5, best of first 3 0.906 (published
  DP2 0.887). dp1 as recorded: median 0.413, 0/5. Every run fit the training lengths (0.999–1.000).
- Self-test on the laptop: 17 checks, 15/15 broken versions caught.
- E2 smoke (dp1, `--answer at_last`): 69.7 ms/step, peak 1.30 GB, 1.94 h per run; 3 runs 5.8 h.
- E1 smoke (their code, 1000 steps, validation every 200): 183 s, so at most 5.08 h per run (start-up counted in).
  **Budget rule applied:** above 4 h per run, so E1 runs seeds 1–2 only, and DIFFER needs both runs above 0.485
  (chance 1/21 = 0.048 if exchangeable with our five).
- Launched 16 Dec afternoon as one job: E1 (seeds 1, 2), then E2 (seeds 11–13). About 16 h.

### Test E — result, 17 December
`results/grazzi_ref_mod_seed{1,2}.log`, `results/chomsky_mod_arith_atlast.{json,log}`, `results/test_e_run.log`.
| arm | runs (scaled, lengths 40–256) | median |
|---|---|---|
| E1 their code, `mod_arithmetic_delta_net_2.yaml`, seeds 1–2 (final validation) | 0.400, 0.448 (highest during training 0.479, 0.539) | 0.424 |
| E2 our dp1, `--answer at_last`, seeds 11–13 | 0.426, 0.463, 0.464 (in-distribution 0.997–0.999) | 0.463 |
| reference: our dp1, protocol v2 (`--answer grazzi`), seeds 11–15 | 0.347, 0.382, 0.413, 0.426, 0.485 | 0.413 |
- **E1: SAME** (median 0.424 ≤ 0.55; neither run above 0.485). Their own code on this laptop scores where ours does.
  **E2: NOT THE OFFSET** (median 0.463 ≤ 0.55; no run above 0.485). Reading at '=' changes nothing measurable.
- **Predictions:** E1 DIFFER — **failed**. E2 NOT THE OFFSET — held.
- **Action, by the rule:** our pipeline is cleared for modular arithmetic; protocol v2 is not amended (so H2's parity
  arm may reuse seeds 11–15); **dp4 resumes as registered** (17 Dec morning, about 21 h).
- **What the gap to the published 0.826 is not:** our pipeline, our model, or the answer reading. Grazzi et al.'s
  repository configuration (batch 256, lr 1e-3) does not reach their published median on this laptop. The paper's
  appendix setting (batch 1024, weight decay 0.1, a learning-rate sweep) differs from the repository's, and
  hardware or library versions may also differ; not investigated further (the attribution budget is spent). The table
  is reported as "our reruns, protocol v2", beside their repository code's two runs, with this stated.

### dp4 resumed; Grazzi et al.'s paper setting found; H2 code ready — 17 December
- **dp4 resumed** 17 Dec about 09:55 (finished dp1 and dp2 runs skipped), after Utkarsh questioned it; kept by the
  registered rule (SAME → dp4 resumes) and because dp4 is the above-demand arm of a natural H2 comparison on this task
  (addition mod 5 is a rotation, demand about 2): dp1 below, dp2 at, dp4 two above.
- **Why their repository config scores ~0.42.** Grazzi et al.'s published modular-arithmetic numbers (Appendix E.1.1)
  come from 3 layers, batch 1024, gradient clipping 1.0, weight decay 0.1, 10% warm-up with cosine to 1e-6, 100k
  steps, and a learning-rate grid {1e-2, 1e-3, 5e-4, 1e-4} with the best rate chosen by the median of 3 runs (Table 5:
  DeltaNet [−1,1] 0.826 ± 0.146, median ± MAD). Their repository's `mod_arithmetic_delta_net_2.yaml`, which test E ran,
  differs in four ways: 2 layers, batch 256, no clipping, one rate (1e-3). Not tested; a faithful test is 12 runs at
  batch 1024 (an estimated 70–100 GPU hours, not measured); a first cut is their code at the paper setting with rates
  1e-3 and 5e-4, one run each. Utkarsh to choose after dp4; nothing registered yet.
- **H2 code** (`work/exp_chomsky.py`): setting `grazzi_parity_cfg` (the parity configuration, for even pairs and cycle
  navigation only, labelled); the answer convention extended to even pairs (its symbol tokens, as in Grazzi et al.'s
  even_pairs.py) and cycle navigation (five position tokens after the vocabulary, as in their cycle_navigation.py,
  where the answer tokens are separate from the moves); option checks moved into `arg_error`; dp5 allowed. Self-test
  here: **19 checks, 17/17 broken versions caught** (new: `cycle_on_symbols`, `guard_open`). Behaviour for parity and
  modular arithmetic is unchanged.

### S1, per-layer order on modular arithmetic — result, 20 December
`results/chomsky_mod_arith_shapes.{json,log}`; analysis `work/analyse_s1.py` (reads this file and
`results/chomsky_mod_arith_v2.json`). Every run fit the training lengths (in-distribution 0.998–1.000): valid.
| shape | runs | test scaled, sorted | median | sd | solved | ms/step (runs) |
|---|---|---|---|---|---|---|
| [1,1] dp1 | 5 | 0.347 0.382 0.413 0.426 0.485 | 0.413 | 0.05 | 0/5 | 65 |
| **[2,1]** | 10 | 0.325 0.333 0.421 0.449 0.508 0.609 0.629 0.769 0.853 0.892 | **0.559** | 0.21 | 0/10 | 81 |
| **[1,2]** | 10 | 0.333 0.343 0.363 0.389 0.493 0.516 0.635 0.638 0.770 0.795 | **0.505** | 0.17 | 0/10 | 80–86 |
| [2,2] dp2 | 5 | 0.402 0.591 0.592 0.813 0.906 | 0.592 | 0.20 | 1/5 | 97 |
| [4,4] dp4 | 5 | 0.346 0.456 0.466 0.505 0.529 | 0.466 | 0.07 | 0/5 | 157 |
**Registered verdicts.**
- Placement: [2,1] against [1,2], one-sided Mann–Whitney p = 0.40; [1,2]'s median (0.505) is below [2,1]'s (0.559), so
  not NOT FIRST LAYER either → **UNCLEAR**.
- [2,1] NOT SHOWN LOWER: its median is 0.034 below dp2's (within 0.05), but it does not exceed dp1 at p < 0.05
  (one-sided Mann–Whitney p = 0.082) → **not established** (the rule needs both).
- **Prediction failed** (FIRST LAYER and NOT SHOWN LOWER were predicted; neither is shown).
- Consequence, as decided 17 Dec: the gate on modular arithmetic is **not registered** (its condition was FIRST LAYER).
**Why it could not decide (exploratory, after the fact).** Shapes with a two-factor layer vary by about 0.2 from run
to run (sd 0.17–0.21); the 95% bootstrap interval for the [2,1] − [1,2] median difference is −0.20 to +0.32. Outcome
does not follow the seed's data stream (Spearman across seeds, [2,1] against [1,2]: −0.26), so the spread is training
randomness and pairing by seed does not help (paired Wilcoxon p = 0.43). Detecting a Boxes-sized difference (about
0.07) at this spread needs on the order of 100–250 runs a shape. **Modular arithmetic in this setting cannot test
placement**; H1 stays open, for tasks with smaller run-to-run spread (group tasks, January).
**Observations for H2 (exploratory, not tests).**
- Median against factors per step (summed over layers): 2 → 0.413, 3 → 0.505 / 0.559, 4 → 0.592, 8 → 0.466. Rising to
  the demand of about two in a layer, falling well above it: the shape H2 predicts.
- Late-training loss of length generalisation (peak validation − mean of the last four evaluations, median per
  shape): dp1 0.03, [1,2] 0.03, [2,1] 0.07, dp2 0.16, dp4 0.16. dp2's runs peaked at a median 0.81 (46 000 steps)
  and ended at 0.59; dp4 peaked earlier (24 000) and lower (0.65). The final checkpoint is often far from the best one.
- Training cost, measured in these runs on one GPU: [2,1] 81 ms/step against dp2's 97 (17% less). Not an inference
  speed claim.

### YAIB installed; demo passes — 23 December
- Laptop: YAIB (GitHub, `~/ext/YAIB`, its own Python 3.12 environment, torch 2.6.0 cu118) installed; the README's demo
  command (XGBoost, mortality, MIMIC-III demo, 5 × 5 cross-validation) finished in 56 s with the GPU visible. The demo
  has about 100 stays, 19–20 per test fold: its scores (AUC 0.59) test the install, not a model.
- Checked in Claude's workspace (CPU, demo data, commit af9a5b3): their GRU with the paper's chosen mortality settings.
  Two traps: (1) without `--tune` and without explicit values, YAIB draws hyperparameters **at random** from its ranges;
  the values must be bound directly (`GRUNet.hidden_dim=77 GRUNet.layer_dim=2 Adam.lr=1.43e-4`), and the saved
  `train_config.gin` confirms they were used. (2) Fewer repetitions must be set with
  `execute_repeated_cv.cv_repetitions_to_train`, which keeps the 5 × 5 splits; `cv_repetitions=1` crashes.
- The current repository is not the paper's: epochs 50 (paper 1000; bound explicitly), learning-rate range 1e-6–1e-4
  (paper 1e-5–3e-4), and the authors warn that cohorts now "might differ marginally" after ricu fixes.
- **Disk:** the laptop drive has about 21 GB free (96% full); space must be found before MIMIC-IV v2.2 is downloaded,
  imported and turned into cohorts.

### Our layer added to YAIB — 23 December (code only, no result)
`work/yaib/` (`deltaproduct.py`, `DeltaProduct.gin`, `install.sh`, `check_model.py`): a YAIB model with any number of
factors per layer, reusing the pure-PyTorch layer of `work/boxes_lib.py` unchanged; it adds files to YAIB and changes none
of theirs. Checks: 5 pass, 4/4 broken versions caught (per-layer orders, causality, memory, equality with the
factor-by-factor reference, one prediction per hour). In Claude's workspace [1,1], [2,1] and [2,2] each trained through
5 folds of the public demo; those scores mean nothing (19–20 stays a fold). Width, learning rate and how they are chosen
fairly against YAIB's tuned baselines are to be registered before any MIMIC-IV run. The laptop has neither Docker inside
Ubuntu nor R; cohorts will be built with the authors' Docker image. Ubuntu sees 7 GB of memory, possibly too little.

### H2 test 1 — result, 23 December
`results/chomsky_parity_v2.json`, `chomsky_even_pairs_h2.json`, `chomsky_cycle_nav_h2.json`, `h2_test1.log`; verdict
script `work/analyse_h2.py`. 90 runs in the design (10 per cell), all fit the training lengths (≥ 0.999): every task valid
by the rule.
| task | d | d + 1 | d + 3 | medians |
|---|---|---|---|---|
| parity (dp1, dp2, dp4) | 4/10 [0.17, 0.69] | 4/10 | 2/10 [0.06, 0.51] | 0.871 / 0.831 / 0.800 |
| even pairs (dp1, dp2, dp4) | 10/10 | 10/10 | 10/10 | 1.000 / 1.000 / 1.000 |
| cycle navigation (dp2, dp3, dp5) | 0/10 | 0/10 | 0/10 | 0.263 / 0.283 / 0.295 |
| **pooled** | **14/30** | | **12/30** | one-sided Fisher p 0.40 |
- **Registered verdict: UNCLEAR** (d solves more often, not significantly; d ≥ d + 3 on every task). **Prediction
  (HOLDS) failed.** On the new parity seeds alone dp1 solved 0/5 and dp4 1/5: the lead behind H2 (4/5 against 4/15)
  did not replicate.
- **Design fault, ours:** two of the three tasks could not discriminate. Even pairs is solved by every model (ceiling);
  cycle navigation by none (floor), although it is fitted at training lengths. The validity rule checked only the fit to
  training lengths, so it did not screen for either. All the information comes from parity.
- **Demand:** cycle navigation at its supposed demand (dp2) does not generalise in this setting, so there d is what a
  layer can represent, not what training finds. No published figure for this setting exists to compare with.
- **Secondary measures** (registered 20 Dec): the drop from peak validation to the last four evaluations is at most
  0.02 in every cell. The late loss seen on modular arithmetic (about 0.16) does not appear on these tasks at 20 000 steps.
- **The registered next step (10 more runs per cell on parity, the widest interval) can hardly decide.** Under the
  pooled rule the chance of HOLDS is about 1% if the true parity rates are 40% and 20%, and 10% at 60% and 20%, because
  the other tasks add only ties. Parity alone would need about 64 runs an arm for 80% power at 40% against 20%.
  **Proposed amendment, awaiting Utkarsh:** do not run it; test 1 closes as UNCLEAR, "no effect shown".
  **Agreed by Utkarsh, 23 December:** the 10 extra runs are not made. H2 test 1 is closed: UNCLEAR, no effect shown.

### YAIB cohort tool works on the demo; MIMIC-IV import prepared — 23 December

**On the laptop:** Docker Desktop does not open (its logs show the backend stopping after it kills three leftover
processes; cause likely, not proved), so Docker Engine was installed inside Ubuntu instead. The YAIB-cohorts image
builds, and its demo mortality cohort has 99 stays and 2,475 rows, the same as the demo cohort YAIB ships. The laptop
has 15.6 GB of memory and 53 GB free.
**Prepared, tested on synthetic files only:** `work/yaib/import_miiv.R`, `run_cohorts.sh`, `summarise_cohorts.R`,
`mimic_files.txt`. ricu's importer unpacks the 314-million-row chartevents table to disk first; ours reads it in pieces
through ricu's own split and merge functions and gives identical files (0 of 40 differ; a version that drops one piece
is caught). Row counts must equal ricu's expected v2.2 counts. Only 12 of the 31 tables are read by these concepts;
the others are written empty so that ricu accepts the source.
**Error caught in testing:** the first table list missed `transfers`, which the ICU-mortality label reads inside a
function; it would have been empty without any warning. The script now searches the concept functions as well.
**Data rule:** YAIB-cohorts prints patient rows and ricu's warnings quote cell values, so all such output goes to log
files beside the data; the screen shows counts only.
**Check before any training:** cohort sizes against the paper (52,045 stays for mortality, 66,032 for kidney injury).
YAIB-cohorts says small differences are expected after later ricu fixes.

### YAIB cohorts built from MIMIC-IV v2.2; why they are smaller than the paper's — 24 December

**Built on the laptop.** All 12 files pass PhysioNet's checksums; all 12 imported tables have exactly ricu's expected
v2.2 row counts, 0 warnings. Import 1 h 44 min; base cohort, mortality and kidney injury 1 h 12 min.

| cohort | ours, v2.2 | paper | ratio | event rate, ours / paper |
|---|---|---|---|---|
| mortality at 24 h | 49,523 | 52,045 | 0.952 | 7.2% / 7.3% |
| kidney injury | 62,818 | 66,032 | 0.951 | 41.7% / 41.7% |

**Cause: the paper used v2.0, not our pipeline.** Its base cohort has 75,652 stays, more than the 73,181 that exist in
v2.2, so it cannot come from v2.2. v2.0 has 76,943 (MIMIC change log), and 73,181 / 76,943 = 0.951, the ratio we see.
The paper names both versions (v2.2 in Table 13, 2.0 in Table 14); ricu's own configuration moved to v2.2 only in
December 2023, after the paper. The per-step exclusion counts were not compared.
**Consequence:** numbers "as published" are on a cohort about 5% larger. Our main comparison is therefore against YAIB's
baselines rerun by us on our cohort; published numbers are shown beside them, labelled as v2.0.

### YAIB step 1: reproduce their GRU on mortality — registered 24 December, before any training on MIMIC-IV

**Run:** YAIB's code unchanged (commit af9a5b3), GRU with the paper's chosen settings (lr 1.43e-4, 2 layers, hidden 77),
seed 1111, at most 1000 epochs with their early stopping, first repetition of their 5 × 5 cross-validation (5 folds;
the paper used 25).
**Rule:** published 87.6 AUROC / 42.8 AUPRC (× 100). REPRODUCED if the 5-fold means are within 1.0 of the AUROC and 2.5
of the AUPRC. Otherwise the gap is recorded, the settings are checked once against the paper, and we move on with our
rerun as the baseline (rule of 18 December).
**Prediction:** REPRODUCED. It fails if either mean is outside its band.
**First, a timing smoke:** one fold, 2 epochs; its scores are ignored.
**Fixed now for step 2 (LSTM, Transformer, then our [1,1], [2,2], [2,1]):** the same folds for every model; AUROC, AUPRC
and time per epoch all reported; every fold's score listed; no choice made on test scores. How our width and learning
rate are chosen fairly against their tuned baselines is registered after the timing smoke and before any run of ours.

### YAIB step 1, result — 25 December: NOT REPRODUCED (prediction failed); full protocol registered

**Result** (their GRU, code unchanged, repetition 0, 5 folds, 33 min): AUROC **86.8**, AUPRC **39.3**, against 87.6 / 42.8
published. AUROC is inside its band (0.8 below); AUPRC is **3.5 below, outside the 2.5 band**. By the registered rule:
NOT REPRODUCED.
**Settings checked once against the paper (Tables 22 and 24):** learning rate, layers, width, batch 64, balanced loss,
Adam with weight decay 1e-6, patience 10, minimum change 1e-4 and the average-precision metric all agree. What differs:
(1) MIMIC-IV v2.2 instead of v2.0; (2) YAIB's code of November 2026 instead of 2023. In the 2023 code we read
(274ad49, September 2023) the test used the weights at the end of training, up to 10 epochs past the best; today's code
tests the best validation epoch. (3) One repetition instead of five.
**Our design fault:** in YAIB all 5 folds of a repetition are tested on the **same** patients (9,905, about 717 deaths);
only repetitions change the test patients. So this was one test group, not five, and the 0.1-point spread between folds
says nothing about it. In a simulation with these counts, AUPRC moves by about 1.8 points (sd) and AUROC by 0.7 from the
choice of test group alone. The 3.5 gap is about 2 sd: chance may explain part of it, and is not shown to explain all.

**Step 1b, registered before running (does not change the verdict above):** the paper's full protocol, 5 repetitions x 5
folds, same settings and seed, for GRU, then LSTM and Transformer (`work/yaib/run_baselines.sh`). Reason: every
patient is then tested once, as in the paper, and step 2 needs these runs in any case.
**Rule:** same bands (1.0 AUROC, 2.5 AUPRC) on the 25-fold mean, per model: REPRODUCED or NOT REPRODUCED. Either way our
reruns are the baselines for step 2, published numbers beside them, and nothing further is tried to close the gap.
**Prediction:** GRU REPRODUCED, with AUPRC near 41 and below the published value. It fails outside the bands.
**Assumption:** the paper does not state the Transformer's attention dropout; 0, the code's default, is used.
**For step 2:** every model gets all 25 folds; differences between models are judged over the 5 repetitions, not over 25
folds as if they were independent.
**Checks:** the runner confirms the settings used in every fold, because YAIB ignores a misspelt setting silently and then
picks that value at random; caught on demo data: misspelt name, overridden value, missing folds, crash.

### YAIB plan reviewed before step 1b; amended — 25 December (asked for by Utkarsh; nothing of step 1b had run)

**Checked and in order:** laptop copies equal the project's (checksums); GRU, LSTM and Transformer settings against the
paper's Tables 24, 25, 27; loss weighting, masking and scoring code; our layer's 5 checks (4/4 broken versions caught).
**Faults found, all ours:**
1. **Mortality is the wrong main task.** Published on MIMIC-IV (AUROC / AUPRC): mortality LightGBM 87.7 / 44.2, GRU 87.6 /
   42.8, i.e. a model without a recurrent state is as good as the best sequence model. Kidney injury: LightGBM 83.8 / 53.3, GRU
   90.7 / 69.6. Only there does a sequence model clearly help. We picked mortality because it is short and first in the docs.
2. **The hoped-for result was empty.** "[2,1] is cheaper than [2,2] at the same accuracy" means nothing if [1,1] is as good
   too; then one factor is enough and [1,1] is the cheap model. [2,2] must first beat [1,1].
3. **The cohort's content was never checked,** only its size and event rate. A measurement that came out empty would lower
   every model's score and could explain part of the AUPRC gap. `work/yaib/check_cohort.py` now compares all 48 measurements
   with the public demo cohort (6 broken cohorts tried: 4 fail the check, a wrong unit and a half-missing column are flagged).
4. "Every patient is then tested once" (step 1b) is not exact: YAIB drops the last incomplete test batch, 177 of 9,905 stays.
**Limits of YAIB itself, the same for every model and for the paper, left unchanged:** splits are by ICU stay, not by
patient, so one patient's stays can fall in both training and test; the incomplete batches above.
**Speed:** our layer is a Python loop in plain PyTorch. On a CPU with random input it took 1.3 to 3.6 times GRU's time per
step, so no speed claim against GRU is possible; speed is compared only among our own shapes.

**Amended order.** (a) Cohort check on both cohorts. (b) Step 1b on mortality for **GRU only**; LSTM and Transformer there are
postponed. (c) Time and memory smoke for GRU on kidney injury, one fold, 2 epochs. (d) **Step 1c:** their GRU on kidney
injury with the paper's settings, 5 x 5, or fewer repetitions if the smoke projects more than 30 h (number fixed before it starts).
Rule as before: REPRODUCED if AUROC is within 1.0 of 90.7 and AUPRC within 2.5 of 69.6. Prediction: REPRODUCED.
**Kidney injury is the main task of step 2; mortality is secondary.**

### YAIB step 2: our layers against their GRU — registered 25 December, before any run of ours on MIMIC-IV

**Models:** ours [1,1], [2,1], [2,2] (2 layers, 4 heads); their GRU. Same cohort, folds, seed, stopping rule, class weights.
**Choosing width and learning rate, same budget for every model:** 8 settings each, trained on folds 0 and 1 of repetition 0,
the lowest mean **validation** loss wins; test scores are not looked at. GRU: the paper's setting plus 7 random draws from
the paper's ranges (width 32–128 log-uniform, 1–3 layers, learning rate 1e-5–3e-4 uniform). Ours: 8 random draws, width from
{32, 64, 96, 128}, same learning-rate range, dropout 0; each shape draws its own. This favours GRU slightly, since its
paper setting already came from 30 trials. If the timing shows more than 20 h of tuning on a task, every model gets 4 settings.
**Final runs:** the chosen setting, all repetitions used in step 1c. Differences are taken within a repetition (mean of its
folds), so there are at most 5 independent values.
**Questions, read in this order, on AUPRC (AUROC reported beside it):**
- **A. Does a second factor help?** YES if [2,2] beats [1,1] by at least 0.5 points on average and in every repetition. Otherwise
  NOT SHOWN: one factor is enough here as far as we can tell, and B is not read.
- **B. Does [2,1] keep it?** Only if A is YES: KEEPS if [2,1] is at most 0.5 below [2,2] on average, with its measured
  training and prediction time beside it.
- **C. Against GRU:** our shape with the lowest validation loss. BETTER if at least 0.5 above on average and in every
  repetition; COMPARABLE if at most 1.0 below; WORSE otherwise.
**Predictions:** A NOT SHOWN; C COMPARABLE. They fail if A is YES, or if C is BETTER or WORSE.
**The learned gate** is trained here only if A is YES; otherwise it has nothing to choose.
**What this can give:** a direct comparison with a published benchmark, which the guide asked for. It probably does not give
evidence for adaptive order; that rests on S₅, Boxes and the medication task.

### Review of December's Chomsky, S1 and H2 work — 25 December (asked for by Utkarsh; no new runs)

**Recomputed from the result files:** 168 runs, 177 GPU hours, plus about 12 h of Grazzi et al.'s own code. Every median, solved
count and p-value recorded for protocol v2, S1 (0.40, 0.082) and H2 (0.40) reproduces. Published table and setting (DeltaProduct,
Appendix) re-read: match our record. No verdict changes.
**Errors and weaknesses, all ours:**
1. **Modular arithmetic was described wrongly.** The task uses +, − and × (as published); 97% of length-21 strings contain ×.
   Multiplying by 0 erases information, so the transitions are not a group and the demand model does not apply. The 17 Dec
   statement "addition mod 5 is a rotation, demand about 2: dp1 below, dp2 at, dp4 two above", and the 18 and 20 Dec
   remarks that medians rise to the demand and fall above it, are **withdrawn**. S1's verdict compared shapes and stands.
   Even pairs is not a group task either: its "demand 1" was only that one factor solves it. It added ties to H2, nothing else.
2. **We reproduced the wrong configuration.** The repository file (2 layers, batch 256, no clipping, one learning rate) is not
   the paper's setting for modular arithmetic (3 layers, batch 1024, clipping, a rate sweep); read only on 17 Dec. Their code ran after ours.
3. **Two tests could not decide.** S1 (46 h) and H2 test 1 (50 h) had no pilot to show that the task separates models.
4. **Parity's gap was never explained.** Their code: 2 of 3 runs at 0.98 or above; ours on that setting: 2 of 22 (Fisher p
   0.057). Test E cleared the pipeline, and the answer position, on modular arithmetic only. Parity is not a reproduction.
5. **Seed 20** draws the same stream as the training-length check set, so that check is not independent for its 11 runs. They
   scored 0.999–1.000, as the other seeds did; no test string of lengths 40–256 is affected.
6. Models with more factors also have more parameters (dp4 39% more than dp1); not controlled.
**A likely cause of the fragile length generalisation, not tested by us:** Howe (2609.18966) shows in a one-layer Householder RNN
that the additive input term gives a shortcut that fits training lengths and fails beyond; parity at one factor goes from 0.50
to 1.00 without it. We had read this on 16 Dec and did not connect it to our runs. His model differs from ours.
**Hours:** about 93 reproducing or attributing, about 96 on S1 and H2.
**Rule added:** before any test longer than one night, a pilot must show that the task separates a model that should work from one
that should not. YAIB: LightGBM against GRU in the paper is that evidence for kidney injury.

### New related work: Pay at the Event (FLINT) — found 25 December
arXiv 2612.38664, 23 Dec 2026; its repository says ICLR 2027. **Read only in search extracts** (the page was rate-limited):
a cheap diagonal update at every token, and k gated Householder factors only at selected tokens; the gate can be learned,
with a target firing rate and no event labels; it states the rank argument and 4 factors for S₅; speed claim 1.2× over Gated
DeltaNet-2 with the gates known in advance. In the extracts the choice is all or nothing (0 or k factors).
**Bearing:** "a learned gate that spends Householder factors only where needed, without supervision" is no longer new by itself.
What may remain ours: a number of factors that varies between 1 and K, the minimum over the alphabet's group, and building
the layer at the order the gate chose. To be settled by reading the PDF before any novelty claim is written.

### Pay at the Event, read in full (Utkarsh supplied the PDF) — 25 December
Lee, Lee and Yang, arXiv 2612.38664v1, 31 pages; the PDF is headed "Published as a conference paper at ICLR 2027".
**What it has that we also have.**
- *The theory.* Appendix B.3 defines b(G) = min over faithful real representations of max over g of rank(π(g) − I), and proves
  b(S₃) = b(A₅) = 2 and b(S₅) = 4. That covers our demand model's worst case, including A₅ at 2.
- *The gate.* Learned, per token, hard with a straight-through gradient, a penalty towards a target rate, no position labels.
**What differs.**
| | FLINT | ours |
|---|---|---|
| choice per token | 0 or k factors, k fixed by hand | 1 to K, chosen by the gate |
| task regime | rare events (10% of tokens act); its learned gate fires on every token when all act | dense S₅: every token acts, costs 1 to 4 |
| reliability on S₅ | best gate 8/8 on uniform events; 1/4 to 3/4 when context decides | 13/20, 18/20 with restarts (different task) |
| knob | target rate, set to 1.2 × the true event rate on synthetic tasks | penalty γ, searched |
| per layer | reports rates; busiest layer differs by seed (layers 6, 2, 4 of 8) | first layer needs the extra factor (Boxes) |
| speed with the learned decision | full language model slower than DeltaNet (213 against 170 ms at 16 × 4096); gains shown with gates known in advance or on long sequences | layer built at the gate's shape is measured faster (16–44% less time) |
| state | input never enters the composition state additively | additive term inside the state |
**Useful to us.** (1) On WikiText a random or periodic schedule is as good as the learned one in perplexity (26.717, 26.653 against
26.705): language modelling at that size does not reward adaptive transitions; S₅ does. A language-model experiment of
ours would probably show nothing. (2) It keeps the input out of the composition state, as Howe recommends. (3) S₃ is solved
with one factor plus a signed diagonal: the diagonal can stand in for a factor. (4) Final accuracy at 4 × the training length
falls to 0.05–0.44 at a 10% event rate, so length is not solved there either.
**Verdict on novelty.** Not ours any more: "a learned gate that spends Householder factors where needed" and the worst-case
group count. Still ours as far as we know: per-layer placement and the first-layer result, building the layer at the learned
shape with measured time, and a variable count per token. Our demand model (13 September) and gate results (from 15 September) are in this
record, before that paper's arXiv date; it is to be cited as independent and close.

### Correction to the demand model (Part 3.3), and what it opens — 25 December
**Error, ours, since September.** D(g) = min over faithful ρ of rank(ρ(g) − I) was used as if every token could reach its own
minimum at once. A layer has one representation for all tokens. D(g) is a valid lower bound for each token, but it is not always
attained jointly. Checked by characters over all irreducible real representations (`work/exp_joint_demand.py`): S₃ and S₅ attain
it with the standard representation, and A₅ with the icosahedral one, so **no S₅ or A₅ result changes**. S₄ does not: the
Part 3.3 row "1, 2, 3" mixes two choices.
| S₄ | transposition | 3-cycle | double transposition | 4-cycle |
|---|---|---|---|---|
| standard | 1 | 2 | 2 | 3 |
| rotations of the cube | 2 | 2 | 2 | 2 |
**What follows.** The cheapest choice depends on **how often each token occurs**. With transpositions at share q and 4-cycles
otherwise, the average cost is 3 − 2q against 2: the standard representation is cheaper above q = 0.5, the cube below it.
The worst-case count b(S₄) = 2 cannot show this, and a gate that spends 0 or k factors cannot use it.
**Status:** algebra checked; not found in the papers read or in one search (not proof that it is new); no run.
**Proposed test, not registered (awaiting Utkarsh):** S₄, one layer, K = 3. *Pilot first* (rule of 25 December): fixed orders 2 and
3 at q = 0.1 and 0.9, to show that both learn. Then the gate at both q: it should use about 1.2 factors per token at q = 0.9
and 2.0 at q = 0.1. **Main risk:** on A₅ our gate stopped at 3 and never found the 2-factor solution, and fixed 2 was not
learned in our setup; the cube solution may fail the same way.

### YAIB: cohort, layer and timing checks on the laptop — 25 December
- **Cohorts: PASS, both.** All 48 measurements are present and close to the public demo's; same stays in all files. Creatine
  kinase (both), its MB form (mortality) and alkaline phosphatase (kidney) differ in median by 1.3–1.8 times: different patients, not
  a unit error. So an empty measurement does **not** explain step 1's AUPRC gap.
- **Our layer:** 5 checks, 4/4 broken versions caught, on the laptop.
- **Training step, random input, batch 64, RTX 4050** (`work/yaib/time_models.py`; ours is plain PyTorch, width 64):
| | GRU | [1,1] | [2,1] | [2,2] |
|---|---|---|---|---|
| mortality, 25 hours | 2.2 ms | 16.5 | 17.4 | 18.6 |
| kidney injury, 169 hours | 21.1 ms | 27.4 | 38.7 | 52.8 |
  Ours is 7.5–8.5 times slower than GRU on mortality and 1.3–2.5 times on kidney injury. At 25 hours the order hardly changes the time
  ([2,1] is 6% below [2,2], within the spread of the rounds); at 169 hours [2,1] takes 27% less. Speed can be studied on kidney injury only.
- **Decision:** step 1b (GRU, mortality, 5 × 5) may start after the kidney-injury smoke.

### YAIB: kidney-injury smoke, and a runner that can resume — 25 December

**Smoke** (their GRU, one fold, 2 epochs; scores ignored): no memory problem; 40,203 training and 10,051 validation stays;
7 min 16 s, most of it probably loading. Projection for 25 folds: roughly 6 to 20 h, depending on the epochs early stopping needs.
Under the 30 h limit, so **step 1c uses all 5 repetitions** (fixed now, before it starts).
**Two faults in `run_baselines.sh`, ours, found before the long runs:** both tasks shared one "finished" marker, so kidney
injury would have been skipped after mortality in the same log folder; and an interruption lost the whole run.
**Replaced by `work/yaib/run_cv.sh`** with `one_repetition.py`: each repetition is a separate, resumable step. On demo data the
patients are the same as in YAIB's own full run in all 25 folds; repetition 0 gives identical scores. The one difference: YAIB
seeds once per run, we seed at the start of each repetition, so starting weights differ from YAIB's in repetitions 1 to 4.
Tested: interrupted and continued, two tasks in one folder, wrong value, misspelt name, wrong repetition.
**Order:** step 1b (GRU, mortality), then step 1c (GRU, kidney injury).

### Published baseline configurations, looked up — 21 December
**Grazzi et al. (ICLR 2025), Chomsky tasks** (arXiv 2411.12537, Appendix E.1.1 and Table 5, read through a summarising
fetch): embedding and heads' dimensions 128; parity 2 layers, modular arithmetic **3 layers** with **gradient
clipping 1.0** (Transformer, Mamba, DeltaNet); **batch 1024**; 100k steps; AdamW, weight decay 0.1; cosine to 1e-6
after 10% warm-up; learning rates **{1e-2, 1e-3, 5e-4, 1e-4}**, 3 runs each, the rate chosen by the **median of the
3 runs**; samples generated fresh each step; which checkpoint is scored is **not stated**. Table 5 reports median ±
MAD and best of 3; DeltaNet [−1,1] on modular arithmetic without brackets: median 0.826. Their repository holds no copy
of this setting: `mod_arithmetic_delta_net.yaml` differs from `_2` only in `sigmoid_scale` 1.0 (DeltaNet [0,1]).
Cost, re-estimated: batch 1024 and 3 layers is about 6× the compute of protocol v2's dp1 run, about 12 h a run on the
laptop, and likely more than 6 GB (gradient accumulation would be needed); the full protocol (12 runs a model) is about
140 h for dp1 alone. The "two-run first cut" of 17 Dec is about 24 h, not 15.
**YAIB (ICLR 2024), MIMIC-IV** (arXiv 2306.05109, Section 4.1, Table 3, Appendix G–H): 5 iterations of 5-fold
cross-validation; deep models tuned by 30 iterations of Bayesian optimisation on the first folds; at most 1000 epochs,
early stopping after 10 epochs without validation gain; Adam, batch 64, weight decay 1e-6, learning rate searched in
[1e-5, 3e-4]. Chosen for MIMIC-IV: GRU mortality lr 1.43e-4, 2 layers, hidden 77; AKI 2.82e-4, 3 layers, hidden 139;
LSTM mortality 3e-4, 2, 185; AKI 3e-4, 3, 256; Transformer mortality 6.18e-5, depth 3, hidden 48, 1 head; AKI 1.22e-4,
depth 3, hidden 72, 2 heads. Results (AUROC / AUPRC × 100, mean ± sd): mortality GRU 87.6 / 42.8, LSTM 86.7 / 41.0,
Transformer 86.9 / 42.2, LightGBM 87.7 / 44.2; AKI GRU 90.7 / 69.6, LSTM 89.7 / 66.5, Transformer 89.6 / 65.6, LightGBM
83.8 / 53.3. Cohorts: mortality 52,045 stays (7.3% died); AKI 66,032 (41.7%). MIMIC-IV version stated inconsistently
(v2.2 in one table, 2.0 in another). Their GPUs: A100, A40, RTX 2080 Ti, RTX Titan; about 30–60 min a deep model run.
Implication: reproduce with their chosen hyperparameters (no re-tuning), fewer repetitions than 5 × 5 if time requires,
stated as such.
**Others' notes on these settings** (searched 21 Dec for issues, reviews and reproductions; the repository's GitHub page
could not be read: the fetch service's rate limit, twice). No third party states the learning rate Grazzi et al. finally
chose. Two independent facts: (1) **DeltaProduct (same group) used one fixed setting, no sweep**, for its Chomsky table:
3 layers, 1 head of 128, batch 1024, lr 5e-4, weight decay 0.1, clipping 1.0 for modular arithmetic, cosine to 1e-6
after 10% warm-up, 100k steps — our C.2 setting. Under it DeltaProduct reports DeltaNet [−1,1] 0.915, DP2 0.887, DP4
0.893 (best of 3). Our C.2 modular-arithmetic runs so far used only the `as_run` variant (dp1 0.117, 0.219); the
`authors` variant has never run there (our C.2 parity under `authors`: 0.166 / 0.763 / 0.831 against a published
0.982). The 12 Dec smoke put a C.2 modular-arithmetic run at 1.7 h (dp1) to 4.2 h (dp4) of training. (2) **Length
Generalization with Log-Depth Recurrent Units** (arXiv 2605.26035): Gated DeltaNet with negative eigenvalues "often
converged to strong generalization performance but then diverges after training for further steps"; they did not use
early stopping and note it "would likely have improved the results". This matches our late-training drop (dp2, dp4 on
modular arithmetic) and suggests that which checkpoint is scored matters; Grazzi et al. do not state theirs.
**Decided 21 Dec (Utkarsh questioned it): DeltaProduct's setting is not rerun on modular arithmetic.** The two dp1 runs
already made under it (`results/chomsky_mod_arith.json`: 1 head, as_run, 0.117 and 0.219) answer the question: on
parity the `authors` and `as_run` variants under this setting gave the same picture (0.166 / 0.763 / 0.831 against
0.627 / 0.775 / 0.824), so a rerun would most likely repeat a far-below-published result. Claude's proposal to rerun it
was redundant. The Chomsky reproduction is closed: reported as it stands, with the setting differences stated.

### YAIB before MultiWOZ — decision, 21 December (Utkarsh agreed)
The guide's items 3 and 4 (28 Nov) ask for our method compared directly with published results, on a well-known
labelled benchmark and on published MIMIC tasks; neither is done (Chomsky's published numbers are not reachable with the
released configuration; our MIMIC results are on tasks we built). YAIB (Yet Another ICU Benchmark, van de Water et al.,
ICLR 2024) answers both: published tasks on MIMIC-IV (mortality at 24 h, acute kidney injury, sepsis, kidney function,
length of stay), published baselines (logistic regression, LightGBM, GRU, LSTM, TCN, Transformer), released code.
So after H2 test 1, **YAIB comes before MultiWOZ**. Its support list names MIMIC-IV **v2.2**; we hold 3.1, so the plan
is to download v2.2 (same credentials) rather than adapt their pipeline. Steps, each registered before it runs:
(1) install YAIB and YAIB-cohorts in their own environment and run their demo data (no MIMIC); (2) build their cohorts
on MIMIC-IV v2.2 with their code; (3) run their GRU, LSTM and Transformer baselines unchanged and compare with their
published numbers (rule of 18 Dec: the authors' code first); (4) add DeltaNet [1,1], DeltaProduct [2,2] and [2,1] as
YAIB models in the same pipeline and compare AUROC / AUPRC and time. Clinical data stays on the laptop; Claude writes
code and reads only aggregate numbers. Also queued: Grazzi et al.'s paper setting for modular arithmetic, two runs
(about 15 h), overnight after H2, once it is checked that batch 1024 fits in 6 GB.

### H2 test 1 — smokes and launch, 20 December
Laptop self-test 20 checks, 18/18. Smokes (`results/chomsky_smoke_h2_{even,cycle}.json`): even pairs dp1 / dp2 / dp4
70.1 / 103.0 / 164.0 ms/step, peak 1.30 / 1.60 / 2.65 GB, 0.39 / 0.57 / 0.91 h a run; cycle navigation dp2 / dp3 / dp5
104.3 / 134.0 / 188.1 ms/step, peak 1.80 / 2.09 / 3.21 GB, 0.58 / 0.75 / 1.05 h a run. Budget about 52 h (parity
seeds 16–20 about 9 h, even pairs about 19 h, cycle navigation about 24 h), within the registered estimate. Launched
20 Dec afternoon as one chained job (`results/h2_test1.log`); parity appends to `results/chomsky_parity_v2.json`.

### H2 — reported secondary measures, added 20 December, before any H2 run
Not part of the decision rule. Per run, from the logged validation curves: the peak validation score, the step of the
peak, and the drop from the peak to the mean of the last four evaluations. Why: on modular arithmetic dp2 and dp4 lost
about 0.16 of their length generalisation late in training while one-factor shapes did not; whether extra factors
do this on H2's tasks bears on how H2 is read. Peak validation is an optimistic maximum over 10 evaluations a run and
is labelled so.

### S1 smokes — 18 December
- Laptop self-test (real library): 20 checks, 18/18 broken versions caught; per-layer shapes built as asked
  (dp2-1 → [2, 1], dp1-2 → [1, 2]).
- First smoke (`results/chomsky_smoke_shapes.{json,log}`): dp2-1 128.0 ms/step, dp1-2 206.0 — implausible (both above
  dp2, dp1-2 above dp4), so not used. The library reads the factor count only inside each layer, so correctness was
  not in question. Re-timed side by side (`results/chomsky_smoke_shapes2.json`): **dp1 70.0, dp2 102.3, dp2-1 89.2,
  dp1-2 90.5 ms/step**; peak 1.30 / 1.60 / 1.43 / 1.43 GB. The first numbers were timing noise (60 timed steps, likely
  kernel compilation inside the window). Lesson: a smoke timing that contradicts the work done is re-timed beside a
  known model before it is used.
- Notional, from a 60-step smoke, not a claim: a [2,1] training step costs 13% less than [2,2].
- **S1 budget:** 10 × 2.48 h + 10 × 2.52 h ≈ 50 h. Launched 18 Dec afternoon.

### Two amendments before S1 runs — 18 December (Utkarsh agreed to Claude's recommendation)
**1. Rule for every new benchmark: the authors' code first.** Where the authors' code exists (TRADE for MultiWOZ,
YAIB, others), it runs first, unchanged, on the laptop. If it lands near the published number, our pipeline must match
it; if not, the gap is recorded as the authors' configuration on this hardware, and work moves to our mechanism without
further attribution. Where no code exists, one reproduction in our pipeline is accepted as it comes. Why: in December
the authors' code ran last (step B, test E), after five rounds of tests on our own pipeline; run first, it would have
settled the question in a day. The calibration's purpose is a baseline that works well enough for comparisons to mean
something, not a match to a published number.
**2. S1 amended to 10 runs per new shape.** On modular arithmetic dp2's runs spread from 0.40 to 0.91; with 5 runs a
shape, the registered Mann–Whitney test could detect only a very large [2,1]–[1,2] difference (Boxes' 0.877 against
0.805 was detectable only because Boxes runs vary far less). Now: [2,1] and [1,2], seeds 11–20 each (about 44 h).
- Validity: each new shape fits the training lengths (in-distribution scaled ≥ 0.99) in at least 8 of 10 runs.
- **FIRST LAYER** if [2,1] exceeds [1,2] (one-sided Mann–Whitney, 10 against 10, p < 0.05); **NOT FIRST LAYER** if
  [1,2]'s median is at least [2,1]'s; otherwise **UNCLEAR**.
- **[2,1] NOT SHOWN LOWER** than [2,2] if its median is no more than 0.05 below dp2's (5 runs, seeds 11–15) and it
  exceeds dp1 (one-sided Mann–Whitney, 10 against 5, p < 0.05). Not an equivalence claim.
- Prediction and cost rules unchanged. Registered before any S1 run; the laptop self-test (real library) passed 20
  checks, 18/18 broken versions caught, including per-layer shapes built as asked.

### Modular arithmetic under protocol v2 — result, 18 December
`results/chomsky_mod_arith_v2.{json,log}`; dp4 resumed 17 Dec after test E, finished 18 Dec (5 × about 263 min,
157 ms/step). Every run fit the training lengths (in-distribution 0.999–1.000).
| model | runs (sorted, scaled at 40–256) | median | solved (≥ 0.9) | best of first 3 | published best of 3 (DeltaProduct) |
|---|---|---|---|---|---|
| dp1 | 0.347, 0.382, 0.413, 0.426, 0.485 | 0.413 | 0/5 | 0.485 | 0.915 (DeltaNet [−1,1]) |
| dp2 | 0.402, 0.591, 0.592, 0.813, 0.906 | 0.592 | 1/5 | 0.906 | 0.887 |
| dp4 | 0.346, 0.456, 0.466, 0.505, 0.529 | 0.466 | 0/5 | 0.529 | 0.893 |
| Grazzi et al.'s repository code (test E) | 0.400, 0.448 | 0.424 | 0/2 | — | median 0.826 (their paper setting) |
- **Prediction of 15 Dec failed on both parts:** dp1's best of 3 is 0.485 (< 0.815); and not every median is 0.10 or
  more below its best (dp1 0.072, dp4 0.063; dp2 0.314).
- Only dp2 reaches its published level, and only in its best run. The table is reported as "our reruns, protocol v2",
  beside their repository code, with the four differences from their paper's setting stated (17 Dec entry).
- **Observations, not tests** (nothing here was registered; for H2 and S1 to test properly):
  - Medians order dp2 (at the demand of about 2) > dp4 (two above) > dp1 (below), the shape H2 predicts. dp2 against
    dp4, post hoc: 21 of 25 pairs, one-sided Mann–Whitney p 0.048 — not a result, being chosen after seeing the data.
  - dp4's validation score peaked early in every run (0.60–0.69 between steps 10 000 and 34 000) and fell to 0.34–0.53
    by the end while training loss went to zero: longer training hurt length generalisation at four factors. Whether
    this happens less at the demand order is a mechanism question for H2 (the logged curves allow it to be checked).

### Decisions for December and January — 17 December (delegated to Claude by Utkarsh)
**Why.** December's GPU time has gone to reproducing published baselines (the Chomsky table); our own layer has not yet
run on any benchmark with published numbers, which is what the guide asked for on 28 Nov. The January summary needs
our method on such a benchmark. dp4's first run (0.529) confirms the pipeline is producing ordinary numbers.
1. **Scope:** the research direction of 16 Dec (how many factors, in which layer, what unneeded order costs); the
   gate is the tool that chooses order.
2. **GPU order, 18–31 Dec:** dp4 to its end (about 08:30, 18 Dec) → **per-layer order on modular arithmetic** (below,
   about 22 h) → **H2 test 1** (about 50 h; the parity arm reuses seeds 11–15 because test E left the reading
   unchanged) → MultiWOZ TRADE reproduction (from about 22 Dec; set-up work, no GPU, from 19 Dec).
3. **January (overnight runs):** H2 test 2 (A₅ with 12 generators; format fixed by a dated amendment in late
   December); YAIB on MIMIC-IV; H1 on group tasks after reproducing DeltaProduct's one-factor depth counts; the gate
   on modular arithmetic, registered only if the per-layer test finds FIRST LAYER; MultiWOZ encoder swap in February.
4. **Grazzi et al.'s learning-rate sweep:** no full sweep (est. 70–100 h). The table reports our reruns beside their
   repository code's two runs, with the four setting differences stated. The two-run first cut runs in January only if
   a night is free.
5. **Deferred, not this year unless time remains:** brackets dp4 (needs a memory amendment), catbAbI, the SQuAD-based
   update chains.

### Per-layer order on modular arithmetic (test S1) — registered 17 December
**Question.** Does the Boxes pattern (the extra factor belongs in the first layer) hold on a benchmark with published
numbers, and does [2,1] keep [2,2]'s accuracy?
**Runs.** Shapes [2,1] (`dp2-1`) and [1,2] (`dp1-2`), seeds 11–15, protocol v2 exactly as dp1/dp2 (setting
`grazzi_repo_mod`, `--answer grazzi`, `--pad_to 256`, `--backward_in_autocast`, `authors`), to
`results/chomsky_mod_arith_shapes.json`. Compared with the protocol v2 runs already made at the same seeds: [1,1] = dp1
(median 0.413) and [2,2] = dp2 (median 0.592). Code: `work/exp_chomsky.py` builds per-layer shapes by rebuilding the
blocks whose order differs (uniform models are built exactly as before); self-test here 20 checks, 18/18 broken
versions caught (new `shape_ignored`).
**Score.** Test scaled accuracy at lengths 40–256 (8,192 examples), final model; in-distribution reported.
**Decision rule.**
- Valid only if every shape fits the training lengths (in-distribution scaled ≥ 0.99) in at least 4 of 5 runs;
  otherwise attribute first.
- **FIRST LAYER** if [2,1] exceeds [1,2] (one-sided Mann–Whitney, 5 against 5, p < 0.05); **NOT FIRST LAYER** if
  [1,2]'s median is at least [2,1]'s; otherwise **UNCLEAR**.
- **[2,1] NOT SHOWN LOWER** than [2,2] if its median is no more than 0.05 below dp2's and it exceeds dp1 (one-sided
  Mann–Whitney p < 0.05). With 5 runs this is not an equivalence claim, and it is not stated as one.
- Cost: training ms/step is read from the run logs (same GPU, runs in sequence) and reported against dp2; no speed
  claim until an inference timing of the saved models (batch 256 and 1) is registered and run.
**Prediction** (moderately held, from Boxes; MIMIC agreed in direction): FIRST LAYER, and [2,1] NOT SHOWN LOWER.
Fails as stated in the rule.
**Budget.** About 22 h (between dp1's 1.8 h and dp2's 2.7 h a run), after a smoke.

### Research direction and prior work — decision, 16 December
Utkarsh asked whether the project is worth doing and how it can grow beyond per-layer order; the baselines the guide
asked for stay. Claude read the closest prior work (through a summarising fetch tool, key sentences quoted; the decisive
passages are to be checked in the PDFs before anything is written for submission). Direction document:
https://claude.ai/artifact/JeHtxCCuKQwNYpt5PGDiTG. What the reading settles:
- **Demand model, partly known.** rank(ρ(g) − I) reflections per representation is classical (Cartan–Dieudonné);
  Howe (arXiv 2609.18966, Jul 2026) states n_h ≥ max rank(I − P_g) "in whatever faithful representation the model
  realizes" and checks that S₅'s bound holds in every faithful representation; DeltaProduct (§5.2) explains S₄ and A₅
  at n_h = 2 by "their isomorphism to subgroups of SO(3)". Ours: the minimum over faithful representations of the group
  the *alphabet* generates, so one cheap token can raise every other token's cost. A supporting section, not a core.
- **Depth for factors, known.** DeltaProduct: S_n in one layer with n−1 factors, three layers with n_h > 1, four with
  n_h = 1 (a lookup table of size 2m·(n!)^2m over the last 2m tokens); dihedral groups in two one-factor layers. Measured
  with n_h = 1: fitting took 3 layers for S₃, 6 for S₄, 3 for A₅; S₅ failed at 10; depth "degrades length-extrapolation".
  Depth ↔ solvability is proved for diagonal layers (Shakerinava et al., ICLR 2026, arXiv 2603.01959; Shikder et al.,
  arXiv 2611.17162). **The draft hypothesis "depth replaces factors only for solvable groups" is withdrawn**: S₄
  (solvable) needed more one-factor layers than A₅.
- **Open, and now central: the cost of order beyond the demand.** No paper read tests it; Howe reports medians above
  the minimum. Terzić et al. (PD-SSM, NeurIPS 2025, arXiv 2509.22284, Table 3): one-layer Gated DeltaProduct [−1,1]
  with n_h = 4 falls as A₅ is generated by more random generators (97.9 / 92.5 / 91.8 / 60.5 at 2 / 6 / 8 / 12) and S₅
  (88.7 / 57.4 / 1.23 at 4 / 8 / 32); two layers do not recover it. A₅'s demand is 2, so n_h = 4 is two above it.
- **Placement stays open** (no work found on which layer should carry the extra factors); our Boxes result is the
  evidence. Revised H1: the extra factors belong in the first layer. Registered later, after DeltaProduct's one-factor
  depth counts are reproduced (our four-layer A₅ 0/10 conflicts with their A₅ fitting at three layers).
- Literature review updated with Terzić, Shakerinava, Howe and Shikder.

### Cost of order beyond the demand (H2) — registered 16 December (chosen by Utkarsh)
**Hypothesis H2.** Householder factors beyond a task's demand d lower the fraction of runs that generalise in length,
although the models fit the training lengths. Corollary, tested only if H2 holds: the gate at d + 3 generalises more
often than fixed d + 3.

**Test 1 — Chomsky tasks.** Protocol v2 machinery (Grazzi et al.'s repository hyperparameters, 2 layers × 4 heads of
32, batch 256, lr 1e-3, weight decay 0, padded to 256, backward in autocast, `authors` variant), with the reading
convention that test E's rule leaves in force.
| task | demand d | models | runs |
|---|---|---|---|
| parity | 1 (one reflection) | dp1, dp2, dp4 | 10 each |
| even pairs | 1 (DeltaNet solves it) | dp1, dp2, dp4 | 10 each |
| cycle navigation (Z₅) | 2 (a rotation of the plane) | dp2, dp3, dp5 | 10 each |
- The demand is the one-layer value; a two-layer model may need less. The comparison is d against d + 3 within a task,
  so the conventions cannot favour either arm.
- Parity reuses protocol v2's seeds 11–15 for dp1, dp2, dp4 and adds seeds 16–20, **only if test E leaves the reading
  unchanged**; if test E amends the reading, all three parity rows rerun with seeds 11–20.
- Even pairs and cycle navigation have no published configuration in Grazzi et al.'s repository; they run at the parity
  setting, labelled as such. Code needed first (Claude): the setting and the answer convention extended to these two
  tasks and to dp5, with self-test checks and broken versions; then a smoke.
- Score: solved = scaled test accuracy ≥ 0.9 at lengths 40–256 (8,192 examples), as for the Chomsky table.

**Test 2 — A₅ with 12 generators** (against Terzić et al.'s unexplained fall). Step a: reproduce their one-layer
n_h = 4 result in their format; **REPRODUCED** if the best of 5 runs is within 10 points of their 60.5 (their number
is the best of a learning-rate grid). The format, generator draw, state size and learning-rate grid are fixed in a
dated amendment after reading their Section 4.2, Appendix D.1 and code, before any run. If not reproduced: stop and
attribute, as for the Chomsky table. Step b: n_h = 2 against n_h = 4 (n_h = 3 reported), 10 runs each.

**Decision rule.**
- A task whose demand-order model fails to fit the training lengths (in-distribution scaled < 0.99) in more than 2 of
  10 runs is a failed baseline: excluded from the pooled test, reported, and attributed before any reading.
- Test 1: **H2 HOLDS** if, pooled over the valid tasks, d solves in more runs than d + 3 with one-sided Fisher p < 0.05,
  and d solves at least as often as d + 3 on every valid task. **H2 FAILS** if d + 3 solves at least as often as d,
  pooled. Otherwise **UNCLEAR** (10 more runs per cell on the task with the widest interval, registered then).
  d + 1 is reported, not tested.
- Test 2 (only if REPRODUCED): **H2-A₅ HOLDS** if n_h = 2's final validation accuracy exceeds n_h = 4's (one-sided
  Mann–Whitney p < 0.05, 10 against 10); **FAILS** if n_h = 4's median is at least n_h = 2's.
- Reported throughout: k/n with Wilson 95% intervals and sorted lists; runs are not seeds (bf16 kernels are
  non-deterministic).

**Prediction** (weakly held, from the parity lead): H2 HOLDS on test 1, and n_h = 2 beats n_h = 4 on A₅ with 12
generators. Fails as stated in the rule.

**What follows.** H2 HOLDS → the gate at d + 3 against fixed d + 3 (registered then), and a probe of which part of the
update the extra factors use. H2 FAILS → the direction rests on placement (H1) and Part 3; recorded as a result, not
re-run under another rule.

**Budget.** About 50 GPU hours for test 1 at the v2 smoke's speeds (parity rows about 9 h if reused, 19 h if rerun; even
pairs about 19 h; cycle navigation about 24 h); test 2 is set by its smoke. January overnight runs, after test E and the
modular-arithmetic table, before MultiWOZ's encoder swap if the two compete for the GPU.

### Documents reorganised — 12 December
The record had outgrown its role as the place to read the current state. From today: `STATUS.md` holds the current
state only (rewritten in place); `OPEN_WORK.md` was rewritten as the live queue only, and its history from 3 October
to 12 December moved unchanged to `archive/OPEN_WORK_history_to_2026-12-12.md`; this file stays append-only, with a
note at the top; `PROGRESS_REPORT.md` (15 Sept), `HANDOFF.md` (13 Sept), `AUDIT.md` (13 Sept) and the audit of
11 November move to `archive/`. `GLOSSARY.md` was corrected where it still described the gate as untrained and the
faster path as unbuilt, and extended with the terms used since October. No result, rule or registration changed.
STATUS.md was checked against the result files: the headline numbers for Boxes (timing, grid, depth, placement, switch-off),
Synthea, MIMIC (re-score, gate, swap, timing), the clinical benchmark (sweep, LSTM rerun, timing), the γ checks and the S₅
kernel timing were found in their summary or JSON files; the S₅ gate counts (13/20, 18/20) and the A₅ statements were
taken from this file's own entries.

### Review of the September to November claims — 26 December (asked for by Utkarsh; no new runs)

**Method.** The main numbers were recomputed from the result files: S₅ gate and timing, Boxes grid, depth, placement and timing, the
MIMIC medication sweep, swap and timing, the clinical benchmark sweep and timing. **All of them reproduce.** What was wrong is how some
were described, and the theory.
**1. Boxes numbers are from the official test file, not validation.** `boxes_lib.py` builds its evaluation sets from `test-t5.jsonl`
(500 examples per group during training, up to 2,000 at the end). Every Boxes "late E" was read there, at every evaluation. STATUS said "no test split
has been read on Boxes depth: every number above is validation". **That was false.** γ was chosen on the dev file, and the grid,
depth and placement runs stored dev scores for the same evaluations. The verdicts re-read on dev:
| | test file (as reported) | dev file |
|---|---|---|
| [2,1] / [1,2] | 0.877 / 0.805 | 0.869 / 0.797 |
| [3,1] / [1,3] | 0.863 / 0.744 | 0.863 / 0.700 |
| [3,2] / [2,3] | 0.892 / 0.889 | 0.890 / 0.886 |
| pooled, one-sided p | 0.001 | 0.003 |
| [2,2,2,2] / [1,1,1,1] | 0.890 / 0.753 | 0.881 / 0.733 |
| [2,1,1,1] / [1,2,1,1] / [1,1,2,1] / [1,1,1,2] | 0.881 / 0.785 / 0.772 / 0.764 | 0.877 / 0.793 / 0.755 / 0.744 |
| gate, four layers | 0.896 | 0.894 |
FIRST LAYER, FIRST LAYER ONLY and order at depth hold on dev as well. The two-layer sweep of fixed 1 / 2 / 3 stored no dev scores.
In a paper: dev for every choice, test once at the end; Boxes needs new runs or an open statement that the test file was watched.
**2. The first-layer comparison reused the runs that suggested it.** The [2,1] runs in the grid came from the gate study. With runs made
only for the grid: [3,1] against [1,3] two-sided p 0.008; [2,1] at the narrower width against [1,2] 0.854 to 0.805, p 0.22; both pairs
pooled p 0.003. At four layers all runs were new: [2,1,1,1] against the three other placements pooled, p 0.0003. So the claim stands, and
**four layers is its real evidence**, on one data set.
**3. Mann–Whitney p values are one-sided and STATUS did not say so.** Two-sided: MIMIC two factors against one 0.095 (reported 0.048);
[1,1,1,1] against [2,2,2,2] on Boxes 0.15 (0.075); [2,1,1,1] against [1,1,1,1] 0.056. "The second factor helps on MIMIC" becomes
"**probably helps**": five runs each, and one of the five one-factor runs failed.
**4. The demand model is wrong a second time** (next entry). No measured S₅ result changes.
**5. Three factors on S₅, open since September (Part 6.1).** Part 6.1 says three factors "provably cannot" do a 5-cycle, yet they
reached token 0.97 and sequence 0.66–0.71 at 10% 5-cycles. The argument missed our short convolution: the factors at a token can depend
on the three tokens before it, so a 5-cycle can be finished one token late, while the readout supplies the missing factor. Built
exactly (`work/exp_cover_demand.py`): with three factors 87% of 128-token sequences can be tracked without error, 0% without
lateness. It also fits the errors seen (median length 1 token, then recovery). **Hypothesis, not tested:** three factors should
collapse when the convolution is removed, while four should not. About 2.5 h of GPU; optional.
**What stands, in one place.** S₅: 13/20, 18/20 with restarts, prediction 0.70–0.77 of the best fixed-4 time at ≥ 16k tokens. Boxes:
only the first layer needs the second factor; the layer built that way takes 10–44% less time. MIMIC medication and the clinical
benchmark: [2,1] is faster than [2,2]; no clear gain from order on the benchmark. Boxes is trained on 0–2 operations and scored on 3 or more,
our protocol, so none of these tasks compares with a published number. YAIB is the first that will.

### Second correction to the demand model; the S₄ test is dropped — 26 December
**Decision.** Utkarsh agreed to the S₄ test if it was still recommended after the reasoning. **It is not:** the reasoning shows its prediction is
wrong. The "token-frequency effect" of 25 December is **withdrawn** as a possible contribution. No GPU time was spent.
**Error, ours.** The demand model asked for matrices that represent the group G. The layer only needs its state to *determine* the
group element, because the readout is non-linear. The matrices may generate a larger group that maps onto G (a cover), and track something extra.
**S₄.** Keep the standard matrix for a swap (1 factor), and use minus the standard matrix for a 4-cycle. Its eigenvalues become 1, i, −i, so it costs
2, not 3. The state then visits 48 points instead of 24, and each still tells the group element. So swaps cost 1 and 4-cycles 2 **at the same
time, at every token frequency**; nothing switches at q = 0.5. The gate should have used 1.1 factors at q = 0.9 and 1.9 at q = 0.1, not the 1.2 and 2.0 proposed.
| | swap | double swap | 3-cycle | 4-cycle |
|---|---|---|---|---|
| S₄, standard representation | 1 | 2 | 2 | 3 |
| S₄, cover of 48 elements | 1 | 1 | 2 | 2 |
**What this means for D(g).** min over faithful ρ of rank(ρ(g) − I) is **not a lower bound** in general. In A₅ a double swap costs 2 in every
faithful representation, but 1 in the cover of 120 elements (the reflections of the icosahedron). What holds for exact tracking by finite groups: a token
whose repetition has a period above 2 needs at least 2 factors, any other at least 1.
**S₅.** Among representations of S₅ the 5-cycle's 4 is proved. That no cover does better when swaps are present is **not proved**; we know of none, and the
gate and the fixed-order runs agree with 4. "A swap in the alphabet doubles a 5-cycle's cost" keeps its measured support, not a full proof.
**Checked** exactly on random words of 200 tokens (`work/exp_cover_demand.py`; 6 checks, 3 broken versions rejected). Not searched whether the
cover argument is known; no claim of novelty.
**H2 test 2 is dropped with nothing in its place.** January's nights go to YAIB, then MultiWOZ.

### YAIB step 2: one amendment, and the tuning runner — 26 December, before any run of ours on MIMIC-IV
**Amendment.** As registered, each of our three shapes drew its own 8 settings. Question A compares shapes, so a lucky draw for one of
them would look like an effect of order. **Now [1,1], [2,1] and [2,2] try the same 8 settings**, with each width used twice (once within the first
four). GRU keeps the paper's setting plus 7 draws. Everything else is as registered.
**Runner:** `work/yaib/tune.py`. Folds 0 and 1 of repetition 0, lowest mean validation loss; YAIB's final evaluation is pointed at the
validation split, so no test patient is scored. Settings are fixed in the code and checked in every fold; a finished trial is not repeated;
4 trials are the first 4 of the 8. Tested on demo data: repeat, interruption, misspelt name, wrong value, setting added behind our back, test
split, changed settings on resume, a loss that is not a number, wrong cohort.
**Order of use:** kidney-injury smoke of the largest settings (memory on 6 GB), then the number of trials by the 20 h rule, then the runs.

### YAIB step 1b, result — 26 December: REPRODUCED (prediction held); kidney injury interrupted

**Their GRU on mortality, code unchanged, 5 × 5 folds** (25 December, 2 h 54 min; settings confirmed in all 25 folds):
| | ours | published | gap | band |
|---|---|---|---|---|
| AUROC | **87.34** | 87.6 | −0.26 | 1.0 |
| AUPRC | **41.93** | 42.8 | −0.87 | 2.5 |
By repetition, sorted: AUROC 86.80, 87.27, 87.40, 87.55, 87.68; AUPRC 39.25, 41.89, 42.25, 42.86, 43.38. **REPRODUCED** on both. The
prediction (AUPRC near 41, below the published value) held. This is the first published number we reproduce under its registered rule
on a public benchmark; the cohort is still v2.2, about 5% smaller than theirs.
**Step 1's miss was mostly the choice of test patients.** Repetition 0, the only one run then, is the lowest of the five. Between
repetitions AUPRC varies by 1.60 (sd; the simulation gave about 1.8), within one by 0.3 to 0.8. Step 1's verdict stays as registered.
**For step 2:** the difference between repetitions is larger than the 0.5 points we look for, so only differences within a repetition mean anything.

**Step 1c (GRU, kidney injury):** repetition 0 finished in 1 h 52 min (scores not read yet); repetition 1 stopped with
`CUDA error: unknown error`, the WSL fault seen several times since October. Finished repetitions are kept; the same command continues.

**Number of settings for tuning, by the 20 h rule: 4 for every model on kidney injury.** One GRU fold takes 21 min. With the measured time per
step of our shapes (width 64) and the same number of epochs, 8 settings need about 37 h and 4 need about 19 h. An estimate; lower learning
rates may need more epochs.
**Order of the final runs, fixed now (changes no question or rule):** about 11 h for [1,1], 16 h for [2,1] and 22 h for [2,2]. [1,1] and [2,2]
run first and answer question A. [2,1] runs only if A is YES, or if it has the lowest validation loss and is therefore needed for question C.

### Why Grazzi et al.'s results did not reproduce: review of both code bases — 26 December (asked for by Utkarsh; no GPU)

**Their DeltaNet runs and ours were compared line by line** (their commit 68f8e5f, model, trainer, schedule, data, scoring), and 12 of our saved parity
models were opened. Our layer was rebuilt in plain float32; on the 8 models scored so far it agrees with the logged GPU scores within 0.03.

**The comparison with YAIB was not like for like.** YAIB was reproduced with *its authors' code* at *the paper's own settings*. On Grazzi et al.:
| | their code here | published | our code, same setting |
|---|---|---|---|
| parity, one factor | 0.788 / 0.984 / 0.985 | median 0.999 | 28 runs in all variants, 3 at 0.98 or above |
| modular arithmetic, one factor | 0.400 / 0.448 | median 0.826 | 0.347 to 0.485 |
So on parity their result is close to reproduced **with their code**. What is missing is ours. On modular arithmetic their code misses it too.

**Mistakes, all ours:**
1. **Modular arithmetic: wrong setting.** The repository's file is not the paper's setting (2 layers for 3, batch 256 for 1024, no clipping, one learning
   rate for a sweep of four). Known since 17 December; it is the most likely cause, not tested, and the full sweep costs about 140 h.
2. **Parity: the answer was read one token too late, and never retested.** Their data read the answer at the last bit; ours adds one more token and reads
   there. Found on 16 December, but the corrected reading (`--answer at_last`) ran only on modular arithmetic, where every version scores about 0.4 and could show
   nothing. Every parity number (steps A, C, D, protocol v2, the parity part of H2) has the extra token. Of the differences found it is the only one that is neither
   tested nor trivial. **Not shown to be the cause.** Their 2 of 3 runs at 0.98 or above against our 3 of 28: Fisher one-sided p 0.06.
3. **New: our per-layer shapes started from the wrong weights (test S1).** For [2,1] and [1,2] the second layer was rebuilt and re-initialised: its
   convolution weights started at 0.02 instead of 0.29, about 15 times too small. Uniform models are not affected, so parity, protocol v2 and H2
   are not. S1's verdict between [2,1] and [1,2] stays UNCLEAR (both had the fault); **its comparisons with one and two factors
   are withdrawn**, and S1 is not evidence about the standard layer. Fixed, with a self-test. Boxes, MIMIC and the clinical benchmark build their layers with other code.
4. **The 13 December statement** "weight initialisation is the same (normal 0.02 for linear and convolution weights)" had the values wrong. Measured: both
   libraries start projections at 0.016 and convolutions at 0.29. The same in both, so not a cause.
**Checked and not a cause:** their model wrapper (returns the logits only), schedule, weight decay, loss, lengths, labels, starting weights, precision.
**Still unexplained:** modular arithmetic at DeltaProduct's own setting (ours 0.117, 0.219; published best 0.915), run with an output gate and the extra token.

**Why parity varies so much from run to run.** On this setting every model opened is right on at least 98.8% of 80-token strings and gets worse with length
(one model: 1.00 at 80, 0.92 at 160, 0.68 at 255). The training loss is 0 on 39 bits, so nothing in training punishes a slow drift. Runs differ in how much they drift. This explains the spread, not the gap to their code.

### Parity with the answer read where Grazzi et al. read it — registered 26 December, optional, after the YAIB kidney-injury run
**Run:** our one-factor model, protocol v2, only the reading changed (`--answer at_last`), seeds 11–20, the same training strings as protocol v2. 10 runs, about 4 h.
**Reference:** the same ten seeds with the extra token: 0 of 10 at 0.98 or above (median 0.871).
**Rule**, by runs at 0.98 or above: **ANSWER POSITION** if 5 or more of 10 (Fisher one-sided p 0.016 at 5); **NOT THE ANSWER POSITION** if 2 or fewer; UNCLEAR at 3 or 4.
If the true rate is their 2 in 3, 5 or more happens 92% of the time.
**Then:** ANSWER POSITION: parity for one to four factors is rerun with the right reading and shown beside the published numbers. Otherwise the search stops for good.
**Prediction**, weakly held: NOT THE ANSWER POSITION; one extra token should not matter much. It fails at 3 or more.

### YAIB step 1c, result — 26 December: AUROC reproduced, AUPRC above the band (NOT REPRODUCED by the rule); cause found in part

**Their GRU on kidney injury, code unchanged, 5 × 5 folds**, settings confirmed in all 25 (two CUDA faults of WSL on the way; repetitions resumed):
| | ours | published | gap | band |
|---|---|---|---|---|
| AUROC | **91.15** | 90.7 | +0.45 | 1.0, inside |
| AUPRC | **72.75** | 69.6 | **+3.15** | 2.5, **outside, above** |
By repetition, sorted: AUROC 91.07, 91.11, 91.14, 91.20, 91.23; AUPRC 72.55, 72.67, 72.71, 72.86, 72.94. **Verdict by the registered rule: NOT REPRODUCED**
(AUPRC). **The prediction (REPRODUCED) failed.** The rule had not foreseen a score that is too high.
**Cause, read in YAIB's history, not tested by a run:** until commit 0241c28 (28 October 2026) YAIB scored the model of the *last* epoch, which early stopping leaves
about 10 epochs past the best one. The code from the paper's time (January 2024) does this. Our version scores the best epoch. In our 25 folds validation
AUPRC is 1.49 lower at the last epoch than at the best (0.70 on mortality). That accounts for about half of the 3.15; the rest, about 1.7, would lie inside the
band and is unexplained (cohort v2.2 against v2.0, other fixes since). Nothing further is tried, as registered.
**Consequences.** (1) The published numbers come from a scoring bug that has since been fixed, so they are too low for sequence models. **Our layers are compared
with our own GRU rerun, 72.75, never with 69.6**; a score of 71 would beat the paper and still be worse than their model. (2) Repetitions differ by only 0.15 here (1.60 on
mortality), so the 0.5-point threshold of step 2 can be resolved on this task. (3) Step 1b stays REPRODUCED; allowing for the same bug its AUPRC gap would be about −1.6, still inside.

**Step 2, made precise before any run of ours:** "in every repetition" means above zero in each one, together with at least 0.5 on average.
**New script:** `work/yaib/final.py`: runs the settings tuning chose on all 25 folds, resumable, settings checked in every fold; `--score` prints questions A, B and C by the
registered rule. If tuning keeps the paper's setting for GRU, the 25 folds above are its final runs. Tuning and final runs now restart by themselves after
`CUDA error: unknown error` (up to 5 attempts); any other error stops them. Tested on demo data: rules A, B and C on made-up scores, missing repetition, wrong setting,
retry, other error not retried; scores agree with `read_run.py`.

### Is the high kidney-injury score a bug? Leakage and scoring checks — 26 December (asked for by Utkarsh)

**No fault found.** Checked on YAIB's public demo data and on two synthetic cohorts, CPU, the same YAIB version:
| check | result |
|---|---|
| a stay in more than one of training, validation, test | 0 of 25 folds |
| test patients' values changed wildly: does any training input change? | no (0.0); control: changing training values does change test inputs |
| only hours after 10 changed: do the inputs of hours 1–10 change? | no (0.0) |
| GRU's output when only later hours change | no change (0.0) |
| labels given to the scorer against the cohort file, padding left out | identical |
| whole pipeline on pure noise (1,500 stays, 10.5% positive hours) | AUROC 0.519 and 0.501, AUPRC 0.109 and 0.099: chance, so nothing leaks |
| control: label hidden in one feature | AUROC 0.995 and 0.996: a leak would show |
| our own scoring of the saved model (scikit-learn) against YAIB's | equal to 4 decimals in 4 folds |
| the scored checkpoint | the epoch with the lowest validation loss |
**What it does not cover:** the real cohort files (their content passed `check_cohort.py` on 25 December). **Known and shared with the paper:** splits are by stay, so one patient's
stays can fall in both training and test; hours up to 6 h after the onset are scored, which makes the task easier than pure prediction.
**So the score is accepted as our baseline.** The verdict of step 1c by the registered rule does not change. Script: `work/yaib/check_leakage.py` (first five rows).

### YAIB step 2, smoke of the largest settings on kidney injury — 26 December: passed
One fold, 2 epochs, the widest setting of each model: GRU 10.1 min, [1,1] 11.4, [2,1] 11.1, [2,2] 10.5. All four ran and none slowed down, so none
appears to spill out of the 6 GB. Most of the time is loading (about 9 min), so the order of the four times says nothing about the models' speed.
**4 settings per model confirmed:** with the epoch counts of GRU's full runs, 4 settings need about 17 h and 8 about 33 h, over the 20 h limit. Estimate.

### YAIB step 2: tuning paused after 6 of 16 trials; our layer is well behind GRU — 27 December
**Validation loss so far, kidney injury** (2 folds each, lower is better; files in `results/yaib_tune_aki/`, no test score seen):
| trial | GRU | [1,1] | [2,1] | [2,2] |
|---|---|---|---|---|
| 0 | **0.3718** (width 139, lr 2.8e-4) | 0.4336 (width 128, lr 2.4e-4) | 0.4447 | 0.4546 |
| 1 | 0.3992 (width 110, lr 3.6e-5) | 0.4307 (width 32, lr 8.0e-5) | not run | not run |
In trial 0 more factors go with a higher loss: one setting, two folds, no conclusion. Ours reaches its best epoch at 4–7 at width 128, GRU at 17–18. **As it stands, question C is
heading for WORSE.**
**Is it our fault? Checked on the CPU** with an imitation of the task (creatinine and urine rules, sparse values carried forward, 2,500 stays, one seed each, so
indications only). The gap appears there too: GRU 0.333, ours 0.377. Not the cause: outliers (gap also without them), clipping the inputs, giving the hour as an input, the final norm.
A forget gate gave little (0.372). **Dropout 0.3 closed about half of the gap (0.352).** I had fixed dropout at 0 for our layer when step 2 was registered, without testing
it: **an error of design, ours**. The rest of the gap may be a true weakness of the layer on this kind of data. The rule of 25 December (a pilot before anything longer than one night) was not
applied to step 2 either; it would have shown this.
**Pilot, registered now:** `work/yaib/pilot_dropout.py`, real data, fold 0, [1,1], the setting of trial 0 with dropout 0.3 instead of 0. Reference: 0.4306 (dropout 0, same
fold), GRU 0.3700. **DROPOUT HELPS** if the loss is 0.4206 or lower: our layers' tuning starts again with dropout among the settings drawn, still 4 trials per model and shared by the three shapes;
GRU's finished trials stay. Otherwise tuning continues as registered. **Prediction:** it helps, and our layer stays behind GRU.
**Times:** trials took 46 to 138 min, so the earlier estimates (17 h of tuning, 28 h of final runs) were too low. New ones after the pilot.

### Dropout pilot on the real data, result — 27 December: DROPOUT HELPS (prediction held); tuning of our layer starts again
**[1,1], fold 0, dropout 0.3: validation loss 0.3969** (best epoch 22 of 32, 34.6 min; `results/yaib_pilot_dropout.json`) against 0.4306 without dropout and GRU's 0.3700
on the same fold. Registered bar 0.4206, passed. About 56% of the gap to GRU is closed; 0.027 remains. One fold, one run.
**So part of our layer's weakness was our own choice of no dropout.** The trials without dropout are not used to judge our layer.
**Tuning restarted, settings fixed now:** widths and learning rates stay as first drawn; dropout is added: 0.3 in trial 0 (the pilot's setting), then 0.1, 0.2 and 0.4 in trials
1 to 3, in drawn order. The three shapes share the settings, 4 trials each. GRU keeps its settings and its two finished trials; YAIB's GRU has no dropout option, as in the paper.
**To be stated with any result:** our layer had help GRU did not have: one pilot, and a design change made after seeing validation losses. No test score has been seen.
**Rules A, B and C are unchanged. Prediction for C is now WORSE** (it was COMPARABLE): the remaining gap is larger than tuning is likely to close.
**Time:** 14 trials, about 20 to 30 h; above the 20 h limit, but 4 settings is already the minimum. Final runs of [1,1] and [2,2]: about 35 h at the pilot's pace.
**Files:** `tune.py` and `final.py` updated (separate folders `...-dropout` for the new trials; every finished trial and the final scores are copied to `results/`, settings and scores only).

### YAIB step 2: a retry now continues instead of starting again — 28 December (runner only; settings and rules unchanged)

**State at 14:23 IST:** 4 of the 14 trials finished in 14.0 h; mean validation loss of two folds (lower is better):

| Trial | Setting | [1,1] | [2,1] | [2,2] | without dropout |
|---|---|---|---|---|---|
| 0 | width 128, dropout 0.3, lr 2.38e-4 | 0.3996 | 0.4057 | 0.4022 | 0.4336 / 0.4447 / 0.4546 |
| 1 | width 32, dropout 0.1, lr 8.03e-5 | **0.3873** | running | next | 0.4307 / not run / not run |

GRU, the paper's setting: 0.3718. Dropout helped in all four trials. Our best is 0.0155 behind GRU (0.0589 before dropout).
Nothing is decided: the registered questions are read on test AUPRC after the final runs. No test score has been seen.

**Problem.** Five `CUDA error: unknown error` in 14 h, about one in 3 h. Each retry started both folds from the first epoch. From the time per
epoch of the runs without dropout, about 6 of the 14 h were lost (an estimate). Trial 1 needs about 6 to 7 h for [2,1] and [2,2]; at that
rate of faults five attempts would more likely fail than succeed, and the runner would stop. This was a weakness of our runner, known since 26 December
(faults in the kidney-injury runs), and not dealt with then.

**Change.** New `work/yaib/continue_repetition.py`, used by `tune.py` and `final.py`: the newest run in the log folder is picked up, finished
folds are kept, an unfinished fold goes on from the last complete epoch with its optimizer and early-stopping state. Attempts 5 → 20. `read_fold` joins the
loss records of several attempts. `one_repetition.py` is unchanged (`run_cv.sh` uses it, and so did the job running at the time). A laptop
shutdown or Ctrl-C is continued in the same way. After an interruption only the order of the examples and the dropout draws differ from an uninterrupted run.

**Tests (demo data, CPU).** With shuffling switched off, five fault patterns (up to 8 faults, in training, before the first checkpoint, and in scoring)
gave the same losses, best epochs, numbers of epochs and scores as the uninterrupted run. Three faults of my first versions were found this way: YAIB's
`last.ckpt` is written only at a new best epoch; the state was saved before early stopping had counted the epoch; the learning rate was missing from
the settings record. Also passed: a run started with the old scripts, stopped by Ctrl-C or killed, and continued with the new ones; a damaged
checkpoint (the fold starts again); GRU; `final.py` with three faults in five folds. Not tested on the GPU.

**Note for the record:** `minutes` of a trial counts from the last start of `tune.py`.

**Time left:** 10 trials, about 25 to 30 h of running. **Final runs may take much longer than the 35 h planned:** that figure is for trial 0's setting (about 30
epochs a fold). If trial 1's setting wins (about 110 epochs a fold), 25 folds of [1,1] and [2,2] would take about 4 to 5 days. To be decided, with a dated
amendment, before the final runs start.

### SCONE chosen as the next benchmark; first runs; where the promises stand — 28 December

**Decision (Utkarsh, 28 Dec):** SCONE (Long et al., ACL 2016) comes after YAIB and before MultiWOZ. It is objective 6 of the September report
(planned there for March) and had dropped out of our plan. Aim: a second dataset, not designed by us, for the first-layer result, and the learned gate on a benchmark with
published scores. Data: github.com/lil-lab/scone, CC BY-SA 4.0. Training / dev / test examples: Alchemy 3,657 / 245 / 899, Scene 3,352 / 198 / 1,035, Tangrams 4,189 / 199 / 800.
Published test scores after five instructions (Alchemy / Scene / Tangrams): Guu 2017 52.9 / 46.2 / 37.1; Suhr and Artzi 2018 62.7 / 62.0 / 62.4;
Fried 2018 72.0 / 72.7 / 69.6; FlowQA 76.4 / 74.5 / 72.3 (tables of Suhr and Artzi and of FlowQA, read through a page summary; to be checked against the PDFs before use).

**A limit on the comparison.** The published systems are given the current world at every step. Our model gets only the first world and the
instructions and must carry the state itself. The nearest published row is Suhr and Artzi's ablation without the current state, on dev: 62.9 / 54.0 / 60.8.

**Code.** `work/exp_scone.py` (self-test 26 checks; no deliberately broken versions yet, needed before registration). 7% of the training examples choose the epoch; dev is scored once per run; the
test file is refused without `--final`. `blind` is a control that sees only the first world and the current instruction. `--relabel` renames
the five Tangrams shapes at random in every training example (the text almost never names a shape, so the example stays right).

**First runs: exploratory, one run each, Tangrams, 30 epochs, CPU of the workspace, not registered.** Dev, whole world right after 1 / 5 instructions, %:

| | [1,1] | [2,2] | LSTM |
|---|---|---|---|
| without relabelling | 89.4 / 4.0 | not run | 82.4 / 5.0 |
| with relabelling | 94.0 / 4.0 | 95.0 / 11.1 | 96.0 / 19.1 |

One instruction is learned; five are not, far below the published range. Relabelling helps the LSTM, and the LSTM is ahead of our layer. [2,2] above [1,1] is 22
against 8 of 199 examples in one run each: a hint, not a result. **SCONE has not passed our own rule** (the task must separate a model that should work
from one that should not). Next, on the GPU after the tuning: longer training, then a registered pilot with 3 runs and the blind control. If no model gets clearly
beyond the control there, SCONE is dropped.

**The brief of 20 November and the minutes of 28 November, checked today.** Done: the three-task clinical benchmark; the comparison of Transformer, LSTM, decay models and
our layer at equal size. Partly: speed (measured only between our own shapes; the Transformer, LSTM and decay model are all faster than our PyTorch layer);
the learned gate itself was not run on the clinical benchmark (its rule was not met), only the shape [2,1]. Not done: release of code, pipeline and synthetic data.
Two sentences of the brief need narrower wording in anything we write next: "we proved that the number of updates needed depends on the task's whole structure" (proved for
representations of the group itself, not as a lower bound for a layer), and "at measured lower cost" (lower than full DeltaProduct, not than Transformers).
Minutes: items 1, 2 and 4 are in the literature review (draft; lacks Pay at the Event and Howe); item 3 is YAIB, running; Chomsky was tried and not reproduced.

**YAIB tuning:** [2,1] trial 1 finished, validation loss 0.3941 ([1,1] at the same setting 0.3873). Continuing after an interruption is confirmed on the GPU
(fold 0 went on after epoch 89). 5 of 14 trials done.

### WikiText-103 and supervised SQuAD — registered 28 December, before any run (Utkarsh's decision: this study goes first)

**Why.** Pay at the Event (Lee, Lee and Yang, ICLR 2027) pretrains 50.7M-parameter language models on WikiText-103 and fine-tunes them on
SQuAD (their Appendix E.2, Table 14). Their table gives published numbers in a fixed procedure, on a famous benchmark, with their code public
(github.com/Brain-Inspired-Computing-Lab/FLINT-EGAM, Apache-2.0, commit aa5e577). Published, mean ± SD of 3 seeds: WikiText-103 perplexity
DeltaNet 30.726 ± 0.110, Gated DeltaProduct (2 factors) 29.876 ± 0.108; SQuAD exact match DeltaNet 19.33 ± 1.03, xLSTM 19.23, Mamba2 15.37,
their model 13.80, attention 9.57. DeltaProduct takes several steps per token on an associative-recall loss, so a second factor may help
SQuAD-style recall; whether it is needed only in the first layer is our question. **YAIB tuning is paused** (it continues from where it stopped).

**Models** (their WikiText backbone: 8 layers, width 512, PDiag branch, the mixer, GELU MLP, sized to their combined model, 50.7M):
| name | what | parameters |
|---|---|---|
| deltanet | their DeltaNet arm, unchanged | 50,714,904 |
| gdp:2,2,2,2,2,2,2,2 | their Gated DeltaProduct arm; built by our code it is identical to theirs, weight for weight | 50,716,992 |
| gdp:1,1,1,1,1,1,1,1 | one factor in every layer | 50,721,104 |
| gdp:2,1,1,1,1,1,1,1 | two factors in layer 1, one elsewhere | 50,714,440 |
Seeds 1234, 1235, 1236 (theirs), seed-major order. Pretraining: their train_lm.py settings (14,400 steps, batch 16 × 1,024, AdamW 1.2e-3,
betas 0.9/0.995, weight decay 0.1, 300 warm-up steps, cosine to 10%, clipping 1, bf16, final checkpoint), their batches step by step. The paper
gives no separate optimiser settings for the fla arms; their script's defaults are used (stated as an assumption).
**Fine-tuning and scoring** (Appendix E.2): followed where specified (see `work/squad/squad.py`). **Not in the paper, fixed by us now:** prompt
`window + "\nQuestion: " + q + "\nAnswer:"`, answer `" " + text + EOS`; training window = first window holding the whole answer; AdamW
betas 0.9/0.95, weight decay 0.1, 100 warm-up steps, cosine to 10%, clipping 1; learning rate from {1e-4, 3e-4, 1e-3}, chosen once on DeltaNet
seed 1234 by exact match on 1,000 held-out training questions (5% of contexts by SHA-256), then used for every model; stop at EOS or newline.

**Rules, fixed now.**
- **R (reproduction)**, means over 3 seeds: DeltaNet perplexity within ±0.5 of 30.726 and exact match within ±2.5 of 19.33 → REPRODUCED;
  Gated DeltaProduct [2×8] perplexity within ±0.5 of 29.876 → REPRODUCED. Otherwise no comparison with their table is claimed, and the cause is
  looked for first. Early stop: if DeltaNet seed 1234 is more than 1.5 perplexity from 30.726, the study pauses for attribution.
- **A (second factor)**: mean perplexity [1×8] − [2×8] ≥ 0.20 and positive in each of the 3 seed pairs → YES; otherwise NOT SHOWN.
- **B (first layer; read only if A is YES)**: g = (mean [1×8] − mean [2,1×7]) / (mean [1×8] − mean [2×8]). g ≥ 0.8 FIRST LAYER ENOUGH;
  0.5 ≤ g < 0.8 FIRST LAYER HELPS; g < 0.5 NOT FIRST LAYER.
- **C (SQuAD)**: the same comparisons on exact match; a difference counts only if ≥ 2.0 points and of the same sign in all 3 seed pairs;
  otherwise NO CLEAR DIFFERENCE. Means ± SD reported beside their Table 14.
- **Timing**: [2,1×7] against [2×8] with fla's kernels, registered separately after the accuracy runs (rule of every earlier timing).
**Predictions.** R: REPRODUCED for perplexity (moderately held: their code and library versions), exact match less sure (our fine-tuning
choices). A: YES (weakly: at 392M parameters the DeltaProduct paper's gain from a second factor was only 0.14 perplexity). B: FIRST LAYER HELPS
(weakly; against it: in their language models the busiest layer of the learned gate differed by seed). C: NO CLEAR DIFFERENCE (moderately).

**Environment (amended 28 December, before any run, at Utkarsh's request: no separate environment).** The project's environment
(`mp`: torch 2.6.0, Triton 3.2.0, transformers 4.49.0, datasets 3.3.0, our patched fla 0.2.2) is used; their `flint` code needs only
torch ≥ 2.2 (its own Triton kernel serves FLINT arms, not used here). The paper used torch 2.11 (nightly), Triton 3.6.0, fla 0.5.2.
Checked by reading both fla versions: DeltaNet takes the same arguments; Gated DeltaProduct takes the arguments their wrapper passes
(head_dim, num_heads, expand_v, num_householder, use_short_conv, allow_neg_eigval) and computes the same thing with the short convolution
off (SiLU on q, k, v; beta = 2 sigmoid(W x); same forget gate; output gate on). Differences: 0.2.2 has one projection per factor where
0.5.2 has one wide projection (same parameter count, different random start); our copy adds a trainable beta bias
(PATCH(beta-parametrisation)), which `models.py` freezes at zero (check, broken version caught); the kernels are older versions of the
same algorithm. Their `flint` package and our scripts import and pass all CPU tests under torch 2.6 (checked here); fla 0.2.2 needs a GPU
to import, so `models.py`'s self-test and the forward pass are checked on the laptop. Rule R (reproduction of their DeltaNet) is what
shows whether the older library matters. A separate environment with fla 0.5.2 (fla 0.5.2 declares torch ≥ 2.7, Triton ≥ 3.3) is the
fallback only if R fails and nothing else explains it.
**Changes to their procedure that change no result, each tested on CPU (deliberately broken versions caught):** batches of 16 cut into
micro-batches of 4 (`pretrain.py`; two steps equal their step written out; 3/3 broken caught); continuing after an interruption (equal to an
uninterrupted run); WikiText prepared article by article (`prepare_wikitext.py`, byte-identical to their script; 2/2 broken caught);
SQuAD script 9 checks, 6/6 broken caught; driver `study.py` 5 checks, 2/2 broken caught; `models.py` 8 checks, 2/2 broken caught.
**Cost**, to be measured by the smoke (`study.py --smoke`): estimate 2–5 h per pretraining, about 1 h per fine-tuning, minutes per scoring:
12 pretrainings and 14 fine-tunings, about 40–75 h.

### YAIB step 2: tuning finished; SQuAD study code passes on the laptop; one fix to `models.py` — 29 December

**YAIB tuning on kidney injury: all 16 trials finished** (`work/yaib/tune.py ... --trials 4`, 37.3 h of training; CUDA faults
continued from the last epoch, as designed). Validation loss, mean of 2 folds (lower is better):
| setting | GRU | [1,1] | [2,1] | [2,2] |
|---|---|---|---|---|
| trial 0 (GRU: the paper's setting; ours: width 128, dropout 0.3) | **0.3718** | 0.3996 | 0.4057 | 0.4022 |
| trial 1 (width 32, dropout 0.1, lr 8.03e-5) | 0.3992 | **0.3873** | 0.3941 | **0.3939** |
| trial 2 (width 64, dropout 0.2, lr 1.77e-4) | 0.4005 | 0.3955 | **0.3934** | 0.3941 |
| trial 3 (width 96, dropout 0.4, lr 2.72e-4) | 0.3915 | 0.3941 | 0.4063 | 0.4037 |
Chosen by the registered rule (lowest validation loss): GRU trial 0 (the paper's setting, so its run_cv.sh runs are used), [1,1] trial 1,
[2,1] trial 2, [2,2] trial 1. GRU stays best on validation, 0.0155 below our best. The three shapes are within 0.007 of each other at
their chosen settings, and the order between them changes from trial to trial: nothing is read from these differences. By the
registered rule, [2,1] enters the final runs only if question A is YES or it has the lowest validation loss; it has not, so the final
runs are [1,1] and [2,2] (`final.py ... --models 1-1,2-2`). Both chose the slow width-32 setting: estimated 20–27 h per repetition of 5
folds, 4–5.5 days for 5 repetitions. **Decision still open, to be recorded before the final runs start:** 5 repetitions as registered,
or 3. The final runs come after the SQuAD study (Utkarsh's order).

**SQuAD study (registered 28 Dec): amendment of 29 December, before any run.** `models.py` failed on the laptop: our fla 0.2.2
refuses DeltaNet with the short convolution off (`raise UserWarning`), where fla 0.5.2, which the paper used, only warns and builds the
layer. The comparison of the two versions on 28 Dec had missed this (my error: I read the arguments and the forward pass, not this
guard; fla 0.2.2 cannot be imported here without a GPU). Gated DeltaProduct has no such guard. Fix, in `models.py` only (their code and
our fla copy unchanged): a DeltaNet subclass builds what 0.2.2 would build without the refusal, the convolutions skipped so that no
module, parameter or random draw is added; with the convolution off, 0.2.2's forward pass applies SiLU to q, k, v as 0.5.2 does
(checked in the source), and beta = 2 sigmoid(W x) in both. Test, in the workspace: a copy of fla 0.5.2 given 0.2.2's refusal fails
without the fix, and with it builds DeltaNet weight for weight equal to the true 0.5.2 build; a broken fix (build the convolutions,
then remove them) gives different weights and is caught. The self-test gains two checks (no convolution in any DeltaNet layer) and,
on the GPU, one forward and backward pass of DeltaNet and [2,1×7] (12 checks on the laptop).
**On the laptop, 29 Dec (torch 2.6.0+cu126, fla 0.2.2):** all self-tests pass: models 12, pretrain 5, SQuAD 9, study 5, WikiText 1
(same bytes as their preparation). Parameter counts: DeltaNet 50,714,904 (as under 0.5.2); [1×8] 50,721,136, [2,1×7] 50,714,476,
[2×8] 50,717,056: each is the 0.5.2 count plus our frozen beta bias (4 per factor per layer: 32, 36, 64), which is not trained, so the
trained counts equal the 0.5.2 counts. Data prepared: WikiText-103 118,225,638 / 247,910 / 283,996 GPT-2 tokens (train / validation /
test); SQuAD 87,599 and 10,570 questions (official counts), 83,180 training questions after the held-out split, 134 dropped for answers
longer than 32 tokens, every kept answer decodes to its text. Next: `study.py --root ~/squad_study --smoke` (timing and memory).

### SQuAD study: smoke, speed check and two fixes — 29 December (amendment before any real run; no result changes)

**Smoke** (`study.py --smoke`, 60 pretraining and 60 fine-tuning steps per model, 10 questions scored; first attempt failed on my bug:
`study.py` did not create a log's folder, so the full study would have failed too; fixed, with a check that the old version fails).
Projected from the logs: pretraining 16.8 h (DeltaNet), 18.7 h ([1×8]), 22.9 h ([2,1×7]), 40.3 h ([2×8]) per run, peak memory 5.88–6.19 GB;
fine-tuning 22.5 / 9.8 / 11.2 / 23.1 h; scoring 318–425 s for 10 questions. In total over 500 h: not feasible.
**Speed check** (`work/squad/diag_speed.py`, laptop, nothing else running). A fine-tuning step (micro-batch 4): DeltaNet 0.43 s at one
fixed length, 3.37 s at a new length each step; [1×8] 0.57 s and 2.33 s. A scoring pass: DeltaNet 0.114 s fixed, 0.605 s new length,
0.119 s padded to a fixed length; [1×8] about 0.11 s in all three. So the GPU kernels are slow on every new length (fine-tuning batches
and scoring passes all had new lengths; pretraining always uses 1,024). Right padding changed no output (largest change 0, same top
token at 100% of positions, DeltaNet and [1×8]). Pretraining at micro-batch 4 needs 6.14 GB (DeltaNet) and 6.45 GB ([2×8]), more than the
card: the run spills into system memory; at micro-batch 2, 3.64 and 3.79 GB, and 4,374 and 4,469 tokens/s (gradients only).
**Fixes, in `squad.py` and `pretrain.py` (changes to procedure that change no result):** (1) every fine-tuning micro-batch and every
scoring pass is padded on the right to a multiple of 64 tokens (`PAD_TO`); labels stay on the answer tokens and the next token is read
at the last real token. New check in `test_squad.py` (10 checks): greedy answers with padding equal an unpadded reference, 32-token
answers crossing a padding boundary; broken version (next token read at the end of the padding) caught; all 7 broken versions caught.
(2) micro-batch 2 instead of 4 for pretraining and fine-tuning (micro-batching already tested equal to the full batch). Also: the smoke
now starts afresh each time and prints the speed after compilation (steps 51–60).
**Cost now expected** (to be confirmed by a second smoke): pretraining about 15 h per run for every model (236M tokens at about
4,400 tokens/s), fine-tuning and scoring about 1–2 h each; one seed of the four models about 3 days, three seeds about 8–9 days.

### SQuAD study: DeltaNet seed 1234 at 23.93, far from the published 30.73 — study paused for attribution (rule R) — 30 December

**Second smoke, 29 Dec (after the fixes):** pretraining 4,641–4,958 tokens/s, peak 3.37–3.53 GB, 13.2–14.1 h per run for every model (as
predicted). **Fine-tuning still slow, prediction failed** (I predicted under about 1 s per step): DeltaNet 13.26 s/step, [2×8] 12.40,
[1×8] 3.45, [2,1×7] 3.72 (steps 51–60), that is 18.2 / 17.0 / 4.7 / 5.1 h per fine-tune. Cause not known; `work/squad/diag_finetune.py`
times the real fine-tuning step micro-batch by micro-batch (forward, backward, new or repeated length, and all micro-batches at one length).
**DeltaNet seed 1234 pretraining finished, 30 Dec:** validation perplexity **23.933** (their evaluation: 40 validation batches, seeds
777000 + i, checked against their `evaluate_ppl`), final = best; training cross-entropy about 3.1 at the end; 3 WSL CUDA faults continued
from the last save. Published DeltaNet 30.726 ± 0.110. **Rule R's early stop applies** (more than 1.5 from 30.726): the study is paused
for attribution, although the difference is in our favour. Our DeltaNet is also below every arm of their Table 4 (attention 28.823,
Mamba2 26.765, their combined model 26.705), so a better result is not read as good news until explained.
**Attribution, registered now, before running.**
1. *Data* (`work/squad/check_wikitext_data.py`, CPU): their `prepare_wikitext103` on the real data against our files, SHA-256.
   SAME → data is not the cause. DIFFERENT → cause found; redo the data and the run.
2. *Pipeline without fla*: their "Diagonal reference" (PDiag + MLP, no fla layer; `models.py` name `diag`, 50,717,992 parameters,
   their build, checked equal weight for weight), seed 1234, our `pretrain.py`. Published 40.739 (3-seed mean). Within ±1.5 → our
   data, training and evaluation match theirs, and the DeltaNet gap is in the fla layer (fla 0.2.2 against 0.5.2, or our build of
   DeltaNet without the convolution); next, the same DeltaNet layer with identical weights and inputs under both versions (needs the
   registered fla 0.5.2 fallback environment). Below 39.24 → the shift is in our pipeline, not in fla: compare `pretrain.py` with their
   `train_lm.py` line by line, then run their `train_lm.py` itself. Above 42.24 → reported as found, cause looked for.
   **Prediction:** within ±1.5 (weakly: their DeltaNet is worse than their attention arm, unusual for DeltaNet, which points at their
   fla arms rather than at our pipeline). About 10–14 h.
The SQuAD fine-tuning of DeltaNet waits (its speed problem first). No comparison with their table is made until this is explained.

### Attribution step 1 and the fine-tuning speed — results, 30 December

**Data: SAME.** Their `prepare_wikitext103` run on the real data gives files identical to ours (SHA-256 train ccf601213b9e, validation
07e4f53bd294, test e09c617da90c). Data is not the cause of DeltaNet's 23.93. Next: the diagonal arm (registered above).
**Fine-tuning speed explained** (`diag_finetune.py`, real rows, micro-batch 2). At a length already seen: DeltaNet forward 0.056 s,
backward 0.093 s per micro-batch, [1×8] 0.067 s and 0.106 s; optimiser 0.028 s; so about 1.2–1.4 s per step, about 2 h per fine-tune.
The first micro-batch at a new padded length compiles the kernels: 1–1.5 s for short lengths, but at 832 tokens 26 s (DeltaNet) and 65 s
([1×8]). With padding to 64 there are at most 13 lengths, so this is a few minutes once per process. The smoke's 60 steps were too short:
its steps 51–60 still met new long lengths (my reading of them as "after compilation" was wrong). No code change.

### Attribution step 2: their diagonal reference — result, 31 December

**Diagonal reference, seed 1234, our `pretrain.py`: validation perplexity 31.997** (final = best; 5,900–6,050 tokens/s, 3.19 GB). Published
40.739. **Below 39.24, so by the registered rule the shift is not in fla** — this model has no fla layer. **Prediction failed** (I predicted
within ±1.5). Both of our runs are lower than published by almost the same factor: DeltaNet 23.933 / 30.726 = 0.779, diagonal 31.997 /
40.739 = 0.785, that is about 0.25 nats of mean cross-entropy in both, across two unrelated architectures.
**Line-by-line comparison of `pretrain.py` with their `train_lm.py` (registered next step), done 31 Dec:** same batches (their `get_batch`,
seed 9000 + 8·step), same schedule (their `cosine_lr`), same optimiser groups (`_no_weight_decay`), AdamW (0.9, 0.995), weight decay 0.1,
clipping 1 with `error_if_nonfinite`, bf16 autocast, cross-entropy on float logits, same evaluation (their `get_batch`, seeds 777000 + i,
mean of 40 batch means). Their `configure_fast` affects FLINT arms only; no dropout anywhere. The only differences: our batch of 16 is
computed as micro-batches of 2 (gradient equal up to rounding, tested on CPU), and the environment (torch 2.6.0 and an RTX 4050 here;
torch 2.11 nightly, Triton 3.6.0 there). Their paper's settings table (Appendix C.4) agrees with their code's defaults. Running their
`train_lm.py` itself, unchanged, needs a batch of 16 × 1,024 in one pass, which does not fit 6 GB (it would spill to system memory).
**State:** not explained. With their code and their data we get about 0.25 nats lower loss than their table, for two architectures.
No comparison with their Table 4 or 14 is claimed until it is explained (rule R).

### SQuAD study resumed as our reruns; authors asked — amendment, 31 December (Utkarsh's decision, before resuming)

Rule R's pause ends with the attribution above recorded as NOT EXPLAINED. The study resumes from where it stopped (DeltaNet's
pretraining kept): every number is labelled as our rerun of their procedure, beside (never merged with) their published numbers, and
no claim of reproducing their Table 4 or 14 is made. Questions A, B and C compare our own four models, all trained here under the same
procedure, so they do not depend on matching the published level. DeltaNet's SQuAD exact match (published 19.33) is a further check.
Utkarsh opens an issue on their repository asking how Table 4 was produced (text drafted 31 Dec). Seed 1234 of all four models first
(about 2.5–3 days); seeds 1235 and 1236 decided after it.

### SQuAD study, seed 1234: DeltaNet and [2×8] scored — 1 January (our reruns; one seed, no verdict)

**Learning rate** (chosen on DeltaNet seed 1234, held-out exact match, as registered): 1e-4 16.2, 3e-4 14.0, 1e-3 10.4 → **1e-4**,
the smallest rate in the registered grid (a smaller rate might do better; the grid is not changed).
**Validation (1,000 questions), our reruns:** DeltaNet exact match **18.50**, F1 26.42 (published 19.33 ± 1.03, 3 seeds: inside one
standard deviation, although its perplexity was not: 23.93 against 30.73); [2×8] exact match **16.00**, F1 25.41 (no published SQuAD
number). One seed each; the sampling error of one exact match on 1,000 questions is about ±1.2 points, and seeds differ more. No
comparison is read until three seeds (questions A, B, C). Times: fine-tuning 1.8–2.3 h, scoring about 10 min, pretraining about 14 h.
Next in the run: [1×8] (pretraining started 1 Jan 04:15 UTC), then [2,1×7]; seed 1234 complete about 3 Jan.

### SQuAD study, seed 1234: pretraining perplexities of three models — 1 January (our reruns; one seed)

Validation perplexity after 14,400 steps (their evaluation): DeltaNet **23.933**, [1×8] **23.844**, [2×8] **23.930** (published Gated
DeltaProduct k = 2: 29.876; the same shift of about 0.22 nats as DeltaNet and the diagonal model). The three are within 0.09 of each
other: on WikiText perplexity at this scale the second factor shows no gain in one seed; no verdict before three. [1×8] fine-tuning
started 1 Jan 18:08 UTC; [2,1×7] next.

### SQuAD study, seed 1234: [1×8] scored — 2 January (our reruns; one seed, no verdict)

[1×8] validation exact match **16.00**, F1 25.84 (learning rate 1e-4). Seed 1234 so far: DeltaNet 18.50 / 26.42, [1×8] 16.00 / 25.84,
[2×8] 16.00 / 25.41. The two DeltaProduct shapes are equal in exact match; F1 differs by 0.43. All within about two sampling errors of
each other (about ±1.2 points on 1,000 questions); no comparison is read before three seeds. [2,1×7] pretraining started 1 Jan 20:34 UTC.

### Revised plan, 8 October (supersedes the October list below)

**Main deliverable:** a DeltaProduct layer whose order is *learned by the halting
gate* and then *built at that size*. Run the working recipe (open start, hard
straight-through gates and the penalty from step 1, first factor always on);
take the largest order the gate gives any token; rebuild the layer with that many
factors and retrain or fine-tune. Factors the gate never uses are removed, so
the saving is real with the existing kernels and can be timed. This is Tier 3 of
Part 7b reached through the Tier-1 gate, and it keeps the gate — the novel
mechanism — at the centre. Per-token savings (Tier 1 proper) remain the
extension and need the ragged kernel (Path B).

1. **Score allocation by the demand model, not transposition length.** Built
   8 October: `exp_gate_train.py --demand model` charges D(g) from the alphabet's
   generated group (S₅ → ℓ; A₅ → 2 for every non-identity element; anything else
   refused). The oracle still uses ℓ. Self-tests T20–T20h.
2. **The A₅ experiment.** The working recipe on the all-5-cycle alphabet (p = 1.0,
   data already generated), scored with `--demand model`; 3-seed probe first,
   20 seeds if it holds. **Prediction:** the gate settles at **2 factors per
   token** — while the same 5-cycles received 4 under the S₅ alphabet. If it does,
   a learned mechanism has independently confirmed the demand model (the
   sharpened Claim 2, item 5b below), and the layer can be rebuilt at 2.
   *Failure condition:* the gate settles at 3 or 4 with accuracy ≥ 0.99 — the
   model is not using the 3-dimensional representation, and the prediction fails
   for learned models. *Known risk:* A₅ at 2 factors escaped the plateau in only
   3 of 10 runs (Part 3c); the gate may never reach 2.
3. **First measured speedup.** Build the layer at the gate's order, train to the
   same accuracy, and time training steps and inference against 4 factors on the
   same GPU. No speedup is claimed before this measurement.
4. **Boxes order sweep** (n_h ∈ {1, 2, 3}), in parallel if Shashwat or the
   institute cluster can take it: does order matter on natural-language state
   tracking at all?
5. **Postponed:** restart-on-failure reliability run; Path B (ragged expansion);
   the open-start / hard-gate attribution of arm B's success.

**Immediate (October) — superseded 8 October, kept as the record**

1. **Find what raised the gate's floor from 1 to 2 factors.** The earliest
   configuration reached the exact 1.2985 on one seed (two runs); nothing since
   has gone below 2.199 (Part 3e). First step: re-run that seed with the
   initialisation it actually had (`--gate_init hf_default`, seeds 1–3,
   γ ∈ {0.03, 0.1}, plus one identical repeat), after a 1-step fingerprint run
   confirms the step-1 losses match `gate_train_p10`. If seed 1 reaches 1.2985
   again, the script edits since are not the cause and the walk continues one
   change at a time (float32 gate, then zero output weight, then bias 4) on the
   same seeds. *Failure condition:* if the fingerprint matches and seed 1 does
   not reach 1.2985, the original was either a draw under bf16 non-determinism
   (the repeat run bounds that) or the result of a script change that was not
   recorded — the script that produced it was not kept.
2. **Measure the gate's escape rate over runs, not seeds**, with ≥20 runs on the
   chosen configuration, reported as k/n with an interval. 3/10 cannot go in a
   document.
   **Stopping rule for the per-token gate (pre-registered 3 October, before the
   hard-gate results).** Usable = closes with the class structure (corr ≥ 0.99)
   *and* hard-gate token accuracy ≥ 0.99. After (i) hard-gate training and
   (ii) penalty from step 1 have each been tried, if the best configuration gives
   fewer than **15 usable runs out of 20 seeds** at p = 0.10, the per-token gate
   goes on hold as a research extension and the main deliverable moves to the
   per-layer learned order (Tier 3, Part 7b). Moving down the ladder must cite
   this rule. Today's figure is 4/20.
2b. **Prototype a per-layer learned order** on the A₅ and S₅ alphabets: does it
   find 2 and 4? It is the shortest path to a *measured* speedup (a layer that
   needs 2 factors is built with 2) and rests directly on the demand model.
3. **Order sweep on Boxes:** DeltaProduct at n_h ∈ {1, 2, 3} (Part 3f). This
   decides whether natural-language entity tracking is a setting where adaptive
   order can help at all.
4. **Re-run the matched-compute sweep over runs** so §5.1's mid-range entries
   mean something, and finish the census on the remaining alphabet cells.
5. **Length extrapolation for `fixed3`** at p=0.1 (§6.1), and the p=0.5 re-run at
   60 000 steps (§6.2). Both need a `--k_test` flag that does not exist yet.

**Next (2–4 weeks)**

5. ~~Wire `budget_loss` into the training loop and train the gate end-to-end.~~
   **Done, and run (Part 3d).** The gate recovered the oracle allocation exactly
   on 1 of 3 seeds and did not close at all on the other 2. The open question is
   no longer *can it* but *why only sometimes*, which is step 5a.

5a. **Make gate closure reproducible.** Suspected cause: the gate starts
   input-independent (output weight initialised to exactly zero) and saturated
   (σ(4.0) = 0.982, derivative 0.018). Two cheap targeted interventions, each a
   flag on `exp_gate_train.py`: `--gate_init_bias 2.0` (derivative 0.105) and
   `--gate_lr` above the model rate. **Stated failure condition:** if closure
   stays at roughly 1 in 3 across ≥5 seeds under both, the initialisation is not
   the cause and the next suspects are the budget schedule (penalty applied
   before the gate is input-dependent) and the straight-through estimator at the
   soft→hard boundary.

5b. **Then the sharpened form of Claim 2:** does the learned gate discover that a
   5-cycle costs 2 under an A₅ alphabet but 4 under an S₅ one? That would be the
   gate inferring a global algebraic property from local statistics — a far
   better interpretability result than "the gate correlates with difficulty".
   Blocked on 5a: a mechanism that fires 1 time in 3 cannot support it.
6. Extend the demand table to S₃, S₄, A₄ empirically; confirm D predicts the
   required `n_h` across groups, not just within S₅.
7. Implement Path B (ragged expansion) and measure real wall-clock.

**Then**

8. Beyond groups: does the demand model say anything about non-group tasks
   (arithmetic, code state)? This is what makes it a paper rather than a note.
9. Write-up. Target venue decided after step 5a.

**Checkpoint discipline.** Each of 1, 2, 5a has a stated failure condition. If
step 1 fails, Claim 2 dies and we fall back to Claim 1 plus the two proved
bounds — which is still a workshop paper. If step 5a fails — closure stays at
roughly 1 in 3 whatever we do to the gate — then what we have is a mechanism
that works sometimes and an oracle that works always, and the honest description
is a theory paper with an oracle, not a mechanism paper. Step 5 itself is no
longer a checkpoint: the gate has been trained end-to-end (Part 3d), and it did
reach the oracle allocation, on one seed in three.

---

## Part 7b — The fallback ladder, pre-registered

**Written 13 September, before the escape census returned.** That timing is the
point: a fallback chosen after seeing the numbers is a rationalisation, and a
fallback chosen before them is a decision. If a later version of this document
moves down this ladder, the trigger below must be the reason given.

### The invariant

The objective is **a linear-RNN layer that spends compute where it is needed
rather than uniformly.** Per-token Householder count is one implementation of
that invariant, not the invariant itself. Implementations that preserve it are
continuations of this project. Anything that abandons it is a different project
and needs saying out loud.

### The tiers

> **8 October:** moved per the stopping rule (Part 3e, "Arm B on 20 seeds"). Tier 1
> is no longer the main deliverable; the main deliverable is Tier 3 with the
> order chosen by the Tier-1 gate (Part 7, revised plan). The trigger was 13/20
> usable against the pre-registered 15/20.

| tier | mechanism | abandon it when |
|---|---|---|
| **1** | Per-token learned gate + ragged expansion (Path B). The current plan. | The base layer still cannot be trained reliably at `K = D` after the β work, curriculum on the demand mixture, and the β=0 warm start; **or** the trained gate cannot approach oracle allocation. **Status 15 Sept:** the second condition is no longer a risk of *possibility* — the gate reached the oracle allocation exactly (Part 3d) — but of *reliability*: it did so on 1 seed in 3. |
| **2** | Per-token gate, scope restricted to the heterogeneous regime `frac(D=max) ≤ 0.25`, stated as a limitation. | The gate cannot be trained at all even where the base layer is reliable. **Status 15 Sept:** this tier's abandon condition has not fired; Part 3d ran inside exactly this regime (p = 0.10) and the gate did train there, intermittently. |
| **3** | Learned order **per layer / per head** instead of per token. | Only if learned order gives no accuracy or cost advantage over the best hand-chosen `n_h`. |
| **4** | The theory plus two tools: a demand predictor that computes the required `n_h` from a task's alphabet before training, and a fix for training at minimal order. No adaptive mechanism. | Never — this is the floor. It is true today. |

Tier 3 deserves more weight than it has had. It still removes the unguessable
knob, which is the *earned* argument of Part 2. It trains far more easily, being
a handful of discrete decisions rather than one per token. And it delivers a real
wall-clock saving **with no ragged kernel at all**, because a layer that learns
it needs two factors is simply built with two — Path B disappears. Less novel
than Tier 1; "works" beats "novel."

### The granularity constraint

The granularity at which demand varies and the granularity at which a GPU
computes efficiently are in tension, and there is nothing usable in between:

- **Per layer** — trivially exploitable, no heterogeneity to exploit.
- **Per token** — all of the heterogeneity, hardest to exploit. Needs ragged
  expansion, and batching dilutes the saving: at batch 1 you get the full
  `E[D]/D_max`, at large batch the cost tends to `max` over the batch. Grouped
  MoE-style kernels could recover it at scale, at MoE-grade engineering cost.
- **Per chunk** — looks like the compromise; the arithmetic kills it. The
  fraction of all-easy chunks is `(1−p)^c`. At p = 0.1 that is 0.43 at c = 8,
  0.19 at c = 16, and **0.001 at c = 64**. This generalises the v1 chunk-routing
  error in Part 9: you would need chunks so small that kernel efficiency dies.

So Tier 1 and Tier 3 are the only viable granularities. Stating this cleanly is
itself a contribution, and it is why there is no Tier 2.5.

### The application objective

**Primary target: chess board-state tracking.** Chosen over the alternatives for
reasons that are checkable rather than plausible:

- Already in this repository (`state_tracking/src/state_tracking/chess/`) and
  benchmarked upstream, so a comparison baseline exists without building one.
- **Not a group task** — which is exactly step 8 above, the thing that makes
  this a paper rather than a note.
- Demand heterogeneity is plausible *and measurable*: most moves change little
  state, captures/castling/promotion change a lot. There is no oracle for a real
  task, so the trained gate is the only instrument that can measure it. This
  makes the gate load-bearing rather than optional.
- Fits in 6 GB.

**Delivery form:** a drop-in `AdaptiveDeltaProduct` layer in
`flash-linear-attention` with a measured benchmark table. A layer someone else
can import is a better answer to "is this real" than a PDF.

**Target statement, at roughly even odds:** *on chess board-state tracking, an
adaptive-order layer matches fixed-`n_h` accuracy at lower measured per-token
cost, and delivers measured wall-clock savings at batch 1.* The batch-1
qualifier is load-bearing, not a hedge — see the granularity constraint.

**Ruled out now, to stop them being reached for later:** financial time series
and general language modelling. Our own result says demand comes from alphabet
closure, and neither has an analogue, so citing the demand model in their support
would borrow credibility we have not earned. Robotics only for genuinely
discrete state.

---

## Part 8 — Repository map

```
work/exp_beta_reachability.py   rank bound, parity wall, representation width,
                                approximation floor.  float64 CPU, ~30s
work/exp_minimal_order.py       the demand model D(g); builds A5's icosahedral
                                rep and verifies it.  float64 CPU, ~10s
work/exp_group_closure.py       THE decisive test of Claim 2.  GPU, ~2.5h
work/exp_matched_compute.py     Checkpoint A, five arms.  GPU
work/exp_error_forensics.py     F1–F5 failure-mode forensics.  GPU
work/gen_heterogeneous.py       heterogeneous-demand data generator
work/reference_deltaproduct.py  float64 oracle for the algebra
src/gating.py                   the halting gate (7 tests)
src/oracle_order.py             ground-truth order injection
flash-linear-attention/…        patched upstream (adaptive_order, external_gates,
                                config forwarding); .orig backups kept
results/                        every log and JSON referenced above
results/escape_census.json      33 runs of the stock architecture; the file that
                                retired the training wall.  Part 3c
AUDIT.md                        methodology audit, 13 Sept: which claims survive,
                                which errors caused which retraction, evidence rules
work/make_figures.py            regenerates every report figure from results/*.json
                                and nothing else; --selftest = 10 known-answer
                                checks, --report writes caption-free versions
work/check_gate_precision.py    bf16 vs fp32 saturation of the halting sigmoid
results/gate_gamma_sweep.json   the penalty-weight sweep, 10 runs.  Part 3e
results/boxes_hybrid.json       Boxes entity-tracking results.  Part 3f
report_sept2026/                mid-semester report, LaTeX sources + PDF (54 pp)
presentation/                   mid-semester presentation (.pptx, 22 slides)
figures/, figures/report/,      figure outputs: screen, report (no titles),
figures/slides/                 and slide-sized (larger fonts)
```

Every experiment file carries a `--selftest` or self-test block that runs
against data whose answer is known in advance. This is not ceremony — §9 lists
three occasions where the self-test caught a wrong result before it reached this
document.

---

## Part 9 — Errors caught, and how

Kept because the methodology is part of the contribution, and because two of
these were mine and stated as findings before being caught.

| what | how it was caught |
|---|---|
| v1 chunk-routing arithmetic: 96% of chunks hard ⟹ zero savings | worked the arithmetic |
| 246 MB of CSVs nearly committed (inline comment in `.gitignore`) | dry run |
| Straight-through estimator grouping bug rounded off {0,1} | unit test |
| `--k_test=512` measured extrapolation, never training-length accuracy | my error; caught on review |
| Per-batch metrics dominated training: 22m34s → 4m47s | profiling, after 3 wrong hypotheses |
| **Overclaimed "trained end-to-end" on the departmental form** | **user caught it** |
| Missed DeltaProduct's own future-work paragraph | user prompted a re-read |
| Vocabulary trap: 34 inputs, 120 targets, 86 would become UNK | caught before running |
| `β = 2·sigmoid(raw)` cannot attain β=2 — exact solutions floored at 1e-5 | disagreed with theory |
| Unconstrained β optimizer collapsed to A=I and reported it as "unreachable" | residual was exactly ‖P−I‖ |
| Persistence statistic scored a purely absorbing world at 3.7× | synthetic self-test |
| Heterogeneity measure counted the identity, hiding the A₅ case | reviewing the output |
| **Parity split divided by an empty set**, printing a "parity wall" verdict on every A₅ cell — where A₅ *is* the even half and there are no odd targets to fail | reading the output; all three arms printed it, including one scoring 0.9997 |
| **Evaluation truncated at 384 sequences** by a stray `break`, while every other script reports over 2000 — headline numbers not comparable | reading the eval loop |
| **Verdict compared against a hardcoded number from another script**, printing FIXED 0.1259→0.9997 when the in-run control had scored 0.9598 | in-run control disagreed with history |
| **Verdict compared medians of a bimodal distribution** — 2/4 vs 1/4 escapes gave medians of 0.98 vs 0.12, an apparent 8× effect at Fisher p = 1.000 | replaying real numbers through the new code |
| **Single-seed reporting on bistable cells**, plus a noise floor measured on a stable cell and applied globally. Cost: the Part 3b training wall, now retracted | the escape census, 33 runs |
| **`par[pred]` indexed a 120-entry table with a 127-token argmax** — device-side assert killed the census at run 34 of 40. Latent in the original; exposed ~5× by fixing the truncated eval above | the crash; now self-test T5b |
| **"Their answer conventions" read one token late**: Grazzi et al.'s targets are shifted by one, so they predict at '=' (or the last bit); our `--answer grazzi` read at the PAD slot after it. Used in test D and protocol v2 | reading their dataset code for test E, 16 Dec |

The last four are the ones that matter: **two would have put a false result in
this document**, and both were caught by a test written to fail rather than to
pass. The reachability question was consequently re-answered by explicit
construction instead of by optimizer, so no claim in Part 2 depends on an
optimizer converging.

---

## Part 10 — Position in the literature

- **DeltaProduct** (NeurIPS 2025) introduces the `n_h`-Householder product and
  fixes `n_h` globally. Its own future-work section names per-token adaptive
  order and cites Graves' ACT. We are downstream of that sentence, and doing it
  carefully is a workshop paper, not a NeurIPS one. **The demand model is not
  in that paper and contradicts its implicit cost accounting.** That is the part
  that is ours.
- **Shakerinava, Khavari, Ravanbakhsh & Chandar** (ICLR 2026), *The Expressive
  Limits of Diagonal SSMs for State-Tracking* (arXiv:2603.01959), study
  input-dependent complex-valued diagonal SSMs and report that multi-layer
  models **often fail to learn state tracking for non-Abelian groups**. Our
  `fixed2` at p=1.0 is that phenomenon for Householder products.
- **PonderNet / ACT** (Banino 2021; Graves 2016) supply the monotone halting
  mechanism. Off the shelf, and we say so.
- **Cartan–Dieudonné** gives the classical reflection count; the representation-
  dependence of the *minimum* over faithful representations is the step nobody
  in this line has taken.

**On the recombination question.** The mechanism — DeltaProduct's recurrence
plus ACT-style halting — is a recombination, and every part is off the shelf.
What makes it research is that building it forced a problem nobody had: the
parity wall, and then the demand model. Part 3 was not available by reading; it
came out of an experiment that contradicted a theorem we had just proved. That
is the part to write the paper around.

---

*Next action, as of 13 September evening.* The β-parametrisation question is
**suspended, not answered.** It was built on the seven-failure list, and the
escape census dissolved that list — every cell escapes some of the time, so there
may be nothing about β to fix. Comparing β modes properly now needs ~20 runs per
arm on a cell we have first shown to be reliably hard, and we do not have one.

What actually comes next is the confound in our longest run (Part 3c):

```
# Does S5_c5_t1:4 escape at CONSTANT learning rate?
# The 250k run that "ruled out under-training" used cosine decay to zero,
# which makes late escape impossible. ~2.1 h.
nohup python -u work/exp_beta_param.py --cells S5_c5_t1:4 --modes sigmoid:0 \
  --seeds 1,2,3,4,5,6,7,8,9,10 \
  --out results/escape_s5t1.json > results/escape_s5t1.log 2>&1 &

# Then finish the interrupted census cell. ~1.5 h.
nohup python -u work/exp_beta_param.py --cells S5_c5_t:4 --modes sigmoid:0 \
  --seeds 4,5,6,7,8,9,10 \
  --out results/escape_census2.json > results/escape_census2.log 2>&1 &
```

If `S5_c5_t1:4` escapes at constant LR, the longest run in this project was
measuring its own learning-rate schedule, and the open problem for the whole
project becomes **"why is the escape rare, and can it be made reliable"** — an
optimisation question, which is more tractable than the representational one we
thought we had.
