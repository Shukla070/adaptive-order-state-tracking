# Status — Adaptive-order state tracking

**As of 12 December 2026.** This file holds the current state of the project and nothing else: what is
established, what is running, what comes next, and where everything is. It is rewritten when the state changes;
it never keeps history. The history, every pre-registration, every result as it happened and every correction is
in `PLAN.md`, which is append-only.

---

## 0. The documents, and the rule that keeps them true

| Document | What it is | How it changes |
|---|---|---|
| `STATUS.md` (this file) | Current state only, fully detailed. Read first. | Edited in place whenever the state changes. |
| `PLAN.md` | The research record: every registration, result, amendment and error, dated, from 10 Sept. | Append-only. New entries go before "### Revised plan, 8 October". Nothing is deleted; corrections are added. |
| `OPEN_WORK.md` | The live queue: what runs now, what is next, what is deferred, with commands. | Items are removed when done; their outcome goes to PLAN.md and STATUS.md. |
| `GLOSSARY.md` | Every term, symbol and label used in the record. | Extended when a new term enters PLAN.md. |
| `archive/` | Documents that were current once and are not now (old queue history, September progress report, September handoff, the two audits). | Never edited. |

**Update rule.** Every result is recorded in the same step in three places: a dated entry in PLAN.md (the full
record), the affected section of this file (the current claim), and OPEN_WORK.md (the item removed or changed).
A number appears in this file only if PLAN.md has the entry it comes from; each claim below names that entry.

Labels used throughout: **proved** (a construction or proof, checked in float64), **measured** (a run, with its
count of runs), **notional** (a factor count, not a time), **not shown** (tested, and the registered rule did
not find it), **planned**.

---

## 1. The project

**Title.** Adaptive-Order State Transitions in Linear RNNs for Efficient State Tracking.
B.Tech major project IT448, NITK Surathkal, September 2026 – April 2027. Utkarsh Shukla and Shashwat
Chaturvedi; guide Anand Kumar M. From December all work is Utkarsh's, with Claude. From January 2027
Utkarsh is an intern at eBay (Bengaluru, January – 9 July 2027): GPU time is then mostly overnight runs.

**Base method.** DeltaProduct (Siems et al., NeurIPS 2025, arXiv 2502.10297): a linear RNN whose state transition
per token is a product of `n_h` generalized Householder factors `I − β k kᵀ`, β ∈ (0, 2) so eigenvalues lie in
[−1, 1]. `n_h` is one global hyperparameter.

**Our mechanism.** A small monotone halting gate chooses how many factors each token uses, under a budget penalty
of strength γ, with no supervision on the allocation. A closed factor has β = 0 and is the identity.

**Why.** The order a token needs is a property of the whole alphabet, not of the token (proved, section 2.1), so
`n_h` cannot be set correctly by inspection; and a layer that uses fewer factors where it can is cheaper.

**What the project now claims, in one paragraph.** At the scale we can train, the gate's useful output is **per
layer**, not per token: it puts the extra factor in the layer that needs it, and a layer **built at that shape**
keeps accuracy and is **measured faster** on standard code (Boxes at two and four layers, MIMIC medication lists,
the clinical state-tracking benchmark). On Boxes the shape is "two factors in the first layer, one elsewhere",
confirmed three independent ways. Per-token skipping gives a measured inference saving only on S₅, at large
batches. The penalty strength γ still has to be chosen on a validation split; no rule for it survived a
prospective test.

---

## 2. What is established

### 2.1 Theory (proved)
- **Rank bound.** A product of K generalized Householder factors changes at most K directions: K ≥ ℓ(g), with
  ℓ the transposition length of a permutation.
- **Parity wall.** With β pinned, the gate cannot produce reflections it needs; it must scale a learnable β.
- **Demand model.** The minimum number of factors for g is `D(g) = min over faithful ρ of ⟨alphabet⟩ of
  rank(ρ(g) − I)`. A 5-cycle costs 4 under an S₅ alphabet and 2 under A₅ (A₅'s 3-dimensional icosahedral
  representation). Adding one transposition to an alphabet of 5-cycles doubles every 5-cycle's cost.
- Scripts: `work/exp_beta_reachability.py`, `work/exp_minimal_order.py` (float64, CPU). PLAN Parts 2–3.

### 2.2 Group tasks
| Claim | Label | Evidence (PLAN entry) |
|---|---|---|
| Gate finds the exact S₅ allocation (1 factor per transposition, 4 per 5-cycle, 1.2985 per token) | measured: **13/20** runs [0.43, 0.82] with the standard recipe (arm B: open start, hard straight-through gates, penalty from step 1, first factor always on, γ 0.1) | `results/gate_early_B20.json`; Part 3e "Arm B on 20 seeds" |
| With the restart procedure (restart a run whose order at step 500 shows a collapse) | measured: **18/20** [0.70, 0.97], 3% extra steps; not significantly above 13/20 (Fisher p 0.13) | `results/gate_restart.json`; Part 7 (14 Oct) |
| Per-token faster path on S₅ (fused projections, ragged packing, float32-state recurrent kernel; default `ragged_kernel="recurrent"`) | measured, **inference only**: 0.70–0.77 of the best fixed-4 time with the same kernels at ≥ 16k tokens per batch (3 models); **18–56% slower** at 0.5k–4k tokens; sequence accuracy equal to the exact path (0.9956 pooled over 20 models) | `results/s5_kernel_timing.json`; Part 7 (25 Oct) |
| A₅: the gate reaches the predicted 2 factors | **not shown**: the gate stops at 3; and fixed `n_h = 2` was never learned in our October setup (token 0.1207, one run of a bistable cell) | Part 3e, Part 7 (11 Oct) |
| S₃ at four layers | measured: four one-factor layers solve S₃ (5/5); one layer needs two factors. Depth can replace the second factor here, so there is nothing to place | "A group task at four layers, stage A (S₃) — result, 17 November" |
| A₅ at four layers | **baseline failed** (0/10 four-layer runs left the plateau in 24k steps; one-layer [3] solved 1/3, one [2] reached 0.964). Our budget and optimisation, not the architecture. Registered 48k retry deferred | "A₅ at four layers, stage A — result, 18 November" |

### 2.3 Boxes (entity tracking in English text; Shashwat's model, `work/boxes_lib.py`)
Metric E: exact match averaged over the 3-, 4- and 5+-operation extrapolation buckets; decided on **late
averages** (mean of the last 4 quick evaluations).

*Two layers.*
- Order sweep (5 runs each, late averages): `n_h` 1 / 2 / 3 → 0.799 / 0.872 / 0.897. Order matters; a third
  factor gives no clear further gain. ("Boxes order sweep", corrected to late averages 11 Nov.)
- Gate at γ 0.003: **GATE WORKS**, late E 0.851 at **1.395 factors per token (notional**; the gated model computes
  every factor and is 5–11% slower). γ 0.1 loses accuracy (0.835 at 1.032). (22–24 Oct entries.)
- **[2, 1]**, the layer built at the gate's order: keeps accuracy (late E 0.877 against fixed 2's 0.855, 8 runs
  each; fixed 2's 8 runs are the 5 sweep runs plus 3 later ones, hence 0.855 here and 0.872 above) and is **measured faster** against fixed 2: 0.793 (batch-64 inference), 0.895 (batch 1), 0.725 (training
  step); pure PyTorch, RTX 4050. (`results/boxes_timing.json`, 24 Oct.)
- Cut-and-fine-tune: cutting a gated model to [2, 1] keeps accuracy at 0 fine-tune steps (median paired change
  −0.021; 2 of 8 parents need a 2 000-step fine-tune); the same shape from scratch for 4 000 steps reaches 0.71.
  (float32 record, 29–30 Oct.)
- Every per-layer shape, 9 shapes × 5 runs: **FIRST LAYER** — [2,1] 0.877 against [1,2] 0.805; [3,1] 0.863 against
  [1,3] 0.744; pooled p 0.001. Accuracy depends on the first layer having two factors (pooled by first-layer
  order 0.745 / 0.877 / 0.889) and not on the second layer (0.863 / 0.872 / 0.870). The cheapest shape within
  0.03 of the best is [2,1], the gate's shape. ("Boxes: every fixed order per layer — result, 13 November".)

*Four layers.*
- Order still matters: [1,1,1,1] 0.753 against [2,2,2,2] 0.890 (p 0.075). (14 Nov.)
- **FIRST LAYER ONLY**: [2,1,1,1] 0.881 recovers; the second factor in layer 2, 3 or 4 gives 0.764–0.785, no better
  than [1,1,1,1]. **GATE PREDICTS**: at γ 0.006 (not searched: the two-layer per-layer price) the gate keeps the
  second factor on 60–94% of layer-1 tokens and ≤ 0.2% in layers 2–4, in 5/5 runs, at late E 0.896. Inside layer 1
  its per-token choice is not systematic. (15 Nov.)
- **Switch-off agrees**: in trained [2,2,2,2] models, removing layer 1's second factor costs 0.67–0.92; layers 2–4
  cost ≤ 0.013 each and 0.002–0.029 together. So on Boxes "train full, then switch off" finds the shape as cheaply
  as the gate. Three methods agree that only layer 1 needs the second factor. (15 Nov.)
- **[2,1,1,1] against [2,2,2,2], measured**: 0.688 (batch-64 inference, 31% less time), 0.841 (batch 1, 16%), 0.557
  (training step, 44%); 95% intervals all below 0.95; one model per shape; pure PyTorch. (15 Nov.)

### 2.4 The penalty strength γ
- Rule R1 (scale by training loss): **FAIL** on S₅, 0/20 (the gate saturates open at small γ). (28 Oct.)
- Rule C0 (γ = late training loss of fixed K−1 minus fixed K): passed on Boxes and the S₅ check (13/20), then
  **failed its prospective test** on Synthea (PARTIAL SAVING, not GATE FINDS THE ORDER). (29 Oct – 3 Nov.)
- Logit wall (bounding the halting logit): removes saturation but does not let a small γ close factors (0/20); not
  adopted. (31 Oct.)
- **Current practice, stated as a limitation:** γ is chosen from a fixed grid on a validation split. On MIMIC that
  choice is a knife edge (on fresh examples no γ meets the selection bar, by 0.00001). The γ-per-layer price
  transferred from two to four layers on Boxes without a search (5/5).

### 2.5 Medical work
*Synthea (synthetic medication lists).* Fixed sweep at 32 000 steps: **NO GAIN** (late E 0.852 / 0.843 / 0.856 for
`n_h` 1 / 2 / 3; one factor is enough, as the rank theory predicts for add-or-remove-one-drug events). Gate:
**PARTIAL SAVING**, late E 0.883 at 1.761 factors (notional). (1–4 Nov.)

*MIMIC-IV 3.1 medication task* (list after 4, 8 or 12 order updates; 627 423 training windows; split by patient;
scored on 59 235 fresh validation examples, re-scored 11 Nov; test split never read).
- Fixed orders, median E: **0.824 / 0.879 / 0.885** for 1 / 2 / 3 factors. The second factor helps (p 0.048); a third
  is not shown to (p 0.50). Per medicine the models are right about 99% of the time.
- Gate at γ 0.003 (chosen on two probe seeds): 0.859 at **1.65 factors (notional)**, within 0.03 of fixed 3 (by 0.004);
  on the straight line between fixed 1 and fixed 2, so no efficiency gain over choosing a fixed order. Layer 1
  keeps 2.0–2.2 factors, layer 2 1.2–1.3.
- **[2,1] keeps fixed 2's accuracy**: 0.8655 against 0.8793 (5 runs each, p 0.111; probably about 0.01 lower).
  [1,2] loses (0.8422). [2,1] against [1,2]: **NO CLEAR DIFFERENCE** (+0.023, below the 0.03 margin), so the
  first-layer rule is **not established on MIMIC**. Switch-off misleads here (it says layer 2 cannot lose a factor);
  the gate's reading was the better guide. (16 Nov.)
- **[2,1] against [2,2], measured**: 0.836 at batch-32 inference (16% less), 0.759 per training step (24% less);
  batch 1 **NO CLAIM** (0.888, interval reaches 0.951). (16 Nov.)
- Registered and deferred: the 64 000-step fixed rerun (NOT CONVERGED at 32 000 on 7 Nov).

*Lab prediction from the medication state* (6 labs including INR on warfarin): **NO SIGNAL**; recent labs already
carry the drugs' effects. Closed as an application. (18–19 Nov; `claude/MEDICAL_APPLICATIONS.md`.)

*Clinical state-tracking benchmark* (built from MIMIC-IV; streams stay on the laptop). Three tasks, each asked at
random times in a stay's event stream: **T1** is drug X active now; **T2** is warfarin active together with an
interacting drug (the alert must clear when either stops); **T3** the current rate band of an ICU drip. Judged on
the queries the best shortcut cannot answer (T1: drug stopped before; T3: deciding event more than 32 tokens back;
T2: all). Train 127 340 medication streams and 44 806 ICU streams; dev 16 827 and 5 589.
- Sweep, 6 models × 3 tasks × 5 runs, late-average medians (24–25 Nov):

  | model | T1 | T2 | T3 |
  |---|---|---|---|
  | Transformer | 0.980 | 0.922 | 0.977 |
  | LSTM (T1 at 20 000 steps) | 0.907 | 0.978 | 0.929 |
  | decay (gated linear attention) | 0.974 | 0.954 | 0.931 |
  | DeltaNet [1,1] | 0.925 | 0.933 | 0.9955 |
  | DeltaProduct [2,2] | 0.951 | 0.937 | 0.9955 |
  | DeltaProduct [2,1] | 0.960 | 0.950 | 0.994 |

- Registered verdicts: order **NO CLEAR DIFFERENCE** on all three, so the gate was not run here; **[2,1] KEEPS**
  [2,2]'s accuracy on all three; [2,2] against the Transformer NO CLEAR DIFFERENCE on all three; [2,2] BETTER than
  the LSTM on T1 (+0.044) and T3, WORSE on T2 (−0.041); BETTER than decay on T3.
- Report only: counting overlapping orders — DeltaNet 0.495 (chance), [2,2] 0.707, [2,1] 0.783, Transformer 0.940,
  decay 0.943; T3 with the deciding event 129–512 tokens back — delta-rule models about 1.0, Transformer 0.818.
  [2,1] is the only model within 0.03 of the best median on all three tasks.
- **Timing, [2,1] against [2,2], measured** (28 Nov): batch inference 0.782 / 0.789 (medication / ICU), single
  stream 0.847 / 0.813, training step 0.646 / 0.614; all six MEASURED SAVING. **No cross-architecture speed claim**:
  with these implementations the Transformer, LSTM and decay model are all faster than our pure-PyTorch
  DeltaProduct.
- **MedState**, a local demonstration tool for the guide (validation patients only, no identifiers, 127.0.0.1 only):
  `work/clinic_export.py`, `work/clinic_app.py`, `work/clinic_ui.html`. Its accuracy figures are the sweep's
  validation scores; its timings are not a speed claim.

### 2.6 What is not claimed, and the known limits
- **No per-token saving on real text.** On Boxes and MIMIC the gated model computes every factor; its factor count
  is notional. Savings are claimed only for layers built at a shape, or for S₅ inference at ≥ 16k tokens per batch.
- **The gate is not shown to beat a search at two layers**: the nine-shape grid finds the same answer (the gate is
  cheaper per seed, and the grid grows as 3^layers). At four layers on Boxes, switch-off is as cheap as the gate.
  The gate's case rests on MIMIC, where switch-off misled, and on depth.
- **The first-layer rule holds on Boxes only** (two and four layers); MIMIC agrees in direction, not by the rule; on
  S₃ at four layers there is nothing to place.
- **γ is chosen on validation data** (section 2.4).
- **Timings**: one GPU (RTX 4050 laptop), float32, our pure-PyTorch recurrence, one model per shape; never against
  another architecture.
- **Run-to-run variation is the limit** (one weak run in most configurations of five); bf16 kernels are
  non-deterministic, so runs are not seeds.
- **A₅** is unresolved in our setup.
- **No test split has been read** on Boxes depth, MIMIC or the benchmark: every number above is validation.

---

## 3. What is happening now (December 2026)

**Guide meeting, 28 November.** The guide asked us to place the work on well-known, labelled benchmarks with
published numbers ("like SQuAD"), and to survey tracking methods and tasks on MIMIC. No meeting in December; the
decisions are ours. Plan document: https://claude.ai/artifact/8XnYVuK1kRYZZ8hMw5swzZ. Literature review (drafted,
awaiting Utkarsh's review): https://claude.ai/artifact/WR2tFxkB8GjjTZbtEzmm4T.

**Rules for every new benchmark** (PLAN "Guide meeting and the December plan"): reproduce one published baseline
first; register before running; smoke and self-tests with broken versions; fixed orders before the gate (γ from a
fixed validation grid); our reruns labelled apart from numbers "as published"; official test splits once per
registered comparison; no untimed speed claim. Priority if time runs short: literature review > Chomsky > MultiWOZ
> catbAbI > YAIB (clinical timing is done).

**Calendar (redrawn 12 Dec after two idle weeks):** Chomsky hierarchy 12–19 Dec · MultiWOZ TRADE reproduction
19–23 Dec · encoder swap 23–31 Dec · catbAbI, YAIB and the SQuAD-based update chains in January (overnight GPU).

### 3.1 Chomsky hierarchy — smoke done, parity next (registered 12 December)
- **Protocol** (DeltaProduct Appendix C.2): 3 layers, one head of 128 (brackets: 12 × 32), convolution 4,
  eigenvalues [−1, 1], no forget gate; AdamW 5e-4, 10% warm-up, cosine to 1e-6, batch 1024, weight decay 0.1,
  clipping 1.0 for modular arithmetic only; parity 20k steps, modular arithmetic 100k; train lengths 3–40, test
  40–256; scaled accuracy; best of 3 runs. Our choices where it is silent: bf16 autocast over float32 weights,
  fla's default MLP and norms, 8 192 test examples.
- **Published, best of 3** (parity / modular arithmetic / with brackets): DeltaNet [−1,1] 0.982 / 0.915 / 0.281;
  DeltaProduct₂ 0.896 / 0.887 / 0.329; DeltaProduct₃ 0.932 / 0.736 / 0.330; DeltaProduct₄ 0.982 / 0.893 / 0.342.
  We also report the median and k/n solved (scaled accuracy ≥ 0.9).
- **Built and checked**: `work/chomsky_tasks.py` (generators; 7 checks, 6/6 broken versions caught; agrees with
  Grazzi et al.'s labels on 30 000/30 000 samples; bracket answer distribution within total variation 0.01) and
  `work/exp_chomsky.py` (trainer; 9 checks, 6/6). Both pass on the laptop.
- **Smoke, 12 Dec, done** (PLAN "Chomsky-hierarchy smoke — result, 12 December"). ms per training step at batch
  1024 (peak memory):

  | task | dp1 | dp2 | dp3 | dp4 |
  |---|---|---|---|---|
  | parity | 65.9 | 96.1 | 123.3 | 155.1 (2.30 GB) |
  | modular arithmetic | 61.4 | 92.1 | 120.9 | 151.1 (2.28 GB) |
  | with brackets | 209.3 (3.04 GB) | 299.1 (4.17 GB) | 743.7 (5.52 GB) | 2 522.4 (6.92 GB) |
  | cycle navigation | 92.9 | 97.0 | 126.9 | 158.4 |

  Training hours per run: parity 0.37–0.86; modular arithmetic 1.7 / 2.6 / 3.4 / 4.2; brackets 5.8 / 8.3 / 20.7 /
  70.1. **Brackets dp3 and dp4 exceed the 6 GB card** and spill into system memory (dp4 runs about 5× slower than
  the trend). The script's printed hours overstate short runs (its evaluation estimate includes compilation); the
  true evaluation cost is not yet known.
- **Budget rule, applied** (registered before the smoke: Chomsky has the GPU until 19 Dec; parity in full; if the
  two modular-arithmetic tasks exceed 100 h, (1) drop dp3, (2) brackets dp1 and dp4 only, (3) the rest to January;
  never fewer than 3 runs or fewer steps for a row beside the published table). Result: **December runs, in order:
  parity dp1–dp4 → modular arithmetic dp1, dp2, dp4 → brackets dp1 if the corrected estimate leaves room; brackets
  dp4 moves to January**, and cannot run there as it stands (about 70 h per run) until a registered amendment makes it
  fit (for example batch 1024 as two accumulated halves). Modular arithmetic dp3 is not run in December.
- **Prediction failed**: parity held (under 1.5 h), but modular arithmetic was below the predicted 3–10 h without
  brackets and far above it with them (20.7 h, 70.1 h).

### 3.2 Next on the list (details and commands in OPEN_WORK.md)
- **MultiWOZ** (downloaded, 2.1 and 2.4): reproduce TRADE (45.6% joint goal accuracy on 2.1; 55.05% on 2.4, whose
  test labels are corrected), then replace its GRU encoder with our layer, everything else fixed. Needs GloVe and
  character embeddings.
- **catbAbI** (bAbI v1.2 en-valid-10k downloaded from ParlAI's copy, SHA-256 checked): published Fast Weight Memory
  96.75%, Transformer-XL 87.66%, LSTM 80.88%.
- **YAIB on MIMIC-IV** (mortality at 24 h; acute kidney injury): check that its ricu pipeline supports MIMIC-IV 3.1;
  the ICU tables must be downloaded.
- **SQuAD-based update chains** (January): passages rewritten as chains of updates so that answers need tracking.
- **Gate on Chomsky tasks** after the fixed rows: predicted orders parity 1, cycle navigation 2, even pairs 1.
- **Guide**: a progress email in mid-December (minutes, plan, literature review, the timing result), a one-page
  summary in January.

---

## 4. Rules that bind every run
- Pre-register the decision rule, the prediction and its failure condition before the run; record amendments,
  dated, before running; say when a prediction fails.
- Smoke-test every configuration; every check in a self-test is confirmed to fail against a deliberately broken
  version.
- Report k/n with a 95% interval and the sorted list, never a mean over bimodal runs; runs are not seeds.
- Decide on late averages wherever the learning rate is constant (Boxes, MIMIC, group tasks at depth, the benchmark).
- Separate notional from measured: a factor count is not a speedup; every timing names its baseline, batch,
  hardware and implementation.
- Attribution before mechanism: every failure so far was in our setup; ask "is this our fault?" first.
- Clinical data under a data use agreement never passes through Claude: Claude writes the code, Utkarsh runs it on
  the laptop, only aggregates come back. Data lives outside the repository and outside synced folders.
- Git is run by Utkarsh only. Commit messages readable by an outsider; no Claude attribution.
- The report, slides and LaTeX are edited only when asked.

---

## 5. Where things are

**Repository.** `C:\D\B.Tech\Major Project\adaptive-order-state-tracking` (WSL
`/mnt/c/D/B.Tech/Major Project/adaptive-order-state-tracking`), branch `ragged-inference`; activate with `mp`.
Built on automl/DeltaProduct, with a patched copy of flash-linear-attention (`adaptive_order`, `ragged_kernel`
default "recurrent"; patches marked `PATCH(adaptive-order)`).

| Area | Files |
|---|---|
| Theory | `work/exp_beta_reachability.py`, `work/exp_minimal_order.py`, `work/reference_deltaproduct.py` |
| Gate | `src/gating.py`; `work/exp_gate_train.py` (group tasks), `work/analyse_penalty_rules.py`, `work/run_s5_check.sh`, `work/run_wall_check.sh` |
| Faster path | `src/ragged_expansion.py`, `work/check_ragged*.py`, `work/check_seq_accuracy.py`, `work/time_s5_kernels.py` |
| Boxes | `work/boxes_lib.py`, `exp_boxes_order.py`, `exp_boxes_gate.py`, `exp_boxes_cut.py`, `exp_boxes_grid.py`, `exp_boxes_depth.py`, `exp_boxes_place.py`, `depth_ablate_time.py`, `factor_ablation.py`, `time_boxes_orders.py` |
| Group tasks at depth | `work/exp_group_depth.py`, `work/exp_a5_depth.py` |
| Synthea | `work/med_synthea.py`, `med_lib.py`, `exp_med_order.py`, `exp_med_gate.py`, `med_gate_layers.py`, `score_med_drugs.py` |
| MIMIC medication task | `work/mimic_task.py`, `mimic_lib.py`, `mimic_screen*.py`, `exp_mimic_order.py`, `exp_mimic_gate.py`, `exp_mimic_swap.py`, `rescore_mimic_full.py`, `time_mimic_shapes.py` |
| Lab screens | `work/lab_signal_screen.py`, `work/lab_inr_screen.py` |
| Clinical benchmark | `work/state_bench_census.py`, `state_bench_build.py`, `state_bench_floors.py`, `state_bench_train.py`, `time_state_bench.py`; demo `clinic_export.py`, `clinic_app.py`, `clinic_ui.html` |
| Chomsky | `work/chomsky_tasks.py`, `work/exp_chomsky.py` |
| Figures | `work/make_figures.py` (`--selftest`) |
| Results | `results/` — every log, JSON and summary cited in PLAN.md (about 300 files) |
| Models | `checkpoints/` (git-ignored): boxes_gate, boxes_cut(_f32), boxes_grid, boxes_depth, boxes_place, gate_B, gate_restart, group_depth, a5_depth, med_gate |

**Data.**
- MIMIC-IV 3.1 (hosp tables; access granted 4 Nov): `~/mimic/3.1` in WSL home. Derived data:
  `~/mimic_task/v1` (medication task), `~/mimic_task/state_bench/v2` (benchmark streams), MedState patients and
  `added.json`. Never in the repository or a synced folder. MIMIC models are saved beside the data
  (`~/mimic_task/v1/models`, and `models/` under the benchmark streams); scorer outputs with example answers stay in
  `~/mimic_task/v1/scores/`.
- Synthea: `synthea_sample_data_csv_latest/`, `synthea_out/`, `med_data/` (synthetic; no restriction).
- Boxes: `boxes_data/`.
- December benchmarks: `~/bench_data/` — `babi.tar.gz` and `tasks_1-20_v1-2/en-valid-10k`, `MultiWOZ_2.1.zip`,
  `MULTIWOZ2.4.zip`.

**Documents outside the record.** Mid-semester report `report_sept2026/` (54 pp) and
`presentation/Major_Project_Mid_Presentation.pptx`; October progress deck `presentation/Progress_Review_Oct2026.pptx`;
end-semester report and slides v8 (12 Nov; carry the MIMIC re-score); IndiaAI Fellowship brief
(`claude/INDIAAI_FELLOWSHIP_BRIEF.md`, 20 Nov). `report/` is an empty September template.

**Environment.** RTX 4050 laptop, 6 GB; WSL2 Ubuntu; Python 3.12.7, torch 2.6.0+cu126, Triton 3.2.0 (`ENVIRONMENT.md`,
`requirements.lock.txt`). Traps: WSL spills to system RAM silently above about 5.5 GB and runs several times slower;
`tail -f` does not work on /mnt/c (use `watch -n 120 "tail -n 8 <log>"`); launch long jobs once with
`nohup python -u … > log 2>&1 &` and check `nvidia-smi` shows one python process; closing the lid suspends a run;
"CUDA error: unknown error" recurs in WSL (9 Oct, 29 Oct, 1 Nov, 6 Nov) and is not reproducible — drivers retry;
bf16 kernels are non-deterministic; the halting sigmoid in bf16 saturates above logit 6.24; timing scripts refuse to
run beside a training job.

---

## 6. Open questions, deferred items
| Item | State |
|---|---|
| MIMIC fixed-order rerun at 64 000 steps (~60 h) | registered 7 Nov, deferred; matters less than more runs |
| A₅ at four layers, 48 000-step retry | deferred 18 Nov; group line paused |
| Per-token allocation that is systematic within a layer (gate with context) | proposed in the 11 Nov audit, not run |
| Penalty timing (strength in the first few hundred steps) | proposed 31 Oct, not run |
| Test-split evaluation of every saved model | not run; once, at the end |
| A fused kernel for our layer (to compare speed with other architectures) | candidate follow-up |
| Paper venue | open; workshops / ML4H / TMLR / Findings were the audit's estimate |
