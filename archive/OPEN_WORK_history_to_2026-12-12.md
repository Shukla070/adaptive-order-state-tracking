# Open work — adaptive-order state tracking

Standing queue. Updated 28 November 2026. PLAN.md is the master record; its
Part 7 entry "Plan, 26–27 October" is the current plan.

---

## Where the project stands (27 October)

**Proved.** The rank bound `K ≥ ℓ`, the parity bound under pinned β, and the order
requirement `D(g) = min over faithful ρ of rank(ρ(g) − I)`: a 5-cycle costs 4
factors under an S₅ alphabet and 2 under an A₅ one.

**Measured on S₅.** Learned gate: exact allocation (1 factor per transposition, 4
per 5-cycle, 1.2985 per token) in 13/20 runs; 18/20 with the restart procedure
[0.70, 0.97] at 3% extra steps. Faster path (inference only; float32-state kernel,
the default): sequence accuracy equal to the exact path; 0.70–0.77 of the best
fixed-4 time at ≥ 16k tokens per batch on 3 models; 18–56% slower on small batches.

**Measured on Boxes (real text).** Order matters, modestly (late E 0.799 for 1
factor vs 0.855 for 2). Learned gate at γ 0.003 keeps accuracy at 1.395 factors per
token (notional). The layer built at the gate's order, [2, 1], holds accuracy
(0.877 vs 0.855, 8 runs each) and is measured faster: 0.79 / 0.90 / 0.73 of fixed
2's time (batch-64 prediction / batch 1 / training step), pure PyTorch.

**Not confirmed.** A₅: the gate stops at 3, the predicted 2 is not reached.

**Open, architecture.** Finish lines 1 and 2 closed 30 Oct: γ from the C0 rule (PASS on
Boxes and on the S₅ check, 13/20), and cut-and-fine-tune on Boxes works at 0 fine-tune
steps. Bounding the gate with the logit wall does not rescue a small γ (31 Oct, 0/20): the
wall is not adopted. See the queue.

---

## Evidence rules that still bind

- **Escape fraction, never a mean,** on bistable cells. Report `k/n` with an
  interval and the sorted list.
- **Seed is not the unit of replication.** bf16 kernels are non-deterministic;
  identical config and seed gave 0.9598 and 0.1177. Hold the data fixed, vary
  the run.
- **A derived statistic gets a known-answer test before it enters a document**,
  and the test must be shown to fail against the wrong implementation.
- **Notional vs measured:** our savings are required factors per token. Never
  state a speedup that has not been timed.
- `work/make_figures.py --selftest` (10 checks) must pass before any figure is
  used; it refuses to draw an escape fraction on a cell that is not bimodal.

---

## Next, in order

**Current queue (27 Oct; PLAN Part 7, "Plan, 26–27 October").** Architecture
first; the gate goes on no new task until items 1–2 meet their finish lines or
their fallbacks are recorded.
1. **Penalty strength without a search** — analysis of existing logs first (no
   GPU): candidate rules must pick γ 0.1 on S₅ and 0.003 (not 0.1) on Boxes, and
   avoid the A₅ collapse; then pre-register; the prospective test is the medical
   task, run once, no search. Fallback: γ on a dev split from a fixed grid.
   *27 Oct:* screen pre-registered and amended twice (PLAN Part 7, "Penalty strength
   without a search — amendment and screen"): size rules judged on Boxes and S₅ only;
   S₅ check runs (20 runs per rule, exact allocation, PASS k ≥ 13, FAIL k ≤ 6)
   pre-registered for rules left INCONCLUSIVE; R2 as a real controller.
   *28–29 Oct:* screen applied — R1 and C0 to the S₅ check, R2 out (Boxes INCONCLUSIVE).
   **S₅ check R1 (γ 0.00295): FAIL, 0/20** — every run learned the task but the gate
   saturated open in float32 by step 500 (the known lock; ours).
   *29–30 Oct:* **S₅ check C0 (γ 0.113): PASS, 13/20** [0.43, 0.82] — exactly at the bar.
   **Finish line 1(a) met by C0**, adopted for the medical gate run as *an empirical rule
   whose original explanation failed*: γ = late loss of fixed (K − 1) minus late loss of
   fixed K, from that task's own fixed-order sweep. 1(b), the real test: the medical gate
   run, once, no search.
   1b. **Penalty timing** (new 27 Oct) — when the penalty starts relative to the task
   starting to learn. The A₅ collapse (effective γ ≈ 0.006 at step 250; a 10× slower
   gate only delays it) is about timing, not size, so it left the size-rule screen.
   Separate item, after 1; one change at a time. Delayed starts hit the float32
   saturation lock unless the logit wall is used (PLAN Part 3e).
2. **Cut-and-fine-tune on Boxes** — build [2, 1] from the saved γ-0.003 gated
   models, fine-tune briefly; must reach the [2, 1] bar at clearly lower training
   cost. Pre-register, smoke, one night.
   *28–29 Oct:* **CUT WORKS at 0 fine-tune steps** (cut0 median 0.863, paired −0.021, scratch
   control 0.705); narrow, with 2 of 8 parents losing 0.17–0.25 (repaired by 2 000 steps of
   fine-tuning). The loss comes from forcing the first layer open, not from cutting the second.
   Deviation (ours): the run was float64 by a self-test dtype leak — fixed; decision
   unaffected (cut0 re-scored in float32, identical).
   *29–30 Oct:* float32 re-run, 32 runs: **CUT WORKS at 0 again** (cut0 0.863, cut2000 0.882,
   cut4000 0.875, scratch 0.714); fine-tuning costs 3.1 / 6.1 min vs 23.6 min from scratch.
   **Finish line 2 met.** Done.
3. **Bounding the gate (closed factors reopening; logit wall)** — implicated by R1's
   saturation lock. *Pre-registered 30 Oct* (PLAN "Bounding the gate under the current
   recipe"): `work/run_wall_check.sh`, ~8 h — smoke (stops if the wall fails to bound the
   logits), W0 control γ 0 seeds 11–15, WS γ 0.00295 seeds 11–30; PASS k ≥ 13 / FAIL k ≤ 6.
   The wall joins the medical recipe only if WS and a later W-C0 both pass and W0 does not
   close. Predicted: FAIL with saturation removed (weakly held).
   *31 Oct:* **FAIL, 0/20, case (a)** — nothing saturated (logits held near 5), yet 19 runs kept
   transpositions over-allocated; one run never learned. W0: 0/5 closed. Prediction held. The
   wall stays out; the medical gate run uses C0 without it and states the small-γ risk.
4. **Medical, in parallel (no gate):** Synthea task design and generator (Java 17+,
   fixed seed; sample in `synthea_sample_data_csv_latest/`); then a fixed-order
   sweep 1/2/3, pre-registered like the Boxes sweep.
   *30 Oct:* task designed (visit sentences; ingredient-level drugs; "renewed" and "given"
   written as no-change events; ≤ 20 windows per patient; split by patient) and built:
   `work/med_synthea.py`, `work/med_lib.py`, `work/exp_med_order.py`, all self-tested; CPU
   smoke end to end. Synthea runs here (20-patient test; CSV filter works). **Sweep
   pre-registered** (PLAN "Medical fixed-order sweep on Synthea"; dev split decides, test held
   back; predicted NO GAIN or a small gain). Next: generate 15 000 patients and `med_data/v1`,
   GPU smoke, the sweep (~6.5 h).
   *31 Oct:* data generated (17 176 records; 87 898 training examples). Checks found shortcuts
   reaching E 0.451 without tracking (renewals name current drugs; acute courses cancel inside a
   window); **amended before any run**: UNINFORMATIVE below 0.551, report-only hard>=3 group
   (1 876 dev examples). Next: `work/run_med_order.sh` (smoke gate, then the sweep).
   *1 Nov:* sweep done (16 000 steps): **NOT CONVERGED** (n_h = 3 still rising by 0.067; per-run
   E swings 0.03–0.15 between checkpoints). Late averages: n_h 1 / 2 / 3 = 0.825 / 0.803 / 0.807;
   the models do track (hard>=3 0.74–0.76; in distribution 0.98–0.99). **Rerun at 32 000 steps
   pre-registered** (`work/run_med_order_32k.sh`, ~19 h; no third rerun). Meanwhile on CPU: the
   two-drug-event data version (the NO GAIN branch).
   *1 Nov:* screen of medical tasks: the two-drug-event version is not viable on Synthea (switches
   0.3%); no candidate both needs extra factors and occurs often in our data
   (`claude/MEDICAL_TASK_SCREEN.md`). *3 Nov:* **32 000 steps: NO GAIN, converged** (late E
   0.852 / 0.843 / 0.856; prediction held). The model tracks (hard>=3 ≈ 0.80); one factor is
   enough here. **Decision needed (with the guide):** what replaces the registered NO GAIN branch.
   *3 Nov:* decided: **the gate on the medication task** (K = 3, γ = 0.000126 by C0, 5 runs,
   32 000 steps) — pre-registered (PLAN "The gate on the medication task"); C0 passes its
   prospective test only with GATE FINDS THE ORDER; predicted ACCURACY, NO SAVING.
   `work/exp_med_gate.py`, `work/run_med_gate.sh` (~12–13 h).
   *3 Nov, result:* **PARTIAL SAVING** — median late E 0.883 (all 5 runs 0.858–0.893, accuracy
   kept), median order 1.761 (1.63–1.87; 0/5 at ≤ 1.25). **Prediction failed** (it said ≥ 2.75).
   **C0 does not pass its prospective test**: finish line 1(b) not met; the γ claim falls back to a
   dev-split grid, stated as a limitation. New observation: here the order kept falling long after
   the task was learned, unlike S₅ (PLAN "The gate on the medication task — result").
   Next: per-medicine scores of the 5 models (scorer prints n/a for empty-list groups now; 6
   checks, 5/5); per-layer orders from the saved models; then decide penalty timing (1b) vs timing
   the medication layer built at the gate's order.
5. **Medical, after 1–2:** the gate on the Synthea task (done, above); MIMIC-IV 3.1 as the real
   test. *4 Nov:* access granted; hosp admissions, patients, prescriptions, pharmacy, emar
   downloaded to `~/mimic/3.1` (outside the repo, not synced), SHA-256 OK. `work/mimic_screen.py`
   built (aggregates only, counts < 10 suppressed, identifier/date scan before output; 9 checks,
   6/6). Screens 1 and 2 run; task design agreed 4 Nov (every medicine kept; train on all
   four-update windows; dev/test on 4, 8, 12 updates; split by patient). *5 Nov:* data built
   (627 423 training windows; dev and test ~98 k each); smoke failed once on CUDA memory in the
   final evaluation (ours: Boxes' evaluation batch of 128), fixed (batch 32), **SMOKE OK**.
   Fixed-order sweep pre-registered (PLAN "MIMIC-IV fixed-order sweep — pre-registered 5
   November"): n_h 1-3 x 5 runs, 32 000 steps, ~28 h, `work/run_mimic_order.sh`; prediction NO
   GAIN. *7 Nov, result:* **NOT CONVERGED** (n_h = 2 rose +0.035 over the last quarter); late E
   0.827 / 0.854 / 0.869 (gains +0.027, +0.041, 4/5 above each); every comparison leans towards
   more factors (post hoc, not claimed); one n_h = 1 run failed to extrapolate. Prediction NO GAIN
   not decided. Registered 64 000-step rerun (~60 h) **deferred until after the end-semester
   review**. Per-medicine scores of the 15 models done 7 Nov (F1 0.987-0.989; the gain from more
   factors is on long / busy histories and comes almost all from the second factor). Gate on
   MIMIC (pre-registered 7 Nov), *8 Nov, result:* γ 0.003 chosen on dev; **ACCURACY WITH SAVING**,
   prediction held: late E median 0.843 (bar 0.839; [0.770, 0.840, 0.843, 0.845, 0.877]) at median
   order 1.65 (5/5 ≤ 2.0, [0.57, 1.00]); p 0.111 below fixed 3. Thin: the 3 new runs alone median
   0.840; seed 4 weak at W12; accuracy per factor on the fixed-1/fixed-2 line, not above it;
   notional, untimed. Layers 2.0–2.2 / 1.2–1.3 again. End-semester report and deck v3 done (8 Nov).
   **Next, after the review:** (a) pre-register the layer at the gate's order on MIMIC — settle the
   rounding first ("rounded up" gives [3, 2]; nearest gives [2, 1]) — train and time against fixed 3;
   (b) the 64 000-step fixed rerun (registered, deferred); (c) test split, every saved model, once.
   *11 Nov, audit (`claude/AUDIT_2026-11-11.md`, a proposal — not adopted):* every MIMIC decision rests
   on 1 000 validation examples. **Next action (registered 11 Nov, report only, ~2–3 h, no training):**
   `python work/rescore_mimic_full.py --data_dir ~/mimic_task/v1` (smoke first: `--limit_models 1
   --per_w 500`) → `results/mimic_rescore.json`, `_summary.txt`. Then decide on the audit's Phase 1
   (per-layer grid, pruning baseline, gate with context, depth, A5 at two factors) before any new
   gate run. Also 11 Nov: Boxes fixed-order figure/text moved to late averages (0.799 / 0.872 / 0.897);
   "a third factor adds nothing" withdrawn; report and slides v7.
   *11 Nov, re-score result (24/24 verified; 59 235 fresh examples):* fixed 0.824 / 0.879 / 0.885, gate
   γ 0.003 0.859 at 1.65. "Within 0.03 of fixed 3" supported (by 0.004; prediction held). But: two and
   three factors indistinguishable (p 0.50); gate below fixed 2 and on the fixed-1–fixed-2 line; the γ
   choice is a knife edge on fresh examples; run-to-run variation (one weak run per configuration)
   is the limit. *12 Nov:* both decided — report and slides v8 carry the re-scoring; **the audit's
   Phase 1 is adopted** (PLAN.md, "Plan change, 12 November").
   *13 Nov, grid result (30 runs, 20.8 h):* all three predictions held. Q1 FIRST LAYER (pooled p 0.001);
   Q2 the cheapest shape within 0.03 of the best is the gate's [2, 1]; Q3 [2, 1] keeps accuracy at the
   narrower MLP. Post hoc: accuracy depends on the first layer having two factors (0.745 / 0.877 /
   0.889 by first-layer order) and not on the second layer's order (0.863 / 0.872 / 0.870). Audit item 9
   corrected: the gate is cheaper than the nine-shape grid, not dearer.
   **RUNNING / NEXT (a), registered 13 Nov:** depth screen on Boxes, `work/exp_boxes_depth.py`
   (`--selftest`, `--smoke`, then `nohup python -u work/exp_boxes_depth.py > results/boxes_depth.log 2>&1 &`):
   4 layers, uniform one v uniform two, 5 runs each, ~8 h → `results/boxes_depth.json`, `_summary.txt`;
   *14 Nov, result:* **ORDER MATTERS AT DEPTH** — [1,1,1,1] 0.753, [2,2,2,2] 0.890 (+0.137, p 0.075); my
   prediction (not shown) failed; depth does not replace the second factor. **RUNNING / NEXT: stage B,
   registered 14 Nov:** `work/exp_boxes_place.py` (`--selftest`, `--smoke`, then
   `nohup python -u work/exp_boxes_place.py > results/boxes_place.log 2>&1 &`): one two-factor layer in
   position 1–4 (20 runs) and the gate at γ 0.006, no search (5 runs), ~19 h → `results/boxes_place.json`;
   *15 Nov, result:* **FIRST LAYER ONLY** ([2,1,1,1] 0.881 ≈ [2,2,2,2] 0.890; others 0.76–0.79 ≈ [1,1,1,1])
   and **GATE PREDICTS** (layer 1 in 5/5 runs, layers 2–4 ≤ 0.002; 0.896 at 1.18 factors; γ not searched).
   Both predictions held. *15 Nov, ablation + timing result:* **POINTS TO LAYER 1** (drop 0.67–0.92 for
   layer 1 in 5/5, |drop| ≤ 0.013 for layers 2–4; mean β does not point, 3/5) — so train-full-then-ablate
   finds the placement as cheaply as the gate; my prediction failed. **MEASURED SAVING** [2,1,1,1] v
   [2,2,2,2]: 31% batch-64 inference, 16% batch 1, 44% training step. *15 Nov, switch-off results:* Boxes **CUT KEEPS ACCURACY** (layers 2–4 off
   together: drop 0.002–0.029, 5/5; a trained [2,2,2,2] contains a working [2,1,1,1]). MIMIC **BOTH LAYERS**
   (fixed-2: layer 1 drop 0.80–0.91, layer 2 0.28–0.88; my FIRST LAYER prediction failed) — and switch-off
   overstates need there (one of three factors off destroys a fixed-3 model, yet fixed-2 trains as well).
   *16 Nov, MIMIC [2,1] v [1,2] result:* PLACEMENT **NO CLEAR DIFFERENCE** (+0.023; my
   FIRST LAYER prediction failed); **[2,1] KEEPS** fixed-2's accuracy (0.8655 v 0.8793), [1,2] LOSES (0.8422; two
   of five runs lost a history length). The gate's reading beat switch-off as a guide on MIMIC; the first-layer
   claim stands for Boxes only. *16 Nov, MIMIC timing result:* [2,1] v [2,2] **MEASURED SAVING** 16% at batch-32
   inference (0.836, 0.814–0.888) and 24% per training step (0.759); batch 1 **NO CLAIM** (0.888, 0.801–0.951).
   *17 Nov, S₃ at four layers:* registered verdict **BASELINE FAILS** ([2,2,2,2] 3/5 by
   final checkpoint; both misses are last-step dips, late average 0.994/0.996 — my design error, final checkpoint
   instead of late averages). [1,1,1,1] solved **5/5**, so ORDER MATTERS AT DEPTH is excluded; my prediction failed.
   Post hoc: DEPTH SUFFICES. Controls AS PUBLISHED. Nothing to place on S₃ at four layers.
   **17 Nov, direction:** the medical application is drug-driven lab prediction with state
   tracking in between (`claude/MEDICAL_APPLICATIONS.md`; PLAN.md "Medical application, decided 17 November", steps
   1–5). Group line paused after A₅. **RUNNING / NEXT, registered 17 Nov:** (a) *18 Nov, A₅ result:* BASELINE FAILS (four layers 0/5 and 0/5,
   all on the plateau); controls ONE LAYER NOT LEARNED ([3] 1/3; one [2] at 0.964). Our budget/optimisation, not the
   architecture. The registered 48k retry is deferred (amendment in PLAN.md); group line paused.
   (b) *18 Nov, lab-signal screen result:* **NO SIGNAL** (signal only for glucose,
   +0.015; active-now never beats ever-started, 0/5). Drug-driven lab prediction is dropped as registered.
   *19 Nov, INR screen:* **NO SIGNAL** (F4 − F1 +0.0045; labs alone 0.909). Lab prediction closed as an application
   (6 labs, 0 usable). Heparin–PTT screen dropped before running (feedback loop; would not test state tracking).
   *19 Nov, census:* **T1, T2, T3 all VIABLE** (31.5% stopped; 16,300 alert episodes ending by a stop; 29,258 ICU
   stays with ≥ 2 drips at once and ≥ 20 rate changes). Builder must drop fluids from T3 and topical routes from T2.
   **RUNNING / NEXT, registered 20 Nov:** the benchmark builder (`work/state_bench_build.py`):
   `python work/state_bench_build.py --selftest`; smoke
   `python work/state_bench_build.py --mimic_dir ~/mimic/3.1 --limit_adm 3000 --out_dir ~/mimic_task/state_bench/smoke --summary results/state_bench_build_smoke.json`;
   then `nohup python -u work/state_bench_build.py --mimic_dir ~/mimic/3.1 > results/state_bench_build.log 2>&1 &` →
   streams in `~/mimic_task/state_bench/v1/`, counts in `results/state_bench_build.json`, `_summary.txt`.
   Then: the trainer and a registered model sweep.
   *22 Nov, builder result:* **all checks pass; T1, T2, T3 kept** (T2 5,066 episodes, T3 17,865 stays; ignore-stops 0.5 on
   each; 10 min). My T2 prediction (> 10,000) failed — it compared the builder's sample with the census's full count.
   T2 is thin (315 dev ENDED queries).
   **RUNNING / NEXT, registered 22 Nov:** builder correction (orders that stopped before admission were read as active
   all stay; ours) → rebuild as v2; then shortcut floors on dev (PLAN "Builder correction and shortcut floors"):
   `python work/state_bench_build.py --selftest`;
   `nohup python -u work/state_bench_build.py --mimic_dir ~/mimic/3.1 > results/state_bench_build_v2.log 2>&1 &`;
   `python work/state_bench_floors.py --selftest`; `python work/state_bench_floors.py --streams ~/mimic_task/state_bench/v2`
   → `results/state_bench_floors.json`, `_summary.txt`. Then the trainer and the registered model sweep.
   *23 Nov, results:* v2 OK (657 training orders set aside; checks pass). Floors: T1 SHORTCUT (`bag` 0.9542; my prediction
   failed), T2 NEEDS TRACKING, T3 SHORTCUT (`recent32` 0.9846; prediction failed); long memory is rare (< 0.5% beyond 512
   tokens). **Amended** (my error: the registered hard subset held one kind only): a SHORTCUT task is judged on the queries
   its shortcut cannot see, both kinds, at least 500 each. **NEXT:** re-run `python work/state_bench_floors.py --streams
   ~/mimic_task/state_bench/v2` (seconds) → judged-subset sizes; then the trainer and the registered model sweep.
   *23 Nov:* re-run as predicted (T1 6,260 / 30,406; T3 644 / 3,783; T2 all 1,038). **RUNNING / NEXT, registered 23 Nov:**
   the model sweep (PLAN "Model sweep on the clinical state-tracking benchmark"; `work/state_bench_train.py`):
   `--selftest`; `--smoke` (fixes the steps by the registered rule); then
   `nohup python -u work/state_bench_train.py --steps_med <S> --steps_icu <S> > results/state_bench_sweep.log 2>&1 &`.
   *24 Nov:* sweep running (44/60 runs at 13:40). **Clinical demo for the guide built** (PLAN \"Clinical demonstration tool\"):
   after the sweep, `python work/clinic_export.py --mimic_dir ~/mimic/3.1`, then `python work/clinic_app.py` and open
   http://127.0.0.1:8765 (local only). Next after the sweep: summary and verdicts; timing of [2,1] v [2,2] on these streams.
   *24 Nov, sweep result:* 60/60. ORDER NO CLEAR DIFFERENCE on T1–T3 (T1 +0.026, p 0.028); [2,1] KEEPS 3/3; gate not run (by
   the registration). Report-only: counting queries — [1,1] at chance (0.495), [2,1] 0.783, [2,2] 0.707, decay 0.943,
   transformer 0.940; T3 long gaps — delta-rule models about 1.0, transformer 0.82. **NEXT:** (a) LSTM med rerun at 20,000
   steps (registered remedy, about 1 h); (b) timing of [2,1] v [2,2] (and [1,1]) on these streams, to register; (c) a
   balanced counting subset (overlap-exposed queries, both kinds) — post hoc on dev from the saved models, then one
   confirmatory test on the test split at the end; (d) the demo: export, then run the app.
   *25 Nov:* demo runs on the laptop (12 validation stays; medians picked). (a) done: LSTM at 20,000 steps converged, T1 0.907;
   **[2,2] BETTER than the LSTM on T1** (+0.044, p 0.004); T2 verdict unchanged ([2,2] WORSE than the LSTM). **NEXT:** (b) timing study.
   *28 Nov, guide meeting:* ground the work in standard, labelled benchmarks (PLAN.md "Guide meeting and the December
   plan"; plan document https://claude.ai/artifact/8XnYVuK1kRYZZ8hMw5swzZ). No guide meeting in December; decisions are ours.
   December, in priority order: literature review (Claude drafts, Utkarsh reviews; all December work is ours) > Chomsky hierarchy (Grazzi et al.'s protocol; our own
   generators) > MultiWOZ 2.1 (TRADE reproduced, then its GRU encoder swapped for our layer) > clinical timing > catbAbI >
   YAIB on MIMIC-IV (mortality 24 h, AKI). **RUNNING / NEXT, registered 28 Nov:** the clinical timing (PLAN.md "Timing on
   the clinical state-tracking benchmark"): `python work/time_state_bench.py --selftest`, then
   `python -u work/time_state_bench.py > results/state_bench_timing.log 2>&1` (under an hour, GPU idle). Next code: the
   Chomsky hierarchy generators and their check against Grazzi et al.'s samples.
   *28 Nov, timing result:* **MEASURED SAVING on all six** ([2,1]/[2,2]: batch 0.782 / 0.789, single stream 0.847 / 0.813,
   training step 0.646 / 0.614, med / icu); all three predictions held, the single-stream one for a wrong reason (streams
   of a few hundred tokens). Report only: Transformer, LSTM and decay are faster than our pure-PyTorch DeltaProduct; no
   cross-architecture speed claim. Literature review drafted (https://claude.ai/artifact/WR2tFxkB8GjjTZbtEzmm4T). **NEXT:**
   Chomsky generators (GPU from about 4 Dec); downloads: bAbI v1.2 (original host now behind a browser check), MultiWOZ
   2.1 (done), MultiWOZ 2.4.
   *28 Nov:* downloads done (bAbI v1.2 from ParlAI's copy, SHA-256 as ParlAI publishes; MultiWOZ 2.1 and 2.4). Chomsky
   generators done and checked (30,000/30,000 agree with Grazzi et al.). *12 Dec:* nothing ran 28 Nov - 12 Dec; plan slipped
   two weeks. **RUNNING / NEXT, registered 12 Dec:** Chomsky trainer and smoke (PLAN.md "Chomsky-hierarchy benchmark:
   generators, trainer and smoke"): `python work/exp_chomsky.py --selftest`, then `python work/exp_chomsky.py --smoke`
   → `results/chomsky_smoke.json`; the budget rule there decides which runs fit before 19 December.
   Older items, 12 Nov (done or superseded): (b) if order still matters, placement of the second
   factor at depth, with the gate as predictor; (c) MIMIC swap [2,1] v [1,2], ~14 h, which also builds
   and times [2,1] on clinical records. Pruning and gate-with-context wait on (a), (b).
   MIMIC data never enters the repo, a synced folder or any online service,
   Claude included: code here, runs local, aggregates back. n2c2 CMED unavailable.
6. **Later:** revise the mid-semester report; small-batch overhead; A₅.

*The record below is how the queue got here.*

**Decided 8 Oct — stopping rule applied, not amended** (PLAN Part 3e, Part 7).
13/20 exact stands as the per-token result. Main deliverable is now a layer whose
order is learned by the gate and then built at that size, so the saving can be
timed with existing kernels; per-token savings become the extension.

**Amended 11 Oct** (PLAN Part 7, "Review, 11 October"): main deliverable is now
the per-token gate with ragged expansion at inference and a measured speedup.
Queue: (1) ragged expansion — *built*, run `work/check_ragged.py`; (2) save a
trained arm-B model and check accuracy through Path B — *built 12 Oct*:
`exp_gate_train.py --save_dir`, `work/check_ragged_trained.py` (T0 reload, T1 same
accuracy and >= 99.9% identical predictions on every path, T2 mutant must fail;
timing with the learned gate inside the forward pass). *Done 13 Oct*
(PLAN, "Trained models through the ragged path"): both trained models pass
every check; ragged runs at 0.80 (32×512) and 0.73–0.74 (32×2048) of the best
4-factor layer with the real gate. Caveat: sequence accuracy drops slightly
(0.9795 → 0.9595, 0.9965 → 0.9940). On the untrained model T1 fails (90%
agreement) but T3 and the margin check show bf16 ties, not a bug;
(2b) optional — test whether the sequence-accuracy drop is training-rounding
(e.g. score the float64 reference recurrence's predictions as a third path);
(3) restart rule — *done 14 Oct: 18/20 exact [0.70, 0.97], meets the bar; restarts are now the standard training procedure (24 restarts, 3% extra steps; one miss; PLAN "Restart rule")*; (4a) Boxes order sweep — *done 14 Oct: ORDER MATTERS*
(E median 0.810 / 0.915 / 0.889 for 1 / 2 / 3 factors, 2 factors 5/5 above
the 1-factor median; PLAN "Boxes order sweep") → next: the learned gate on
Boxes — *built and pre-registered 22 Oct* (PLAN "Learned gate on Boxes": hand rule + γ probe on dev, then 5 final runs);
(4) Boxes order sweep → gate on Boxes or chess; (5) A₅ written up as is.
*23 Oct:* learned gate on Boxes — **LOSES ACCURACY** (γ 0.1, 5 runs: median E
0.835, order 1.032; hand rule 0.793, below the bar). The second layer's second
factor is closed in 7/7 γ-0.1 runs; the first layer keeps it on the 100 item words
in 4/7. Review the same day: Boxes E is noisy (constant LR; final-step E swings
~0.03), so decisions now use the **late average** (mean of the last 4 quick
evaluations) and a bar relative to fixed 2's late average (0.872 − 0.03). Next,
pre-registered and amended before running (PLAN "Learned gate on Boxes —
follow-up"): **[2, 1] fixed orders, 8 runs + 3 more fixed-2 references**, then the
gate at **γ 0.001 / 0.003** (3 runs each, a hypothesis test). ≈ 8.5 h, one night.
If [2,1] holds → time it against fixed 2 (first measured saving on a real task).
Still open from 13 Oct: (2b), the sequence-accuracy drop through the ragged path.
*24 Oct:* **[2,1] HOLDS** (median late E 0.877 vs fixed 2's 0.855, 8 runs each;
whole training runs 23.6 vs 33.4 min). Gate at γ 0.001 / 0.003: the γ-scale
explanation fails its pre-registered condition (still falling at 0.001); γ 0.003
chosen on dev → final stage (5 runs, ~3 h). At small γ the gate itself allocates
≈ [2, 1] in 6/6 runs. Next: (i) controlled timing of [2, 1] vs fixed 2 (training
step + inference); (ii) gate final stage at γ 0.003; (iii) (2b).
*24 Oct, done:* γ 0.003 final → **GATE WORKS** (median late E 0.851, order 1.395;
notional — the gated model itself is 5–11% slower than fixed 2). Timing → **[2, 1]
is 21% faster at batch-64 prediction, 10% at batch 1, 27% per training step**
(MEASURED SAVING on all three; pure-PyTorch recurrence, RTX 4050). Next: (2b); cut
the closed factor from a gated model and fine-tune briefly (instead of retraining);
γ set from the task's own loss so it transfers; then the medical task (Synthea first,
PhysioNet applications in parallel).
*25 Oct:* (2b) built and pre-registered — `work/check_seq_accuracy.py`, a third, exact
float64 recurrence path decides between a faster-path fault and rounding sensitivity
(PLAN "Sequence accuracy on the faster path"). Run on the 23 saved S₅ models.
*25 Oct, result:* **UNCLEAR** by the rule, prediction failed. Pooled sequence accuracy
A 0.9891, faster path 0.9706, exact recurrence **0.9956**: exact arithmetic beats both;
the faster path loses ~4x more sequences to bf16 rounding than Path A. Its maths is
proven; the extra loss is numerical and ours to fix. Next: localise it and try a more
accurate kernel for the packed recurrence. The S₅ speed claim must state the sequence-
level gap until then.
*25 Oct:* fix built and pre-registered — `work/check_ragged_fix.py`: tests packing, fusion and
gate flips on our side first, localises the error, and tries float16 and float32-state
kernels (PLAN "Fixing the faster path's sequence accuracy").
*25 Oct, result:* our side CLEAR (packing 100%, fusion 100%, 0 gate flips); the loss is the
bf16 chunk kernel on packed sequences. **Rrec (float32-state recurrent kernel) ADOPTED:**
pooled sequence 0.9956 (Path A 0.9891), 0.63–0.64 of the best 4-factor time. Before any
claim: time a fixed-4 layer with the same recurrent kernel (fair baseline), batch-1 latency,
more models; then make Rrec the faster path's default kernel.
*25 Oct:* fair-baseline timing built and pre-registered — `work/time_s5_kernels.py` (fixed 4
with both kernels; 3 models; batch 1/8/32 x length 512/2048).
*25 Oct, result:* GATE SAVING on all 3 models at the 3 large sizes (≥16k tokens per
batch): 0.70–0.77 of the best fixed-4 time with the same kernels (the kernel itself gives
fixed 4 ~0.88). Small batches (2k–4k tokens) are 18–56% slower: overhead-bound, plus the
faster path's fixed cost. Next: make the recurrent kernel the faster path's default
(+ re-run its correctness checks); optionally cut the small-batch overhead or dispatch
by workload size; then the progress deck.
*25 Oct:* default switched to the recurrent kernel in the layer patch (`ragged_kernel`),
checks C9/C1r/C2r/C6r/C3r/C7r added to `work/check_ragged.py`; pre-registered, awaiting the GPU run.
*25 Oct, result:* **adopted** — check_ragged ALL PASS (recurrent 1.66e-3 from float64);
end-to-end the default reproduces Rrec exactly on seeds 12/13/1040 (0.9925/0.9960/0.9850) and
matches the exact path on every sequence. Next: progress deck; γ from the task loss; Synthea.
The items below are the 8 Oct queue, kept as the record.

**A. Demand-model scoring** — *built 8 Oct*: `--demand model` (S₅ alphabet → ℓ;
A₅ alphabet → 2 for every element; other groups refused). Self-tests T20–T20h;
numbering verified against both data files.
**B. A₅ experiment** — working recipe at p = 1.0 with `--demand model`; 3-seed
probe, then 20. Predicted: 2 factors per token. Fails if it settles at 3 or 4.
  *9 Oct:* first probe 0/3 — the penalty shut every run to 1 factor by step 250,
  before the task was learned (prediction untested). Without the penalty the
  task is learned at 4 by step ~2 000, but the logits then saturate in float32.
  Delayed-penalty smoke: without the wall the logits lock open in float32; with
  the wall the task is learned at 4 and the wall alone closes nothing; whether
  the penalty then trims was not reached (CUDA error at step 7 750). Next: wall
  5 + delay at 20 000 steps, γ 0.1 and 0.3, 3 runs each (PLAN Part 3e,
  "The A₅ experiment, first attempt"). On group tasks this is the only route
  to a per-layer saving: the S₅ mix needs 4 for its 5-cycles.
  *11 Oct, 20k-step result:* no run reached 2 (orders 4, 4, 3.37 at γ 0.1;
  1 (collapse), 4, 3.00 at γ 0.3). Prediction fails for this recipe by the
  pre-registered rule; no 20-run follow-up. A 3-factor exact tracker must be
  using a 3-D representation (rank argument), so the gate stops one spare
  factor short rather than missing the representation. One run gives a
  gate-chosen 3 at 0.9994 → enough to start C (build at 3, time against 4).
**C. Rebuild at the gate's order and time it** — the first measured speedup.
**D. Boxes order sweep** — parallel, Shashwat or cluster.
**Postponed:** restart-recipe reliability run; Path B; attribution of arm B.

*Everything below is the record of how we got here.*

**1. Find what raised the gate's floor from 1 to 2 factors.** The earliest
configuration (`gate_train_p10.json`) reached the exact 1.2985 on seed 1 (two
runs). Nothing since has gone below 2.199, across four later configurations and
37 further runs — but no later run used seed 1 with the initialisation it had.

  a. **Done 1 October — 20/20 MATCH.** Fingerprint (1 step, ~1 min): `--gate_init hf_default --steps 1
     --fingerprint results/gate_train_p10.json`, seeds 1–3, and the same against
     `gate_bias40_more.json`, seeds 4–10. Every line must read MATCH before
     anything long is run.
  b. Reconstruction (7 runs, ~2 h): `hf_default`, seeds 1–3, γ ∈ {0.03, 0.1},
     plus seed 1 at γ=0.03 a second time, dense warmup logging.
  c. If seed 1 recovers 1.2985: walk forward one change at a time on the same
     seeds — float32 gate, then zero output weight, then bias 4.

*Failure condition:* fingerprint MATCH and seed 1 does not recover 1.2985 — the
original was a draw or an unrecorded script change, and there is no regression
to find.

**Result (2 October) — closed, no regression.** `gate_hfinit_p10.json`: the
identical earliest configuration gives 1.2985 once and 2.199 once on seed 1 at
γ = 0.1, and 2.199 / 1.4778 at γ = 0.03. Seed 1 closes 4/4, seeds 2–3 0/8. Which
seeds close is decided in the first ~1 000 warmup steps by whether the gate
saturates fully open (PLAN Part 3e, "Rebuilding the earliest configuration").

**2. Establish the gate's success rate over runs.** ≥20 runs on the chosen
configuration, reported as `k/n` with an interval. 3/10 cannot go in a document.
Since the seed decides closure, replicate over **distinct seeds**, not repeats.
First lever tested (2 October): a logit wall. It removed saturation (0/20) but
did not raise closure (8/20 vs 10/20 without) and slowed learning, so it is
dropped. Two findings from that run now lead (PLAN Part 3e, "The logit wall"):
**(a)** most closed runs lose accuracy only at hard-gate evaluation — fix first:
evaluate soft and hard, and train with hard (straight-through) gates once the
penalty has ramped; **(b)** the warmup locks factors open by more than
saturation — next lever: penalty from step 1.
*Run 3 Oct (6 seeds, `gate_hard_6seeds.json`):* hard gates from step 12 000 did
not raise usable runs (1/6 vs 2/6) and shocked training at the switch (seed 13:
loss 0.004 → 0.937, ended 0.983); only 4/12 runs closed by step 12 000, so the mismatch test
had no collapsed runs to explain. Seeds do not reliably repeat closure. PLAN Part
3e, "Hard gates late in training".
Candidate levers once the baseline is known: when the penalty switches on and
how it ramps, the gate's initial bias, PonderNet-style halting (every step
receives gradient), and a curriculum on the demand mixture.

**Stopping rule (pre-registered 3 Oct, PLAN Part 7):** after hard-gate training
and penalty-from-step-1 have each been tried, fewer than 15/20 usable runs
(corr ≥ 0.99 and hard token ≥ 0.99) at p = 0.10 puts the per-token gate on hold
and makes the per-layer learned order the main deliverable. Today: 4/20.
**Penalty-from-step-1 probe (6 Oct, 3 seeds):** arm A 0/3 usable — stopped by the
pre-registered rule; arm B (open start, hard gates and penalty from step 1, first
factor always on) **3/3 at the exact 1.2985** with accuracy ≥ 0.9992 — earns the
full 20 seeds. A same-seed smoke of B had not escaped by step 2 500, so this is
still a race. PLAN Part 3e, "Penalty from step 1".
**Arm B on 20 seeds (7 Oct, `gate_early_B20.json`): 13/20 usable, all 13 exact
(1.2985, token ≥ 0.9986).** Every failure under-allocates 5-cycles and never
learns the task; the outcome is visible at step 500. **Stopping rule triggered**
(13 < 15). Decision pending: apply it (per-layer becomes the main track) or
record an amendment with its reason before any further run. PLAN Part 3e,
"Arm B on 20 seeds".
*Built 6 Oct, not yet run:* `work/run_gate_early_penalty.sh` — 20 seeds, two arms:
(A) pre-repair start, soft gates, penalty from step 1; (B) open start, hard
straight-through gates and penalty from step 1. ~11 h. Both arms keep the first
factor always on (`--min_order 1`, new 6 Oct): without it, a 500-step smoke of
arm A closed every factor by step 250 (order 0.07, loss at chance) — penalty
from step 1 drives the gate shut before the task is learned, and a layer at
order 0 writes nothing.

**2b. Per-layer learned order prototype** on A₅ / S₅ alphabets — should find 2
and 4. Shortest path to a measured speedup.

**3. Order sweep on Boxes:** (run in parallel if Shashwat or the institute
cluster can take it) DeltaProduct at `n_h ∈ {1, 2, 3}`, three seeds
each. This decides whether natural-language entity tracking is a setting where
adaptive order can help at all. If `n_h = 1` already matches `n_h = 2`, it is
not. Then train the gate there and check whether operation tokens receive more
factors than description tokens.

**4. Ragged expansion, and a measured wall-clock number.** There is now a real
learned allocation to exploit (2.199 against a ceiling of 4). A per-level
capacity router in the spirit of Mixture-of-Depths is the natural design,
because static tensor shapes are the whole reason it can pay.

**5. Re-run the matched-compute sweep over runs**, so §5.1's mid-range entries
mean something, and finish the census on the remaining alphabet cells.

**6. Known-answer tests for `effective_cost` and the A₅-ceiling calculation.**
Both are derived statistics that entered documents without one, and two
statistics of that class have already turned out wrong.

**7. Re-run S₃** so the reproduction has a log behind it (the console log was
not kept; only a checkpoint directory survives). Five minutes.

**8. Length extrapolation for `fixed3` at p = 0.1**, and the p = 0.5 re-run at
60 000 steps. Both need a `--k_test` flag that does not exist yet, plus a
512-length heterogeneous dataset.

---

## Broader applications to try (discussion, 3 Oct)

Exploring is not claiming: try these, claim only what is measured.

- **bAbI-style / Boxes-style entity tracking QA** — closest to what works; cheap,
  trainable from scratch on 6 GB.
- **SQuAD** — mainstream extractive QA. Mostly recall, little state change, so
  expect little from order; still a useful check of the layer on ordinary text,
  and the gate's allocation shows which tokens it treats as expensive.
- **Situation tracking over update streams (e.g. a disaster-response RAG
  system)** — reports arrive as updates (road closed, shelter full, resource
  moved); a query needs the *current* state, which plain retrieval gets wrong
  when facts go stale. Most tokens are filler and a few are updates:
  heterogeneous demand, the regime where per-token order should pay. Start with a
  synthetic Boxes-like generator in that domain.
- **Building occupancy from WiseNET** (Marroquin et al., Data in Brief 2019;
  6 indoor cameras, 77 annotated people tracks, building model with rooms and
  doors). Not as a vision task: derive the event stream (person enters/leaves a
  space, groups merge/split) from the ground-truth annotations and ask "who is
  in room X now". Real movement data for Boxes-style tracking; links to the
  disaster idea (who is still inside during an evacuation). Too small to train
  on: use as a real test set, train on a simulator of the same building. First
  check: do the annotations give identities across cameras?
- **Chess board-state tracking** — already the Part 7b application target.

## Deferred deliberately

**The additive input pathway** (arXiv:2609.18966). Worth testing, but it targets
the high-demand regime, which the census showed is not the blocker it was
believed to be and which adaptivity does not target anyway.

**SCONE, ProPara, NPN-Cooking.** The right second and third domains after Boxes,
but only once the gate is reliable and the Boxes order sweep says the order
matters there.

---

## Deliverables that exist

- `report_sept2026/` — mid-semester report, LaTeX sources and PDF, 54 pages.
  Chapters 1–5 total 30 pages. Front matter carries both authors.
- `presentation/Major_Project_Mid_Presentation.pptx` — 22 slides with speaker
  notes, matching the report's numbers.
- `work/make_figures.py` — every figure, regenerated from `results/*.json`.
  `--report` for the report, and a slide variant with larger fonts in
  `figures/slides/`.
- `results/boxes_hybrid.json` — the Boxes numbers, transcribed from the notebook
  on the `nlp_experiment` branch. **Ask Shashwat to commit the run's own
  `hybrid_results.json`**, which also carries the training curves.

### Still to do on the documents

- The report and the deck both state the results above correctly, including the
  caveats. If any number changes, regenerate figures first, then edit the
  chapter, then rebuild.
- Report placeholders: the guide's designation on the certificate, and the
  declaration date.
- `PROGRESS_REPORT.md` predates the γ sweep and Boxes; `PLAN.md` v7 is the
  current record.
