# Open work — the live queue

**As of 12 December 2026.** What is running, what comes next, and what is deliberately deferred, with commands.
The current state of the project is in `STATUS.md`; the full record in `PLAN.md`. When an item finishes, its
result goes into PLAN.md (dated entry) and STATUS.md in the same step, and the item leaves this file. The queue as
it stood from 3 October to 12 December is kept in `archive/OPEN_WORK_history_to_2026-12-12.md`.

Every item: registered in PLAN.md before it runs, self-test and smoke first, one GPU job at a time.

---

## Now

### 1. Chomsky hierarchy (GPU until 19 December)
Registered 12 Dec (PLAN "Chomsky-hierarchy benchmark: generators, trainer and smoke").
Smoke done 12 Dec; the budget rule decided the December runs (PLAN "Chomsky-hierarchy smoke — result, 12 December").
**Now — locate the gap in our pipeline** (attribution stops 16 Dec). Step B: PIPELINES DIFFER — their code 0.788 /
0.984 / 0.985 (median 0.984) against ours 0.899 / 0.906 / 0.966 on the same setting. Next (Claude to build and
register): their DeltaNet model inside our trainer, run in their environment; then, if needed, their data stream
in our trainer. Their environment `~/venvs/grazzi` and clone `~/ext/unlocking_state_tracking` were deleted on 28 Dec for disk space (closed work).
  **14 Dec, overnight — swap test C** (PLAN "Swap test C"), no venv active:
  Done 14 Dec: C2 0.810 / 0.887 / 0.888 (padding excluded); C1 failed on my wiring error (fixed).
  14 Dec: the C1 rerun stopped at their model's first backward pass (needs the backward inside autocast); amended.
  Done 14 Dec: swap C — TRAINER OR DATA (their model 0.870, ours 0.924 in our trainer); our model and library cleared.
  Done 14 Dec: test D — NOT FOUND (their model 0.895); our model with their conventions 0.927 / 0.989 / 0.997.
  Done 15 Dec: parity under protocol v2 (20 runs) — best of 3 at the published level for dp2–dp4, medians low.
  Done 15 Dec: modular-arithmetic smoke — self-test 16 checks, 14/14; 5 runs projected 47.0 h (≤ 55 h), all seeds now.
  16 Dec: dp1 0.347–0.485 (prediction failed); dp2 0.591 / 0.813 / 0.906 so far. Stop after dp2 (about 14:00).
  Done 16 Dec: dp2 complete (median 0.592, 1/5); job stopped before dp4; test E smokes clean; E1 cut to 2 runs by
  the budget rule.
  Done 17 Dec: test E — SAME (their code 0.400, 0.448); NOT THE OFFSET (at '=' 0.426, 0.463, 0.464); pipeline cleared.
  Done 18 Dec: modular arithmetic v2 table complete (dp4 median 0.466; prediction of 15 Dec failed).
  **Next, in order (PLAN "Decisions for December and January", 17 Dec):**
  Done 20 Dec: S1 — UNCLEAR ([2,1] 0.559 against [1,2] 0.505, p 0.40); prediction failed; the gate on modular
  arithmetic not registered.
  Done 23 Dec: H2 test 1 — UNCLEAR (14/30 against 12/30, p 0.40); prediction failed.
  H2 test 1 closed 23 Dec without the extra parity runs (Utkarsh agreed).
  0. **WikiText-103 + supervised SQuAD (first, decided 28 Dec; PLAN, same date).** Done 29 Dec: their code cloned to ~/ext/FLINT-EGAM at aa5e577,
     all self-tests pass on the laptop (after the `models.py` fix, PLAN 29 Dec), data in ~/squad_study. Smoke and speed check done 29 Dec
     (PLAN "SQuAD study: smoke, speed check and two fixes"). **Next:** with `mp` active and `PYTHONPATH=~/ext/FLINT-EGAM:<repo>/work/squad`,
     the tests, `python work/squad/study.py --root ~/squad_study --smoke` again, then `--seeds 1234` (about 3 days), then decide on seeds 1235 and 1236.
     **Resumed 31 Dec as our reruns** (PLAN, 31 Dec: diagonal 31.997 against 40.739, not explained):
     `nohup python study.py --root ~/squad_study --seeds 1234 >> ~/squad_study/run_seed1234.log 2>&1 &` (about 2.5–3 days); issue to the authors
     posted 1 Jan 2027 (github.com/Brain-Inspired-Computing-Lab/FLINT-EGAM/issues/1), awaiting a reply; then decide seeds 1235 and 1236.
  1. **YAIB on MIMIC-IV** (PLAN "YAIB before MultiWOZ" and "YAIB installed; demo passes"): install and demo done 23 Dec.
     Cohorts built 24 Dec. Step 1 (GRU, one repetition) 25 Dec: AUROC reproduced, AUPRC not. Plan amended 25 Dec. Now, in
     order: checks done 25 Dec (all pass); kidney-injury smoke done; runs use the resumable `work/yaib/run_cv.sh` (`run_baselines.sh` is retired); step 1b (GRU,
     mortality, 5 x 5) done, REPRODUCED; step 1c (GRU, kidney injury) done, AUPRC above the band;
     dropout pilot done (it helps); tuning with dropout done 29 Dec (PLAN, same date; [1,1] and [2,2] chose width 32); **after the SQuAD study** `work/yaib/final.py ... --trials 4 --models 1-1,2-2` (4–5.5 days for 5 repetitions: decide 3 or 5 before starting),
     then `--score`; [2,1] only if question A is YES or it has the lowest validation loss.
  **Dropped 26 Dec:** the S₄ test (its prediction was wrong, PLAN "Second correction to the demand model") and H2 test 2.
  **Optional, about 2.5 h, not registered:** S₅ with three and four factors without the short convolution (PLAN "Review of the September to
  November claims", point 5).
  **Registered 26 Dec, optional, after the kidney-injury run (about 4 h):** parity with the answer read at the last bit, `mp` active:
  `nohup python -u work/exp_chomsky.py --task parity --models dp1 --seeds 11,12,13,14,15,16,17,18,19,20 --setting grazzi_repo --answer at_last --pad_to 256 --backward_in_autocast --out results/chomsky_parity_atlast.json > results/chomsky_parity_atlast.log 2>&1 &`
  **Before any paper:** Boxes with every choice on dev and one final test reading.
  **To write:** Pay at the Event and Howe in the literature review; the research-direction document (H2's result, the novelty
  table and the paper outlook are out of date).
  2. **SCONE** (chosen 28 Dec; PLAN, same date): `work/exp_scone.py`. First, on the GPU after the tuning: longer training on Tangrams with `--relabel`; broken versions for the
     self-test; then a registered pilot (3 runs, with the blind control). Fixed shapes before the gate. Dropped if no model gets clearly beyond the control.
  3. **MultiWOZ TRADE reproduction** after SCONE (set-up from 19 Dec, no GPU): TRADE's own code first, unchanged
     (rule of 18 Dec).
  Then MultiWOZ from 19 Dec. Later: the factor-count / length-generalisation hypothesis, with more runs.
  **16 Dec:** time limit — decide the Chomsky protocol whatever D shows (registered then).
  Done 13 Dec: step A PIPELINE SUSPECT; authors'-model check NOT EXPLAINED; float32 rules out precision. Modular
  arithmetic paused (dp1 as run: 0.117, 0.219).
The original December plan, kept until the check decides:
- **a. Parity, in full, now** (4 models × 3 runs; about 7.5 h of training plus evaluation):
  `nohup python -u work/exp_chomsky.py --task parity --models dp1,dp2,dp3,dp4 --seeds 1,2,3 --out results/chomsky_parity.json > results/chomsky_parity.log 2>&1 &`
  The `--out` file is resumable: finished runs are skipped on relaunch.
- **b. Fix the projection defect** (Claude, while parity runs): time one evaluation after a warm-up evaluation, so the
  estimate excludes Triton compilation; re-estimate from the parity log's real evaluation times. Changes no rule.
- **c. Modular arithmetic, dp1, dp2, dp4** (dp3 dropped by the rule; about 25 h of training):
  `nohup python -u work/exp_chomsky.py --task mod_arith --models dp1,dp2,dp4 --seeds 1,2,3 --out results/chomsky_mod_arith.json > results/chomsky_mod_arith.log 2>&1 &`
- **d. Brackets dp1** (about 17 h of training for 3 runs; peak 3.04 GB, fits) — only if the corrected estimate says it
  ends by 19 Dec; otherwise January:
  `nohup python -u work/exp_chomsky.py --task mod_arith_brackets --models dp1 --seeds 1,2,3 --out results/chomsky_brackets.json > results/chomsky_brackets.log 2>&1 &`
- **e. Brackets dp4 → January**, after an amendment that makes it fit 6 GB (for example batch 1024 as two accumulated
  halves of 512), registered with its reason and a check that one accumulated step equals one full step to rounding.
  To decide.
- **f. Cycle navigation and even pairs** (about 8 h for cycle navigation): only if the budget leaves room after a–d;
  otherwise January.
- Results are read as registered: best of 3 beside the published table, median and k/n solved.

### 2. Guide email, mid-December
Minutes of 28 Nov, the plan document, the literature review, the clinical timing result, and the Chomsky status.
Claude drafts when Utkarsh asks.

### 3. Literature review
Drafted (https://claude.ai/artifact/WR2tFxkB8GjjTZbtEzmm4T). Utkarsh to review.

---

## Next

### 4. MultiWOZ (from about 19 December)
Downloads done (`~/bench_data/MultiWOZ_2.1.zip`, `MULTIWOZ2.4.zip`).
- a. Register: reproduce TRADE on 2.1 (published 45.6% joint goal accuracy) and 2.4 (55.05%), tolerance fixed at
  registration; our reruns labelled apart from the published numbers.
- b. Fetch what TRADE needs: GloVe and character embeddings.
- c. Swap TRADE's GRU encoder for our layer, everything else fixed; fixed orders first, then [2,1] and a timing.

### 5. January (overnight GPU runs)
- **H2, cost of order beyond the demand** (PLAN "Cost of order beyond the demand (H2)", registered 16 Dec), after
  test E and the modular-arithmetic table:
  1. Done 17 Dec (Claude): setting `grazzi_parity_cfg`, answer convention for even pairs and cycle navigation, dp5;
     self-test 19 checks, 17/17. After dp4, `mp` active: `python work/exp_chomsky.py --selftest`, then
     `python work/exp_chomsky.py --smoke --tasks even_pairs --models dp1,dp2,dp4 --setting grazzi_parity_cfg --answer grazzi --pad_to 256 --backward_in_autocast --out results/chomsky_smoke_h2_even.json 2>&1 | tee results/chomsky_smoke_h2_even.log`
     and the same with `--tasks cycle_nav --models dp2,dp3,dp5` (`..._h2_cycle`).
  2. Test 1, one chained job after the smokes (parity appends seeds 16–20 to protocol v2's file; secondary curve
     measures added 20 Dec):
     `nohup bash -c 'python -u work/exp_chomsky.py --task parity --models dp1,dp2,dp4 --seeds 11,12,13,14,15,16,17,18,19,20 --setting grazzi_repo --answer grazzi --pad_to 256 --backward_in_autocast --out results/chomsky_parity_v2.json; python -u work/exp_chomsky.py --task even_pairs --models dp1,dp2,dp4 --seeds 11,12,13,14,15,16,17,18,19,20 --setting grazzi_parity_cfg --answer grazzi --pad_to 256 --backward_in_autocast --out results/chomsky_even_pairs_h2.json; python -u work/exp_chomsky.py --task cycle_nav --models dp2,dp3,dp5 --seeds 11,12,13,14,15,16,17,18,19,20 --setting grazzi_parity_cfg --answer grazzi --pad_to 256 --backward_in_autocast --out results/chomsky_cycle_nav_h2.json' > results/h2_test1.log 2>&1 &`
  3. Test 2: read Terzić et al.'s Section 4.2, Appendix D.1 and code; fix A₅-with-12-generators format by a dated
     amendment; reproduce n_h = 4 (5 runs); then n_h 2 against 4, 10 runs each.
- **Grazzi et al.'s paper setting for modular arithmetic:** decided 17 Dec — no full sweep; the two-run first cut only
  if a January night is free.
- **H1, placement** (first layer): register after reproducing DeltaProduct's one-factor depth counts (S₃, A₅).
- **Chomsky leftovers** by the budget rule; then the gate on cycle navigation and even pairs (predicted orders:
  parity 1, cycle navigation 2, even pairs 1).
- **catbAbI** from bAbI v1.2 en-valid-10k (`~/bench_data/tasks_1-20_v1-2/en-valid-10k`, SHA-256 as ParlAI
  publishes). Published: Fast Weight Memory 96.75%, Transformer-XL 87.66%, LSTM 80.88%.
- **YAIB on MIMIC-IV** (mortality at 24 h; acute kidney injury). First check that its ricu pipeline supports
  MIMIC-IV 3.1; the ICU tables must be downloaded (PhysioNet credentials).
- **SQuAD-based update chains**: design and register.
- **Guide**: one-page summary, early January (wording limits: PLAN, 28 Dec, SCONE entry).

---

## Deferred deliberately (registered or proposed; each needs a dated entry before it runs)
| Item | Why deferred |
|---|---|
| MIMIC fixed-order rerun at 64 000 steps (~60 h) | registered 7 Nov; after the re-score it matters less than more runs |
| A₅ at four layers, 48 000-step retry | 18 Nov amendment; group line paused; the fix may not be steps alone |
| Gate with context (convolved features as gate input) | 11 Nov audit; would test whether per-token allocation can become systematic |
| Penalty timing (strength in the first few hundred steps) | 31 Oct; on MIMIC and Synthea the allocation was not set early, so its design needs care |
| Balanced counting subset on the clinical benchmark | 24 Nov; post hoc on dev from saved models, then one confirmatory test-split run |
| Test-split evaluation of every saved model | once, at the end |
| A fused kernel for our layer | needed before any speed comparison with other architectures |

## Documents
- Report, slides and LaTeX: edited only when asked. December results enter the final report once their verdicts
  are recorded.
- Draft project instructions for the claude.ai project (pointing to STATUS.md): `claude/PROJECT_INSTRUCTIONS.md`
  in the project; Utkarsh pastes them into the project settings.
