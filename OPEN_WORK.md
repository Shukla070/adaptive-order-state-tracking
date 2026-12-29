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
- **Chomsky leftovers** by the budget rule; then the gate on cycle navigation and even pairs (predicted orders:
  parity 1, cycle navigation 2, even pairs 1).
- **catbAbI** from bAbI v1.2 en-valid-10k (`~/bench_data/tasks_1-20_v1-2/en-valid-10k`, SHA-256 as ParlAI
  publishes). Published: Fast Weight Memory 96.75%, Transformer-XL 87.66%, LSTM 80.88%.
- **YAIB on MIMIC-IV** (mortality at 24 h; acute kidney injury). First check that its ricu pipeline supports
  MIMIC-IV 3.1; the ICU tables must be downloaded (PhysioNet credentials).
- **SQuAD-based update chains**: design and register.
- **Guide**: one-page summary.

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
