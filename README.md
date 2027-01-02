# Adaptive-Order State Transitions in Linear RNNs

BTech Major Project — **Shashwat Chaturvedi and Utkarsh Shukla**, NITK Surathkal
Guide: Anand Kumar M · Sept 2026 – Apr 2027

**→ [`STATUS.md`](STATUS.md) is the current state of the project** — what is established, what is running,
where everything is. [`PLAN.md`](PLAN.md) is the full research record (every registration, result and
correction, dated); [`OPEN_WORK.md`](OPEN_WORK.md) is the live queue; [`GLOSSARY.md`](GLOSSARY.md) explains
every term.

---

## What this is

DeltaProduct's state-transition matrix is a product of `n_h` generalized Householder
factors. `n_h` is a **global hyperparameter** — set once, applied to every token and every layer.

But the expressivity a token *needs* varies, and **what it needs is not a property
of the token.** Among representations of the group that the *whole alphabet* generates, the minimum number
of factors is

> `D(g) = min over faithful representations ρ of ⟨alphabet⟩ of rank(ρ(g) − I)`

The same 5-cycle costs 4 factors among the representations of S₅ and only 2 among those of A₅, because A₅
has a 3-dimensional faithful representation (the icosahedral rotation group) and S₅ does not. So adding one
transposition to an alphabet of 5-cycles — the cheapest symbol there is — doubles the cost of every 5-cycle
among the group's own representations. Proved by construction in `work/exp_minimal_order.py`; see `PLAN.md`
Part 3.

This is a minimum among representations of the group itself, not a lower bound for every layer: a layer can
sometimes do better by tracking a larger group that maps onto it (`work/exp_cover_demand.py`). For S₅ no such
case is known, and the runs agree with the count.

So `n_h` is a hyperparameter **nobody can choose correctly** without knowing the
closure of their alphabet. A fixed-`n_h` model over-provisions and wastes compute,
or under-provisions and fails silently.

This project makes that order **input-dependent and learned**, via a monotone
halting gate trained with a budget penalty and no supervision on the allocation.

## Status (2 January 2027), in short

Measured results (numbers, run counts and limits are in `STATUS.md`):

- **Group tasks.** On S₅ the gate finds the exact allocation in 13 of 20 runs, and in 18 of 20 when runs that
  collapse early are restarted (3% extra steps). Skipping closed factors per token gives a measured inference
  saving on S₅ (0.70–0.77 of the time of the best fixed four-factor layer, with the same kernels) at 16k tokens
  per batch or more, and is slower on small batches.
- **Text and clinical tasks: the useful output is per layer.** On Boxes (entity tracking in English text) at
  four layers, the gate keeps the second factor in the first layer and drops it elsewhere in 5 of 5 runs. A layer
  built at that shape, [2,1,1,1], keeps accuracy (0.881; a second factor in any other single layer gives
  0.764–0.785) and takes 0.69 of the time of [2,2,2,2] at batch inference and 0.56 per training step. Built
  shapes also keep accuracy with measured savings on MIMIC-IV medication lists and on a clinical state-tracking
  benchmark built from MIMIC-IV.
- **Published benchmarks (in progress).** YAIB on MIMIC-IV (their GRU reproduced on mortality; our layers
  tuned; GRU is best on validation so far). WikiText-103 pretraining and supervised SQuAD, following the
  procedure of Lee, Lee and Yang (ICLR 2027): our DeltaNet's SQuAD exact match (18.50, one seed) is in line with
  the published 19.33 ± 1.03; the layer order shows no gain on this benchmark so far (one seed). Our
  perplexities come out below their published table for every model, including their own diagonal model, for a
  reason not yet found ([issue](https://github.com/Brain-Inspired-Computing-Lab/FLINT-EGAM/issues/1)), so they
  are reported as our reruns.

Limits: the penalty strength is chosen on a validation split; every timing is of our pure-PyTorch recurrence on
one laptop GPU (RTX 4050), against other shapes of the same layer, never against another architecture; A₅ is
unresolved in our setup.

## Related and concurrent work

*Pay at the Event* (Lee, Lee and Yang, ICLR 2027, arXiv 2612.38664) also learns when to spend Householder
factors: its gate applies none or a fixed number per event. This project differs in choosing a variable number
of factors per token, in finding which layer needs the extra factor, and in building that layer at the learned
shape and timing it. Other prior work we build on or compare with is listed in `STATUS.md` and `PLAN.md`.

## Relationship to upstream

This repository is built on **[automl/DeltaProduct](https://github.com/automl/DeltaProduct)**
(Siems, Carstensen, Zela, Hutter, Pontil, Grazzi — NeurIPS 2025), whose history is
preserved here. Upstream's README is kept as [`README_upstream.md`](README_upstream.md).

Everything under `work/` is ours. Changes to upstream files are marked
`PATCH(adaptive-order)` in-line, with originals kept alongside as `*.orig`.

## Layout

| Path | |
|---|---|
| `STATUS.md`, `PLAN.md`, `OPEN_WORK.md`, `GLOSSARY.md` | Current state, full research record, live queue, terms |
| `src/` | The halting gate (`gating.py`) and the faster path's packing (`ragged_expansion.py`) |
| `flash-linear-attention/` | Vendored fla 0.2.2; the DeltaProduct layer we extend (`adaptive_order`, `ragged_kernel`) |
| `state_tracking/` | Upstream group-task benchmark and training entry point (one patch) |
| `work/` | Our experiments, checks and tools (below) |
| `results/` | Every log, JSON and summary cited in `PLAN.md` |
| `experiments/` | Shashwat's hybrid delta-attention notebook on Boxes (September 2026) |
| `report_sept2026/`, `presentation/`, `figures/` | Mid-semester report, slides and figures |
| `archive/` | Documents that were current once (old queue, audits, September hand-off) |

### `work/`, by area

| Area | Main files |
|---|---|
| Theory (float64, CPU) | `exp_beta_reachability.py`, `exp_minimal_order.py`, `exp_cover_demand.py`, `reference_deltaproduct.py` |
| Gate on group tasks | `exp_gate_train.py` (`--selftest`), `analyse_penalty_rules.py` |
| Faster path (S₅) | `check_ragged*.py`, `check_seq_accuracy.py`, `time_s5_kernels.py` |
| Boxes | `boxes_lib.py`, `exp_boxes_order.py`, `exp_boxes_gate.py`, `exp_boxes_grid.py`, `exp_boxes_depth.py`, `exp_boxes_place.py`, `time_boxes_orders.py` |
| Synthetic medication lists (Synthea) | `med_synthea.py`, `med_lib.py`, `exp_med_order.py`, `exp_med_gate.py` |
| MIMIC-IV medication task | `mimic_task.py`, `mimic_lib.py`, `exp_mimic_order.py`, `exp_mimic_gate.py`, `time_mimic_shapes.py` |
| Clinical state-tracking benchmark | `state_bench_build.py`, `state_bench_train.py`, `time_state_bench.py` |
| Chomsky-hierarchy tasks | `chomsky_tasks.py`, `exp_chomsky.py` |
| YAIB (MIMIC-IV) | `yaib/` (our layer as a YAIB model, tuning and final runs) |
| WikiText-103 and SQuAD | `squad/` (`models.py`, `pretrain.py`, `squad.py`, `study.py`, each with tests) |

File-level detail for every area is in `STATUS.md`, section 5.

## Data

No clinical data is in this repository. MIMIC-IV is used under PhysioNet's data use agreement: the scripts
build their inputs on a local machine, outside the repository, and only aggregate results are committed. Boxes,
WikiText-103 and SQuAD are downloaded by the scripts; Synthea data is synthetic and generated locally.

## Reproducing

```bash
pip install --no-build-isolation -e ./flash-linear-attention
bash work/install_deps.sh
python work/reference_deltaproduct.py     # maths — all checks must pass
python work/check_beta_identity.py        # kernel — must PASS

cd state_tracking
PYTHONPATH=$PWD python src/generate_data.py --group=S3 --k=128 --samples=100000
PYTHONPATH=$PWD python src/main.py train --group=S3 --k=128 --k_test=128 \
  --n_layers=1 --epochs=100 --allow_neg_eigval=True --num_householder=2 \
  --batch_size=256 --seed=666 --lr=1e-3 --n_heads=8 --use_scheduler=True --logging=False
```

`n_h=2` reaches sequence accuracy 1.000 in one epoch; `n_h=1` stays at 0.000 — S₃'s
3-cycles need two transpositions. The exact environment is pinned in `requirements.lock.txt` and
`ENVIRONMENT.md`. Each experiment script has a self-test (`--selftest` or a `test_*.py` beside it); the
commands for the current experiments are in `OPEN_WORK.md`.

## License

Upstream code is MIT (see `LICENSE`). Our additions are released under the same terms.
