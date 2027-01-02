#!/usr/bin/env bash
# Swap test C (PLAN.md, "Swap test C — registered 14 December"): where does our pipeline lose long-input parity
# accuracy against Grazzi et al.'s? Both runs use our trainer and data, on their repository setting (2 layers x 4 heads,
# batch 256, lr 1e-3, weight decay 0, 20 000 steps), with every batch right-padded to 256 tokens as their runs are.
#   C1  their DeltaNet model (their fla copy, run in ~/venvs/grazzi)            -> results/chomsky_swap_c1.{json,log}
#   C2  our DeltaProduct model with one factor (our fla, the project .venv)     -> results/chomsky_swap_c2.{json,log}
# The full self-test runs first in the project environment; C1 is allowed only for the file that passed it.
#
#   nohup bash work/run_swap_c.sh > results/chomsky_swap_c.log 2>&1 &        (about 4 h; run with no venv active)
#   nohup bash work/run_swap_c.sh c1 > results/chomsky_swap_c1_rerun.log 2>&1 &   (C1 only; c2 likewise)
#   nohup bash work/run_swap_c.sh c1b > results/chomsky_swap_c1b_run.log 2>&1 &   (amendment 14 Dec: C1 and C2b, both
#     with the backward pass inside autocast, as their trainer does; their model cannot train otherwise)
#   nohup bash work/run_swap_c.sh d > results/chomsky_swap_d_run.log 2>&1 &      (D1 and D2: their answer conventions)
set -euo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
OURPY="$REPO/.venv/bin/python"
REFPY="$HOME/venvs/grazzi/bin/python"
[ -x "$OURPY" ] && [ -x "$REFPY" ] || { echo "needs $OURPY and $REFPY"; exit 1; }
COMMON=(--task parity --models dp1 --seeds 1,2,3 --setting grazzi_repo --pad_to 256)
WHICH="${1:-all}"

echo "=== self-test (project environment) $(date)"
"$OURPY" work/exp_chomsky.py --selftest
export CHOMSKY_SELFTEST_PASSED="$(sha256sum work/exp_chomsky.py | cut -c1-64)"

if [ "$WHICH" = all ] || [ "$WHICH" = c1 ]; then
echo "=== C1: their DeltaNet in our trainer (their environment) $(date)"
"$REFPY" -u work/exp_chomsky.py "${COMMON[@]}" --backend grazzi_deltanet \
  --out results/chomsky_swap_c1.json > results/chomsky_swap_c1.log 2>&1 || echo "C1 FAILED (see results/chomsky_swap_c1.log)"
grep -E "CHOMSKY|RUN" results/chomsky_swap_c1.log || true
fi

if [ "$WHICH" = all ] || [ "$WHICH" = c2 ]; then
echo "=== C2: our DeltaProduct-1 in our trainer, padded to 256 (project environment) $(date)"
"$OURPY" -u work/exp_chomsky.py "${COMMON[@]}" --variant authors \
  --out results/chomsky_swap_c2.json > results/chomsky_swap_c2.log 2>&1 || echo "C2 FAILED (see results/chomsky_swap_c2.log)"
grep -E "CHOMSKY|RUN" results/chomsky_swap_c2.log || true
fi
if [ "$WHICH" = c1b ]; then
echo "=== C1 (backward in autocast): their DeltaNet in our trainer (their environment) $(date)"
"$REFPY" -u work/exp_chomsky.py "${COMMON[@]}" --backend grazzi_deltanet --backward_in_autocast \
  --out results/chomsky_swap_c1b.json > results/chomsky_swap_c1b.log 2>&1 || echo "C1 FAILED (see results/chomsky_swap_c1b.log)"
grep -E "CHOMSKY|RUN" results/chomsky_swap_c1b.log || true
echo "=== C2b (backward in autocast): our DeltaProduct-1, padded to 256 (project environment) $(date)"
"$OURPY" -u work/exp_chomsky.py "${COMMON[@]}" --variant authors --backward_in_autocast \
  --out results/chomsky_swap_c2b.json > results/chomsky_swap_c2b.log 2>&1 || echo "C2b FAILED (see results/chomsky_swap_c2b.log)"
grep -E "CHOMSKY|RUN" results/chomsky_swap_c2b.log || true
fi
if [ "$WHICH" = d ]; then     # registered 14 Dec: Grazzi et al.'s answer conventions, both models (as C1 / C2b otherwise)
echo "=== D1: their DeltaNet, their answer conventions (their environment) $(date)"
"$REFPY" -u work/exp_chomsky.py "${COMMON[@]}" --backend grazzi_deltanet --backward_in_autocast --answer grazzi \
  --out results/chomsky_swap_d1.json > results/chomsky_swap_d1.log 2>&1 || echo "D1 FAILED (see results/chomsky_swap_d1.log)"
grep -E "CHOMSKY|RUN" results/chomsky_swap_d1.log || true
echo "=== D2: our DeltaProduct-1, their answer conventions (project environment) $(date)"
"$OURPY" -u work/exp_chomsky.py "${COMMON[@]}" --variant authors --backward_in_autocast --answer grazzi \
  --out results/chomsky_swap_d2.json > results/chomsky_swap_d2.log 2>&1 || echo "D2 FAILED (see results/chomsky_swap_d2.log)"
grep -E "CHOMSKY|RUN" results/chomsky_swap_d2.log || true
fi
echo "=== done $(date)"
