#!/usr/bin/env bash
# S5 check runs for the penalty-strength rules (PLAN.md Part 7, "Penalty strength
# without a search", second amendment and clarifications, 27 October 2026).
#
# Each arm: the recipe of results/gate_early_B20.json (arm B of
# work/run_gate_early_penalty.sh) with only the penalty weight changed --
# 20 runs, seeds 11-30, 20 000 steps, no restarts.
#   R1  gamma 0.00295  (loss-scale rule, constant fitted on Boxes)
#   C0  gamma 0.113    (loss-gap rule: an empirical rule whose original explanation failed)
# Before each arm a 1-step run is compared with gate_early_B20 at step 1; the arm
# runs only if the task loss and the order match for all 20 seeds.
# Read-out (pre-registered): python work/analyse_penalty_rules.py --s5check <json> --gamma <g>
#   PASS k >= 13 exact of 20; FAIL k <= 6; otherwise INCONCLUSIVE.
#
# About 5.8 h per arm on an RTX 4050. ARMS="R1" runs only R1.
# Launch ONCE, from the repo root:
#   nohup bash work/run_s5_check.sh > results/s5check_driver.log 2>&1 &
# Watch:
#   watch -n 120 "tail -n 5 results/s5check_driver.log"
set -u
cd "$(dirname "$0")/.."
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
python work/analyse_penalty_rules.py --selftest > results/s5check_selftest.log 2>&1 \
    || { echo "$(date -u) analysis self-test FAILED (results/s5check_selftest.log) -- not starting"; exit 1; }

SEEDS="$(seq -s, 11 30)"
COMMON="--arms learned --budget_warmup 0 --budget_ramp 4000 --min_order 1 --gate_init repaired --hard_froms 1 --log_dense_until 4000 --seeds $SEEDS"
for arm in ${ARMS:-R1 C0}; do
    case "$arm" in
        R1) G=0.00295 ;;
        C0) G=0.113 ;;
        *) echo "unknown arm $arm"; exit 1 ;;
    esac
    echo "$(date -u) $arm: step-1 fingerprint, gamma $G"
    python -u work/exp_gate_train.py $COMMON --gammas $G --steps 1 \
        --fingerprint results/gate_early_B20.json --out "results/s5check_${arm}_fp.json" \
        > "results/s5check_${arm}_fp.log" 2>&1
    if ! python work/analyse_penalty_rules.py --fingerprint_ok "results/s5check_${arm}_fp.json" \
            > "results/s5check_${arm}_fp_verdict.txt" 2>&1; then
        echo "$(date -u) $arm: fingerprint FAILED (results/s5check_${arm}_fp_verdict.txt) -- stopping"
        exit 1
    fi
    echo "$(date -u) $arm: fingerprint OK; 20 runs start"
    python -u work/exp_gate_train.py $COMMON --gammas $G \
        --out "results/s5check_${arm}.json" > "results/s5check_${arm}.log" 2>&1
    rc=$?    # saved first: a $(...) inside the echo would reset $? (bug fixed 29 Oct)
    echo "$(date -u) $arm: exit $rc"
    if [ "$rc" -ne 0 ]; then
        echo "$(date -u) $arm: training FAILED -- see results/s5check_${arm}.log; no read-out"
        continue
    fi
    python work/analyse_penalty_rules.py --s5check "results/s5check_${arm}.json" --gamma $G \
        > "results/s5check_${arm}_readout.txt" 2>&1
    echo "$(date -u) $arm: read-out in results/s5check_${arm}_readout.txt"
done
