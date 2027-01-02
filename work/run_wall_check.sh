#!/usr/bin/env bash
# Bounding the gate under the current recipe (PLAN.md Part 7, item 3, "Bounding the gate under
# the current recipe -- pre-registered 30 October, before any run").
#
# The gate_early_B20 recipe (arm B of work/run_gate_early_penalty.sh) with the logit wall on
# (--logit_walls 5, weight 1, from step 1) and only the penalty weight changed; 20 000 steps,
# no restarts.
#   smoke  gamma 0.00295, seed 11, 600 steps: largest halting logit <= 7 at step 500
#          (R1 without the wall: 21.04 on this seed). Stops the driver if it fails.
#   W0     control, gamma 0,       seeds 11-15: does the wall close the gate on its own?
#   WS     gamma 0.00295 (R1's),   seeds 11-30: does a small gamma work once the gate is bounded?
# Before each arm a 1-step run is compared with gate_early_B20 at step 1 (the wall is inactive
# there: every logit starts at 4.0); the arm runs only if task loss and order match.
# Read-outs (pre-registered):
#   python work/analyse_penalty_rules.py --control results/wallcheck_W0.json --wall 5 --seeds 11-15
#   python work/analyse_penalty_rules.py --s5check results/wallcheck_WS.json --gamma 0.00295 --wall 5
#
# About 8 h on an RTX 4050 (18-19 min per run, 25 runs). ARMS="W0" runs only W0.
# Launch ONCE, from the repo root:
#   nohup bash work/run_wall_check.sh > results/wallcheck_driver.log 2>&1 &
# Watch:
#   watch -n 120 "tail -n 5 results/wallcheck_driver.log"
set -u
cd "$(dirname "$0")/.."
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
for f in results/wallcheck_smoke.json results/wallcheck_W0.json results/wallcheck_WS.json; do
    if [ -e "$f" ]; then
        echo "$f already exists -- move it aside first"
        exit 1
    fi
done
python work/analyse_penalty_rules.py --selftest > results/wallcheck_selftest.log 2>&1 \
    || { echo "$(date -u) analysis self-test FAILED (results/wallcheck_selftest.log) -- not starting"; exit 1; }

COMMON="--arms learned --budget_warmup 0 --budget_ramp 4000 --min_order 1 --gate_init repaired --hard_froms 1 --log_dense_until 4000 --logit_walls 5"

echo "$(date -u) smoke: gamma 0.00295 + wall, seed 11, 600 steps"
python -u work/exp_gate_train.py $COMMON --gammas 0.00295 --seeds 11 --steps 600 \
    --out results/wallcheck_smoke.json > results/wallcheck_smoke.log 2>&1
rc=$?    # saved first: a $(...) inside the echo would reset $?
if [ "$rc" -ne 0 ]; then
    echo "$(date -u) smoke: training FAILED (exit $rc, results/wallcheck_smoke.log) -- stopping"
    exit 1
fi
if ! python work/analyse_penalty_rules.py --wall_smoke results/wallcheck_smoke.json --wall 5 \
        > results/wallcheck_smoke_verdict.txt 2>&1; then
    echo "$(date -u) smoke: the wall did not bound the logits (results/wallcheck_smoke_verdict.txt) -- stopping"
    exit 1
fi
echo "$(date -u) smoke OK: $(head -n 1 results/wallcheck_smoke_verdict.txt)"

for arm in ${ARMS:-W0 WS}; do
    case "$arm" in
        W0) G=0; SEEDS="$(seq -s, 11 15)"; RANGE=11-15 ;;
        WS) G=0.00295; SEEDS="$(seq -s, 11 30)"; RANGE=11-30 ;;
        *) echo "unknown arm $arm"; exit 1 ;;
    esac
    echo "$(date -u) $arm: step-1 fingerprint, gamma $G, seeds $RANGE"
    python -u work/exp_gate_train.py $COMMON --gammas $G --seeds $SEEDS --steps 1 \
        --fingerprint results/gate_early_B20.json --out "results/wallcheck_${arm}_fp.json" \
        > "results/wallcheck_${arm}_fp.log" 2>&1
    if ! python work/analyse_penalty_rules.py --fingerprint_ok "results/wallcheck_${arm}_fp.json" \
            --seeds $RANGE > "results/wallcheck_${arm}_fp_verdict.txt" 2>&1; then
        echo "$(date -u) $arm: fingerprint FAILED (results/wallcheck_${arm}_fp_verdict.txt) -- stopping"
        exit 1
    fi
    echo "$(date -u) $arm: fingerprint OK; runs start"
    python -u work/exp_gate_train.py $COMMON --gammas $G --seeds $SEEDS \
        --out "results/wallcheck_${arm}.json" > "results/wallcheck_${arm}.log" 2>&1
    rc=$?
    echo "$(date -u) $arm: exit $rc"
    if [ "$rc" -ne 0 ]; then
        echo "$(date -u) $arm: training FAILED -- see results/wallcheck_${arm}.log; no read-out"
        continue
    fi
    if [ "$arm" = W0 ]; then
        python work/analyse_penalty_rules.py --control "results/wallcheck_${arm}.json" --wall 5 \
            --seeds $RANGE > "results/wallcheck_${arm}_readout.txt" 2>&1
    else
        python work/analyse_penalty_rules.py --s5check "results/wallcheck_${arm}.json" --gamma $G \
            --wall 5 --seeds $RANGE > "results/wallcheck_${arm}_readout.txt" 2>&1
    fi
    echo "$(date -u) $arm: read-out in results/wallcheck_${arm}_readout.txt"
done
