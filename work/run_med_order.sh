#!/usr/bin/env bash
# Medical fixed-order sweep on Synthea (PLAN.md Part 7, "Medical fixed-order sweep on Synthea",
# pre-registered 30 October, amended 31 October before any run).
#
#   1. GPU smoke: n_h 1, 2, 3, seed 0, 500 steps -> results/med_order_smoke.json. The sweep starts
#      only if every order finished 500 steps, did not diverge, and took <= 4 min (a RAM spill in
#      WSL runs ~8x slower).
#   2. The sweep: n_h 1, 2, 3 x seeds 0-4, 16 000 steps -> results/med_order.json (~5-7 h).
#   3. Read-out: python work/exp_med_order.py --summary -> results/med_order_summary.txt
# exp_med_order.py runs its self-test before training and refuses to train if it fails.
#
# Launch ONCE, from the repo root (mp):
#   nohup bash work/run_med_order.sh > results/med_order_driver.log 2>&1 &
# Watch:
#   watch -n 120 "tail -n 3 results/med_order_driver.log; grep '<<<' results/med_order.log | tail -n 3"
set -u
cd "$(dirname "$0")/.."
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py|exp_med_order.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
for f in results/med_order_smoke.json results/med_order.json; do
    if [ -e "$f" ]; then
        echo "$f already exists -- move it aside first (runs in it would be skipped)"
        exit 1
    fi
done
[ -s med_data/v1/train.jsonl ] || { echo "med_data/v1 not found -- generate it with work/med_synthea.py"; exit 1; }

echo "$(date -u) smoke: n_h 1,2,3, seed 0, 500 steps"
python -u work/exp_med_order.py --steps 500 --seeds 0 --eval_every 250 \
    --out results/med_order_smoke.json > results/med_order_smoke.log 2>&1
rc=$?    # saved first: a $(...) inside the echo would reset $?
if [ "$rc" -ne 0 ]; then
    echo "$(date -u) smoke: FAILED (exit $rc, results/med_order_smoke.log) -- not starting the sweep"
    exit 1
fi
if ! python work/exp_med_order.py --smoke_ok results/med_order_smoke.json > results/med_order_smoke_verdict.txt 2>&1; then
    echo "$(date -u) smoke gate FAILED (results/med_order_smoke_verdict.txt) -- not starting the sweep"
    exit 1
fi
echo "$(date -u) smoke OK:"; sed 's/^/    /' results/med_order_smoke_verdict.txt

echo "$(date -u) sweep: n_h 1,2,3 x seeds 0-4, 16 000 steps"
python -u work/exp_med_order.py > results/med_order.log 2>&1
rc=$?
echo "$(date -u) sweep: exit $rc"
python work/exp_med_order.py --summary > results/med_order_summary.txt 2>&1
echo "$(date -u) read-out in results/med_order_summary.txt"
if [ "$rc" -eq 0 ]; then echo "$(date -u) COMPLETE: the sweep finished"; else echo "$(date -u) INCOMPLETE: the sweep stopped with exit $rc"; fi
exit "$rc"    # so the shell reports "Exit", not "Done", when the sweep failed
