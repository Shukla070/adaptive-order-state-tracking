#!/usr/bin/env bash
# One night of GPU work, 27 October 2026 (PLAN.md Part 7, "Order of GPU work"):
#   1. cut-and-fine-tune on Boxes (work/exp_boxes_cut.py, ~2.5 h; it runs its own
#      self-test first and refuses to train if it fails)
#   2. the S5 check for the R1 rule (work/run_s5_check.sh with ARMS=R1, ~5.8 h,
#      behind its step-1 fingerprint gate)
# Step 2 runs even if step 1 fails: the two are independent.
#
# Before launching, by hand (minutes):
#   python work/exp_boxes_cut.py --selftest
#   python -u work/exp_boxes_cut.py --smoke > results/boxes_cut_smoke.log 2>&1
# Launch ONCE, from the repo root:
#   nohup bash work/run_cut_then_s5_check.sh > results/overnight_27oct.log 2>&1 &
# Watch:
#   watch -n 120 "tail -n 4 results/overnight_27oct.log; tail -n 2 results/boxes_cut.log"
set -u
cd "$(dirname "$0")/.."
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
echo "$(date -u) cut-and-fine-tune start"
python -u work/exp_boxes_cut.py > results/boxes_cut.log 2>&1
rc=$?    # saved first: a $(...) inside the echo would reset $? (bug fixed 29 Oct)
echo "$(date -u) cut-and-fine-tune exit $rc"
ARMS="${ARMS:-R1}" bash work/run_s5_check.sh
echo "$(date -u) all done"
