#!/usr/bin/env bash
# 29 October 2026, two jobs in sequence:
#   1. finish the float32 cut-and-fine-tune re-run: its scratch4000 control (8 runs, ~50 min)
#      was cut short by a CUDA "unknown error" on 29 Oct. exp_boxes_cut.py skips the 24 runs
#      already in results/boxes_cut_f32.json and appends to its log.
#   2. the S5 check for the C0 rule (work/run_s5_check.sh with ARMS=C0, gamma 0.113, ~6-7.5 h,
#      behind its step-1 fingerprint gate). Runs even if step 1 fails: the two are independent.
# Launch ONCE, from the repo root, with the laptop plugged in and set not to sleep:
#   nohup bash work/run_control_then_c0.sh > results/control_then_c0_driver.log 2>&1 &
# Watch:
#   watch -n 120 "tail -n 4 results/control_then_c0_driver.log; grep '<<<' results/boxes_cut_f32.log | tail -n 2"
set -u
cd "$(dirname "$0")/.."
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
if [ ! -e results/boxes_cut_f32.json ]; then
    echo "results/boxes_cut_f32.json not found -- nothing to resume"
    exit 1
fi
echo "$(date -u) float32 control (scratch4000) start; completed runs are skipped"
python -u work/exp_boxes_cut.py --out results/boxes_cut_f32.json --save_dir checkpoints/boxes_cut_f32 \
    >> results/boxes_cut_f32.log 2>&1
rc=$?
echo "$(date -u) float32 control exit $rc"
ARMS=C0 bash work/run_s5_check.sh
echo "$(date -u) all done"
