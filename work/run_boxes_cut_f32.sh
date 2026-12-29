#!/usr/bin/env bash
# Float32 re-run of the cut-and-fine-tune experiment on Boxes (PLAN.md, "Cut-and-fine-tune
# on Boxes -- result", 28-29 October): the 27 October run trained in float64 because the
# self-test leaked torch's default dtype (fixed 29 Oct). Same arms, seeds, settings and
# decision rule; this run becomes the record of the fine-tuned arms and the control.
#
# Writes to new files, so nothing from the float64 run is skipped or overwritten:
#   results/boxes_cut_f32.json, results/boxes_cut_f32.log, checkpoints/boxes_cut_f32/
# exp_boxes_cut.py runs its self-test first and refuses to train unless the default dtype
# is float32. About 2.5 h on an RTX 4050.
#
# Launch ONCE, from the repo root:
#   nohup bash work/run_boxes_cut_f32.sh > results/boxes_cut_f32_driver.log 2>&1 &
# Watch:
#   watch -n 120 "tail -n 3 results/boxes_cut_f32_driver.log; grep '<<<' results/boxes_cut_f32.log | tail -n 3"
set -u
cd "$(dirname "$0")/.."
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
if [ -e results/boxes_cut_f32.json ]; then
    echo "results/boxes_cut_f32.json already exists -- move it aside first (runs in it would be skipped)"
    exit 1
fi
echo "$(date -u) float32 cut-and-fine-tune start"
python -u work/exp_boxes_cut.py --out results/boxes_cut_f32.json --save_dir checkpoints/boxes_cut_f32 \
    > results/boxes_cut_f32.log 2>&1
rc=$?    # saved first: a $(...) inside the echo would reset $? (bug fixed 29 Oct)
echo "$(date -u) exit $rc"
