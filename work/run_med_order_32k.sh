#!/usr/bin/env bash
# Medical fixed-order sweep, rerun at twice the steps (PLAN.md Part 7: the 16 000-step sweep gave
# NOT CONVERGED on 1 November; the registered response is a rerun at 32 000 steps; addition
# pre-registered 1 November, before this run: if NOT CONVERGED again, no third rerun -- the rest of
# the rule decides on the 32 000-step late averages, with the non-convergence stated).
#
# Everything else as the 16 000-step sweep: n_h 1, 2, 3 x seeds 0-4, interleaved by seed, dev
# split, the same data, model and rule. Results go to a NEW file, results/med_order_32k.json, so
# the 16 000-step record is untouched. About 19 h on an RTX 4050 (30 / 64 / 136 min per run).
# RESUMABLE: if it stops (sleep, crash), launch it again -- finished runs are skipped. After a CUDA
# fault it resumes by itself (up to 3 times).
# No smoke: the configuration is the smoke-tested one with only the step count changed;
# exp_med_order.py still runs its self-test before training.
#
# Launch from the repo root (mp):
#   nohup bash work/run_med_order_32k.sh >> results/med_order_32k_driver.log 2>&1 &
# Watch:
#   watch -n 300 "tail -n 2 results/med_order_32k_driver.log; grep '<<<' results/med_order_32k.log | tail -n 3"
set -u
cd "$(dirname "$0")/.."
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py|exp_med_order.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
[ -s med_data/v1/train.jsonl ] || { echo "med_data/v1 not found"; exit 1; }
if [ -e results/med_order_32k.json ]; then
    echo "$(date -u) resuming: runs already in results/med_order_32k.json are skipped"
fi
# A GPU fault in WSL ("CUDA error: unknown error", seen 9 Oct, 29 Oct, 1 Nov) kills the process;
# finished runs are saved, so the sweep resumes. Retry up to 3 times, 2 min apart, only after a
# CUDA error -- never after any other failure (a failed self-test, a code error).
for attempt in 1 2 3 4; do
    echo "$(date -u) sweep: n_h 1,2,3 x seeds 0-4, 32 000 steps (attempt $attempt)"
    start=$( (wc -l < results/med_order_32k.log) 2>/dev/null || echo 0 )   # judge only this attempt's lines
    python -u work/exp_med_order.py --steps 32000 --out results/med_order_32k.json >> results/med_order_32k.log 2>&1
    rc=$?    # saved first: a $(...) inside the echo would reset $?
    echo "$(date -u) sweep: exit $rc"
    [ "$rc" -eq 0 ] && break
    if ! tail -n +"$((start + 1))" results/med_order_32k.log | grep -q "CUDA error"; then
        echo "$(date -u) the failure is not a CUDA fault -- not retrying"
        break
    fi
    [ "$attempt" -eq 4 ] && { echo "$(date -u) CUDA fault again after 3 retries -- stopping"; break; }
    echo "$(date -u) CUDA fault -- resuming in 2 min (finished runs are kept)"
    sleep "${RETRY_WAIT:-120}"
done
python work/exp_med_order.py --summary --out results/med_order_32k.json > results/med_order_32k_summary.txt 2>&1
echo "$(date -u) read-out in results/med_order_32k_summary.txt"
done_runs=$(grep -c "<<<" results/med_order_32k.log 2>/dev/null)   # grep -c prints 0 (and exits 1) when none
[ -n "$done_runs" ] || done_runs=0
if [ "$rc" -eq 0 ]; then
    echo "$(date -u) COMPLETE: the sweep finished ($done_runs finished-run lines in the log)"
else
    echo "$(date -u) INCOMPLETE: the sweep stopped with exit $rc ($done_runs finished-run lines in the log) -- relaunch to resume"
fi
exit "$rc"    # so the shell reports "Exit", not "Done", when the sweep failed
