#!/usr/bin/env bash
# MIMIC-IV medication task: the fixed-order sweep (PLAN.md, "MIMIC-IV fixed-order sweep --
# pre-registered 5 November"). n_h 1, 2, 3 at equal parameter count x seeds 0-4, interleaved by
# seed (so after 9 runs every order has 3), 32 000 steps, dev split; the test split is not touched.
# About 28 h on an RTX 4050 (estimated from the 500-step smoke: ~65 / 90 / 175 min per run).
# RESUMABLE: if it stops (lid closed, crash), launch it again -- finished runs are skipped. After a
# CUDA fault it resumes by itself (up to 3 times). Models are saved to <data folder>/models
# (outside the repository); only aggregate numbers go to results/.
#
# Launch from the repo root (mp):
#   nohup bash work/run_mimic_order.sh >> results/mimic_order_driver.log 2>&1 &
# Watch:
#   watch -n 300 "tail -n 2 results/mimic_order_driver.log; grep '<<<' results/mimic_order.log | tail -n 3"
set -u
cd "$(dirname "$0")/.."
DATA="${MIMIC_DIR:-$HOME/mimic_task/v1}"
OUT=results/mimic_order.json
LOG=results/mimic_order.log
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py|exp_med_order.py|exp_med_gate.py|exp_mimic_order.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
[ -s "$DATA/train.jsonl" ] || { echo "$DATA/train.jsonl not found -- run work/mimic_task.py first"; exit 1; }
# The configuration must have passed its smoke test (500 steps at every order, 5 November).
if ! python work/exp_mimic_order.py --smoke_ok results/mimic_order_smoke.json; then
    echo "the smoke test has not passed -- refusing to start the sweep"
    exit 1
fi
if [ -e "$OUT" ]; then
    echo "$(date -u) resuming: runs already in $OUT are skipped"
fi
# A GPU fault in WSL ("CUDA error: unknown error", seen 9 Oct, 29 Oct, 1 Nov) kills the process;
# finished runs are saved, so the sweep resumes. Retry up to 3 times, 2 min apart, only after a
# CUDA error -- never after any other failure (a failed self-test, a code error).
rc=1
for attempt in 1 2 3 4; do
    echo "$(date -u) sweep: n_h 1,2,3 x seeds 0-4, 32 000 steps (attempt $attempt)"
    start=$( (wc -l < "$LOG") 2>/dev/null || echo 0 )   # judge only this attempt's lines
    python -u work/exp_mimic_order.py --steps 32000 --data_dir "$DATA" --out "$OUT" >> "$LOG" 2>&1
    rc=$?    # saved first: a $(...) inside the echo would reset $?
    echo "$(date -u) sweep: exit $rc"
    [ "$rc" -eq 0 ] && break
    if ! tail -n +"$((start + 1))" "$LOG" | grep -q "CUDA error"; then
        echo "$(date -u) the failure is not a CUDA fault -- not retrying"
        break
    fi
    [ "$attempt" -eq 4 ] && { echo "$(date -u) CUDA fault again after 3 retries -- stopping"; break; }
    echo "$(date -u) CUDA fault -- resuming in 2 min (finished runs are kept)"
    sleep "${RETRY_WAIT:-120}"
done
python work/exp_mimic_order.py --summary --out "$OUT" > results/mimic_order_summary.txt 2>&1
echo "$(date -u) read-out in results/mimic_order_summary.txt"
done_runs=$(grep -c "<<<" "$LOG" 2>/dev/null)   # grep -c prints 0 (and exits 1) when none
[ -n "$done_runs" ] || done_runs=0
if [ "$rc" -eq 0 ]; then
    echo "$(date -u) COMPLETE: the sweep finished ($done_runs finished-run lines in the log)"
else
    echo "$(date -u) INCOMPLETE: the sweep stopped with exit $rc ($done_runs finished-run lines in the log) -- relaunch to resume"
fi
exit "$rc"    # so the shell reports "Exit", not "Done", when the sweep failed
