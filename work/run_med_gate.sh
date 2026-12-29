#!/usr/bin/env bash
# The gate on the medication task (PLAN.md Part 7, "The gate on the medication task --
# pre-registered 3 November, before any run").
#
#   1. GPU smoke: seed 0, 300 steps -> results/med_gate_smoke.json. The runs start only if it
#      finished 300 steps without diverging, logged the early order, scored every E bucket and
#      took <= 6 min (a RAM spill in WSL runs ~8x slower).
#   2. The runs: seeds 0-4, 32 000 steps -> results/med_gate.json, models in
#      checkpoints/med_gate/ (about 12-13 h). gamma is computed by the script from
#      results/med_order_32k.json (the C0 rule). RESUMABLE: launch again and finished runs are
#      skipped; after a CUDA fault it resumes by itself (up to 3 retries, 2 min apart).
#   3. Read-out: results/med_gate_summary.txt (python work/exp_med_gate.py --summary).
# The script runs its self-test before training and refuses to train if it fails.
#
# Launch from the repo root (mp):
#   nohup bash work/run_med_gate.sh >> results/med_gate_driver.log 2>&1 &
# Watch:
#   watch -n 300 "tail -n 3 results/med_gate_driver.log; grep '<<<' results/med_gate.log | tail -n 3"
set -u
cd "$(dirname "$0")/.."
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py|exp_med_order.py|exp_med_gate.py" > /dev/null; then
    echo "a training run is already active -- refusing to start a second one"
    exit 1
fi
[ -s med_data/v1/train.jsonl ] || { echo "med_data/v1 not found"; exit 1; }
[ -s results/med_order_32k.json ] || { echo "results/med_order_32k.json (the fixed sweep) is needed for gamma"; exit 1; }

if [ -e results/med_gate_smoke.json ]; then
    if python work/exp_med_gate.py --smoke_ok results/med_gate_smoke.json > results/med_gate_smoke_verdict.txt 2>&1; then
        echo "$(date -u) smoke already passed (results/med_gate_smoke_verdict.txt)"
    else
        echo "$(date -u) an earlier smoke failed (results/med_gate_smoke_verdict.txt) -- move results/med_gate_smoke.json aside to retry"
        exit 1
    fi
else
    echo "$(date -u) smoke: seed 0, 300 steps"
    python -u work/exp_med_gate.py --steps 300 --seeds 0 --out results/med_gate_smoke.json --save_dir "" \
        > results/med_gate_smoke.log 2>&1
    rc=$?    # saved first: a $(...) inside the echo would reset $?
    if [ "$rc" -ne 0 ]; then
        echo "$(date -u) smoke: FAILED (exit $rc, results/med_gate_smoke.log) -- not starting the runs"
        exit 1
    fi
    if ! python work/exp_med_gate.py --smoke_ok results/med_gate_smoke.json > results/med_gate_smoke_verdict.txt 2>&1; then
        echo "$(date -u) smoke gate FAILED (results/med_gate_smoke_verdict.txt) -- not starting the runs"
        exit 1
    fi
    echo "$(date -u) smoke OK:"; sed 's/^/    /' results/med_gate_smoke_verdict.txt
fi

if [ -e results/med_gate.json ]; then
    echo "$(date -u) resuming: runs already in results/med_gate.json are skipped"
fi
rc=1
for attempt in 1 2 3 4; do
    echo "$(date -u) runs: seeds 0-4, 32 000 steps (attempt $attempt)"
    start=$( (wc -l < results/med_gate.log) 2>/dev/null || echo 0 )   # judge only this attempt's lines
    python -u work/exp_med_gate.py >> results/med_gate.log 2>&1
    rc=$?
    echo "$(date -u) runs: exit $rc"
    [ "$rc" -eq 0 ] && break
    if ! tail -n +"$((start + 1))" results/med_gate.log | grep -q "CUDA error"; then
        echo "$(date -u) the failure is not a CUDA fault -- not retrying"
        break
    fi
    [ "$attempt" -eq 4 ] && { echo "$(date -u) CUDA fault again after 3 retries -- stopping"; break; }
    echo "$(date -u) CUDA fault -- resuming in 2 min (finished runs are kept)"
    sleep "${RETRY_WAIT:-120}"
done
python work/exp_med_gate.py --summary > results/med_gate_summary.txt 2>&1
echo "$(date -u) read-out in results/med_gate_summary.txt"
done_runs=$(grep -c "<<<" results/med_gate.log 2>/dev/null)   # grep -c prints 0 (and exits 1) when none
[ -n "$done_runs" ] || done_runs=0
if [ "$rc" -eq 0 ]; then
    echo "$(date -u) COMPLETE: the runs finished ($done_runs finished-run lines in the log)"
else
    echo "$(date -u) INCOMPLETE: the runs stopped with exit $rc ($done_runs finished-run lines in the log) -- relaunch to resume"
fi
exit "$rc"    # so the shell reports "Exit", not "Done", when the runs failed
