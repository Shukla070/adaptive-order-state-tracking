#!/usr/bin/env bash
# The gate on the MIMIC-IV medication task (PLAN.md, "The gate on the MIMIC-IV medication task --
# pre-registered 7 November, before any run").
#
#   1. GPU smoke: gamma 0.003, seed 0, 300 steps -> results/mimic_gate_smoke.json. The runs start
#      only if it finished 300 steps without diverging, logged the early order, scored W8 and W12,
#      reported the order of both layers and took <= 8 min.
#   2. Stage 1 (probe): gamma 0.001, 0.003, 0.01 x seeds 0, 1 (6 runs, ~22 h).
#   3. Stage 2 (final): the script chooses gamma from stage 1 by the registered rule and runs
#      seeds 2, 3, 4 (~11 h). If no gamma qualifies it exits with code 3 and stage 2 is not run.
#   4. Read-out: results/mimic_gate_summary.txt.
# Results in results/mimic_gate.{json,log}; models in ~/mimic_task/v1/models (outside the repo).
# RESUMABLE: launch again and finished runs are skipped (the smoke is not repeated). After a CUDA
# fault each stage resumes by itself (up to 3 retries, 2 min apart); never after other failures.
#
# Launch from the repo root (mp), with no other GPU job running:
#   nohup bash work/run_mimic_gate.sh >> results/mimic_gate_driver.log 2>&1 &
# Watch:
#   watch -n 300 "tail -n 3 results/mimic_gate_driver.log; grep '<<<' results/mimic_gate.log | tail -n 3"
set -u
cd "$(dirname "$0")/.."
DATA="${MIMIC_DIR:-$HOME/mimic_task/v1}"
OUT=results/mimic_gate.json
LOG=results/mimic_gate.log
SMOKE=results/mimic_gate_smoke.json
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py|exp_med_order.py|exp_med_gate.py|exp_mimic_order.py|exp_mimic_gate.py|score_med_drugs.py" > /dev/null; then
    echo "a training or scoring run is already active -- refusing to start a second one"
    exit 1
fi
[ -s "$DATA/train.jsonl" ] || { echo "$DATA/train.jsonl not found"; exit 1; }
[ -s results/mimic_order.json ] || { echo "results/mimic_order.json (the fixed sweep) is needed as the reference"; exit 1; }

if [ -e "$SMOKE" ]; then
    if python work/exp_mimic_gate.py --smoke_ok "$SMOKE" > results/mimic_gate_smoke_verdict.txt 2>&1; then
        echo "$(date -u) smoke already passed (results/mimic_gate_smoke_verdict.txt)"
    else
        echo "$(date -u) an earlier smoke failed (results/mimic_gate_smoke_verdict.txt) -- move $SMOKE aside to retry"
        exit 1
    fi
else
    echo "$(date -u) smoke: gamma 0.003, seed 0, 300 steps"
    python -u work/exp_mimic_gate.py --stage probe --steps 300 --seeds 0 --gammas 0.003 --data_dir "$DATA" \
        --out "$SMOKE" --save_dir "" > results/mimic_gate_smoke.log 2>&1
    rc=$?    # saved first: a $(...) inside the echo would reset $?
    if [ "$rc" -ne 0 ]; then
        echo "$(date -u) smoke: FAILED (exit $rc, results/mimic_gate_smoke.log) -- not starting the runs"
        exit 1
    fi
    if ! python work/exp_mimic_gate.py --smoke_ok "$SMOKE" > results/mimic_gate_smoke_verdict.txt 2>&1; then
        echo "$(date -u) smoke gate FAILED (results/mimic_gate_smoke_verdict.txt) -- not starting the runs"
        exit 1
    fi
    echo "$(date -u) smoke OK:"; sed 's/^/    /' results/mimic_gate_smoke_verdict.txt
fi
[ -e "$OUT" ] && echo "$(date -u) resuming: runs already in $OUT are skipped"

stage() {   # $1 = probe | final; returns the script's exit code
    local rc=1 attempt start
    for attempt in 1 2 3 4; do
        echo "$(date -u) stage $1 (attempt $attempt)"
        start=$( (wc -l < "$LOG") 2>/dev/null || echo 0 )   # judge only this attempt's lines
        python -u work/exp_mimic_gate.py --stage "$1" --data_dir "$DATA" --out "$OUT" >> "$LOG" 2>&1
        rc=$?
        echo "$(date -u) stage $1: exit $rc"
        [ "$rc" -eq 0 ] && return 0
        [ "$rc" -eq 3 ] && return 3
        if ! tail -n +"$((start + 1))" "$LOG" | grep -q "CUDA error"; then
            echo "$(date -u) the failure is not a CUDA fault -- not retrying"
            return "$rc"
        fi
        [ "$attempt" -eq 4 ] && { echo "$(date -u) CUDA fault again after 3 retries -- stopping"; return "$rc"; }
        echo "$(date -u) CUDA fault -- resuming in 2 min (finished runs are kept)"
        sleep "${RETRY_WAIT:-120}"
    done
    return "$rc"
}

stage probe; rc=$?
if [ "$rc" -eq 0 ]; then
    stage final; rc=$?
    [ "$rc" -eq 3 ] && echo "$(date -u) NO GAMMA QUALIFIES: as registered, stage 2 is not run"
fi
python work/exp_mimic_gate.py --summary --out "$OUT" > results/mimic_gate_summary.txt 2>&1
echo "$(date -u) read-out in results/mimic_gate_summary.txt"
done_runs=$(grep -c "<<<" "$LOG" 2>/dev/null)   # grep -c prints 0 (and exits 1) when none
[ -n "$done_runs" ] || done_runs=0
if [ "$rc" -eq 0 ]; then
    echo "$(date -u) COMPLETE: both stages finished ($done_runs finished-run lines in the log)"
elif [ "$rc" -eq 3 ]; then
    echo "$(date -u) COMPLETE (stage 1 only, as registered: no gamma qualified)"
else
    echo "$(date -u) INCOMPLETE: stopped with exit $rc ($done_runs finished-run lines in the log) -- relaunch to resume"
fi
exit "$rc"
