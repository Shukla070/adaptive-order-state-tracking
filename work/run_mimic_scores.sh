#!/usr/bin/env bash
# Per-medicine scores of the 15 fixed-order MIMIC models (PLAN.md, "MIMIC-IV fixed-order sweep --
# result, 7 November"): exact match by sequence and by set, precision, recall and F1 by group, on one
# fixed random sample of 2 000 dev examples per history length (4, 8, 12 updates), the same for
# every model. Aggregates go to results/mimic_scores/; example answers only to
# <data folder>/scores/ (credentialed; never shared).
# RESUMABLE: models already scored are skipped. Launch from the repo root (mp):
#   nohup bash work/run_mimic_scores.sh >> results/mimic_scores_driver.log 2>&1 &
# Watch:
#   watch -n 120 "tail -n 4 results/mimic_scores_driver.log"
set -u
cd "$(dirname "$0")/.."
DATA="${MIMIC_DIR:-$HOME/mimic_task/v1}"
OUTD=results/mimic_scores
if pgrep -f "exp_gate_train.py|exp_boxes_gate.py|exp_boxes_order.py|exp_boxes_cut.py|exp_med_order.py|exp_med_gate.py|exp_mimic_order.py|score_med_drugs.py" > /dev/null; then
    echo "a training or scoring run is already active -- refusing to start a second one"
    exit 1
fi
[ -s "$DATA/dev.jsonl" ] || { echo "$DATA/dev.jsonl not found"; exit 1; }
mkdir -p "$OUTD"
failed=0; scored=0; skipped=0
for s in 0 1 2 3 4; do
    for n in 1 2 3; do
        name="fixed_nh${n}_seed${s}"
        ck="$DATA/models/$name.pt"
        out="$OUTD/$name.json"
        if [ -s "$out" ]; then skipped=$((skipped + 1)); continue; fi
        if [ ! -s "$ck" ]; then echo "$(date -u) $name: checkpoint missing"; failed=$((failed + 1)); continue; fi
        echo "$(date -u) $name: scoring"
        python -u work/score_med_drugs.py --task mimic --med_dir "$DATA" --checkpoint "$ck" --out "$out" \
            >> "$OUTD/$name.log" 2>&1
        rc=$?
        if [ "$rc" -eq 0 ] && [ -s "$out" ]; then
            scored=$((scored + 1)); echo "$(date -u) $name: done ($(grep -m1 'decoded' "$OUTD/$name.log"))"
        else
            failed=$((failed + 1)); rm -f "$out"; echo "$(date -u) $name: FAILED (exit $rc; see $OUTD/$name.log)"
        fi
    done
done
echo "$(date -u) scored $scored, skipped $skipped (already done), failed $failed"
if [ "$failed" -eq 0 ]; then echo "$(date -u) COMPLETE"; exit 0; fi
echo "$(date -u) INCOMPLETE -- relaunch to retry the failed models"; exit 1
