#!/bin/bash
# Build YAIB's mortality and AKI cohorts from MIMIC-IV v2.2, using the YAIB-cohorts container.
# YAIB-cohorts prints patient rows. Here that output goes only to log files next to the data;
# the screen shows step names, row counts and pass/fail, which are safe to share.
#   sudo bash run_cohorts.sh <YAIB-cohorts folder> <ricu data folder>
set -u
COHORTS=${1:?folder of YAIB-cohorts}; DATA=${2:?ricu data folder}
HERE=$(cd "$(dirname "$0")" && pwd); LOGS="$DATA/logs"; mkdir -p "$LOGS"
cp "$HERE/import_miiv.R" "$HERE/summarise_cohorts.R" "$COHORTS/R/" || exit 1
cd "$COHORTS/docker" || exit 1
in_container() { docker compose run --rm -T -w /home/ruser/app/R yaib_cohorts Rscript "$@" </dev/null; }

echo "== import ($(date +%H:%M))"
in_container import_miiv.R 2>"$LOGS/import_stderr.log" | tee "$LOGS/import.log"
[ "${PIPESTATUS[0]}" -eq 0 ] || { echo "STOPPED: import failed"; exit 1; }
for step in base_cohort mortality aki; do
  echo "== $step ($(date +%H:%M))"
  in_container $step.R --src miiv >"$LOGS/$step.log" 2>&1; code=$?
  [ $code -eq 0 ] || { echo "STOPPED: $step failed with code $code (137 means out of memory). Log, may hold patient rows: $LOGS/$step.log"; exit 1; }
done
echo "== done ($(date +%H:%M))"
in_container summarise_cohorts.R miiv 2>/dev/null | grep -E "stays|no cohort"
