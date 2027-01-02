#!/bin/bash
# YAIB's own models, code unchanged, with the paper's chosen settings for MIMIC-IV: 5 repetitions x 5 folds, as in the
# paper. Every repetition is a separate step: after an interruption, the same command
# continues with the first unfinished one.
#   bash run_cv.sh <mortality|aki> <YAIB folder> <cohort folder> <dataset name> <log folder> GRU [LSTM Transformer]
# SMOKE=1 trains one fold for 2 epochs, to measure time and memory; its scores mean nothing.
# EXTRA="..." adds one setting, for tests only.
set -u
TASK=${1:?mortality or aki}; YAIB=${2:?YAIB folder}; DATA=${3:?cohort folder}; NAME=${4:?dataset name}; LOGS=${5:?log folder}; shift 5
case $TASK in mortality) TN=Mortality24; DIR=mortality24;; aki) TN=AKI; DIR=aki;; *) echo "task must be mortality or aki"; exit 1;; esac
case $DATA in *$DIR*) ;; *) echo "the cohort folder does not look like $TASK: $DATA"; exit 1;; esac
SMOKE=${SMOKE:-0}; REPS=5; FOLDS=5; RUNSET=("train_common.epochs=1000")
if [ "$SMOKE" = 1 ]; then REPS=1; FOLDS=1; LOGS="${LOGS%/}_smoke"
  RUNSET=("train_common.epochs=2" "execute_repeated_cv.cv_folds_to_train=1"); fi
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$LOGS" || exit 1
DATA=$(cd "$DATA" && pwd) || exit 1; LOGS=$(cd "$LOGS" && pwd) || exit 1
cd "$YAIB" || exit 1
RUN=${RUN:-uv run}
for M in "$@"; do
  case $TASK-$M in   # paper, Tables 24, 25 and 27
    mortality-GRU)  HP=("GRUNet.hidden_dim=77" "GRUNet.layer_dim=2" "Adam.lr=1.43e-4");;
    mortality-LSTM) HP=("LSTMNet.hidden_dim=185" "LSTMNet.layer_dim=2" "Adam.lr=3e-4");;
    mortality-Transformer) HP=("Transformer.hidden=48" "Transformer.heads=1" "Transformer.dropout=0.165" "Adam.lr=6.18e-5");;
    aki-GRU)  HP=("GRUNet.hidden_dim=139" "GRUNet.layer_dim=3" "Adam.lr=2.82e-4");;
    aki-LSTM) HP=("LSTMNet.hidden_dim=256" "LSTMNet.layer_dim=3" "Adam.lr=3e-4");;
    aki-Transformer) HP=("Transformer.hidden=72" "Transformer.heads=2" "Transformer.dropout=0.0413" "Adam.lr=1.22e-4");;
    *) echo "unknown model $M"; exit 1;;
  esac
  # the paper does not state the Transformer's attention dropout: 0, the code's default, is our choice
  if [ "$M" = Transformer ]; then HP+=("Transformer.depth=3" "Transformer.dropout_att=0.0" "Transformer.ff_hidden_mult=2"); fi
  BASE="$LOGS/$TASK-$M"; mkdir -p "$BASE"
  for ((R = 0; R < REPS; R++)); do
    OUT="$BASE/rep_$R"
    if [ -e "$OUT.done" ]; then echo "== $TASK $M repetition $R already finished"; continue; fi
    echo "== $TASK $M repetition $R started $(date +%H:%M)"
    $RUN python "$HERE/one_repetition.py" $R train -d "$DATA" -n "$NAME" -t BinaryClassification -tn "$TN" -m "$M" \
      --seed 1111 -l "$OUT/" -hp "${HP[@]}" "${RUNSET[@]}" ${EXTRA:+"$EXTRA"} >"$OUT.log" 2>&1
    code=$?
    if [ $code -ne 0 ]; then echo "STOPPED: code $code"; grep -E "Error" "$OUT.log" | tail -n 3 | cut -c1-300; exit 1; fi
    # YAIB ignores a misspelt setting without a word, so compare what was asked with what was used in every fold.
    python3 - "$OUT/$NAME/$TN/$M" $R $FOLDS "${HP[@]}" <<'PY' || { echo "STOPPED: wrong settings or folds"; exit 1; }
import glob, os, sys
run = sorted(glob.glob(os.path.join(sys.argv[1], "20*")))[-1]
rep, n, wanted = sys.argv[2], int(sys.argv[3]), sys.argv[4:]
files = glob.glob(os.path.join(run, "repetition_*", "fold_*", "train_config.gin"))
if len(files) != n or any(f"repetition_{rep}{os.sep}" not in f for f in files):
    sys.exit(f"  expected {n} folds of repetition {rep}, found {len(files)}")
for f in files:
    used = dict(line.split(" = ", 1) for line in open(f) if " = " in line)
    for want in wanted:
        key, value = want.split("=")
        if key not in used or abs(float(used[key]) - float(value)) > 1e-12:
            sys.exit(f"  {key}: wanted {value}, used {used.get(key, 'nothing').strip()}")
    asked = {w.split("=")[0] for w in wanted}
    model = {k.split(".")[0] for k in asked} - {"Adam"}
    extra = [k for k in used if k.split(".")[0] in model and k not in asked and not k.endswith(".num_classes")]
    if extra:   # a misspelt name leaves the real setting to YAIB's random choice, which shows up here
        sys.exit(f"  set by YAIB, not by us: {', '.join(extra)}")
print(f"  settings confirmed in {n} fold(s)")
PY
    touch "$OUT.done"
    echo "== $TASK $M repetition $R finished $(date +%H:%M)"
    grep -hoE "PROCEDURE DURATION [0-9:]+" "$OUT.log" | tr '\n' ' '; echo
  done
  $RUN python "$HERE/read_run.py" "$BASE"
done
