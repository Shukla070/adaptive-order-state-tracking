#!/usr/bin/env bash
# Their main.py is started through work/grazzi_launch.py, which maps one PyTorch argument renamed in 2.6
# (include_paths(cuda=...) -> device_type=...) used by their sLSTM import; their files are not edited.
# Grazzi et al.'s own code (github.com/automl/unlocking_state_tracking, commit 68f8e5f) on this laptop, on their
# DeltaNet [-1,1] parity configuration (xlstm/experiments/parity_delta_net_2.yaml), for comparison with our trainer on
# the same setting (PLAN.md, "Chomsky parity: Grazzi et al.'s own code (step B)"). Their code is read and run here only;
# nothing of it is copied into this repository (it is AGPL-licensed).
#
# It lives outside this repository, in its own virtual environment, so our .venv is never touched:
#   clone  ~/ext/unlocking_state_tracking      venv  ~/venvs/grazzi      logs  results/grazzi_ref_*.log (this repo)
#
#   bash work/run_grazzi_reference.sh setup     # clone, venv, torch 2.6.0+cu126, their fla copy, small packages
#   bash work/run_grazzi_reference.sh smoke     # 400 steps of seed 1: must print validation lines and finish
#   nohup bash work/run_grazzi_reference.sh run > results/grazzi_ref_run.log 2>&1 &     # seeds 1-3, 20 000 steps
#   bash work/run_grazzi_reference.sh summary   # final validation accuracy per seed -> scaled, sorted, median
#
# Modular arithmetic (16 Dec, PLAN "Modular-arithmetic attribution (test E)"): add "mod" after the subcommand.
#   bash work/run_grazzi_reference.sh smoke mod     # 1000 steps, validation every 200 as in the real run; prints hours
#   nohup bash work/run_grazzi_reference.sh run mod > results/grazzi_ref_mod_run.log 2>&1 &   # seeds 1-3, 100 000 steps
#   bash work/run_grazzi_reference.sh summary mod
# Their config xlstm/experiments/mod_arithmetic_delta_net_2.yaml, unchanged; chance 1/5, scaled = (acc - 0.2) / 0.8.
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
EXT="$HOME/ext/unlocking_state_tracking"
VENV="$HOME/venvs/grazzi"
COMMIT=68f8e5f
TASK="${2:-parity}"
case "$TASK" in
  parity) CFG=experiments/parity_delta_net_2.yaml;         LOGP=grazzi_ref_parity; SMOKE_LOG=grazzi_ref_smoke;     SMOKE_STEPS=400 ;;
  mod)    CFG=experiments/mod_arithmetic_delta_net_2.yaml; LOGP=grazzi_ref_mod;    SMOKE_LOG=grazzi_ref_smoke_mod; SMOKE_STEPS=1000 ;;
  *) echo "task must be parity or mod"; exit 1 ;;
esac
SEEDS="${3:-1 2 3}"
export WANDB_MODE=disabled          # their code logs to wandb; disabled makes every wandb call a no-op

need_venv() { [ -x "$VENV/bin/python" ] || { echo "run 'setup' first"; exit 1; }; }

case "${1:-}" in
setup)
  if [ -n "${VIRTUAL_ENV:-}" ]; then echo "deactivate the project's .venv first (run: deactivate)"; exit 1; fi
  mkdir -p "$HOME/ext" "$HOME/venvs"
  [ -d "$EXT/.git" ] || git clone https://github.com/automl/unlocking_state_tracking.git "$EXT"
  git -C "$EXT" -c advice.detachedHead=false checkout "$COMMIT"
  [ -x "$VENV/bin/python" ] || python3 -m venv "$VENV"
  "$VENV/bin/pip" install --upgrade pip
  "$VENV/bin/pip" install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
  "$VENV/bin/pip" install "transformers==4.46.3" einops ninja mambapy torchmetrics dacite omegaconf wandb tqdm
  # their fla copy requires the causal-conv1d CUDA kernel; the same version our .venv uses (1.7.0), so not a difference
  "$VENV/bin/pip" install --no-build-isolation "causal-conv1d==1.7.0"
  FLA_SKIP_CUDA_BUILD=TRUE "$VENV/bin/pip" install --no-build-isolation -e "$EXT/flash-linear-attention_mod"
  "$VENV/bin/python" - <<'EOF'
import torch, fla, triton
print("torch", torch.__version__, "| triton", triton.__version__, "| cuda", torch.cuda.is_available(), "| fla from", fla.__file__)
EOF
  ;;
smoke)
  need_venv
  cd "$EXT/xlstm"
  SMOKE_CFG="experiments/_smoke_$(basename "$CFG")"
  "$VENV/bin/python" - "$CFG" "$SMOKE_CFG" "$SMOKE_STEPS" <<'EOF'
import sys
from omegaconf import OmegaConf
src, dst, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
c = OmegaConf.load(src)
full = c.training.num_steps
c.training.num_steps, c.training.val_every_step = n, 200   # the real runs validate every 200 steps too
c.dataset.kwargs.count.train = n * 256
OmegaConf.save(c, dst)
print(f"smoke config {dst}: {n} of {full} steps, validation every 200, task {c.dataset.kwargs.synth_lang_type}")
EOF
  "$VENV/bin/python" "$REPO/work/grazzi_launch.py" --selftest
  t0=$(date +%s)
  PYTHONPATH="$PWD" "$VENV/bin/python" "$REPO/work/grazzi_launch.py" experiments/main.py \
    --config "$SMOKE_CFG" --seed 1 2>&1 | tee "$REPO/results/$SMOKE_LOG.log"
  t1=$(date +%s)
  grep -c "Validation\[" "$REPO/results/$SMOKE_LOG.log" | xargs -I{} echo "SMOKE: {} validation lines (need at least 2)"
  "$VENV/bin/python" - "$CFG" "$SMOKE_STEPS" "$((t1 - t0))" <<'EOF'
import sys
from omegaconf import OmegaConf
full, n, wall = OmegaConf.load(sys.argv[1]).training.num_steps, int(sys.argv[2]), int(sys.argv[3])
h = wall * full / n / 3600
print(f"SMOKE: {wall} s for {n} steps -> at most {h:.2f} h per run of {full:,} steps (start-up counted in), "
      f"{3 * h:.1f} h for 3 runs")
EOF
  ;;
run)
  need_venv
  cd "$EXT/xlstm"
  for s in $SEEDS; do
    echo "=== seed $s  $(date)"
    PYTHONPATH="$PWD" "$VENV/bin/python" "$REPO/work/grazzi_launch.py" experiments/main.py --config "$CFG" --seed "$s" \
      > "$REPO/results/${LOGP}_seed$s.log" 2>&1
    echo "=== seed $s done $(date)"
  done
  ;;
summary)
  python3 - "$REPO/results" "$LOGP" "$TASK" $SEEDS <<'EOF'
import re, statistics, sys, os
pat = re.compile(r"Validation\[(\w+)\].*?Accuracy'?: tensor\(([0-9.]+)")
logp, task, seeds = sys.argv[2], sys.argv[3], [int(x) for x in sys.argv[4:]]
chance = {"parity": 0.5, "mod": 0.2}[task]
rows = []
for s in seeds:
    p = os.path.join(sys.argv[1], f"{logp}_seed{s}.log")
    if not os.path.exists(p):
        print(f"seed {s}: no log"); continue
    hits = [float(m.group(2)) for m in pat.finditer(open(p, errors="replace").read())]
    if not hits:
        print(f"seed {s}: no validation line"); continue
    acc = hits[-1]; scaled = (acc - chance) / (1 - chance)
    rows.append(scaled)
    print(f"seed {s}: {len(hits)} validations; final accuracy {acc:.4f} -> scaled {scaled:.3f}; "
          f"highest scaled {max((h - chance) / (1 - chance) for h in hits):.3f}")
if rows:
    print(f"GRAZZI REFERENCE {task} DeltaNet[-1,1]: sorted {[round(x, 3) for x in sorted(rows)]}, "
          f"median {statistics.median(rows):.3f}, best {max(rows):.3f}, n {len(rows)}")
EOF
  ;;
*) sed -n 2,20p "$0"; exit 1 ;;
esac
