#!/usr/bin/env bash
# A separate environment for the WikiText-103 + SQuAD study (PLAN, 28 December). The project's main environment (`mp`:
# torch 2.6, our patched fla 0.2.2) and YAIB's environment are not touched.
# Why separate: fla 0.5.2, which their baselines use, declares torch>=2.7 and triton>=3.3 in its package metadata.
# Versions as close to theirs as stable releases allow (their Appendix C.3: torch 2.11.0 nightly, Triton 3.6.0,
# fla 0.5.2, transformers 4.57.3). torch 2.11.0 from PyPI is built for CUDA 13.0 and pins triton 3.6.0.
# Run once, from anywhere:  bash work/squad/install.sh
set -euo pipefail
V="$HOME/venvs/squad"
[ -d "$HOME/ext/FLINT-EGAM" ] || { echo "first clone their code (see the instructions): ~/ext/FLINT-EGAM is missing"; exit 1; }
python3.12 -m venv "$V"
. "$V/bin/activate"
pip install --upgrade pip
pip install torch==2.11.0 triton==3.6.0
pip install fla-core==0.5.2 flash-linear-attention==0.5.2 transformers==4.57.3 "datasets>=3.3" einops numpy pytest
python - <<'E'
import torch, triton, fla, transformers
print("torch", torch.__version__, "CUDA", torch.version.cuda, "| triton", triton.__version__, "| fla", fla.__version__,
      "| transformers", transformers.__version__)
assert torch.cuda.is_available(), "no GPU visible: check the Windows NVIDIA driver (CUDA 13.0 needs driver 580 or newer)"
print("GPU", torch.cuda.get_device_name(0), "| bf16", torch.cuda.is_bf16_supported())
x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
print("matmul ok", float((x @ x).float().abs().mean()) > 0)
E
pip freeze > "$HOME/venvs/squad_freeze.txt"
echo "installed in $V; package list in ~/venvs/squad_freeze.txt"
