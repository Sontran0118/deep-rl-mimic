#!/usr/bin/env bash
# One-time setup on a Linux CUDA machine (e.g. a rented RTX 5070 Ti box).
#   git clone https://github.com/Sontran0118/deep-rl-mimic.git && cd deep-rl-mimic
#   bash scripts/setup_gpu.sh
# Creates .venv, installs torch for CUDA 12.8 (needed for RTX 50xx / Blackwell)
# and JAX with CUDA, checks both see the GPU, runs the tests, then benchmarks MJX.
set -euo pipefail

PY=${PYTHON:-}
if [ -z "$PY" ]; then
  for candidate in python3.12 python3.11 python3.10; do
    if command -v "$candidate" >/dev/null; then PY=$candidate; break; fi
  done
fi
[ -n "$PY" ] || { echo "Need Python 3.10-3.12 (set PYTHON=...)"; exit 1; }
echo "Using $($PY --version)"

$PY -m venv .venv
. .venv/bin/activate
python -m pip install -q --upgrade pip
python -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -q -e ".[mjx]"
python -m pip install -q "jax[cuda12]==0.5.3"

python - <<'EOF'
import jax, torch
print("torch", torch.__version__, "cuda available:", torch.cuda.is_available(),
      torch.cuda.get_device_name(0) if torch.cuda.is_available() else "")
print("jax", jax.__version__, "devices:", jax.devices())
assert torch.cuda.is_available(), "torch cannot see the GPU"
assert any(d.platform == "gpu" for d in jax.devices()), "JAX cannot see the GPU"
EOF

export XLA_PYTHON_CLIENT_PREALLOCATE=false  # let JAX and torch share GPU memory
python -m unittest discover -s tests
python scripts/bench_mjx.py --n-envs 512 1024 2048 4096

cat <<'EOF'

Setup done. Train inside tmux so it survives disconnects:
  tmux new -s walk
  source .venv/bin/activate && export XLA_PYTHON_CLIENT_PREALLOCATE=false
  python scripts/train.py --config configs/walk_mjx.yaml
Pick --n-envs from the benchmark above (the largest before steps/s stops improving).
EOF
