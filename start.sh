#!/usr/bin/env bash
set -euo pipefail
VIES_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
VIES_ENV_PREFIX="${VIES_ENV_PREFIX:-$HOME/.conda/envs/vies}"
if [[ ! -x "$VIES_ENV_PREFIX/bin/python" ]]; then
    if [[ -n "${CONDA_PREFIX:-}" && "${CONDA_DEFAULT_ENV:-}" == vies ]]; then
        VIES_ENV_PREFIX="$CONDA_PREFIX"
    else
        echo '找不到 vies 环境。请设置 VIES_ENV_PREFIX，或先 conda activate vies。' >&2
        exit 1
    fi
fi
export PATH="$VIES_ROOT/tools/ffmpeg/bin:$VIES_ENV_PREFIX/bin:$PATH"
export PYTHONPATH="$VIES_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export LD_LIBRARY_PATH="$VIES_ENV_PREFIX/lib:$VIES_ENV_PREFIX/lib/python3.10/site-packages/torch/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export CUDA_PATH="$VIES_ENV_PREFIX"
export MKL_THREADING_LAYER=GNU
exec "$VIES_ENV_PREFIX/bin/python" "$VIES_ROOT/run_vies.py" "$@"
