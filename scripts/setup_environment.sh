#!/usr/bin/env bash
# Reproducible Linux runtime: Python 3.10, PyTorch 2.0.1, CUDA 11.8.
set -euo pipefail
VIES_PROJECT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
VIES_CONDA="${CONDA_EXE:-$(command -v conda || true)}"
if [[ -z "$VIES_CONDA" ]]; then
    echo '请先初始化 conda，或设置 CONDA_EXE 为 conda 可执行文件。' >&2
    exit 1
fi
if ! "$VIES_CONDA" run -n vies python -c 'import sys; assert sys.version_info[:2] == (3, 10)' >/dev/null 2>&1; then
    "$VIES_CONDA" env create --file "$VIES_PROJECT/environment-linux.yml"
fi
"$VIES_CONDA" run -n vies python -m pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 --index-url https://download.pytorch.org/whl/cu118
"$VIES_CONDA" run -n vies python -m pip install -r "$VIES_PROJECT/requirements-linux.txt"
# Skip mmcv's opencv-python dependency because its bundled Qt conflicts with PyQt5.
"$VIES_CONDA" run -n vies python -m pip install --no-deps 'https://download.openmmlab.com/mmcv/dist/cu118/torch2.0.0/mmcv_full-1.7.2-cp310-cp310-manylinux1_x86_64.whl'
"$VIES_CONDA" run -n vies python -m pip install --no-deps -e "$VIES_PROJECT"
"$VIES_CONDA" run -n vies python "$VIES_PROJECT/scripts/install_tools.py"
"$VIES_CONDA" run -n vies python "$VIES_PROJECT/scripts/check_install.py"
