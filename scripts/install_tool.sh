#!/usr/bin/env bash
# VNN-COMP 규약: install_tool.sh v1 — 의존성 설치(한 번). CPU 전용, Gurobi 없음.
set -euo pipefail
VERSION="$1"
[ "$VERSION" = "v1" ] || { echo "unsupported version $VERSION" >&2; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PYTHON" -m pip install -r "$REPO_ROOT/envs/requirements.txt"
"$PYTHON" -c "import nn_verifier, torch, onnxruntime; print('nn_verifier', nn_verifier.__version__, 'torch', torch.__version__, 'onnxruntime', onnxruntime.__version__)"
