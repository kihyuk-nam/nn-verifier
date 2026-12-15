#!/usr/bin/env bash
# VNN-COMP 규약: prepare_instance.sh v1 <category> <onnx> <vnnlib> — 적재·지원 검사·파싱만(분석 금지). 지원 밖이면 비영 종료.
set -euo pipefail
VERSION="$1"; CATEGORY="$2"; ONNX="$3"; VNNLIB="$4"
[ "$VERSION" = "v1" ] || { echo "unsupported version $VERSION" >&2; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
"$PYTHON" -m nn_verifier.run "$ONNX" "$VNNLIB" --prepare-only --json /dev/null
