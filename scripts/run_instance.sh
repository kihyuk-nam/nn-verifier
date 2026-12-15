#!/usr/bin/env bash
# VNN-COMP 규약: run_instance.sh v1 <category> <onnx> <vnnlib> <out.txt> <timeout_s> — 검증 후 결과 파일 작성.
set -euo pipefail
VERSION="$1"; CATEGORY="$2"; ONNX="$3"; VNNLIB="$4"; OUT="$5"; TIMEOUT="$6"
[ "$VERSION" = "v1" ] || { echo "unsupported version $VERSION" >&2; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/_common.sh"
ARGS="$(preset_args "$CATEGORY")"
# shellcheck disable=SC2086
"$PYTHON" -m nn_verifier.run "$ONNX" "$VNNLIB" $ARGS --timeout "$TIMEOUT" --vnncomp-out "$OUT" --json "${OUT%.txt}.json"
