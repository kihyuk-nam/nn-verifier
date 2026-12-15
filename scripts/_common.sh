#!/usr/bin/env bash
# 공통: 저장소 루트·파이썬 실행 파일·PYTHONPATH (VNN-COMP 규약 스크립트 3개가 source 한다)
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
if [ -x "$REPO_ROOT/.venv/Scripts/python.exe" ]; then
  PYTHON="$REPO_ROOT/.venv/Scripts/python.exe"
elif [ -x "$REPO_ROOT/.venv/bin/python" ]; then
  PYTHON="$REPO_ROOT/.venv/bin/python"
else
  PYTHON="${PYTHON:-python3}"
fi
export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"

# presets.json에서 category의 옵션 목록을 공백 구분 문자열로
preset_args() {
  "$PYTHON" - "$SCRIPT_DIR/presets.json" "$1" <<'EOF'
import json, sys
d = json.load(open(sys.argv[1], encoding="utf-8"))
print(" ".join(d.get(sys.argv[2], d["default"])))
EOF
}
