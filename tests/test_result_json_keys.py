"""순서 7-0 — result.json(D10)의 키 이름: `abstraction` 키가 있고 `envelope` 키는 어디에도 없다(HANDOFF-04 §1·§5)."""

import json
import subprocess
import sys


def _keys(o, acc):
    if isinstance(o, dict):
        for k, v in o.items():
            acc.add(k)
            _keys(v, acc)
    elif isinstance(o, list):
        for v in o:
            _keys(v, acc)
    return acc


def test_result_json_keys(tmp_path, toy_paths):
    js = tmp_path / "result.json"
    cmd = [
        sys.executable,
        "-m",
        "nn_verifier.run",
        str(toy_paths[0]),
        str(toy_paths[1]),
        "--attack",
        "pgd",
        "--timeout",
        "30",
        "--inter",
        "ibp",
        "--abstraction",
        "crown",
        "--json",
        str(js),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    d = json.loads(js.read_text(encoding="utf-8"))
    keys = _keys(d, set())
    assert "abstraction" in keys and d["scope"]["abstraction"] == "crown"
    assert d["scope"]["engine"] == "scratch"  # HANDOFF-08-L F14-1: 엔진 기록(crown = 스크래치)
    assert not any("envelope" in k.lower() for k in keys), sorted(k for k in keys if "envelope" in k.lower())
