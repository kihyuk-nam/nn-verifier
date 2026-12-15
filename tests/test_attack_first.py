"""순서 9-C F4 — 뿌리 공격·국소 탐색을 중간 구간 조이기(prepare) 앞으로(리포트 박스 2-10, HANDOFF-08 H8-4, 기본 on).

보장하는 것: (1) 공격이 실패하는 인스턴스(toy unsat)에서 attack_first on/off의 판정·reason·bound·tree·stats(시간 키 제외)·scope(attack_first 제외)가
  같다(같은 호출 순서·같은 난수열 — bab.root_falsify 한 곳). (2) 공격이 성공하는 인스턴스(test_sat)에서 on은 prepare(조이기)를 부르지 않고
  off와 같은 반례(x·항 번호)를 내며 stats.inter에 건너뜀 표시가 남는다. (3) CLI --no-attack-first가 scope.attack_first=False로 남고
  presets_to_opts는 기본(켬)일 때 키를 넣지 않는다(CONFIG 열 불변).
보장하지 않는 것: 시간 수치의 동일성(순서가 바뀌므로 공격 시작 시각이 다르다); 공격이 시간 상한에 걸리는 큰 인스턴스에서의 동일성."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np

from conftest import testbench_file as tb_file
from nn_verifier.run import result_json, run_instance


def _strip(o):
    """시간·메모리 키(…_s, …bytes…)를 재귀적으로 뺀 사본 — 순서가 바뀌면 달라지는 값."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (isinstance(k, str) and (k.endswith("_s") or "bytes" in k))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def test_attack_first_equivalent(toy_paths):
    """toy(공격 실패 → BaB 증명): on/off 결과가 시간 키 외에 같다."""
    outs = []
    for on in (True, False):
        combined, cases, info = run_instance(toy_paths[0], toy_paths[1], attack="pgd", inter="ibp", timeout=30, local_search=True, attack_first=on)
        d = json.loads(json.dumps(result_json(combined, cases, info)))  # result.json과 같은 직렬화
        assert d["scope"]["attack_first"] is on
        d["scope"].pop("attack_first")
        outs.append(_strip({"status": d["status"], "reason": d["reason"], "case": d["cases"][0], "scope": d["scope"]}))
    assert outs[0]["status"] == "verified" and outs[0]["case"]["reason"] == "bab_exhausted"
    assert outs[0]["case"]["payload"]["stats"]["inter"]["method"] == "ibp"  # 조이기는 두 경우 모두 실행
    assert outs[0] == outs[1]


def test_attack_first_skips_prepare(test_dir, monkeypatch):
    """test_sat(공격 성공): on은 prepare 호출 0회·stats.inter 건너뜀 표시·bound {}; off는 prepare 1회; 반례는 같다."""
    import nn_verifier.prepare as vp

    calls = []
    real = vp.prepare
    monkeypatch.setattr(vp, "prepare", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    res = {}
    for on in (True, False):
        calls.clear()
        combined, cases, _ = run_instance(
            tb_file(test_dir, "test_sat.onnx"), tb_file(test_dir, "test_prop.vnnlib"), attack="apgd", timeout=20, attack_first=on
        )
        assert combined.status.value == "falsified" and cases[0].reason == "attack", (on, cases[0].reason)
        st = cases[0].payload["stats"]
        if on:
            assert calls == [] and st["inter"] == {"method": "crown", "skipped": "attack_first"} and cases[0].payload["bound"] == {}
        else:
            assert len(calls) == 1 and st["inter"]["method"] == "crown" and "skipped" not in st["inter"]
        res[on] = cases[0].payload["counterexample"]
    assert res[True]["term"] == res[False]["term"]
    np.testing.assert_array_equal(np.asarray(res[True]["x"]), np.asarray(res[False]["x"]))


def test_attack_first_cli_and_preset(tmp_path, toy_paths):
    from nn_verifier.io.vnncomp import presets_to_opts

    for cat in ("default", "acasxu_2023", "yolo_2023", "test", "toy"):
        assert "attack_first" not in presets_to_opts(cat), cat  # 기본(켬)은 키 없음 — CSV CONFIG 불변
    js = tmp_path / "r.json"
    cmd = [
        sys.executable,
        "-m",
        "nn_verifier.run",
        str(toy_paths[0]),
        str(toy_paths[1]),
        "--attack",
        "pgd",
        "--timeout",
        "20",
        "--inter",
        "ibp",
        "--no-attack-first",
        "--json",
        str(js),
    ]
    subprocess.run(cmd, check=True, capture_output=True, text=True)
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["scope"]["attack_first"] is False and d["status"] == "verified"
