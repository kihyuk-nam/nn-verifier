"""순서 5 — VNN-COMP 입출력: 5종 Status → out.txt 첫 줄; sat이면 둘째 줄 S-식의 X 개수 = 입력 차원, Y 개수 = 출력 차원,
Y가 onnxruntime 출력과 상대 1e-3 이내; instances.csv 3열 파싱과 .gz 경로 해석; run.py로 toy 실행 → unsat + result.json."""

from __future__ import annotations

import json
import subprocess
import sys

import numpy as np
import pytest

from conftest import ROOT, testbench_file as tb_file, testbench_problem as tb_problem
from nn_verifier.io.vnncomp import benchmark_dir, cex_sexpr, parse_out, read_instances, resolve_path, write_out
from nn_verifier.result import Counterexample, Result, Status, ort_forward, recheck
from nn_verifier.run import combine, run_instance


@pytest.mark.parametrize(
    "status,first",
    [(Status.VERIFIED, "unsat"), (Status.FALSIFIED, "sat"), (Status.UNKNOWN, "unknown"), (Status.TIMEOUT, "timeout"), (Status.ERROR, "error")],
)
def test_vnncomp_io_first_line(tmp_path, status, first, test_dir):
    r = Result(status, "x")
    if status is Status.FALSIFIED:
        p = tb_problem(test_dir, "test_sat")
        ok, k, y = recheck(p, p.input_set.center)
        assert ok
        r.payload["counterexample"] = Counterexample(p.input_set.center.astype(np.float32).astype(np.float64), y, k).to_dict()
    out = tmp_path / "out.txt"
    write_out(r, out)
    lines = out.read_text().strip().split("\n")
    assert lines[0] == first and r.to_vnncomp() == first
    assert len(lines) == (2 if status is Status.FALSIFIED else 1)


def test_vnncomp_io_sat_sexpr(tmp_path, test_dir):
    p = tb_problem(test_dir, "test_sat")
    g = p.graph
    x = p.input_set.center
    ok, k, y = recheck(p, x)
    r = Result(Status.FALSIFIED, "attack", {"counterexample": Counterexample(x.astype(np.float32).astype(np.float64), y, k).to_dict()})
    out = tmp_path / "out.txt"
    write_out(r, out)
    status, cex = parse_out(out)
    assert status == "sat" and cex is not None
    xs, ys = cex
    assert xs.size == g.input_dim and ys.size == int(np.prod(g.output_shape))
    np.testing.assert_allclose(ys, ort_forward(g, xs), rtol=1e-3, atol=1e-6)  # Y = onnxruntime 출력
    np.testing.assert_array_equal(xs.astype(np.float32), x.astype(np.float32))
    assert cex_sexpr([0.5], [1.0]).startswith("((X_0 0.5) (Y_0 1.0))")


def test_vnncomp_io_instances_gz():
    for name in ("yolo_2023", "acasxu_2023"):
        d = benchmark_dir(name)
        if d is None:
            pytest.skip(f"{name} not downloaded")
        inst = read_instances(d / "instances.csv")
        assert inst and all(len(t) == 3 for t in inst)
        onnx, vnnlib, timeout = inst[0]
        assert onnx.suffix == ".gz" and vnnlib.suffix == ".gz" and onnx.exists() and vnnlib.exists()
        assert timeout == (300.0 if name == "yolo_2023" else 116.0)
    d = benchmark_dir("test")
    if d is not None:
        inst = read_instances(d / "instances.csv")
        assert inst[0][0].name in ("test_nano.onnx", "test_nano.onnx.gz") and inst[0][2] == 60.0  # 기본 2026 = onnx/*.gz(8g·9-A-0); 2024 명시 = 평면
    with pytest.raises(FileNotFoundError):
        resolve_path(ROOT / "benchmarks" / "nope.onnx")


def test_vnncomp_io_instances_missing_ok(tmp_path):
    """HANDOFF-14 14-0: instances.csv에 적힌 파일이 없는 행(cgan2026 small_transformer — large_models.zip 미수신)은 기본(missing_ok=True)으로
    CSV 경로 그대로 돌려 인스턴스 수를 유지한다(일괄 실행에서 error 행이 됨); missing_ok=False면 종전대로 FileNotFoundError."""
    (tmp_path / "onnx").mkdir()
    (tmp_path / "vnnlib").mkdir()
    (tmp_path / "onnx" / "a.onnx.gz").write_bytes(b"x")
    (tmp_path / "vnnlib" / "p.vnnlib").write_text("; p", encoding="utf-8")
    (tmp_path / "instances.csv").write_text("onnx/a.onnx,vnnlib/p.vnnlib,10\nonnx/missing.onnx,vnnlib/p.vnnlib,20\n", encoding="utf-8")
    inst = read_instances(tmp_path / "instances.csv")
    assert len(inst) == 2 and inst[0][0].name == "a.onnx.gz" and inst[0][1].name == "p.vnnlib"
    assert inst[1][0] == tmp_path / "onnx" / "missing.onnx" and not inst[1][0].exists() and inst[1][2] == 20.0
    with pytest.raises(FileNotFoundError):
        read_instances(tmp_path / "instances.csv", missing_ok=False)


def test_run_toy_cli(tmp_path, toy_paths):
    """python -m nn_verifier.run toy → out.txt = unsat, result.json 생성(D10 형식)."""
    out, js = tmp_path / "out.txt", tmp_path / "result.json"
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
        "--vnncomp-out",
        str(out),
        "--json",
        str(js),
    ]  # toy preset = ibp(순서 6b 뒤 CLI 기본은 crown)
    env = {"PYTHONPATH": str(ROOT / "src")}
    import os

    proc = subprocess.run(cmd, capture_output=True, text=True, env={**os.environ, **env})
    assert proc.returncode == 0, proc.stderr
    assert out.read_text().strip() == "unsat"
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["status"] == "verified" and d["cases"][0]["reason"] == "bab_exhausted"
    import onnxruntime
    from conftest import REFERENCE_ONNXRUNTIME, REFERENCE_PLATFORM

    assert d["env"]["onnxruntime"] == onnxruntime.__version__  # env는 실제 설치 버전(recheck 기준)을 적는다
    if REFERENCE_PLATFORM:  # 기준 플랫폼에서는 고정판(envs/requirements.txt) 그대로
        assert d["env"]["onnxruntime"] == REFERENCE_ONNXRUNTIME
    assert d["scope"]["abstraction"] == "crown" and d["scope"]["inter"] == "ibp"
    assert set(d["cases"][0]["payload"]) >= {"bound", "stats", "attack", "spec_tree", "certificate"}
    assert d["cases"][0]["payload"]["stats"]["inter"]["method"] == "ibp"
    assert d["problem"]["onnx_sha256"] and d["problem"]["cases"] == 1


def test_run_prepare_only_and_combine(tmp_path, test_dir):
    r, cases, info = run_instance(tb_file(test_dir, "test_nano.onnx"), tb_file(test_dir, "test_nano.vnnlib"), prepare_only=True)
    assert r.reason == "prepare_only" and info["cases"] == 1
    v, f, u = Result(Status.VERIFIED, "a"), Result(Status.FALSIFIED, "attack", {"counterexample": {}}), Result(Status.UNKNOWN, "max_domains")
    assert combine([v, v]).status is Status.VERIFIED
    assert combine([v, f, u]).status is Status.FALSIFIED and combine([v, f, u]).payload["case_index"] == 1
    assert combine([v, u]).status is Status.UNKNOWN
