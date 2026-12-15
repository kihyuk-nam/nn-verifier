"""late verified 수집 옵션(2026-10-23): run_benchmark(timeout_scale)·rows_with_status·bench_run.only_set·scoring_9f의
scale_instances_text·late_verified_rows. _run_one은 가짜로 바꿔 검증기를 돌리지 않는다(toy 모델 사본으로 만든 임시 벤치마크).

보장하는 것: 기본 1.0에서 job timeout·CONFIG가 종전과 같음, scale이 job timeout에만 곱해지고 opts["timeout"]은 덮어쓰지 않음, 거르기·목록 함수의 규칙.
보장하지 않는 것: 실제 검증 실행·timeout 시간 준수(run_instance 몫)·주최 측 채점(process_results) 실행·bench_run/scoring_9f CLI 전체 경로.
"""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import pytest

import nn_verifier.io.vnncomp as vnncomp_mod
from nn_verifier.io.vnncomp import CSV_HEADER, instance_stem, rows_with_status, run_benchmark

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import bench_run  # noqa: E402
import scoring_9f  # noqa: E402


@pytest.fixture
def toybench(tmp_path, toy_paths):
    """benchmarks/toy/instances.csv와 같은 1행(timeout 60) — 저장소의 toy 폴더에는 onnx가 없어(make_toy로 생성) 임시 폴더에 만든다."""
    onnx, vnnlib = toy_paths
    bench = tmp_path / "toy"
    bench.mkdir()
    shutil.copy(onnx, bench / onnx.name)
    shutil.copy(vnnlib, bench / vnnlib.name)
    (bench / "instances.csv").write_text(f"{onnx.name},{vnnlib.name},60\n", encoding="utf-8")
    return bench


def test_run_benchmark_timeout_scale(tmp_path, toybench, monkeypatch):
    jobs = []

    def fake(job):
        jobs.append(job)
        return ["x"] * len(CSV_HEADER)

    monkeypatch.setattr(vnncomp_mod, "_run_one", fake)
    res = tmp_path / "res"

    def run(**kw):
        jobs.clear()
        run_benchmark(toybench, kw.pop("opts", {}), tmp_path / "o.csv", results_dir=res, workers=1, **kw)
        assert len(jobs) == 1
        return jobs[0]

    j = run()  # 기본: 종전과 같은 job·CONFIG
    assert j[3] == 60.0 and "timeout_scale" not in j[7]
    j1 = run(timeout_scale=1.0)
    assert j1[3] == 60.0 and j1[7] == j[7]
    j = run(timeout_scale=0.5)
    assert j[3] == 30.0 and j[7].endswith(";timeout_scale=0.5")
    j = run(opts={"timeout": 7}, timeout_scale=2)  # 고정 timeout이 덮는다: _run_one의 kw = {"timeout": job[3], **opts}
    kw = {"timeout": j[3], **j[4]}
    assert kw["timeout"] == 7 and j[7].endswith(";timeout_scale=2")
    for bad in (0, -1.0):
        with pytest.raises(ValueError):
            run_benchmark(toybench, {}, tmp_path / "o.csv", results_dir=res, workers=1, timeout_scale=bad)


def _write_rows(path: Path, rows: list[tuple[str, str, str]]) -> None:
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(CSV_HEADER)
        for onnx, vnn, res in rows:
            w.writerow(["b", onnx, vnn, "0.1", res, "1.0", "", "cfg"])


def test_rows_with_status(tmp_path):
    p = tmp_path / "r.csv"
    _write_rows(
        p,
        [
            ("n1.onnx", "p1.vnnlib", "timeout"),
            ("n1.onnx", "p2.vnnlib", "unsat"),
            ("onnx/medical/n2.onnx.gz", "vnnlib/medical/p3.vnnlib.gz", "timeout"),
        ],
    )
    assert rows_with_status(p, {"timeout"}) == {"n1__p1", "medical_n2__medical_p3"}
    assert rows_with_status(p, {"unsat"}) == {"n1__p2"}
    assert rows_with_status(p, {"sat"}) == set()


def test_bench_run_only_from(tmp_path):
    p = tmp_path / "r.csv"
    _write_rows(p, [("n1.onnx", "p1.vnnlib", "timeout"), ("n1.onnx", "p2.vnnlib", "unsat"), ("n1.onnx", "p3.vnnlib", "unknown")])
    assert bench_run.only_set(None, None) is None
    assert bench_run.only_set("a__b, c__d", None) == {"a__b", "c__d"}
    assert bench_run.only_set(None, str(p)) == {"n1__p1"}
    assert bench_run.only_set(None, str(p), "timeout,unknown") == {"n1__p1", "n1__p3"}
    assert bench_run.only_set("n1__p1,n1__p2", str(p), "timeout,unknown") == {"n1__p1"}  # --only와 교집합
    assert bench_run.scaled_name(1.0) == "" and bench_run.scaled_name(3) == "_x3" and bench_run.scaled_name(1.5) == "_x1.5"


def test_scale_instances_text():
    text = "# header comment\nonnx/a.onnx,vnnlib/p.vnnlib,116\n\nb.onnx, c.vnnlib , 30.5\r\nd.onnx,e.vnnlib,60"
    assert scoring_9f.scale_instances_text(text, 1.0) is text
    got = scoring_9f.scale_instances_text(text, 2)
    assert got == "# header comment\nonnx/a.onnx,vnnlib/p.vnnlib,232\n\nb.onnx, c.vnnlib ,61\r\nd.onnx,e.vnnlib,120"
    assert scoring_9f.scale_instances_text(text, 0.5).splitlines()[1] == "onnx/a.onnx,vnnlib/p.vnnlib,58"


def _row(res: str, rt: float, cat: str = "bx") -> dict:
    return {"CATEGORY": cat, "RESULT_STR": res, "RUNTIME": f"{rt:.3f}"}


def test_late_verified_rows():
    inst = [
        ("./n.onnx", "./p1.vnnlib", 100.0),
        ("n.onnx", "p2.vnnlib", 100.0),
        ("n.onnx", "p3.vnnlib", 100.0),
        ("n.onnx", "p4.vnnlib", 100.0),
        ("n.onnx", "p5.vnnlib", 50.0),
    ]
    k = [instance_stem(o.removeprefix("./"), v.removeprefix("./")) for o, v, _ in inst]
    ours = {k[0]: _row("unsat", 250.0), k[1]: _row("unsat", 40.0), k[2]: _row("timeout", 300.0), k[3]: _row("sat", 120.0), k[4]: _row("unsat", 160.0)}
    base = {
        k[0]: _row("timeout", 100.2),
        k[1]: _row("unsat", 41.0),
        k[2]: _row("timeout", 100.1),
        k[3]: _row("timeout", 100.3),
    }  # k[4]: base에 행 없음 → 1× 판정 없음으로 친다

    rows = scoring_9f.late_verified_rows(ours, inst, base)
    assert [r["vnnlib"] for r in rows] == ["p1.vnnlib", "p4.vnnlib", "p5.vnnlib"]  # 1× unsat·×m timeout 제외, inst 순서
    assert rows[0] == {
        "category": "bx",
        "onnx": "n.onnx",
        "vnnlib": "p1.vnnlib",
        "result": "unsat",
        "runtime": "250.000",
        "timeout_1x": "100",
        "ratio": "2.500",
        "base_result": "timeout",
        "base_runtime": "100.200",
    }
    assert rows[1]["ratio"] == "1.200" and rows[1]["result"] == "sat"
    assert rows[2]["ratio"] == "3.200" and rows[2]["base_result"] == "" and rows[2]["base_runtime"] == ""
    assert list(rows[0]) == scoring_9f.LATE_FIELDS
    assert scoring_9f.late_summary(rows) == "late_verified=3 sat=1 unsat=2 ratio<=1.5:1 <=2:0 <=3:1 >3:1"

    rows = scoring_9f.late_verified_rows(ours, inst, None, category="cz")  # base 없음: RUNTIME > timeout_1x인 sat/unsat만
    assert [r["vnnlib"] for r in rows] == ["p1.vnnlib", "p4.vnnlib", "p5.vnnlib"]
    assert all(r["category"] == "cz" and r["base_result"] == "" for r in rows)
    ours[k[1]] = _row("unsat", 100.0)  # RUNTIME == timeout_1x: 넘지 않음 → 제외
    assert "p2.vnnlib" not in [r["vnnlib"] for r in scoring_9f.late_verified_rows(ours, inst, None)]
