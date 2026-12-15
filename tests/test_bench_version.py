"""HANDOFF-20 20-0: 명세 버전 폴더 선택 — benchmark_dir(version=)·환경 변수 NN_VERIFIER_BENCH_VERSION.

기본(인자·환경 변수 없음)은 종전과 같은 폴더(가장 낮은 버전). 버전을 고르면 그 폴더만, 없으면 None(다른 버전으로 후퇴하지 않음).
"""

from __future__ import annotations

import warnings

import pytest

from nn_verifier.io import vnncomp
from nn_verifier.io.vnncomp import BENCH_VERSION_ENV, bench_version, benchmark_dir


def _mk(root, name, versions):
    for v in versions:
        d = root / "_vnncomp2026" / "benchmarks" / name / v
        d.mkdir(parents=True)
        (d / "instances.csv").write_text("onnx/a.onnx,vnnlib/a.vnnlib,10\n", encoding="utf-8")


@pytest.fixture
def fake_bench(tmp_path, monkeypatch):
    monkeypatch.setattr(vnncomp, "BENCH", tmp_path)
    monkeypatch.delenv(BENCH_VERSION_ENV, raising=False)
    vnncomp._VERSION_WARNED.clear()
    _mk(tmp_path, "both", ["1.0", "2.0"])
    _mk(tmp_path, "only1", ["1.0"])
    _mk(tmp_path, "only2", ["2.0"])
    flat = tmp_path / "_vnncomp2026" / "benchmarks" / "flat"
    flat.mkdir(parents=True)
    (flat / "instances.csv").write_text("", encoding="utf-8")
    return tmp_path


def test_bench_version_default_is_lowest(fake_bench):
    assert bench_version() is None
    assert benchmark_dir("both").name == "1.0"
    assert benchmark_dir("only2").name == "2.0"  # 종전 규칙: 1.0이 없으면 가장 낮은 버전
    assert benchmark_dir("flat").name == "flat"


def test_bench_version_argument_and_env(fake_bench, monkeypatch):
    assert benchmark_dir("both", version="2.0").name == "2.0"
    assert benchmark_dir("both", 2026, "2.0").name == "2.0"
    monkeypatch.setenv(BENCH_VERSION_ENV, "2.0")
    assert bench_version() == "2.0"
    assert benchmark_dir("both").name == "2.0"
    assert benchmark_dir("both", version="1.0").name == "1.0"  # 인자가 환경 변수보다 먼저
    assert benchmark_dir("flat").name == "flat"  # 버전 폴더가 없는 벤치마크는 그대로
    monkeypatch.setenv(BENCH_VERSION_ENV, "  ")
    assert bench_version() is None and benchmark_dir("both").name == "1.0"


def test_bench_version_missing_has_no_fallback(fake_bench, monkeypatch):
    # 종전 규칙의 후퇴 폴더(benchmarks/<name>)가 있어도 쓰지 않는다
    (fake_bench / "only1").mkdir()
    (fake_bench / "only1" / "instances.csv").write_text("", encoding="utf-8")
    with pytest.warns(UserWarning, match="version folder '2.0' not found"):
        assert benchmark_dir("only1", version="2.0") is None
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # 같은 (이름, 버전)은 한 번만 경고
        assert benchmark_dir("only1", version="2.0") is None
    monkeypatch.setenv(BENCH_VERSION_ENV, "2.0")
    assert benchmark_dir("only1") is None
