"""순서 8g(H6-1): 벤치마크 기본 연도 2026 — benchmark_dir(name)의 기본 폴더, 연도 파싱, 2024 명시 경로.

보장하는 것: 2026 저장소가 있으면 year 없음 = `_vnncomp2026/benchmarks/<이름>/1.0`(가장 낮은 버전); yolo_2023 2026 instances.csv 72행;
  ACAS 1_1 onnx의 압축 푼 바이트가 기본(2026)과 2024에서 같음(sha256); year=2024 명시는 여전히 _vnncomp2024 폴더.
보장하지 않는 것: 2026 폴더가 없을 때의 후퇴 경고(그 환경에서는 건너뛴다); 저장소 커밋 값이 README와 같다는 것.
"""

from __future__ import annotations

import gzip
import hashlib
from pathlib import Path

import pytest

from nn_verifier.io.vnncomp import BENCH, DEFAULT_BENCHMARK_YEAR, benchmark_dir, benchmark_name, benchmark_year_of, read_instances, resolve_path

ACAS_ONNX = "onnx/ACASXU_run2a_1_1_batch_2000.onnx"


def _sha(p: Path) -> str:
    b = p.read_bytes()
    return hashlib.sha256(gzip.decompress(b) if p.suffix == ".gz" else b).hexdigest()


def test_benchmark_year_default():
    if not (BENCH / "_vnncomp2026" / "benchmarks").is_dir():
        pytest.skip("benchmarks/_vnncomp2026 not cloned — see benchmarks/README.md")
    assert DEFAULT_BENCHMARK_YEAR == 2026
    for name in ("acasxu_2023", "yolo_2023"):
        d = benchmark_dir(name)
        assert d is not None and d == BENCH / "_vnncomp2026" / "benchmarks" / name / "1.0", d
        assert benchmark_year_of(d) == 2026
        assert benchmark_dir(name, 2026) == d and benchmark_name(d) == name  # CSV CATEGORY는 "1.0"이 아니라 이름

    assert len(read_instances(benchmark_dir("yolo_2023") / "instances.csv")) == 72

    a24 = benchmark_dir("acasxu_2023", 2024)
    assert a24 == BENCH / "_vnncomp2024" / "benchmarks" / "acasxu_2023" and benchmark_year_of(a24) == 2024
    assert _sha(resolve_path(benchmark_dir("acasxu_2023") / ACAS_ONNX)) == _sha(resolve_path(a24 / ACAS_ONNX))

    assert benchmark_year_of(None) is None
    assert benchmark_year_of(Path("benchmarks") / "toy" / "toy2x2.onnx") is None
    assert benchmark_year_of("benchmarks/_vnncomp2026_results/x/results.csv") is None  # 결과 저장소는 벤치마크 연도 아님
    assert benchmark_year_of(r"C:\x\benchmarks\_vnncomp2025\benchmarks\test\a.onnx") == 2025
