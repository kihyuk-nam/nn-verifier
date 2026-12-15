"""순서 8a: 연도별 정답표 생성기(scripts/tools/vnncomp_truth.py)와 벤치마크 이름 매핑(tests/data/truth_name_map.json).

보장하는 것: --year 2024 정답표가 순서 6c~7c의 tests/data/acasxu_2023_truth.csv와 행 단위로 같다(일반화가 2024 동작을 바꾸지 않음);
  이름 매핑 파일의 모든 연도에서 acasxu_2023 → acasxu_2023.
보장하지 않는 것: 2025·2026 정답의 옳고 그름(그것은 반례 재검증과 EXPERIMENTS #8a의 교차 확인) — 결과 저장소가 없으면 건너뛴다.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RESULTS_2024 = ROOT / "benchmarks" / "_vnncomp2024_results"


def test_truth_year_map(tmp_path):
    if not RESULTS_2024.is_dir():
        pytest.skip("benchmarks/_vnncomp2024_results not cloned — see benchmarks/README.md")
    sys.path.insert(0, str(ROOT / "scripts" / "tools"))
    import vnncomp_truth as vt

    out = tmp_path / "acasxu_2023_truth_2024.csv"
    counts = vt.build_truth("acasxu_2023", "2024", RESULTS_2024, out, verbose=False)
    assert sum(counts.values()) == 186
    new = list(csv.reader(open(out, newline="", encoding="utf-8")))
    old = list(csv.reader(open(ROOT / "tests" / "data" / "acasxu_2023_truth.csv", newline="", encoding="utf-8")))
    assert len(new) == len(old)
    for a, b in zip(new, old):
        assert a == b

    nm = json.loads((ROOT / "tests" / "data" / "truth_name_map.json").read_text(encoding="utf-8"))
    assert nm, "truth_name_map.json has no year"
    for year, info in nm.items():
        assert info["map"]["acasxu_2023"] == "acasxu_2023", year
        assert "acasxu_2023" in info["repo_benchmarks"], year
