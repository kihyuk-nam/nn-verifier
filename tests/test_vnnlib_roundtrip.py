"""순서 3 — 파싱 → dump → 파싱이 동일(C·d·상자 비트 일치). acasxu 명세 10개(prop_6은 case별) + TinyYOLO 1개(.gz) + toy.
TinyYOLO는 conftest TINYYOLO_PROP — 순서 9-A-0부터 2026 prop_000221(종전 2024 prop_000034)."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import TINYYOLO_ONNX, TINYYOLO_PROP
from nn_verifier.model.graph import load_graph
from nn_verifier.spec.vnnlib import dump, load_cases


def _same(p, q) -> None:
    np.testing.assert_array_equal(p.input_set.lo, q.input_set.lo)
    np.testing.assert_array_equal(p.input_set.hi, q.input_set.hi)
    assert len(p.objectives) == len(q.objectives)
    for a, b in zip(p.objectives, q.objectives):
        np.testing.assert_array_equal(a.C, b.C)
        np.testing.assert_array_equal(a.d, b.d)


@pytest.mark.parametrize("prop", range(1, 11))
def test_vnnlib_roundtrip(acas_dir, tmp_path, prop):
    g = load_graph(acas_dir / "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz")
    for k, p in enumerate(load_cases(acas_dir / f"vnnlib/prop_{prop}.vnnlib.gz", g)):
        out = tmp_path / f"prop_{prop}_case{k}.vnnlib"
        dump(p, out)
        (q,) = load_cases(out, g)
        _same(p, q)


def test_vnnlib_roundtrip_tinyyolo(yolo_dir, tmp_path):
    g = load_graph(yolo_dir / TINYYOLO_ONNX)
    (p,) = load_cases(yolo_dir / TINYYOLO_PROP, g)
    out = tmp_path / "yolo.vnnlib"
    dump(p, out)
    (q,) = load_cases(out, g)
    _same(p, q)


def test_vnnlib_roundtrip_toy(toy_problem, toy_graph, tmp_path):
    out = tmp_path / "toy.vnnlib"
    dump(toy_problem, out)
    (q,) = load_cases(out, toy_graph)
    _same(toy_problem, q)
