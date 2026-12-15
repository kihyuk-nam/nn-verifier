"""순서 3 — 명세 카탈로그: detection_confidence(cell=84)의 Objective = conftest TINYYOLO_PROP 파싱 결과(C·d), robustness·linear_output 형태.
순서 9-A-0: TINYYOLO_PROP = 2026 prop_000221(종전 2024 prop_000034) — 출력 색인 84 + 169a가 같아 cell=84 그대로(실측)."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import TINYYOLO_ONNX, TINYYOLO_PROP
from nn_verifier.model.graph import load_graph
from nn_verifier.spec import catalog
from nn_verifier.spec.types import Box
from nn_verifier.spec.vnnlib import load


def test_catalog(yolo_dir):
    g = load_graph(yolo_dir / TINYYOLO_ONNX)
    parsed = load(yolo_dir / TINYYOLO_PROP, g)
    built = catalog.build("detection_confidence", graph=g, x0=parsed.input_set.center, eps=1 / 255, cell=84)
    assert len(built.objectives) == 1
    np.testing.assert_array_equal(built.objectives[0].C, parsed.objectives[0].C)
    np.testing.assert_array_equal(built.objectives[0].d, parsed.objectives[0].d)
    # 상자는 클리핑 때문에 비교하지 않는다(HANDOFF-02 §3.2)


def test_catalog_robustness_and_linear(toy_graph):
    p = catalog.build("robustness", graph=toy_graph, x0=[0.0, 0.0], eps=0.25, label=0)  # 출력 1개 → 항 0개
    assert p.objectives == []
    box = Box([-1, -1], [1, 1])
    q = catalog.build("linear_output", graph=toy_graph, box=box, C=[[1.0]], d=[0.0])
    assert len(q.objectives) == 1 and q.objectives[0].rows == 1
    with pytest.raises(NotImplementedError):
        catalog.build("brightness")
    with pytest.raises(NotImplementedError):
        catalog.build("equivalence")
    with pytest.raises(KeyError):
        catalog.build("nope")


def test_catalog_robustness_rows(acas_dir):
    g = load_graph(acas_dir / "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz")
    p = catalog.build("robustness", graph=g, x0=np.zeros(5), eps=0.1, label=2, clip=(-0.5, 0.5))
    assert len(p.objectives) == 4
    for o, j in zip(p.objectives, [0, 1, 3, 4]):
        row = np.zeros(5)
        row[2], row[j] = 1.0, -1.0
        np.testing.assert_array_equal(o.C, row[None])
        assert o.d[0] == 0.0
    np.testing.assert_array_equal(p.input_set.lo, -0.1 * np.ones(5))
