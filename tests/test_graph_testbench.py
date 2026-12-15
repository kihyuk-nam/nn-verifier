"""순서 3 (D-B) — VNN-COMP `test` 벤치마크: opset 8(test_sat·test_unsat, [1,1,1,5])·opset 14 + 1-D 입력(test_nano/tiny/small, [1])
적재·순전파가 onnxruntime과 일치. 1-D 입력은 앞에 배치 축을 붙여 (1, d)로 다루고, `W @ x` MatMul을 허용한다.
순서 9-A-0: 기본 2026 배치(onnx/·vnnlib/ + .gz) — 경로는 conftest testbench_file(2024 평면 배치도 해석)."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import testbench_file as tb_file
from nn_verifier.model.graph import load_graph
from nn_verifier.result import ort_forward
from nn_verifier.spec.vnnlib import load


@pytest.mark.parametrize(
    "name,opset,onnx_in,ours_in",
    [
        ("test_sat", 8, (1, 1, 1, 5), (1, 1, 1, 5)),
        ("test_unsat", 8, (1, 1, 1, 5), (1, 1, 1, 5)),
        ("test_nano", 14, (1,), (1, 1)),
        ("test_tiny", 14, (1,), (1, 1)),
        ("test_small", 14, (1,), (1, 1)),
    ],
)
def test_testbench_forward_vs_ort(test_dir, name, opset, onnx_in, ours_in):
    g = load_graph(tb_file(test_dir, f"{name}.onnx"))
    assert g.opset == opset and g.onnx_input_shape == onnx_in and g.input_shape == ours_in
    rng = np.random.default_rng(0)
    xs = rng.uniform(-1, 1, (16, g.input_dim)).astype(np.float32)
    ours = g.forward(xs).reshape(16, -1)
    ref = np.stack([ort_forward(g, x) for x in xs])
    np.testing.assert_allclose(ours, ref, rtol=1e-4, atol=1e-5)
    spec = "test_prop.vnnlib" if name in ("test_sat", "test_unsat") else f"{name}.vnnlib"
    p = load(tb_file(test_dir, spec), g)
    assert p.input_set.lo.size == g.input_dim


def test_testbench_sat_unsat_samples(test_dir):
    """HANDOFF-02 사실 3(실측 재현): test_sat는 무작위 점이 모두 위반, test_unsat는 위반 0."""
    rng = np.random.default_rng(0)
    for name, expect_all in (("test_sat", True), ("test_unsat", False)):
        g = load_graph(tb_file(test_dir, f"{name}.onnx"))
        p = load(tb_file(test_dir, "test_prop.vnnlib"), g)
        xs = rng.uniform(p.input_set.lo, p.input_set.hi, (2000, 5))
        m = p.objectives[0].value(g.forward(xs))
        frac = float(np.mean(m <= 0))
        print(f"\n{name}: violated {frac:.3f}, m min {m.min():.5f}")
        assert frac == (1.0 if expect_all else 0.0)
