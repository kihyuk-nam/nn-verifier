"""순서 4 — inter="crown"의 원뿔 제한: 소형 CNN(Conv 3×3 두 층 + AvgPool + Gemm, 출력 1칸 목적)에서 cone=True/False의 원뿔 안
중간 구간·최종 L이 같고, 원뿔 밖 뉴런의 실제 Λ = 0; 원뿔 제한이 IBP보다 촘촘하고 건전(표본 최소 ≥ L).
순서 6a 확장: 조이기 산술 float32(+여유, 기본)·float64 둘 다에서 켬/끔이 비트 동일.
순서 9-C F6(DECISIONS -92): 비트 동일은 기준 플랫폼(Windows)에서만 단언하고, 다른 플랫폼은 conftest.PLATFORM_TOL(float32 atol 1e-6 ·
float64 atol 1e-12)로 완화한다 — 원뿔 켬(행 6)·끔(행 1148)은 역전파 배치 모양이 달라 BLAS 합산 순서가 바뀐다(맥 M2 Max 실측 2.4e-7·4.4e-16).
원뿔 밖 = IBP 복사와 건전성(표본 최소 ≥ L)은 플랫폼과 무관하게 그대로."""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper

from _nets import make_model, save
from conftest import REFERENCE_PLATFORM, assert_platform_close, device_is_cuda
from nn_verifier.abstraction.base import backward, cone_mask, relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem


@pytest.fixture(scope="module")
def cnn(tmp_path_factory):
    rng = np.random.default_rng(5)
    w = lambda *s: rng.normal(0, 0.5, s).astype(np.float32)
    inits = {"W1": w(4, 1, 3, 3), "b1": w(4), "W2": w(4, 4, 3, 3), "b2": w(4), "G": w(3, 4 * 6 * 6), "g": w(3)}
    nodes = [
        helper.make_node("Conv", ["x", "W1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "W2", "b2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("AveragePool", ["r2"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("Flatten", ["p"], ["f"]),
        helper.make_node("Gemm", ["f", "G", "g"], ["y"], transB=1),
        helper.make_node("Relu", ["y"], ["ry"]),
    ]
    # 출력 [1,3]; 마지막 Relu는 출력에 붙어 원뿔이 자명해지므로 y를 출력으로 쓴다(ry는 소비자 없음 → 제거)
    nodes = nodes[:-1]
    path = save(make_model(nodes, inits, [1, 1, 12, 12]), tmp_path_factory.mktemp("cnn") / "cnn.onnx")
    g = load_graph(path)
    # 목적: G의 첫 행 중 첫 풀링 칸(f 색인 0)만 쓰도록 G를 희소화하지 않고, 출력 y_0만 보는 목적 → 원뿔 = y_0에 이어지는 f 원소들
    G = g.nodes["y"].params["W"]
    G[0, :] = 0
    G[0, 0] = 1.0  # y_0 = f_0 + g_0 → 원뿔은 풀링 칸 (0,0) 하나에서 시작
    c = rng.uniform(-1, 1, g.input_dim)
    return Problem(g, Box(c - 0.3, c + 0.3), [Objective([[1.0, 0.0, 0.0]], [0.0])], "cnn")


@pytest.mark.parametrize("dtype", ["float32", "float64"])
def test_inter_cone(cnn, dtype):
    p_on, i_on = prepare(cnn, "crown", inter="crown", cone=True, inter_dtype=dtype)
    p_off, i_off = prepare(cnn, "crown", inter="crown", cone=False, inter_dtype=dtype)
    _, i_ibp = prepare(cnn, "crown", inter="ibp")
    assert i_on.stats["dtype"] == dtype and i_off.stats["dtype"] == dtype
    assert i_on.stats["pad"] == (1e-5 if dtype == "float32" else 0.0)
    masks = cone_mask(cnn.graph, cnn.objectives[0].C)
    names = relu_inputs(cnn.graph)
    fracs = [float(masks[t].mean()) for t in names]
    print(
        f"\n[{dtype}] cone fraction per ReLU input: {fracs}; rows on/off: {[x['rows'] for x in i_on.stats['layers']]} / "
        f"{[x['rows'] for x in i_off.stats['layers']]}"
    )
    assert 0 < fracs[1] < 1  # 원뿔이 자명하지 않음
    for t in names:
        m = masks[t]
        for a_on, a_off in zip(i_on.bounds[t], i_off.bounds[t]):
            assert_platform_close(a_on[m], a_off[m], f"cone_{dtype}", f"cone on/off inside cone, tensor {t}")  # 원뿔 안: 기준 플랫폼 비트 동일
        for a_on, a_ibp in zip(i_on.bounds[t], i_ibp.bounds[t]):
            np.testing.assert_array_equal(a_on[~m], a_ibp[~m])  # 원뿔 밖: IBP 그대로
    L_on = CrownAbstraction().bound(p_on, None, i_on)
    L_off = CrownAbstraction().bound(p_off, None, i_off)
    L_ibp = CrownAbstraction().bound(cnn, None, i_ibp)
    if REFERENCE_PLATFORM and not device_is_cuda():  # 10-0 (c): 장치가 cuda면 비기준 허용오차
        assert L_on.L == L_off.L and np.array_equal(L_on.L_rows, L_off.L_rows)
    else:
        assert_platform_close(np.asarray(L_on.L_rows), np.asarray(L_off.L_rows), f"cone_{dtype}", "L_rows cone on/off")
        assert_platform_close(np.float64(L_on.L), np.float64(L_off.L), f"cone_{dtype}", "L cone on/off")
    assert L_on.L >= L_ibp.L
    assert i_on.stats["cone"] and not i_off.stats["cone"] and i_on.stats["unstable_after"] <= i_ibp.stats["unstable_after"]
    # 원뿔 밖 Λ = 0 (구조적 원뿔 ⊇ 실제)
    rec = {t: None for t in names}
    backward(cnn.graph, cnn.objectives[0].C, cnn.objectives[0].d, i_on, record=rec)
    for t in names:
        nz = (rec[t].numpy() != 0).any(0)
        assert not np.any(nz & ~masks[t])
    # 건전성: 표본 최소 ≥ L
    rng = np.random.default_rng(0)
    xs = rng.uniform(cnn.input_set.lo, cnn.input_set.hi, (3000, cnn.graph.input_dim))
    m = cnn.objectives[0].value(cnn.graph.forward(xs))
    assert m.min() >= L_on.L - 1e-5 * (1 + abs(m.min()))
