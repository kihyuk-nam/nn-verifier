"""순서 2 — DAG 되밀기: (1) 입력 → (Conv A ∥ Conv B) → Add2 → Relu → Gemm 과, 같은 함수를 Conv 하나(가중치 합)로 만든
사슬 망의 CROWN L·A 일치(상대오차 1e-6). (2) 순수 선형 DAG에서 되밀기 결과 Λ·x + c가 함수와 정확히 같음(전치 규칙 검사)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from onnx import helper

from _nets import coverage_net, make_model, save
from nn_verifier.abstraction.base import DTYPE, Inter, backward
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem


def _nets(conv_kw: dict, in_shape, rng):
    ci, co = in_shape[1], 3
    k = conv_kw["kernel_shape"]
    # 2⁻¹⁰ 격자 값 — float32에서 WA+WB가 정확해 두 망이 비트 단위로 같은 함수(반올림 차이를 규칙 오류와 섞지 않기 위해)
    q = lambda *s: (np.round(rng.normal(size=s) * 1024) / 1024).astype(np.float32)
    WA, WB, bA, bB = q(co, ci, *k), q(co, ci, *k), q(co), q(co)
    dag = [
        helper.make_node("Conv", ["x", "WA", "bA"], ["a"], **conv_kw),
        helper.make_node("Conv", ["x", "WB", "bB"], ["b"], **conv_kw),
        helper.make_node("Add", ["a", "b"], ["s"]),
        helper.make_node("Relu", ["s"], ["r"]),
        helper.make_node("Flatten", ["r"], ["f"]),
        helper.make_node("Gemm", ["f", "G", "g"], ["y"], transB=1),
    ]
    chain = [
        helper.make_node("Conv", ["x", "W", "bW"], ["s"], **conv_kw),
        helper.make_node("Relu", ["s"], ["r"]),
        helper.make_node("Flatten", ["r"], ["f"]),
        helper.make_node("Gemm", ["f", "G", "g"], ["y"], transB=1),
    ]
    return dag, chain, {"WA": WA, "WB": WB, "bA": bA, "bB": bB}, {"W": WA + WB, "bW": bA + bB}


@pytest.mark.parametrize(
    "conv_kw,in_shape",
    [
        ({"kernel_shape": [3, 3], "pads": [1, 1, 1, 1]}, [1, 2, 3, 3]),
        ({"kernel_shape": [3, 3], "strides": [2, 2], "pads": [0, 0, 1, 1]}, [1, 2, 5, 5]),  # stride 2 · 비대칭 pad
    ],
)
def test_dag_backward(tmp_path, conv_kw, in_shape):
    rng = np.random.default_rng(3)
    dag, chain, dag_w, chain_w = _nets(conv_kw, in_shape, rng)
    pads = conv_kw.get("pads", [0, 0, 0, 0])
    xp = torch.nn.functional.pad(torch.zeros(in_shape), (pads[1], pads[3], pads[0], pads[2]))
    flat = torch.nn.functional.conv2d(xp, torch.as_tensor(dag_w["WA"]), stride=conv_kw.get("strides", [1, 1]))[0].numel()
    G, g = rng.normal(size=(2, flat)).astype(np.float32), rng.normal(size=2).astype(np.float32)
    gd = load_graph(save(make_model(dag, {**dag_w, "G": G, "g": g}, in_shape), tmp_path / "dag.onnx"))
    gc = load_graph(save(make_model(chain, {**chain_w, "G": G, "g": g}, in_shape), tmp_path / "chain.onnx"))
    assert not gd.is_chain() and gc.is_chain()
    n = gd.input_dim
    c0 = rng.uniform(-1, 1, n)
    box = Box(c0 - 0.3, c0 + 0.3)
    obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
    pc, ic = prepare(Problem(gc, box, [obj], "chain"), "crown", inter="ibp")  # 사양 §4.3·§5 수치는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
    pd, idag = prepare(Problem(gd, box, [obj], "dag"), "crown", inter="ibp")
    # 같은 함수의 같은 텐서(Relu 입력)에 같은 중간 구간을 준다 — IBP는 두 갈래 합에서 더 느슨하므로, 되밀기 규칙만 비교하기 위해
    idag = Inter({**idag.bounds, "s": ic.bounds["s"]})
    bc = CrownAbstraction().bound(pc, None, ic)
    bd = CrownAbstraction().bound(pd, None, idag)
    print(f"\nchain L_rows {bc.L_rows}, dag L_rows {bd.L_rows}")
    np.testing.assert_allclose(bd.L_rows, bc.L_rows, rtol=1e-6, atol=1e-9)
    np.testing.assert_allclose(bd.A, bc.A, rtol=1e-6, atol=1e-9)


@pytest.mark.parametrize("opset", [9, 13])
def test_backward_linear_dag_exact(tmp_path, opset):
    """Relu 없는 coverage_net(18종 중 Relu 외 전부, 잔차 합류 3곳 + F1 선택·모양·Concat·MatMulLeft 가지): Λ·x + c = C·y(x) − d (float64, 무작위 점)."""
    g = load_graph(save(coverage_net(opset, relu=False), tmp_path / "lin.onnx"))
    rng = np.random.default_rng(4)
    C, d = rng.normal(size=(4, 3)), rng.normal(size=4)
    lam, const = backward(g, C, d, Inter({}))
    xs = torch.as_tensor(rng.normal(size=(16, *g.input_shape[1:])), dtype=DTYPE)
    y = g.run(xs).reshape(16, -1).numpy()
    lhs = (lam.reshape(4, -1) @ xs.reshape(16, -1).T).T.numpy() + const.numpy()
    np.testing.assert_allclose(lhs, y @ C.T - d, rtol=1e-9, atol=1e-9)
