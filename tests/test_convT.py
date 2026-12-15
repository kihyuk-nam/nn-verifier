"""HANDOFF-14 14-2 — ConvTranspose 적재·순전파·BN 접기·거부(완화 규칙 apply_abs·_back_convT·cone은 따로 시험).

test_convT_forward_vs_ort: stride 1·2·3·(2,1), pads 0·1·비대칭, output_padding 유무·축별 다름, bias 유무 — 적재 params(pads (t,l,b,r)·
  output_padding·has_bias)와 모양 (H−1)·s − t − b + k + op, 순전파 = onnxruntime(≤ 1e-5), 배치 순전파 = 한 점씩.
test_convT_bn_fold: ConvTranspose → BatchNormalization(추론 모드, opset 9) → Relu — 적재 뒤 BN 노드 없음, ConvTranspose 노드에
  folded_bn·has_bias, W[:, c]·b[c]는 float64 a·b로 접은 값과 비트 동일, 순전파 = 접기 전 ONNX의 onnxruntime(≤ 1e-5).
test_convT_rejects: group 2·dilation 2 → ConvTranspose(group/dilation), output_padding ≥ stride → ConvTranspose(output_padding),
  output_shape 속성 → ConvTranspose(output_shape), auto_pad → ConvTranspose(auto_pad), 3-D W → ConvTranspose(nd) —
  prepare가 시작 전에 Result(ERROR, unsupported_op).
"""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper, numpy_helper

from _nets import convT_net, convT_out, ort_run, save
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.result import Result, Status
from nn_verifier.spec.types import Box, Objective, Problem

COMBOS = [  # (stride, pads (t, l, b, r), output_padding, bias)
    (1, (0, 0, 0, 0), None, True),
    (2, (0, 0, 0, 0), None, True),
    (1, (1, 1, 1, 1), None, True),
    (2, (1, 1, 1, 1), None, True),  # cgan2026 transposedConvPadding 꼴
    (2, (1, 1, 1, 1), (1, 1), True),
    (2, (1, 0, 0, 1), (1, 0), True),  # 비대칭 pads
    ((2, 1), (0, 1, 2, 0), (1, 0), False),  # 축별 stride·비대칭 pads·bias 없음
    (3, (2, 1, 0, 2), (2, 1), True),
]


def _ct(g):
    return next(g.nodes[n] for n in g.order if g.nodes[n].op == "ConvTranspose")


@pytest.mark.parametrize("i", range(len(COMBOS)))
def test_convT_forward_vs_ort(tmp_path, i):
    stride, pads, op_, bias = COMBOS[i]
    path = save(convT_net(i, stride=stride, pads=pads, output_padding=op_, bias=bias), tmp_path / f"ct{i}.onnx")
    g = load_graph(path)
    assert [g.nodes[n].op for n in g.order] == ["ConvTranspose", "Relu", "Flatten", "Gemm"]
    p = _ct(g).params
    s = (stride, stride) if isinstance(stride, int) else stride
    assert p["strides"] == s and p["pads"] == pads and p["output_padding"] == (op_ or (0, 0)) and p["has_bias"] is bias
    assert p["W"].shape == (2, 3, 3, 3) and p["W"].dtype == np.float32 and p["b"].shape == (3,)
    want = (1, 3, convT_out(3, 3, s[0], pads[0], pads[2], (op_ or (0, 0))[0]), convT_out(3, 3, s[1], pads[1], pads[3], (op_ or (0, 0))[1]))
    assert g.shapes["ct"] == want
    xs = np.random.default_rng(100 + i).normal(size=(6, 1, 2, 3, 3)).astype(np.float32)
    for x in xs:
        np.testing.assert_allclose(g.forward(x), ort_run(path, x), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g.forward(xs), np.concatenate([g.forward(x) for x in xs]), rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("bias", [True, False])
@pytest.mark.parametrize("stride,pads", [(1, (0, 0, 0, 0)), (2, (1, 1, 1, 1)), (2, (1, 0, 0, 1))])
def test_convT_bn_fold(tmp_path, bias, stride, pads):
    model = convT_net(7, stride=stride, pads=pads, bn=True, bias=bias)
    path = save(model, tmp_path / "ctbn.onnx")
    g = load_graph(path)
    assert [g.nodes[n].op for n in g.order] == ["ConvTranspose", "Relu", "Flatten", "Gemm"]  # BN(Affine) 없음
    node = _ct(g)
    assert node.name == "bn" and "ct" not in g.shapes  # 접힌 노드 = BN 출력 텐서 이름
    assert node.params["folded_bn"] and node.params["has_bias"] is True
    # 접기 규칙: 출력 채널 축 = W.shape[1], float64로 계산 뒤 float32
    init = {t.name: numpy_helper.to_array(t).astype(np.float64) for t in model.graph.initializer}
    a64 = init["bn_s"] / np.sqrt(init["bn_v"] + 1e-5)
    b64 = init["bn_b"] - init["bn_m"] * a64
    W64 = init["W"].astype(np.float32).astype(np.float64)
    b0 = init["b"].astype(np.float32).astype(np.float64) if bias else np.zeros(3)
    np.testing.assert_array_equal(node.params["W"], (W64 * a64.reshape(1, -1, 1, 1)).astype(np.float32))
    np.testing.assert_array_equal(node.params["b"], (b0 * a64 + b64).astype(np.float32))
    xs = np.random.default_rng(3).normal(size=(6, 1, 2, 3, 3)).astype(np.float32)
    for x in xs:
        np.testing.assert_allclose(g.forward(x), ort_run(path, x), rtol=1e-5, atol=1e-5)


def _problem(graph) -> Problem:
    n = graph.input_dim
    return Problem(graph, Box(-np.ones(n), np.ones(n)), [Objective(np.ones((1, 2)), [0.0])], id="t")


def _with_attr(model, **kw):
    for k, v in kw.items():
        model.graph.node[0].attribute.append(helper.make_attribute(k, v))
    return model


@pytest.mark.parametrize(
    "case,expected",
    [
        ("group", "ConvTranspose(group/dilation)"),
        ("dilation", "ConvTranspose(group/dilation)"),
        ("output_padding", "ConvTranspose(output_padding)"),
        ("output_shape", "ConvTranspose(output_shape)"),
        ("auto_pad", "ConvTranspose(auto_pad)"),
    ],
)
def test_convT_rejects(tmp_path, case, expected):
    if case == "group":
        model = convT_net(0, c_out=4, group=2)
    elif case == "dilation":
        model = convT_net(0, dilations=(2, 2))
    elif case == "output_padding":
        model = convT_net(0, stride=2, output_padding=(2, 0))  # output_padding < stride 위반
    elif case == "output_shape":
        model = _with_attr(convT_net(0), output_shape=[5, 5])
    else:
        model = _with_attr(convT_net(0), auto_pad="SAME_UPPER")
    g = load_graph(save(model, tmp_path / f"{case}.onnx"))  # 적재 자체는 예외 없이
    assert g.nodes["ct"].op == expected and g.nodes["ct"].params["detail"]
    for e in ("ibp", "crown", "zono"):
        r = prepare(_problem(g), e, None)
        assert isinstance(r, Result) and r.status is Status.ERROR and r.reason == "unsupported_op", (case, e)
        assert r.payload["op"] == expected and r.to_vnncomp() == "error"


def test_convT_rejects_nd(tmp_path):
    """1-D ConvTranspose(W 3-D) → ConvTranspose(nd)."""
    from _nets import make_model

    W = np.random.default_rng(0).normal(size=(2, 3, 3)).astype(np.float32)
    m = make_model([helper.make_node("ConvTranspose", ["x", "W"], ["y"], kernel_shape=[3])], {"W": W}, [1, 2, 4])
    g = load_graph(save(m, tmp_path / "nd.onnx"))
    assert g.nodes["y"].op == "ConvTranspose(nd)"
