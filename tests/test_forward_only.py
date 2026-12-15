"""HANDOFF-14 14-3 — forward-only op(Sign·Softmax·MaxPool·Upsample) 적재·순전파·모양 추론·check_support(attack-only 흐름
run·prepare·result는 따로 — test_forward_only_never_verified·test_forward_only_recheck는 그쪽).

HANDOFF-18 18-2: MaxPool은 재작성 op(ops/maxpool.py) — 아래 CASES의 maxpool 망은 forward·모양 검사에 남기되 check_support는 통과(ops []),
  nhwc_bnn은 ForwardOnly ops [Sign, Softmax]. forward 비교는 원 그래프(forward_graph — F.max_pool2d); 재작성 그래프 ≈ 원 그래프는
  tests/test_lower.py::test_lower_maxpool_identical.
test_forward_only_vs_ort: 빌더마다 forward_graph(graph).forward = onnxruntime(≤ 1e-5, 배치 순전파 = 한 점씩). Sign은 입력이 0 근처(|z| < 1e-3)인 점을
  빼고 비교(float32 반올림으로 부호가 갈릴 수 있음).
test_sign_ste_grad: graph.run 기울기 — Sign 망의 d(Σy)/dx = 같은 가중치에서 Sign을 Identity로 바꾼 망의 기울기(straight-through
  estimator, 항등 backward), 순전파 값은 torch.sign(입력).
test_forward_only_check_support: check_support가 ForwardOnly(ops = 그래프의 forward-only op, graph.order 순)를 ibp·crown·zono마다
  낸다; forward-only op + Elu(순서상 나중; H-18 18-1′부터 LeakyRelu는 forward-only라 Elu로 바꿈)는 Unsupported(Elu); 잎(z3·milp): 나머지 op가 잎 행을 통과하면 ForwardOnly,
  아니면(Conv) Unsupported. forward-only op는 SUPPORTED_OPS·SUPPORT에 없다(verified 불가).
test_forward_only_rejects: 지원 밖 변형(MaxPool ceil_mode·dilations·pads ≥ kernel, Upsample linear·정수 아닌 scales, Softmax 배치 축)은
  표시 이름 → Unsupported(ForwardOnly 아님).
test_forward_only_shapes: MaxPool·Upsample·Softmax·Sign을 지나 모든 텐서 모양이 추론되고 output_shape = onnxruntime 출력 모양;
  upsample 망의 뒤 BatchNormalization은 Affine(orig BatchNormalization)이 되고 '(shape unknown)'이 없다.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest
import torch

from _nets import maxpool_net, nhwc_bnn_net, ort_run, save, sign_net, softmax_net, upsample_net
from nn_verifier.model.graph import forward_graph, load_graph
from nn_verifier.model.support import ABSTRACTIONS, FORWARD_ONLY_OPS, LEAVES, SUPPORT, SUPPORTED_OPS, ForwardOnly, Unsupported, check_support

# (이름, 빌더, 입력 모양(배치 1), forward-only op 목록(graph.order 순; 18-2부터 MaxPool은 재작성 op라 빠짐 — maxpool 망은 []))
CASES = [
    ("sign", lambda: sign_net(0), (1, 4), ["Sign"]),
    ("softmax13", lambda: softmax_net(1, opset=13), (1, 4), ["Softmax"]),
    ("softmax13_ax1", lambda: softmax_net(2, opset=13, axis=1), (1, 4), ["Softmax"]),
    ("softmax13_axm2", lambda: softmax_net(3, opset=13, axis=-2), (1, 4), ["Softmax"]),
    ("softmax9", lambda: softmax_net(4, opset=9), (1, 4), ["Softmax"]),  # 기본 axis 1 + 2-D 강제(펴서 softmax)
    ("softmax9_ax2", lambda: softmax_net(5, opset=9, axis=2), (1, 4), ["Softmax"]),
    ("maxpool", lambda: maxpool_net(6), (1, 2, 6, 6), []),
    ("maxpool_pad", lambda: maxpool_net(7, kernel=(3, 3), strides=(2, 2), pads=(1, 1, 1, 1)), (1, 2, 6, 6), []),
    ("maxpool_asym", lambda: maxpool_net(8, kernel=(2, 3), strides=(1, 2), pads=(1, 0, 0, 2)), (1, 2, 6, 6), []),
    ("maxpool_default", lambda: maxpool_net(9, kernel=(2, 2), strides=None), (1, 2, 6, 6), []),  # strides 기본 1
    ("upsample", lambda: upsample_net(10), (1, 4), ["Upsample"]),
    ("upsample_const23", lambda: upsample_net(11, scales=(1, 1, 2, 3), scales_as="const"), (1, 4), ["Upsample"]),
    ("upsample_attr", lambda: upsample_net(12, scales=(1, 1, 3, 1), scales_as="attr"), (1, 4), ["Upsample"]),
    ("nhwc_bnn", lambda: nhwc_bnn_net(13), (1, 8, 8, 3), ["Sign", "Softmax"]),  # 18-2: MaxPool은 재작성 op
]
IDS = [c[0] for c in CASES]


def _load(tmp_path, name, build):
    path = save(build(), tmp_path / f"{name}.onnx")
    return path, load_graph(path)


def _sign_safe(g, xs: np.ndarray, tol: float = 1e-3) -> np.ndarray:
    """Sign 입력이 모두 |z| ≥ tol인 점만 남긴다(Sign 없는 망은 그대로)."""
    signs = [g.nodes[n] for n in g.order if g.nodes[n].op == "Sign"]
    if not signs:
        return xs
    with torch.no_grad():
        vals = g.run(torch.from_numpy(xs.reshape(len(xs), *g.input_shape[1:])), keep_all=True)
    keep = np.ones(len(xs), bool)
    for node in signs:
        z = vals[node.inputs[0]].reshape(len(xs), -1).abs().min(dim=1).values.numpy()
        keep &= z >= tol
    return xs[keep]


@pytest.mark.parametrize("i", range(len(CASES)), ids=IDS)
def test_forward_only_vs_ort(tmp_path, i):
    name, build, in_shape, _ = CASES[i]
    path, g = _load(tmp_path, name, build)
    g = forward_graph(g)  # 18-2: 원 그래프(원 MaxPool) — 재작성 그래프 비교는 test_lower
    xs = np.random.default_rng(200 + i).normal(0, 1.5, size=(40, *in_shape)).astype(np.float32)
    xs = _sign_safe(g, xs)
    assert len(xs) >= 10, len(xs)
    for x in xs[:10]:
        np.testing.assert_allclose(g.forward(x), ort_run(path, x), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(g.forward(xs[:10]), np.concatenate([g.forward(x) for x in xs[:10]]), rtol=1e-5, atol=1e-5)


def test_softmax_default_axis_rule(tmp_path):
    """axis 속성 없음: opset ≥ 13 → −1(마지막 축만), opset < 13 → 1 + 2-D 강제([1,2,3] 전체 6개 합 1) — 두 결과가 서로 다르다."""
    _, g13 = _load(tmp_path, "s13", lambda: softmax_net(0, opset=13))
    _, g9 = _load(tmp_path, "s9", lambda: softmax_net(0, opset=9))
    sm = lambda g: next(g.nodes[n] for n in g.order if g.nodes[n].op == "Softmax").params
    assert sm(g13) == {"axis": -1, "coerce2d": False, "onnx_name": "y"}
    assert sm(g9) == {"axis": 1, "coerce2d": True, "onnx_name": "y"}
    x = np.random.default_rng(0).normal(size=(1, 4)).astype(np.float32)
    y13, y9 = g13.forward(x), g9.forward(x)
    np.testing.assert_allclose(y13.sum(axis=-1), 1.0, rtol=1e-6)
    np.testing.assert_allclose(y9.sum(), 1.0, rtol=1e-6)
    assert not np.allclose(y13, y9)


def test_sign_ste_grad(tmp_path):
    """Sign의 backward = 항등(STE): Sign 망의 d(Σy)/dx = 같은 가중치에서 Sign → Identity 망의 기울기(아핀 사슬이라 점과 무관).
    순전파 값은 torch.sign(입력) — 중간 텐서 s1·s2 ∈ {−1, 0, 1}."""
    _, gs = _load(tmp_path, "sign", lambda: sign_net(3))
    _, gi = _load(tmp_path, "ident", lambda: sign_net(3, act="Identity"))
    assert [gs.nodes[n].op for n in gs.order] == ["Gemm", "Sign", "Affine", "Sign", "Gemm"]
    assert [gi.nodes[n].op for n in gi.order] == ["Gemm", "Affine", "Gemm"]
    x = torch.as_tensor(np.random.default_rng(1).normal(size=(5, 4)), dtype=torch.float32).requires_grad_(True)
    vals = gs.run(x, keep_all=True)
    vals["y"].sum().backward()
    g_sign = x.grad.clone()
    x2 = x.detach().clone().requires_grad_(True)
    gi.run(x2).sum().backward()
    torch.testing.assert_close(g_sign, x2.grad, rtol=1e-6, atol=1e-6)
    assert g_sign.abs().sum() > 0  # torch.sign 그대로면 0 기울기
    for s, z in (("s1", "z"), ("s2", "a")):
        torch.testing.assert_close(vals[s].detach(), torch.sign(vals[z].detach()), rtol=0, atol=0)


@pytest.mark.parametrize("i", range(len(CASES)), ids=IDS)
def test_forward_only_check_support(tmp_path, i):
    name, build, _, ops = CASES[i]
    _, g = _load(tmp_path, name, build)
    for e in ABSTRACTIONS:
        if not ops:  # 18-2: MaxPool만 있던 망 — 재작성 그래프는 지원 검사를 통과한다
            check_support(g, e, None)
            continue
        with pytest.raises(ForwardOnly) as ei:
            check_support(g, e, None)
        assert ei.value.ops == ops and ei.value.op == ops[0] and ei.value.node, (name, e, ei.value.ops)
        assert not isinstance(ei.value, Unsupported)


def test_forward_only_unsupported_wins(tmp_path):
    """지원 밖 op(Elu — 18-1′ 전에는 LeakyRelu)가 forward-only op(Sign)보다 순서상 뒤에 있어도 Unsupported가 이긴다(attack-only를 주장하지 않음)."""
    _, g = _load(tmp_path, "sl", lambda: sign_net(0, extra_op="Elu"))
    assert [g.nodes[n].op for n in g.order] == ["Gemm", "Sign", "Affine", "Sign", "Elu", "Gemm"]
    for e in ABSTRACTIONS:
        with pytest.raises(Unsupported) as ei:
            check_support(g, e, None)
        assert ei.value.op == "Elu"


def test_forward_only_leaf(tmp_path):
    """잎(z3·milp): 나머지 op가 잎 행을 모두 통과하면 ForwardOnly(sign 망: Gemm·Affine), 잎 행이 없는 op(Conv)가 있으면 Unsupported."""
    _, gs = _load(tmp_path, "sign", lambda: sign_net(0))
    _, gm = _load(tmp_path, "mp", lambda: maxpool_net(0))
    for leaf in LEAVES:
        with pytest.raises(ForwardOnly) as ei:
            check_support(gs, "crown", leaf)
        assert ei.value.ops == ["Sign"]
        with pytest.raises(Unsupported) as eu:
            check_support(gm, "crown", leaf)
        assert eu.value.op == "Conv"


def test_forward_only_not_in_support_table():
    """forward-only op에는 SUPPORT 행이 없다(어느 추상화·잎에서도 False) — verified로 가는 경로가 없다."""
    assert set(FORWARD_ONLY_OPS) == {"Sign", "Softmax", "Upsample", "Pow", "Resize"}  # 18-1′: +3 · 18-1: LeakyRelu · 18-2: MaxPool → 재작성 op
    assert not set(FORWARD_ONLY_OPS) & set(SUPPORTED_OPS)
    assert not any(SUPPORT.get((e, op), False) for e in (*ABSTRACTIONS, *LEAVES) for op in FORWARD_ONLY_OPS)


REJECTS = [
    ("mp_ceil", lambda: maxpool_net(0, extra={"ceil_mode": 1}), "MaxPool(other)"),
    ("mp_dil", lambda: maxpool_net(0, kernel=(2, 2), strides=(1, 1), extra={"dilations": [2, 2]}), "MaxPool(other)"),
    ("mp_bigpad", lambda: maxpool_net(0, kernel=(2, 2), pads=(2, 0, 0, 0)), "MaxPool(other)"),
    ("up_linear", lambda: upsample_net(0, mode="linear"), "Upsample(other)"),
    ("up_frac", lambda: upsample_net(0, scales=(1, 1, 1.5, 2)), "Upsample(other)"),
    ("up_chan", lambda: upsample_net(0, scales=(1, 2, 2, 2), bn=False), "Upsample(other)"),
    ("sm_batch", lambda: softmax_net(0, opset=13, axis=0), "Softmax(batch axis)"),
    ("sm_batch_neg", lambda: softmax_net(0, opset=13, axis=-3), "Softmax(batch axis)"),
]


@pytest.mark.parametrize("i", range(len(REJECTS)), ids=[r[0] for r in REJECTS])
def test_forward_only_rejects(tmp_path, i):
    name, build, op = REJECTS[i]
    _, g = _load(tmp_path, name, build)
    assert op in Counter(g.nodes[n].op for n in g.order)
    for e in ABSTRACTIONS:
        with pytest.raises(Unsupported) as ei:
            check_support(g, e, None)
        assert ei.value.op == op and not isinstance(ei.value, ForwardOnly)


@pytest.mark.parametrize("i", range(len(CASES)), ids=IDS)
def test_forward_only_shapes(tmp_path, i):
    name, build, in_shape, _ = CASES[i]
    path, g = _load(tmp_path, name, build)
    ops = [g.nodes[n].op for n in g.order]
    assert not any("(" in o for o in ops), ops  # 거부 표시('(shape unknown)' 등) 없음
    assert all(n in g.shapes for n in g.order)  # 모든 텐서 모양 추론
    x = np.random.default_rng(300 + i).normal(size=in_shape).astype(np.float32)
    assert g.output_shape == ort_run(path, x).shape
    if name.startswith("upsample"):
        bn = g.nodes["bn"]
        assert bn.op == "Affine" and bn.params["orig"] == "BatchNormalization"
        assert g.shapes["u"] == (1, 2, 3 * g.nodes["u"].params["scales"][0], 3 * g.nodes["u"].params["scales"][1])
        assert bn.params["scale"].shape == (2, 1, 1)
    if name == "nhwc_bnn":
        src_ops = [forward_graph(g).nodes[n].op for n in forward_graph(g).order]  # 18-2: 원 그래프(재작성 그래프는 MaxPool이 펼쳐짐)
        assert src_ops == ["Transpose", "Conv", "MaxPool", "Affine", "Transpose", "Sign", "Affine", "Sign", "Reshape", "MatMul", "Softmax"]
        assert "MaxPool" not in ops and g.nodes["p"].params["orig"] == "MaxPool"
        assert g.shapes["p"] == (1, 4, 3, 3) and g.shapes["f"] == (1, 36) and g.output_shape == (1, 5)
