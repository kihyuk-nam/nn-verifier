"""HANDOFF-18 18-1′ — collins_aerospace_benchmark forward 규칙(attack-only): LeakyRelu·Pow·Resize(forward-only op 3개)와 Split(적재에서
출력마다 Slice로 바뀜)의 순전파가 onnxruntime과 같은지, check_support가 ForwardOnly(verified 경로 없음, 개발 규칙 §2-1)를 내는지.

test_leakyrelu_forward_vs_ort · test_pow_forward_vs_ort · test_resize_forward_vs_ort · test_split_lowering_vs_ort: collins와 같은 속성 꼴의
  소형 망(LeakyRelu alpha 0.1 · Sigmoid → Mul(×2) → Pow(Constant 노드 float32 스칼라 2.0) · Resize opset 12 (X, 빈 roi, scales
  [1,1,2,2]) nearest·asymmetric·floor · Reshape → Transpose → Split axis 4 [2,2,7] → Concat 순서 바꿈)을 적재해 우리 forward(배치 1·N)와
  onnxruntime을 대조(rtol 1e-4, atol 1e-5). Pow·Resize 망은 check_support → ForwardOnly(ops = [그 op]), Split 망은 예외 없음
  (Slice는 ibp·crown·zono 전부 지원). HANDOFF-18 18-1: LeakyRelu는 재작성 op — 원 그래프(load_graph(lower=False) · forward_graph)의 forward가
  onnxruntime과 같고, 재작성 그래프(기본 적재)는 check_support 통과(예외 없음).
test_resize_other_rejected · test_pow_other_rejected: 받지 않는 변형(nearest_mode 기본 round_prefer_floor · mode linear ·
  coordinate_transformation_mode 기본 half_pixel · sizes 입력 · 변수 지수)은 표시 이름 'Resize(other)'·'Pow(other)' → Unsupported.
test_collins_forward_vs_ort: 실제 망(yolov5nano_LRelu_640, 벤치마크 파일이 없으면 skip) — 표시 이름(괄호) 노드 0 · ForwardOnly ops ⊇
  {Pow, Resize}(18-1: LeakyRelu · 18-2: MaxPool은 펼쳐져 없음) · 무작위 입력 1개 [1,3,640,640] ∈ [0,1]에서 forward_graph(원 그래프) forward가
  onnxruntime과 일치(rtol 1e-4, atol 1e-5).
test_forward_only_registry_has_collins_ops: FORWARD_ONLY_OPS = catalog 순서 6개(18-1: LeakyRelu 빠짐).
"""

from __future__ import annotations

import gzip

import numpy as np
import pytest
from onnx import helper

from _nets import const_node, make_model, ort_run, save
from conftest import benchmark_dir
from nn_verifier.model.graph import forward_graph, load_graph
from nn_verifier.model.support import FORWARD_ONLY_OPS, ForwardOnly, Unsupported, check_support

# 18-1 검토: 단일 스레드(OMP 1)에서 Gemm 합산 순서 차이 6.6e-6(출력 5.8e-3)이 1e-6을 넘음 → 실제 collins 망 대조와 같은 허용치
RTOL, ATOL = 1e-4, 1e-5
COLLINS_ONNX = "onnx/yolov5nano_LRelu_640.onnx.gz"


def _ops(g) -> list[str]:
    return [g.nodes[n].op for n in g.order]


def _check_vs_ort(path, g, in_shape, seed: int, n: int = 6, scale: float = 1.5) -> None:
    """무작위 입력 n개 — 하나씩 onnxruntime과 대조, 그리고 배치 N 순전파 = 하나씩 순전파(공격은 배치로 돈다)."""
    xs = np.random.default_rng(seed).normal(0, scale, size=(n, *in_shape)).astype(np.float32)
    for x in xs:
        np.testing.assert_allclose(g.forward(x), ort_run(path, x), rtol=RTOL, atol=ATOL)
    # 배치 N vs 하나씩: torch Conv·Gemm은 N에 따라 합산 순서가 달라 상쇄 출력(~6e-3)에서 1.2e-5 차이가 났다(단일 스레드 실측) → atol 1e-4
    np.testing.assert_allclose(g.forward(xs), np.concatenate([g.forward(x) for x in xs]), rtol=RTOL, atol=1e-4)


# ---------------------------------------------------------------- 소형 망 (collins 속성 꼴)


def leakyrelu_net(seed: int = 0, alpha: float = 0.1) -> object:
    """x [1, 2, 5, 5] → Conv(2→3, k 3, pads 1) → LeakyRelu(alpha) → Conv(3→3, k 1) → LeakyRelu(alpha) → Flatten → Gemm(2) (opset 12)."""
    r = np.random.default_rng(seed)
    inits = {
        "W0": r.normal(0, 0.7, (3, 2, 3, 3)),
        "b0": r.normal(0, 0.5, 3),
        "W1": r.normal(0, 0.7, (3, 3, 1, 1)),
        "b1": r.normal(0, 0.5, 3),
        "G": r.normal(0, 0.5, (2, 75)),
        "gb": r.normal(0, 0.5, 2),
    }
    nodes = [
        helper.make_node("Conv", ["x", "W0", "b0"], ["c0"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("LeakyRelu", ["c0"], ["a0"], alpha=alpha),
        helper.make_node("Conv", ["a0", "W1", "b1"], ["c1"], kernel_shape=[1, 1]),
        helper.make_node("LeakyRelu", ["c1"], ["a1"], alpha=alpha),
        helper.make_node("Flatten", ["a1"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "G", "gb"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, [1, 2, 5, 5], opset=12)


def pow_net(seed: int = 0, var_exponent: bool = False) -> object:
    """collins 검출 헤드 wh 꼴: x [1, 4] → Gemm(6) → Sigmoid → Mul(Constant 스칼라 2.0) → Pow(Constant 노드 float32 스칼라 2.0)
    → Mul(상수 벡터, anchor 자리) → Gemm(3) (opset 12). Pow 입력 ∈ [0, 2]. var_exponent면 지수 자리에 변수(Sigmoid 출력)를 넣는다(거부 검사용)."""
    r = np.random.default_rng(seed)
    inits = {
        "W0": r.normal(0, 1, (6, 4)),
        "b0": r.normal(0, 0.5, 6),
        "anc": r.uniform(3, 10, 6),
        "W1": r.normal(0, 0.5, (3, 6)),
        "b1": r.normal(0, 0.5, 3),
    }
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z"], transB=1),
        helper.make_node("Sigmoid", ["z"], ["s"]),
        const_node("two", np.array(2.0, np.float32)),
        helper.make_node("Mul", ["s", "two"], ["m"]),
        const_node("ex", np.array(2.0, np.float32)),
        helper.make_node("Pow", ["m", "s" if var_exponent else "ex"], ["p"]),
        helper.make_node("Mul", ["p", "anc"], ["q"]),
        helper.make_node("Gemm", ["q", "W1", "b1"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, [1, 4], opset=12)


def resize_net(
    seed: int = 0,
    scales: tuple = (1, 1, 2, 2),
    attrs: dict | None = None,
    opset: int = 12,
    sizes: tuple | None = None,
) -> object:
    """collins neck 업샘플 꼴: x [1, 4] → Gemm(18) → Reshape [1, 2, 3, 3] → Resize(r, roi = 빈 float32 Constant, scales = Constant) →
    Conv(2→3, k 3, pads 1) → Relu → Flatten → Gemm(2). attrs None = collins 속성(mode nearest · coordinate_transformation_mode asymmetric ·
    nearest_mode floor · cubic_coeff_a −0.75). sizes를 주면 scales 자리는 빈 이름, 넷째 입력 sizes(int64 Constant; 거부 검사용 — opset 13)."""
    r = np.random.default_rng(seed)
    a = (
        {"mode": "nearest", "coordinate_transformation_mode": "asymmetric", "nearest_mode": "floor", "cubic_coeff_a": -0.75}
        if attrs is None
        else attrs
    )
    ho, wo = 3 * int(scales[2]), 3 * int(scales[3])
    inits = {
        "W0": r.normal(0, 1, (18, 4)),
        "b0": r.normal(0, 0.5, 18),
        "Wc": r.normal(0, 0.5, (3, 2, 3, 3)),
        "bc": r.normal(0, 0.5, 3),
        "G": r.normal(0, 0.5, (2, 3 * ho * wo)),
        "gb": r.normal(0, 0.5, 2),
    }
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z"], transB=1),
        const_node("shp", np.array([1, 2, 3, 3], np.int64)),
        helper.make_node("Reshape", ["z", "shp"], ["rs"]),
        const_node("roi", np.zeros(0, np.float32)),
    ]
    if sizes is None:
        nodes += [const_node("sc", np.asarray(scales, np.float32)), helper.make_node("Resize", ["rs", "roi", "sc"], ["u"], **a)]
    else:
        nodes += [const_node("sz", np.asarray(sizes, np.int64)), helper.make_node("Resize", ["rs", "roi", "", "sz"], ["u"], **a)]
    nodes += [
        helper.make_node("Conv", ["u", "Wc", "bc"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["h"]),
        helper.make_node("Flatten", ["h"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "G", "gb"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, [1, 4], opset=opset)


def split_net(seed: int = 0, how: str = "attr", axis: int = 4, opset: int = 12) -> object:
    """collins 검출 헤드 꼴: x [1, 2, 4, 4] → Conv(2→33, k 1) → Reshape [1, 3, 11, 4, 4] → Transpose [0,1,3,4,2] → [1, 3, 4, 4, 11] →
    Split(axis; how = "attr": 속성 split [2, 2, 7](opset ≤ 12) · "input": int64 Constant 둘째 입력 [2, 2, 7](opset 13+) ·
    "equal": split 없이 축 1(길이 3)을 3등분) → s0, s1, s2 → m1 = s1 × 2.0 → Concat(같은 축, 순서 s2, m1, s0) → Reshape [1, 48, 11] = y."""
    r = np.random.default_rng(seed)
    inits = {"W": r.normal(0, 0.7, (33, 2, 1, 1)), "b": r.normal(0, 0.5, 33)}
    nodes = [
        helper.make_node("Conv", ["x", "W", "b"], ["c"], kernel_shape=[1, 1]),
        const_node("shp", np.array([1, 3, 11, 4, 4], np.int64)),
        helper.make_node("Reshape", ["c", "shp"], ["r5"]),
        helper.make_node("Transpose", ["r5"], ["t"], perm=[0, 1, 3, 4, 2]),
    ]
    outs = ["s0", "s1", "s2"]
    if how == "attr":
        nodes.append(helper.make_node("Split", ["t"], outs, axis=axis, split=[2, 2, 7]))
    elif how == "input":
        nodes += [const_node("spl", np.array([2, 2, 7], np.int64)), helper.make_node("Split", ["t", "spl"], outs, axis=axis)]
    else:
        nodes.append(helper.make_node("Split", ["t"], outs, axis=axis))
    nodes += [
        const_node("two", np.array(2.0, np.float32)),
        helper.make_node("Mul", ["s1", "two"], ["m1"]),
        helper.make_node("Concat", ["s2", "m1", "s0"], ["cat"], axis=axis),
        const_node("shp2", np.array([1, 48, 11], np.int64)),
        helper.make_node("Reshape", ["cat", "shp2"], ["y"]),
    ]
    return make_model(nodes, inits, [1, 2, 4, 4], opset=opset)


# ---------------------------------------------------------------- forward = onnxruntime


@pytest.mark.parametrize("alpha", [0.1, 0.01])
def test_leakyrelu_forward_vs_ort(tmp_path, alpha):
    path = save(leakyrelu_net(0, alpha=alpha), tmp_path / "lr.onnx")
    g = load_graph(path, lower=False)  # 18-1: 원 그래프(재작성 전)
    assert _ops(g) == ["Conv", "LeakyRelu", "Conv", "LeakyRelu", "Flatten", "Gemm"]
    assert all(g.nodes[n].params["alpha"] == pytest.approx(alpha) for n in g.order if g.nodes[n].op == "LeakyRelu")
    assert g.output_shape == (1, 2)  # 모양 추론이 LeakyRelu를 지난다
    _check_vs_ort(path, g, (1, 2, 5, 5), seed=1)
    with pytest.raises(Unsupported):  # 18-1: 펼치지 않은 재작성 op는 추상화에 넘기면 안 된다
        check_support(g, "crown")
    gl = load_graph(path)  # 기본 적재 = 재작성 그래프: LeakyRelu 없음, forward_graph는 원 op로
    assert "LeakyRelu" not in _ops(gl) and _ops(forward_graph(gl)) == _ops(g)
    _check_vs_ort(path, forward_graph(gl), (1, 2, 5, 5), seed=1)
    check_support(gl, "crown")  # 예외 없음


def test_pow_forward_vs_ort(tmp_path):
    path = save(pow_net(0), tmp_path / "pow.onnx")
    g = load_graph(path)
    assert _ops(g) == ["Gemm", "Sigmoid", "Affine", "Pow", "Affine", "Gemm"]
    p = next(g.nodes[n].params for n in g.order if g.nodes[n].op == "Pow")
    assert p["exponent"].dtype == np.float32 and p["exponent"].shape == () and float(p["exponent"]) == 2.0
    assert g.output_shape == (1, 3)
    _check_vs_ort(path, g, (1, 4), seed=2)
    with pytest.raises(ForwardOnly) as ei:
        check_support(g, "crown")
    assert ei.value.ops == ["Pow"]


@pytest.mark.parametrize("scales", [(1, 1, 2, 2), (1, 1, 3, 2), (1, 1, 1, 1)])
def test_resize_forward_vs_ort(tmp_path, scales):
    path = save(resize_net(0, scales=scales), tmp_path / "rz.onnx")
    g = load_graph(path)
    assert _ops(g) == ["Gemm", "Reshape", "Resize", "Conv", "Relu", "Flatten", "Gemm"]
    assert next(g.nodes[n].params for n in g.order if g.nodes[n].op == "Resize")["scales"] == (scales[2], scales[3])
    assert g.output_shape == (1, 2)
    _check_vs_ort(path, g, (1, 4), seed=3)
    with pytest.raises(ForwardOnly) as ei:
        check_support(g, "crown")
    assert ei.value.ops == ["Resize"]


@pytest.mark.parametrize(
    "how,axis,opset",
    [("attr", 4, 12), ("attr", -1, 12), ("input", 4, 13), ("equal", 1, 13)],
    ids=["attr12", "neg_axis", "input13", "equal_axis1"],
)
def test_split_lowering_vs_ort(tmp_path, how, axis, opset):
    path = save(split_net(0, how=how, axis=axis, opset=opset), tmp_path / "sp.onnx")
    g = load_graph(path)
    ops = _ops(g)
    assert not any(o.startswith("Split") for o in ops), ops
    sl = [g.nodes[n] for n in g.order if g.nodes[n].op == "Slice"]
    assert len(sl) == 3 and all(s.params["orig"] == "Split" and s.params["steps"] == [1] for s in sl)
    assert {s.name for s in sl} == {"s0", "s1", "s2"}  # 노드 이름 = ONNX 출력 텐서 이름
    if how != "equal":
        assert sorted((s.params["starts"][0], s.params["ends"][0]) for s in sl) == [(0, 2), (2, 4), (4, 11)]
        assert all(s.params["axes"] == [4] for s in sl)  # 음의 축은 rank 5로 정규화
    assert g.output_shape == (1, 48, 11)
    _check_vs_ort(path, g, (1, 2, 4, 4), seed=4)
    check_support(g, "crown")  # Split → Slice: 전부 지원(예외 없음)


# ---------------------------------------------------------------- 받지 않는 변형


@pytest.mark.parametrize(
    "kw",
    [
        {"attrs": {"mode": "nearest", "coordinate_transformation_mode": "asymmetric"}},  # nearest_mode 기본 round_prefer_floor
        {"attrs": {"mode": "linear", "coordinate_transformation_mode": "asymmetric"}},
        {"attrs": {"mode": "nearest", "nearest_mode": "floor"}},  # coordinate_transformation_mode 기본 half_pixel
        {"attrs": {"mode": "nearest", "coordinate_transformation_mode": "asymmetric", "nearest_mode": "ceil"}},
        {"scales": (1, 1, 1.5, 2)},
        {"scales": (1, 2, 2, 2)},
        {"sizes": (1, 2, 6, 6), "opset": 13},
    ],
    ids=["round_prefer_floor", "linear", "half_pixel", "ceil", "frac_scale", "chan_scale", "sizes"],
)
def test_resize_other_rejected(tmp_path, kw):
    g = load_graph(save(resize_net(0, **kw), tmp_path / "rz.onnx"))
    ops = _ops(g)
    assert "Resize" not in ops and any(o.startswith("Resize(other)") for o in ops), ops
    with pytest.raises(Unsupported) as ei:
        check_support(g, "crown")
    assert ei.value.op == "Resize(other)" and ei.value.detail


def test_pow_other_rejected(tmp_path):
    """지수가 변수(Pow(x, s))면 'Pow(other)' → Unsupported(ForwardOnly 아님)."""
    g = load_graph(save(pow_net(0, var_exponent=True), tmp_path / "pv.onnx"))
    assert "Pow(other)" in _ops(g)
    with pytest.raises(Unsupported) as ei:
        check_support(g, "crown")
    assert ei.value.op == "Pow(other)"


# ---------------------------------------------------------------- 실제 망 · 등록 표


def test_collins_forward_vs_ort():
    """collins_aerospace_benchmark 실제 망: 지원 밖 표시 이름 0 · ForwardOnly · onnxruntime 일치(입력 1개)."""
    import onnxruntime as ort

    d = benchmark_dir("collins_aerospace_benchmark")
    if d is None or not (d / COLLINS_ONNX).exists():
        pytest.skip("collins_aerospace_benchmark not downloaded — see benchmarks/README.md")
    path = d / COLLINS_ONNX
    g = load_graph(path)  # 18-1: 재작성 그래프(LeakyRelu 펼침), 원 그래프는 forward_graph(g)
    bad = sorted({o for o in _ops(g) if "(" in o})
    assert not bad, f"display-name (unsupported) ops left: {bad}"
    assert g.input_shape == (1, 3, 640, 640) and g.output_shape == (1, 25200, 11)
    assert sum(1 for n in g.order if g.nodes[n].op == "Slice" and g.nodes[n].params.get("orig") == "Split") == 9  # Split 3개 × 출력 3
    with pytest.raises(ForwardOnly) as ei:
        check_support(g, "crown")
    assert set(ei.value.ops) == {"Pow", "Resize"}, ei.value.ops  # 18-1: LeakyRelu · 18-2: MaxPool은 재작성 op(펼쳐져 없음)
    assert "MaxPool" in _ops(forward_graph(g)) and "MaxPool" not in _ops(g)
    assert "LeakyRelu" in _ops(forward_graph(g)) and "LeakyRelu" not in _ops(g)
    sess = ort.InferenceSession(gzip.open(path).read(), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(0, 1, (1, 3, 640, 640)).astype(np.float32)
    ref = sess.run(None, {sess.get_inputs()[0].name: x})[0]
    ours = forward_graph(g).forward(x)
    assert ours.shape == ref.shape
    diff = np.abs(ours - ref)
    np.testing.assert_allclose(
        ours, ref, rtol=1e-4, atol=1e-5, err_msg=f"max abs {diff.max():.3g}, max rel {(diff / (np.abs(ref) + 1e-12)).max():.3g}"
    )


def test_forward_only_registry_has_collins_ops():
    assert FORWARD_ONLY_OPS == ("Sign", "Softmax", "Upsample", "Pow", "Resize")  # 18-1: LeakyRelu · 18-2: MaxPool은 재작성 op
