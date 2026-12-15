"""HANDOFF-16-ext 16e-3 — Mul2(두 변수 입력 원소별 곱): IBP 구간 곱 · CROWN McCormick 고정 평면(하한 L1, 상한 U1) 건전성,
Sub(var,var)·Neg·ReduceSum 적재 환원, lsnc_relu 적재·실행. 격자 최소값 ≥ L(개발 규칙 §2-3)."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import numpy as np
import pytest
import torch
from onnx import helper

from _nets import make_model, ort_run, save
from nn_verifier.abstraction.base import InterStack, backward, interval_forward, linear_lower, mccormick_planes, tt
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.model.support import SUPPORT, Unsupported, check_support
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem

BOX = Box(np.array([-1.0, -2.0]), np.array([2.0, 1.0]))
LSNC = Path(__file__).resolve().parents[1] / "benchmarks/_vnncomp2026/benchmarks/lsnc_relu/1.0"


def _grid(box: Box, n: int = 201) -> np.ndarray:
    g0, g1 = (np.linspace(box.lo[i], box.hi[i], n) for i in range(2))
    return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)


def _tol(v: float) -> float:
    return 1e-5 * (1 + abs(v))  # 격자는 float32 순전파, L은 float64 (test_sound_grid와 같은 여유)


def mul_net(seed: int = 0, tail_relu: bool = False):
    """x (1,2) → h = Gemm 2→3 → r = Relu(h) → a = Gemm 3→3(r), b = Gemm 2→3(x) → z = a·b → [Relu] → y = Gemm 3→2(z)."""
    rng = np.random.default_rng(seed)
    W = {
        k: rng.normal(size=s).astype(np.float32)
        for k, s in (("W1", (2, 3)), ("b1", (3,)), ("W2", (3, 3)), ("b2", (3,)), ("W3", (2, 3)), ("b3", (3,)), ("W4", (3, 2)), ("b4", (2,)))
    }
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["h"]),
        helper.make_node("Relu", ["h"], ["r"]),
        helper.make_node("Gemm", ["r", "W2", "b2"], ["a"]),
        helper.make_node("Gemm", ["x", "W3", "b3"], ["b"]),
        helper.make_node("Mul", ["a", "b"], ["z"]),
    ]
    if tail_relu:
        nodes += [helper.make_node("Relu", ["z"], ["zr"]), helper.make_node("Gemm", ["zr", "W4", "b4"], ["y"])]
    else:
        nodes += [helper.make_node("Gemm", ["z", "W4", "b4"], ["y"])]
    return make_model(nodes, W, [1, 2])


def square_net(seed: int = 1):
    """x → h = Gemm 2→3 → z = h·h (같은 텐서 두 번) → y = Gemm 3→2(z)."""
    rng = np.random.default_rng(seed)
    W = {"W1": rng.normal(size=(2, 3)), "b1": rng.normal(size=3), "W2": rng.normal(size=(3, 2)), "b2": rng.normal(size=2)}
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["h"]),
        helper.make_node("Mul", ["h", "h"], ["z"]),
        helper.make_node("Gemm", ["z", "W2", "b2"], ["y"]),
    ]
    return make_model(nodes, W, [1, 2])


def _check_grid(g, obj, box, inters=("ibp", "crown")):
    """격자 최소값 m_min과 (inter, 엔진)별 L. 반환 (m_min, {(inter, 엔진): L})."""
    m_min = float(obj.value(g.forward(_grid(box).astype(np.float32))).min())
    out = {}
    for inter_kind in inters:
        problem, inter = prepare(Problem(g, box, [obj], "mul"), "crown", inter=inter_kind)
        for env in (IbpAbstraction(), CrownAbstraction()):
            out[(inter_kind, env.name)] = env.bound(problem, None, inter).L
    return m_min, out


def test_mul_sound_grid(tmp_path):
    """toy 망 4개(seed 0~3; Mul2 뒤 Relu 있음·없음) × 무작위 목적 2행: 격자 201² 최소값 ≥ L(ibp), L(crown) (inter ibp·crown).
    CROWN ≥ IBP는 McCormick 고정 평면에서 보장되지 않으므로 단언하지 않는다(값은 실행 기록: EXPERIMENTS #16e-3)."""
    rng = np.random.default_rng(16_3)
    for seed in range(4):
        g = load_graph(save(mul_net(seed, tail_relu=seed % 2 == 1), tmp_path / f"m{seed}.onnx"))
        assert "Mul2" in Counter(g.nodes[n].op for n in g.order)
        x = rng.uniform(BOX.lo, BOX.hi, (5, 2)).astype(np.float32)
        for xi in x:
            np.testing.assert_allclose(g.forward(xi[None]), ort_run(tmp_path / f"m{seed}.onnx", xi[None]), rtol=1e-5, atol=1e-5)
        obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
        m_min, Ls = _check_grid(g, obj, BOX)
        print(f"seed {seed}: grid_min {m_min:.6f} " + " ".join(f"{k[0]}/{k[1]} {v:.6f}" for k, v in Ls.items()))
        for k, L in Ls.items():
            assert np.isfinite(L) and m_min >= L - _tol(m_min), (seed, k, m_min, L)


def test_mul_ibp_vs_crown(tmp_path):
    """1-D 손 계산: x ∈ [−1, 2], y ∈ [−2, 1] → z = x·y ∈ [−4, 2](꼭짓점 곱 2, −1, −4, 2). McCormick 네 평면이 격자에서 성립하고,
    CROWN 단일 Mul2의 하한·상한이 고정 평면(L1·U1)의 상자 최솟값·최댓값과 같다. toy 망에서 두 엔진 모두 건전."""
    nodes = [helper.make_node("Gemm", ["x", "I0"], ["p"]), helper.make_node("Gemm", ["x", "I1"], ["q"]), helper.make_node("Mul", ["p", "q"], ["y"])]
    g = load_graph(save(make_model(nodes, {"I0": [[1.0], [0.0]], "I1": [[0.0], [1.0]]}, [1, 2]), tmp_path / "xy.onnx"))
    inter = interval_forward(g, BOX)
    l, u = inter.bounds[g.output_name]
    assert float(l.ravel()[0]) == -4.0 and float(u.ravel()[0]) == 2.0
    # 네 평면 검사(격자): L1, L2 ≤ xy ≤ U1, U2
    P = _grid(BOX)
    xs, ys, z = P[:, 0], P[:, 1], P[:, 0] * P[:, 1]
    l1, u1, l2, u2 = -1.0, 2.0, -2.0, 1.0
    assert (z >= l2 * xs + l1 * ys - l1 * l2 - 1e-12).all() and (z >= u2 * xs + u1 * ys - u1 * u2 - 1e-12).all()
    assert (z <= u2 * xs + l1 * ys - l1 * u2 + 1e-12).all() and (z <= l2 * xs + u1 * ys - u1 * l2 + 1e-12).all()
    (ax, ay, ac), (bx, by, bc) = mccormick_planes(*(tt(np.array(v)) for v in (l1, u1, l2, u2)))
    assert (float(ax), float(ay), float(ac)) == (l2, l1, -l1 * l2) and (float(bx), float(by), float(bc)) == (u2, l1, -l1 * u2)
    # CROWN 하한(+1 행)·상한(−1 행 → −하한): 고정 평면의 상자 극값. L1: −2x − y − 2 → min at (2, 1) = −7; U1: x − y + 1 → max (2, −2) = 5
    lam, c = backward(g, np.array([[1.0], [-1.0]]), np.zeros(2), inter)
    Lr = linear_lower(lam, c, BOX)
    assert np.allclose(Lr, [-7.0, -5.0])
    assert z.min() >= Lr[0] and -z.max() >= Lr[1]
    # sense="upper"는 −backward(−C)와 같다
    lu, cu = backward(g, np.array([[1.0]]), np.zeros(1), inter, sense="upper")
    ln, cn = backward(g, np.array([[-1.0]]), np.zeros(1), inter)
    assert torch.allclose(lu, -ln) and torch.allclose(cu, -cn)
    # toy 망: IBP·CROWN 둘 다 건전(값 기록)
    gm = load_graph(save(mul_net(7), tmp_path / "m7.onnx"))
    obj = Objective(np.array([[1.0, -0.5], [0.3, 1.0]]), np.array([0.2, -0.1]))
    m_min, Ls = _check_grid(gm, obj, BOX, inters=("ibp",))
    print(f"mul_net(7): grid_min {m_min:.6f} ibp {Ls[('ibp', 'ibp')]:.6f} crown {Ls[('ibp', 'crown')]:.6f}")
    for k, L in Ls.items():
        assert m_min >= L - _tol(m_min), (k, m_min, L)


def test_mul_square_same_input(tmp_path):
    """z = h·h(같은 텐서 두 입력): backward 루프가 두 계수를 같은 이름에 더한다. 격자 최소값 ≥ L(ibp, crown), 목적 3세트."""
    g = load_graph(save(square_net(), tmp_path / "sq.onnx"))
    node = next(g.nodes[n] for n in g.order if g.nodes[n].op == "Mul2")
    assert node.inputs[0] == node.inputs[1]
    rng = np.random.default_rng(3)
    for _ in range(3):
        obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
        m_min, Ls = _check_grid(g, obj, BOX)
        print(f"square: grid_min {m_min:.6f} " + " ".join(f"{k[0]}/{k[1]} {v:.6f}" for k, v in Ls.items()))
        for k, L in Ls.items():
            assert np.isfinite(L) and m_min >= L - _tol(m_min), (k, m_min, L)


def test_mul_stack_k2_matches_k1(tmp_path):
    """InterStack K = 2(같은 구간 두 번)의 되밀기 행 = K = 1 결과 반복(_back_mul2의 K > 1 reshape 경로)."""
    g = load_graph(save(mul_net(2, tail_relu=True), tmp_path / "m.onnx"))
    inter = interval_forward(g, BOX)
    C, d = np.array([[1.0, -1.0], [0.5, 2.0]]), np.zeros(2)
    lam1, c1 = backward(g, C, d, inter)
    from nn_verifier.abstraction.base import stack_inputs

    st = InterStack.of([inter, inter], stack_inputs(g))
    lam2, c2 = backward(g, C, d, st, alpha={t: torch.zeros(2, *g.shapes[t]) for t in stack_inputs(g) if g.nodes.get(g.consumers[t][0]).op == "Relu"})
    assert torch.allclose(lam2, torch.cat([lam1, lam1])) and torch.allclose(c2, torch.cat([c1, c1]))


def test_sub_neg_reducesum_lowering(tmp_path):
    """Sub(var,var) → Affine(−1) + Add2, Neg → Affine, ReduceSum(axes [-1], keepdims 1) → Gemm(1행); onnxruntime과 같은 값."""
    W = {"W1": np.random.default_rng(0).normal(size=(2, 3)), "ax": np.array([-1])}
    nodes = [
        helper.make_node("Gemm", ["x", "W1"], ["h"]),
        helper.make_node("Relu", ["h"], ["r"]),
        helper.make_node("Sub", ["h", "r"], ["s"]),
        helper.make_node("Neg", ["s"], ["n"]),
        helper.make_node("Mul", ["n", "h"], ["m"]),
        helper.make_node("ReduceSum", ["m", "axk"], ["y"], keepdims=1),
    ]
    m = make_model(nodes, {"W1": W["W1"]}, [1, 2])
    from onnx import numpy_helper

    m.graph.initializer.append(numpy_helper.from_array(np.array([-1], np.int64), "axk"))
    p = save(m, tmp_path / "s.onnx")
    g = load_graph(p)
    ops = Counter(g.nodes[n].op for n in g.order)
    assert ops == Counter({"Gemm": 2, "Relu": 1, "Affine": 2, "Add2": 1, "Mul2": 1}), ops
    x = np.random.default_rng(1).uniform(-1, 1, (4, 2)).astype(np.float32)
    for xi in x:
        np.testing.assert_allclose(g.forward(xi[None]), ort_run(p, xi[None]), rtol=1e-5, atol=1e-6)
    check_support(g, "crown")
    obj = Objective(np.array([[1.0]]), np.array([0.0]))
    m_min, Ls = _check_grid(g, obj, BOX)
    for k, L in Ls.items():
        assert m_min >= L - _tol(m_min), (k, m_min, L)


def test_mul2_support_rows(tmp_path):
    """Mul2는 ibp·crown만(zono·잎 False) — zono·z3를 켜면 check_support가 Unsupported."""
    assert SUPPORT.get(("ibp", "Mul2")) and SUPPORT.get(("crown", "Mul2"))
    assert not any(SUPPORT.get((e, "Mul2"), False) for e in ("zono", "z3", "milp"))
    g = load_graph(save(mul_net(0), tmp_path / "m.onnx"))
    check_support(g, "crown")
    for e, leaf in (("zono", None), ("crown", "z3")):
        with pytest.raises(Unsupported):
            check_support(g, e, leaf)


@pytest.mark.skipif(not (LSNC / "onnx/relu_quadrotor2d_state.onnx.gz").exists(), reason="lsnc_relu benchmark missing")
def test_lsnc_loads():
    """lsnc_relu: 적재 → 모든 노드 (crown, op) 지원 · onnxruntime 일치 · 명세 상자에서 IBP 구간 유한 · run_instance(crown, 5 s)가 error 아님."""
    import gzip

    import onnxruntime as ort

    from nn_verifier.run import run_instance

    onnx_p, spec_p = LSNC / "onnx/relu_quadrotor2d_state.onnx.gz", LSNC / "vnnlib/quadrotor2d_state_0.vnnlib.gz"
    g = load_graph(onnx_p)
    check_support(g, "crown")
    assert g.output_shape == (1, 8)
    sess = ort.InferenceSession(gzip.open(onnx_p).read(), providers=["CPUExecutionProvider"])
    x = np.random.default_rng(0).uniform(-0.5, 0.5, (1, 6)).astype(np.float32)
    np.testing.assert_allclose(g.forward(x), sess.run(None, {sess.get_inputs()[0].name: x})[0], rtol=1e-5, atol=1e-5)
    box = Box(-np.array([0.7, 0.7, 1, 3, 3, 2]), np.array([0.7, 0.7, 1, 3, 3, 2]))
    l, u = interval_forward(g, box).bounds[g.output_name]
    assert np.isfinite(l).all() and np.isfinite(u).all()
    combined, _, _ = run_instance(onnx_p, spec_p, abstraction="crown", timeout=5)
    assert combined.status.value in ("verified", "falsified", "unknown", "timeout"), combined
