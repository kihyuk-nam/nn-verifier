"""순서 1 — 지원 행렬: 지원 밖 op는 prepare에서 예외 없이 Result(ERROR, 'unsupported_op'); True 행마다 구현이 있다."""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from _nets import coverage_net, save, sigmoid_net, single_op_net
from nn_verifier.model.graph import load_graph
from nn_verifier.model.support import ABSTRACTIONS, FORWARD_ONLY_OPS, LEAF_OPS, LEAVES, PARTIAL_OPS, SUPPORT, SUPPORTED_OPS, ForwardOnly, check_support
from nn_verifier.prepare import prepare
from nn_verifier.result import Result, Status
from nn_verifier.spec.types import Box, Objective, Problem
from nn_verifier.abstraction.ops.catalog import REGISTRY

REWRITE_OPS = tuple(n for n, sp in REGISTRY.items() if sp.kind == "rewrite")  # HANDOFF-18 18-1: LeakyRelu


def _problem(graph) -> Problem:
    n = graph.input_dim
    try:
        m = int(np.prod(graph.output_shape[1:]))  # 목적 행은 출력 차원과 맞아야 한다(순서 6b: inter 기본 crown은 원뿔 마스크를 만든다)
    except KeyError:  # 지원 밖 op 뒤의 모양은 추론되지 않는다 — prepare가 ERROR를 내는 경우
        m = 1
    return Problem(graph, Box(-np.ones(n), np.ones(n)), [Objective(np.ones((1, m)), [0.0])], id="t")


@pytest.mark.parametrize(
    "op,expected",
    [
        ("Elu", "Elu"),  # 14-1: Sigmoid는 지원(아래 test_leaf_rejects_sigmoid); 18-1′: LeakyRelu는 forward-only라 Elu로 바꿈
        ("Sign", "Sign"),  # 18-2: MaxPool은 재작성 op(지원) — forward-only 예시는 Sign(tests/test_maxpool.py가 MaxPool 행 검사)
        ("MatMulVar", "MatMul(var×var)"),
    ],
)
@pytest.mark.parametrize("abstraction", ABSTRACTIONS)
def test_unsupported_op_is_error_result(tmp_path, op, expected, abstraction):
    g = load_graph(save(single_op_net(op), tmp_path / f"{op}.onnx"))  # 적재 자체는 예외 없이
    if op in FORWARD_ONLY_OPS:  # HANDOFF-14 14-3: forward-only op(Sign) — Unsupported가 아니라 ForwardOnly(attack-only 모드, run 쪽)
        with pytest.raises(ForwardOnly) as ei:
            check_support(g, abstraction, None)
        assert ei.value.op == expected and ei.value.ops == [expected] and ei.value.node
        return
    r = prepare(_problem(g), abstraction, None)
    assert isinstance(r, Result)
    assert r.status is Status.ERROR and r.reason == "unsupported_op"
    assert r.payload["op"] == expected and r.payload["node"]
    assert r.to_vnncomp() == "error"


def test_leaf_rows_match_leaf_ops(toy_graph, tmp_path):
    """순서 9d: 잎(z3·milp) 행은 LEAF_OPS(구현한 선형 op + Relu)만 True — toy(Gemm·Relu)는 통과, Conv·AvgPool·Pad가 든 coverage_net은
    시작 전에 Result(ERROR, unsupported_op). (순서 8 전에는 test_leaf_rows_absent_until_step8: 잎 행이 없어 toy도 ERROR였다.)"""
    cov = load_graph(save(coverage_net(13), tmp_path / "cov.onnx"))
    for leaf in LEAVES:
        assert isinstance(prepare(_problem(toy_graph), "crown", leaf), tuple)
        r = prepare(_problem(cov), "crown", leaf)
        assert isinstance(r, Result) and r.reason == "unsupported_op" and r.payload["op"] not in LEAF_OPS


def test_leaf_rejects_sigmoid(tmp_path):
    """HANDOFF-14 14-1: Sigmoid·Tanh는 ibp·crown·zono 행만 — 잎(z3·milp)을 켜면 시작 전에 Result(ERROR, unsupported_op), op = "Sigmoid"
    (Tanh는 적재에서 Affine∘Sigmoid∘Affine이 되므로 같은 op로 거부). 잎 없이는 지원 검사를 통과한다."""
    from nn_verifier.model.support import check_support
    from _nets import tanh_net

    for name, model in (("sig", sigmoid_net()[0]), ("tanh", tanh_net()[0])):
        g = load_graph(save(model, tmp_path / f"{name}.onnx"))
        for e in ABSTRACTIONS:
            check_support(g, e, None)  # 예외 없음
        for leaf in LEAVES:
            r = prepare(_problem(g), "crown", leaf)
            assert isinstance(r, Result) and r.status is Status.ERROR and r.reason == "unsupported_op", (name, leaf)
            assert r.payload["op"] == "Sigmoid" and r.to_vnncomp() == "error"
    assert "Sigmoid" in SUPPORTED_OPS and "Sigmoid" not in LEAF_OPS


@pytest.mark.parametrize("bn", [False, True])
def test_leaf_rejects_convT(tmp_path, bn):
    """HANDOFF-14 14-2: ConvTranspose는 ibp·crown·zono 행만(Conv와 같이 잎 행 없음) — z3·milp를 켜면 시작 전에 Result(ERROR,
    unsupported_op), op = "ConvTranspose"(뒤 BN은 접혀 같은 노드). 잎 없이는 지원 검사를 통과한다."""
    from nn_verifier.model.support import check_support
    from _nets import convT_net

    g = load_graph(save(convT_net(0, stride=2, pads=(1, 1, 1, 1), bn=bn), tmp_path / "ct.onnx"))
    for e in ABSTRACTIONS:
        check_support(g, e, None)  # 예외 없음
    for leaf in LEAVES:
        r = prepare(_problem(g), "crown", leaf)
        assert isinstance(r, Result) and r.status is Status.ERROR and r.reason == "unsupported_op", leaf
        assert r.payload["op"] == "ConvTranspose" and r.to_vnncomp() == "error"
    assert "ConvTranspose" in SUPPORTED_OPS and "ConvTranspose" not in LEAF_OPS


def test_supported_graphs_pass(toy_graph, tmp_path):
    for g in (toy_graph, load_graph(save(coverage_net(13), tmp_path / "cov.onnx"))):
        for e in ABSTRACTIONS:
            out = prepare(_problem(g), e, None)
            assert isinstance(out, tuple), out


def test_tinyyolo_passes_support(tinyyolo):
    g, box, _ = tinyyolo
    for e in ABSTRACTIONS:
        assert isinstance(prepare(Problem(g, box, [], "yolo"), e, None, inter="ibp"), tuple)  # 지원 검사만(조이기 불필요)


def test_support_table_matches_implementation(tmp_path):
    """SUPPORT True 행 = SUPPORTED_OPS × ibp·crown·zono, 그리고 그 op 전부가 coverage_net에 나타나 onnxruntime과 일치하는
    순전파 규칙을 가진다(test_graph.test_coverage_net_vs_ort). 추상화별 규칙은 아래 test_abstraction_rules_cover_support_table."""
    assert {k for k, v in SUPPORT.items() if v} == (
        {(e, op) for e in ABSTRACTIONS for op in SUPPORTED_OPS}
        | {(e, op) for e in LEAVES for op in LEAF_OPS}  # 잎 행: 순서 9d
        | {(e, op) for op, es in PARTIAL_OPS.items() for e in es}
    )  # 16e-3: Mul2 ibp·crown
    assert set(LEAF_OPS) <= set(SUPPORTED_OPS)
    g = load_graph(save(coverage_net(13), tmp_path / "cov.onnx"))
    # 18-1: 재작성 op(LeakyRelu)는 적재 뒤 펼쳐져 그래프에 남지 않는다 — 규칙은 test_leakyrelu·test_lower가 검사
    assert set(Counter(g.nodes[n].op for n in g.order)) == set(SUPPORTED_OPS) - set(REWRITE_OPS)


def test_abstraction_rules_cover_support_table(tmp_path):
    """순서 2: SUPPORT True인 op마다 CROWN 되밀기 규칙(BACKWARD)이 있고, 18종(F1 뒤)이 모두 든 coverage_net에서
    IBP·CROWN·zono 세 추상화가 실제로 돌아(14-2: ConvTranspose 포함) 표본 최소값 ≥ L(건전)."""
    from nn_verifier.abstraction.base import BACKWARD
    from nn_verifier.abstraction.crown import CrownAbstraction
    from nn_verifier.abstraction.ibp import IbpAbstraction
    from nn_verifier.abstraction.zono import ZonoAbstraction

    assert (set(SUPPORTED_OPS) - set(REWRITE_OPS)) | set(PARTIAL_OPS) <= set(BACKWARD)  # 16e-3: Mul2(ibp·crown) 규칙 — 건전성은 test_mul2
    assert not set(REWRITE_OPS) & set(BACKWARD)  # 18-1: 재작성 op는 자기 규칙이 없다(펼친 노드가 가진다)
    rng = np.random.default_rng(5)
    for opset in (9, 13):
        g = load_graph(save(coverage_net(opset), tmp_path / f"cov{opset}.onnx"))
        c = rng.normal(size=g.input_dim)
        obj = Objective(rng.normal(size=(2, 3)), rng.normal(size=2))
        for eps in (0.01, 0.1):
            problem, inter = prepare(Problem(g, Box(c - eps, c + eps), [obj], "cov"), "crown")
            xs = rng.uniform(c - eps, c + eps, (5000, g.input_dim))
            m_min = float(obj.value(g.forward(xs)).min())
            for env in (IbpAbstraction(), CrownAbstraction(), ZonoAbstraction()):
                L = env.bound(problem, None, inter).L
                assert np.isfinite(L) and m_min >= L - 1e-5 * (1 + abs(m_min)), (opset, eps, env.name, m_min, L)
