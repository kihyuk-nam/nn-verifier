"""순서 2·3 — Objective의 max 의미(05 §2.1): (a) L == max(L_rows) (b) 한 행 L>0·다른 행 L<0이면 max 규칙은 verified(L>0),
"모든 행 > 0" 규칙이면 unknown (c) violated(y)는 모든 행 ≤ 0일 때만 True — 순서 3부터 recheck(onnxruntime)로도 검사(DECISIONS -2)."""

from __future__ import annotations

import numpy as np
import pytest

from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.prepare import prepare
from nn_verifier.result import recheck
from nn_verifier.spec.types import Objective, Problem
from nn_verifier.spec.vnnlib import load_box

ENVS = (IbpAbstraction(), CrownAbstraction(), ZonoAbstraction())


def test_objective_max(toy_graph, toy_paths):
    box = load_box(toy_paths[1], 2)
    # 행 0: Y_0 (CROWN L ≈ −0.05) ; 행 1: Y_0 + 1 (L ≈ 0.95).  m = max(Y_0, Y_0 + 1)
    obj = Objective([[1.0], [1.0]], [0.0, -1.0])
    problem, inter = prepare(
        Problem(toy_graph, box, [obj], "toy2rows"), "crown", inter="ibp"
    )  # 사양 §4.3·§5 수치는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
    for env in ENVS:
        br = env.bound(problem, None, inter)
        assert br.L_rows.shape == (2,)
        assert br.L == br.L_rows.max()  # (a)
    crown = CrownAbstraction().bound(problem, None, inter)
    assert crown.L_rows[0] == pytest.approx(-0.05, abs=1e-6) and crown.L_rows[1] == pytest.approx(0.95, abs=1e-6)
    assert crown.L > 0  # (b) max 규칙: verified(순서 4 전이라 L>0만)
    assert not (crown.L_rows.min() > 0)  #     "모든 행 > 0" 규칙: unknown


def test_objective_violated_and_value():
    obj = Objective([[1.0, 0.0], [0.0, 1.0]], [0.0, 0.0])  # 위반 항 T: y₀ ≤ 0 ∧ y₁ ≤ 0
    assert obj.violated([-1.0, -2.0])  # (c) 모든 행 ≤ 0
    assert not obj.violated([-1.0, 0.5])  #     한 행만 ≤ 0 → 위반 아님
    assert not obj.violated([0.1, -3.0])
    assert obj.violated([0.0, 0.0])  #     경계(= 0)는 위반(≤)
    assert obj.violated([1e-7, -1.0], atol=1e-6) and not obj.violated([1e-7, -1.0])
    assert obj.value([-1.0, 0.5]) == 0.5  # m = max
    np.testing.assert_allclose(obj.value(np.array([[-1.0, 0.5], [-2.0, -3.0]])), [0.5, -2.0])


def test_objective_violated_via_recheck(toy_graph, toy_problem):
    """(c) recheck 판정(순서 3): 위반 항 전체가 onnxruntime 출력에서 성립할 때만 True."""
    box = toy_problem.input_set
    x = np.array([0.25, 0.0])  # Y_0 = 0.10
    # 행 (Y_0 ≤ 0.2) ∧ (Y_0 ≤ 1): 둘 다 성립 → 통과
    assert recheck(Problem(toy_graph, box, [Objective([[1.0], [1.0]], [0.2, 1.0])], "a"), x)[0]
    # 행 (Y_0 ≤ 0) ∧ (Y_0 ≤ 1): 첫 행 불성립 → 거부 ("모든 행 ≤ 0"이어야 위반)
    assert not recheck(Problem(toy_graph, box, [Objective([[1.0], [1.0]], [0.0, 1.0])], "b"), x)[0]
    # 항 2개 중 둘째만 성립 → 통과, term = 1
    ok, k, _ = recheck(Problem(toy_graph, box, [Objective([[1.0]], [0.0]), Objective([[1.0]], [0.5])], "c"), x)
    assert ok and k == 1


def test_multiple_terms_min(toy_graph, toy_paths):
    """논리합 항이 여럿이면 L = min_k (maxᵢ L_{k,i}) — 모든 항이 성립해야 verified."""
    box = load_box(toy_paths[1], 2)
    o1, o2 = Objective([[1.0]], [-1.0]), Objective([[1.0]], [0.0])  # 항1 L≈0.95, 항2 L≈−0.05
    problem, inter = prepare(Problem(toy_graph, box, [o1, o2], "toy2terms"), "crown", inter="ibp")
    br = CrownAbstraction().bound(problem, None, inter)
    assert br.L == pytest.approx(-0.05, abs=1e-6) and br.L == br.L_rows.min()
