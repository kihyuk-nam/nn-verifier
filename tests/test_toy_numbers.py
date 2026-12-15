"""순서 2 — toy에서 IBP / CROWN / zono의 L = −0.40 / −0.05 / −0.05 (05 §5 예 1, HANDOFF §5.3)."""

from __future__ import annotations

import numpy as np
import pytest

from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Objective, Problem
from nn_verifier.spec.vnnlib import load_box

TOL = 1e-6


@pytest.fixture(scope="module")
def toy_problem(toy_graph, toy_paths):
    box = load_box(toy_paths[1], 2)
    np.testing.assert_array_equal(box.lo, [-0.25, -0.25])
    return Problem(toy_graph, box, [Objective([[1.0]], [0.0])], id="toy")  # m = Y_0, 위반 (<= Y_0 0)


def test_toy_numbers(toy_problem):
    problem, inter = prepare(toy_problem, "crown", inter="ibp")  # 사양 §4.3·§5 수치는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
    l, u = inter.bounds["z"]  # z₁, z₂ IBP 구간
    np.testing.assert_allclose(l.ravel(), [-0.3, -0.3], atol=TOL)
    np.testing.assert_allclose(u.ravel(), [0.7, 0.7], atol=TOL)
    ibp = IbpAbstraction().bound(problem, None, inter)
    crown = CrownAbstraction(alpha_iters=0).bound(problem, None, inter)
    zono = ZonoAbstraction().bound(problem, None, inter)
    print(f"\nIBP {ibp.L:.9f}  CROWN {crown.L:.9f} A={crown.A}  zono {zono.L:.9f}")
    assert ibp.L == pytest.approx(-0.40, abs=TOL)
    assert crown.L == pytest.approx(-0.05, abs=TOL)
    assert zono.L == pytest.approx(-0.05, abs=TOL)
    np.testing.assert_allclose(crown.A, [[-1.4, 0.0]], atol=TOL)  # 05 §5 예 1: A=[-1.4, 0.0]
    for br in (ibp, crown, zono):
        assert br.L == br.L_rows.max() and not br.exact
    # zono 부산물: 출력 조노토프·relevance(입력 모양)
    assert zono.relevance.shape == (1, 2) and zono.out_set["generators"].shape[1] == 1
