"""순서 3 — recheck(onnxruntime 1.30.0, 원 ONNX 바이트): (a) 상자 밖 거부 (b) 항의 일부 행만 성립하면 거부
(c) toy는 m ≤ 0인 점이 없으므로 모두 거부 (d) test_sat의 무작위 점은 통과."""

from __future__ import annotations

import numpy as np

from conftest import testbench_problem as tb_problem
from nn_verifier.result import Counterexample, recheck
from nn_verifier.spec.types import Objective, Problem


def test_recheck_toy_all_rejected(toy_problem):
    rng = np.random.default_rng(0)
    box = toy_problem.input_set
    for x in rng.uniform(box.lo, box.hi, (200, 2)):
        ok, k, y = recheck(toy_problem, x)
        assert not ok and k is None and y.shape == (1,)
    ok, k, y = recheck(toy_problem, [0.25, 0.0])
    assert not ok and abs(float(y[0]) - 0.10) < 1e-6


def test_recheck_outside_box_rejected(toy_graph, toy_problem):
    # 상자 밖 점 x = (1, 1): m = 1 − 2.2 − 0.2 < 0 이지만 상자 밖이라 거부
    ok, k, y = recheck(toy_problem, [1.0, 1.0])
    assert not ok and y[0] < 0
    # 위반 항이 성립하는 상자 밖 점은 허용오차를 키워도 상자 밖이면 거부, 상자를 넓히면 통과
    p = Problem(toy_graph, toy_problem.input_set, [Objective([[1.0]], [0.0])], "t")
    assert not recheck(p, [1.0, 1.0], atol_in=1e-3)[0]
    from nn_verifier.spec.types import Box

    p_wide = Problem(toy_graph, Box([-2, -2], [2, 2]), [Objective([[1.0]], [0.0])], "w")
    assert recheck(p_wide, [1.0, 1.0])[0]
    # 경계 허용오차: 1e-7 밖은 atol_in=1e-6에서 상자 안으로 보고, atol_in=0에서는 밖
    p_edge = Problem(toy_graph, Box([-0.25, -0.25], [0.25, 0.25]), [Objective([[1.0]], [1.0])], "e")  # Y_0 ≤ 1 항상 성립
    assert recheck(p_edge, [0.25 + 1e-7, 0.0])[0]
    assert not recheck(p_edge, [0.25 + 1e-7, 0.0], atol_in=0.0)[0]


def test_recheck_partial_rows_rejected(toy_graph, toy_problem):
    # 행 2개: Y_0 ≤ 0 ∧ Y_0 − 1 ≤ 0. x=(0.25,0)에서 Y_0 = 0.1 → 둘째 행만 성립 → 거부
    p = Problem(toy_graph, toy_problem.input_set, [Objective([[1.0], [1.0]], [0.0, 1.0])], "two")
    ok, k, y = recheck(p, [0.25, 0.0])
    assert not ok and y[0] <= 1.0
    # 두 행 모두 성립하는 항으로 바꾸면 통과: Y_0 − 0.2 ≤ 0 ∧ Y_0 − 1 ≤ 0
    p2 = Problem(toy_graph, toy_problem.input_set, [Objective([[1.0], [1.0]], [0.2, 1.0])], "two")
    ok, k, y = recheck(p2, [0.25, 0.0])
    assert ok and k == 0
    # 항이 여럿이면 성립한 항의 번호
    p3 = Problem(toy_graph, toy_problem.input_set, [Objective([[1.0]], [0.0]), Objective([[1.0]], [0.2])], "three")
    ok, k, _ = recheck(p3, [0.25, 0.0])
    assert ok and k == 1


def test_recheck_test_sat_random_points(test_dir):
    """HANDOFF-02 사실 3: test_sat는 무작위 점이 모두 위반, test_unsat는 위반 0."""
    p = tb_problem(test_dir, "test_sat")
    rng = np.random.default_rng(1)
    box = p.input_set
    n_ok = 0
    for x in rng.uniform(box.lo, box.hi, (100, box.lo.size)):
        ok, k, y = recheck(p, x)
        n_ok += ok
        if ok:
            assert k == 0 and p.objectives[0].violated(y)
    assert n_ok == 100
    q = tb_problem(test_dir, "test_unsat")
    assert not any(recheck(q, x)[0] for x in rng.uniform(q.input_set.lo, q.input_set.hi, (100, 5)))


def test_counterexample_roundtrip():
    c = Counterexample(np.array([0.1, -0.2, 1 / 3], np.float32).astype(np.float64), np.array([1e-9, -7.0]), 2)
    d = c.to_dict()
    assert all(isinstance(v, str) for v in d["x"])
    r = Counterexample.from_dict(d)
    np.testing.assert_array_equal(r.x.astype(np.float32), c.x.astype(np.float32))
    np.testing.assert_array_equal(r.y, c.y)
    assert r.term == 2
