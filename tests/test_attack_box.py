"""순서 3 — 공격 3종: 결과가 상자 안(폭 0 성분 포함), Candidate.U 재계산 일치, toy에서 PGD·APGD 최종 U = 0.10 ± 1e-4, FGSM ≥ 0.10."""

from __future__ import annotations

import numpy as np
import pytest

from nn_verifier.attack import Apgd, Fgsm, Pgd
from nn_verifier.attack.base import objective_np
from nn_verifier.spec.types import Box, Objective, Problem


@pytest.mark.parametrize("attack", [Fgsm(), Pgd(), Apgd()])
def test_attack_box(toy_problem, attack):
    cand, _ = attack.run(toy_problem)
    assert cand is None  # toy: m ≥ 0.10 > 0 → 후보 없음
    best = attack.best
    box = toy_problem.input_set
    assert box.contains(best.x, atol=1e-6)
    U, term = objective_np(toy_problem, best.x)
    assert U == pytest.approx(best.U, abs=1e-6) and term == best.term == 0
    print(f"\n{attack.name}: U_best {best.U:.6f} at {best.x}, stats {attack.last_stats}")
    if attack.name == "fgsm":
        assert best.U >= 0.10 - 1e-6
    else:
        assert best.U == pytest.approx(0.10, abs=1e-4)


@pytest.mark.parametrize("attack", [Fgsm(restarts=3), Pgd(steps=30, restarts=3), Apgd(steps=30, restarts=3)])
def test_attack_zero_width_and_restarts(toy_graph, attack):
    # 폭 0 성분(x₁ = 0.1 고정)과 재시작: 모든 결과가 상자 안이고 폭 0 성분은 정확히 그 값
    box = Box([0.1, -0.25], [0.1, 0.25])
    p = Problem(toy_graph, box, [Objective([[1.0]], [0.0])], "zw")
    attack.run(p)
    assert attack.best.x[0] == np.float32(0.1) and box.contains(attack.best.x, atol=1e-6)
    assert attack.last_stats["restarts"] == 3 + 1  # 고정 묶음 3 + 표본 최선점 시작 1(DECISIONS -54)
