"""순서 4 — β는 투영 후 항상 ≥ 0이고, 최적화 과정의 최선(running best) L은 비감소; β를 키우면 L이 나빠지는 조각(z₁ ≥ 0)에서도
반환 L ≥ β=0 값(최댓값을 쓰므로)."""

from __future__ import annotations

import numpy as np
import pytest

from nn_verifier.bab import Domain, Split
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.prepare import prepare


@pytest.mark.parametrize("splits", [[Split(0, 0, -1)], [Split(0, 0, 1)], [Split(0, 0, 1), Split(0, 1, -1)]])
def test_beta_nonneg(toy_problem, splits):
    problem, inter = prepare(toy_problem, "crown", inter="ibp")  # 사양 §4.3·§5 수치는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
    d = Domain(problem.input_set, splits, beta={s: 0.0 for s in splits})
    env = CrownAbstraction(beta_iters=30, lr=0.1)
    br = env.bound(problem, d, inter)
    assert all(v >= 0.0 for v in br.beta.values())
    hist = np.array(env.last_history)
    best = np.maximum.accumulate(hist)
    assert np.all(np.diff(best) >= 0)  # running best 비감소
    assert br.L == pytest.approx(best[-1], abs=1e-12)  # 반환 L = 본 값 중 최댓값
    assert br.L >= hist[0] - 1e-12  # ≥ β=0(초기) 값


def test_beta_negative_input_is_projected(toy_problem):
    problem, inter = prepare(toy_problem, "crown", inter="ibp")
    s = Split(0, 0, -1)
    d = Domain(problem.input_set, [s], beta={s: 0.7})
    br = CrownAbstraction(beta_iters=5).bound(problem, d, inter)
    assert br.beta[s] >= 0 and br.L >= 0.44 - 1e-6
