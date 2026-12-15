"""순서 4 — 분할 후 두 조각의 조건 합집합 = 원 조각: 무작위 점을 원 망에 넣어 z_j 부호를 보면 정확히 한쪽 자식에 속한다
(z_j = 0인 측도 0 집합만 양쪽). 뿌리에서 두 뉴런 점수가 같으면(0.21) 색인이 작은 z₁을 먼저 고른다."""

from __future__ import annotations

import numpy as np
import torch

from nn_verifier.bab import ActivationSplit, Domain
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.prepare import prepare


def _in_child(z: np.ndarray, splits) -> bool:
    return all((z[s.neuron] >= 0) if s.sign > 0 else (z[s.neuron] <= 0) for s in splits)


def test_split_union(toy_problem):
    problem, inter = prepare(toy_problem, "crown", inter="ibp")  # 사양 §4.3·§5 수치는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
    g = problem.graph
    root = Domain(problem.input_set, [])
    env = CrownAbstraction()
    br = env.bound(problem, root, inter)
    sp = ActivationSplit()
    scores = sp.scores(problem, root, br, inter)
    assert sorted(round(s, 6) for s, _, _ in scores) == [0.21, 0.21]  # HANDOFF-02 §4.4: 두 뉴런 모두 0.21
    kids = sp.children(root, br, problem, inter)
    assert [k.splits[0].sign for k in kids] == [1, -1] and kids[0].splits[0].neuron == 0  # 동점 → 색인 0(z₁)
    rng = np.random.default_rng(0)
    xs = rng.uniform(problem.input_set.lo, problem.input_set.hi, (5000, 2)).astype(np.float32)
    with torch.no_grad():
        vals = g.run(torch.as_tensor(xs), keep_all=True)
    z = vals[relu_inputs(g)[0]].numpy()
    for i in range(len(xs)):
        member = [_in_child(z[i], k.splits) for k in kids]
        assert sum(member) >= 1 and (sum(member) == 1 or z[i][0] == 0.0)
    # 두 단계: (z₁ ≥ 0) 자식을 다시 나누면 z₂가 선택되고, 손자 둘의 합집합 = 그 자식
    b1 = env.bound(problem, kids[0], inter)
    grand = sp.children(kids[0], b1, problem, inter)
    assert grand and grand[0].splits[-1].neuron == 1
    for i in range(len(xs)):
        if _in_child(z[i], kids[0].splits):
            assert any(_in_child(z[i], gk.splits) for gk in grand)
