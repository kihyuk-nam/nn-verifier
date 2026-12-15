"""IbpAbstraction — DAG 구간 순전파(중간 구간 Inter의 생산자)와 출력 구간에서의 하한.

보장하는 것: 실수 산술에서 모든 x∈B, 모든 텐서 t에 대해 l_t ≤ t(x) ≤ u_t, 그리고 m(x) ≥ L.
보장하지 않는 것: 촘촘함 — 변수 사이 상관을 버리므로 깊은 망에서 구간이 빠르게 넓어진다.

Basis
  Literature: Gowal, S. et al. (2018). On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models (IBP).
    arXiv:1810.12715 (§3: interval bounds through each layer).
  Our variant: the forward pass runs on a DAG of ops; each op rule comes from abstraction/ops/ (base.interval_forward).
  Reference code: none.
  History: 순서 2, 7-0, 8h, 17-1.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from nn_verifier.abstraction.base import BoundResult, Abstraction, Inter, combine_rows, interval_forward, stack_objectives
from nn_verifier.spec.types import Problem


class IbpAbstraction(Abstraction):
    name = "ibp"

    def intermediate(self, problem: Problem) -> Inter:
        return interval_forward(problem.graph, problem.input_set)

    def bound(self, problem: Problem, domain: Any | None = None, inter: Inter | None = None) -> BoundResult:
        if domain is not None and getattr(domain, "splits", None):
            raise NotImplementedError("활성 분할 조각(splits)의 IBP 하한은 범위 밖(IBP 추상화는 뿌리·입력 상자 전용)")
        if domain is not None and getattr(domain, "box", None) is not None and domain.box is not problem.input_set:
            import dataclasses

            problem, inter = dataclasses.replace(problem, input_set=domain.box), None  # 뿌리 Domain·입력 분할 조각: 자기 상자
        inter = inter or self.intermediate(problem)
        l, u = inter.bounds[problem.graph.output_name]
        C, d, term = stack_objectives(problem)
        l, u = l.reshape(-1), u.reshape(-1)
        L_rows = np.clip(C, 0, None) @ l + np.clip(C, None, 0) @ u - d
        return BoundResult(L=combine_rows(L_rows, term), L_rows=L_rows)
