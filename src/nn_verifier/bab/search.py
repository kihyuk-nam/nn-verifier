"""탐색 큐 정책: MinLowerBoundFirst — 하한 L이 가장 작은 조각을 먼저 꺼낸다(heapq).

보장하는 것: pop은 항상 현재 큐에서 L 최소 조각을 준다; 같은 L이면 먼저 넣은 것.
보장하지 않는 것: IVAN 재사용(new(leaves)는 시그니처만, 05 §3.1 [A8]).

Basis
  Literature: Bunel, R. et al. (2018). A Unified View of Piecewise Linear Neural Network Verification. NeurIPS 2018.
    arXiv:1711.00455 (pick the domain with the lowest lower bound first).
  Our variant: none.
  Reference code: none.
  History: 순서 4.
"""

from __future__ import annotations

import heapq
import itertools

from nn_verifier.bab.domain import Domain


class MinLowerBoundFirst:
    name = "min_lower_bound_first"

    def __init__(self):
        self._counter = itertools.count()

    def new(self, root_or_leaves) -> list:
        """뿌리 조각 하나 또는 (IVAN) 잎 목록으로 큐를 만든다."""
        bank: list = []
        items = root_or_leaves if isinstance(root_or_leaves, (list, tuple)) else [root_or_leaves]
        for d in items:
            heapq.heappush(bank, (d.L, next(self._counter), d))
        return bank

    def pop(self, bank: list) -> Domain:
        return heapq.heappop(bank)[2]

    def push(self, bank: list, domain: Domain, br=None) -> None:
        if br is not None:
            domain.L = float(br.L)
        heapq.heappush(bank, (domain.L, next(self._counter), domain))
