"""FGSM(Goodfellow 외 2015)의 상자 판: 한 스텝, 경사 부호 방향의 **상자 끝점**으로 투영.

보장하는 것: 결과는 상자 안. 재시작은 상자 안 무작위 시작점(첫 시작점은 중심).
보장하지 않는 것: 반복이 없으므로 국소 최소를 찾지 못한다 — toy에서 최종 U ≥ 0.10(참 최소)일 뿐 도달을 보장하지 않는다.
"""

from __future__ import annotations

import torch

from nn_verifier.attack.base import Attack, grad_of, objective


class Fgsm(Attack):
    name = "fgsm"

    def __init__(self, restarts: int = 1, seed: int = 0, samples: int = 20000, lattice=None):
        super().__init__(restarts, seed, samples, lattice)

    def _run_batch(self, problem, x0, lo, hi, gen, deadline, state=None, max_steps=None):
        """한 스텝이라 중간에 끊을 곳이 없다(13-2): state는 받지 않고(None이어야 함) bstate는 늘 None(끝남). max_steps ≥ 1이면 영향 없음."""
        if state is not None:
            raise ValueError("Fgsm has no resumable per-restart state (one step)")
        g, U0, t0 = grad_of(problem, x0)
        # ε·sign(∇) 대신 상자의 해당 끝점: ∇ > 0 → lo, ∇ < 0 → hi, 0 → 그대로 (f를 줄이는 방향)
        x1 = torch.where(g > 0, lo.expand_as(x0), torch.where(g < 0, hi.expand_as(x0), x0))
        with torch.no_grad():
            U1, t1 = objective(problem, x1)
        better = U1 < U0
        xb = torch.where(better[:, None], x1, x0)
        Ub, tb = torch.where(better, U1, U0), torch.where(better, t1, t0)
        self.last_stats["steps"] = 1
        return xb, Ub, tb, None
