"""PGD(Madry 외 2018)의 상자 판: x ← clamp(x − η·sign(∇f)), η = step_frac × (hi − lo) 성분별, 재시작 k회, U ≤ 0이면 조기 종료.
기본 step_frac = 0.01(H3-3; 0.1은 상자 모서리에 갇힘 — DECISIONS -29, EXPERIMENTS #3).

보장하는 것: 모든 반복점이 상자 안. 최종 결과는 본 점 중 최선(U 최소). 끊긴 재시작은 반복 상태로 이어 달린다(13-2).
보장하지 않는 것: 수렴·전역 최소. 폭 0 성분은 η = 0이라 움직이지 않는다.
"""

from __future__ import annotations

import time

import torch

from nn_verifier.attack.base import Attack, grad_of, project


class Pgd(Attack):
    name = "pgd"

    def __init__(self, steps: int = 100, step_frac: float = 0.01, restarts: int = 5, seed: int = 0, samples: int = 20000, lattice=None):
        super().__init__(restarts, seed, samples, lattice)
        self.steps, self.step_frac = steps, step_frac

    _STATE_KEYS = ("x", "g", "U", "t", "xb", "Ub", "tb", "eta")

    def _run_batch(self, problem, x0, lo, hi, gen, deadline, state=None, max_steps=None):
        """state(13-2): 끊긴 재시작의 반복 상태 dict(_STATE_KEYS + k(마친 스텝 번호)·reason) — 주면 x0는 무시하고 k + 1번째 스텝부터.
        끊김: 마감(U ≤ 0 없이, k < steps) 또는 이 호출의 스텝 수가 max_steps에 닿을 때(k < steps). 둘 다 None이면 종전과 같은 연산."""
        if state is None:
            eta = self.step_frac * (hi - lo)
            x = x0.clone()
            g, U, t = grad_of(problem, x)
            xb, Ub, tb = x.clone(), U.clone(), t.clone()
            k_start = 1
        else:
            x, g, U, t, xb, Ub, tb, eta = (state[n] for n in self._STATE_KEYS)
            k_start = state["k"] + 1

        def snapshot(k, reason):
            return {**dict(zip(self._STATE_KEYS, (x, g, U, t, xb, Ub, tb, eta))), "k": k, "reason": reason}

        steps = 0
        for k in range(k_start, self.steps + 1):
            steps += 1
            x = project(x - eta * torch.sign(g), (lo, hi))
            g, U, t = grad_of(problem, x)
            better = U < Ub
            xb = torch.where(better[:, None], x, xb)
            Ub, tb = torch.where(better, U, Ub), torch.where(better, t, tb)
            if bool((Ub <= 0).any()) or (deadline is not None and time.perf_counter() > deadline):
                if bool((Ub <= 0).any()) or k == self.steps:
                    break
                self.last_stats["steps"] = steps
                return xb, Ub, tb, snapshot(k, "time")
            if max_steps is not None and steps >= max_steps and k < self.steps:
                self.last_stats["steps"] = steps
                return xb, Ub, tb, snapshot(k, "max_steps")
        self.last_stats["steps"] = steps
        return xb, Ub, tb, None
