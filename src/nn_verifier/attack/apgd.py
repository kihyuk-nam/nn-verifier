"""APGD(Croce & Hein 2020, Alg. 1)를 상자 투영·우리 목적 f로 옮긴 것: 적응 스텝(체크포인트에서 절반), 모멘텀 0.75, 최선점 복귀.

보장하는 것: 모든 반복점이 상자 안. 최종 결과는 본 점 중 최선. 손실은 CE·DLR이 아니라 f = min_k maxᵢ m_{k,i}.
  끊긴 재시작(마감·max_steps)은 반복 상태(x·x_prev·g·η·최선점·체크포인트 통계·k)로 이어 달리면 끊지 않은 것과 같은 연산(13-2).
보장하지 않는 것: 원 논문과의 세부 일치(분류기용 부분은 쓰지 않음) · 수렴.

Basis
  Literature: Croce, F., Hein, M. (2020). Reliable evaluation of adversarial robustness with an ensemble of diverse
    parameter-free attacks. ICML 2020. arXiv:2003.01690 (Algorithm 1, APGD: step halving at checkpoints, momentum 0.75).
  Our variant: projection onto the input box. The loss is f = min_k max_i m_{k,i}, not CE or DLR.
    A time budget and a patience rule stop the restarts. A stopped run can resume from its state.
  Reference code: none copied.
  History: 순서 3, 6d, 8d, 13-2, 15-3.
"""

from __future__ import annotations

import math
import time

import torch

from nn_verifier.attack.base import Attack, grad_of, project


def checkpoints(n_iter: int) -> list[int]:
    """p₀=0, p₁=0.22, p_{j+1} = p_j + max(p_j − p_{j−1} − 0.03, 0.06); w_j = ⌈p_j·N⌉."""
    p = [0.0, 0.22]
    while p[-1] < 1.0:
        p.append(p[-1] + max(p[-1] - p[-2] - 0.03, 0.06))
    return sorted({math.ceil(v * n_iter) for v in p if 0 < v <= 1.0})


class Apgd(Attack):
    name = "apgd"

    def __init__(
        self, steps: int = 100, restarts: int = 1, rho: float = 0.75, seed: int = 0, momentum: float = 0.75, samples: int = 20000, lattice=None
    ):
        super().__init__(restarts, seed, samples, lattice)
        self.steps, self.rho, self.momentum = steps, rho, momentum

    _STATE_KEYS = ("x", "x_prev", "g", "U", "t", "xb", "Ub", "tb", "eta", "succ", "Ub_at_cp", "eta_halved_since_cp", "last_cp")

    def _run_batch(self, problem, x0, lo, hi, gen, deadline, state=None, max_steps=None):
        """state(13-2): 끊긴 재시작의 반복 상태 dict(_STATE_KEYS + k(마친 스텝 번호)·cp_done(k의 체크포인트 처리 여부)·reason) —
        주면 x0는 무시하고 k + 1번째 스텝부터 잇는다(마감으로 끊겨 k의 체크포인트 처리가 남았으면 그것부터). 체크포인트 집합은
        self.steps로 다시 만든다(같은 steps로 이어야 한다). 끊김: 마감(U ≤ 0 없이, k < steps) → cp_done False; 이 호출의 스텝 수가
        max_steps에 닿으면(k < steps) 체크포인트 처리 뒤 → cp_done True. state=None·max_steps=None이면 종전과 같은 연산·순서."""
        cps = set(checkpoints(self.steps))
        if state is None:
            R = x0.shape[0]
            width = hi - lo
            eta = width.expand_as(x0).clone()  # η⁽⁰⁾ = 지름(성분별), 표본별로 줄어든다
            x_prev = x0.clone()
            x = x0.clone()
            g, U, t = grad_of(problem, x)
            xb, Ub, tb = x.clone(), U.clone(), t.clone()
            last_cp = 0
            succ = torch.zeros(R, device=x0.device)  # 체크포인트 구간에서 f가 줄어든 횟수
            Ub_at_cp = Ub.clone()
            eta_halved_since_cp = torch.zeros(R, dtype=torch.bool, device=x0.device)
            k_start = 1
        else:
            x, x_prev, g, U, t, xb, Ub, tb, eta, succ, Ub_at_cp, eta_halved_since_cp, last_cp = (state[n] for n in self._STATE_KEYS)
            R = x.shape[0]
            k_start = state["k"] + 1
            if not state["cp_done"] and state["k"] in cps:  # 마감으로 끊겨 미룬 체크포인트 처리
                (x, x_prev, g, U, t, eta, succ, Ub_at_cp, eta_halved_since_cp, last_cp) = self._checkpoint(
                    problem, state["k"], x, x_prev, xb, Ub, eta, succ, Ub_at_cp, eta_halved_since_cp, last_cp, R
                )

        def snapshot(k, cp_done, reason):
            vals = (x, x_prev, g, U, t, xb, Ub, tb, eta, succ, Ub_at_cp, eta_halved_since_cp, last_cp)
            return {**dict(zip(self._STATE_KEYS, vals)), "k": k, "cp_done": cp_done, "reason": reason}

        steps = 0
        for k in range(k_start, self.steps + 1):
            steps += 1
            z = project(x - eta * torch.sign(g), (lo, hi))
            x_new = project(x + self.momentum * (z - x) + (1 - self.momentum) * (x - x_prev), (lo, hi))
            x_prev, x = x, x_new
            g, U_new, t_new = grad_of(problem, x)
            succ += (U_new < U).to(succ.dtype)
            U, t = U_new, t_new
            better = U < Ub
            xb = torch.where(better[:, None], x, xb)
            Ub, tb = torch.where(better, U, Ub), torch.where(better, t, tb)
            if bool((Ub <= 0).any()) or (deadline is not None and time.perf_counter() > deadline):
                if bool((Ub <= 0).any()) or k == self.steps:
                    break
                self.last_stats["steps"] = steps  # 마감으로 끊김 — k의 체크포인트 처리는 resume에서
                return xb, Ub, tb, snapshot(k, False, "time")
            if k in cps:
                (x, x_prev, g, U, t, eta, succ, Ub_at_cp, eta_halved_since_cp, last_cp) = self._checkpoint(
                    problem, k, x, x_prev, xb, Ub, eta, succ, Ub_at_cp, eta_halved_since_cp, last_cp, R
                )
            if max_steps is not None and steps >= max_steps and k < self.steps:
                self.last_stats["steps"] = steps
                return xb, Ub, tb, snapshot(k, True, "max_steps")
        self.last_stats["steps"] = steps
        return xb, Ub, tb, None

    def _checkpoint(self, problem, k, x, x_prev, xb, Ub, eta, succ, Ub_at_cp, eta_halved_since_cp, last_cp, R):
        """체크포인트 k의 처리(Alg. 1): 조건 1·2면 η 절반 + 최선점 복귀, 구간 통계 초기화."""
        span = k - last_cp
        cond1 = succ < self.rho * span
        cond2 = (~eta_halved_since_cp) & (Ub >= Ub_at_cp)
        halve = cond1 | cond2
        eta = torch.where(halve[:, None], eta / 2, eta)
        x = torch.where(halve[:, None], xb, x)  # 최선점으로 복귀
        x_prev = torch.where(halve[:, None], xb, x_prev)
        g, U, t = grad_of(problem, x)
        eta_halved_since_cp = halve
        Ub_at_cp, succ, last_cp = Ub.clone(), torch.zeros(R, device=x.device), k
        return x, x_prev, g, U, t, eta, succ, Ub_at_cp, eta_halved_since_cp, last_cp
