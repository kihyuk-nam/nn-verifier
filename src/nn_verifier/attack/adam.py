"""Adam 보폭 공격(HANDOFF-15 15-1 (b), `--attack-step adam:<lr_frac>,<decay>`) — α,β-CROWN `AdamClipping`·vibecheck sign-attack의 보폭 규칙.

보장하는 것: 모든 반복점이 상자 안(매 스텝 project). 손실은 Apgd와 같은 f = min_k maxᵢ m_{k,i}(U 최소화, attack-only의 softmax surrogate
  규칙은 호출자 몫 그대로). 학습률 lr = ε × lr_frac(ε = 상자 반폭 (hi − lo)/2, 성분별), 매 스텝 뒤 lr ← lr × decay(ExponentialLR).
  끊긴 재시작(마감·max_steps)은 반복 상태(x·g·U·최선점·exp_avg·exp_avg_sq·step·lr)로 이어 달리면 끊지 않은 것과 같은 연산(Apgd와 같은 계약).
보장하지 않는 것: torch.optim.Adam과 비트 일치(식은 같음: β = (0.9, 0.999), eps 1e-8, 편향 보정; 갱신량 clip(`_clip_update`)은 두지 않음) · 수렴.
  Apgd._run_batch·AttackState는 바꾸지 않는다 — 이 클래스는 별도 _run_batch 구현이고 기본(`--attack-step apgd`)이면 쓰이지 않는다.

Basis
  Literature: Kingma, D. P., Ba, J. (2015). Adam: A Method for Stochastic Optimization. ICLR 2015. arXiv:1412.6980 (Algorithm 1).
  Our variant: the learning rate is a fraction of the box half-width; it decays after each step.
    A mix schedule can combine this step rule with APGD (HANDOFF-16 16-6).
  Reference code: alpha-beta-CROWN (AdamClipping), vibecheck (sign attack) — idea only, no code copied.
  History: 순서 15-1, 15-3, 16-6.
"""

from __future__ import annotations

import time

import torch

from nn_verifier.attack.base import Attack, grad_of, project

ADAM_DEFAULT = (0.25, 0.99)  # (lr_frac, decay) — 두 도구의 ε/4 · 0.99/스텝(공격 검토 v0.2 §4)


def parse_attack_step(spec: str | None) -> tuple[str, tuple[float, float] | None]:
    """'apgd' → ('apgd', None); 'adam' · 'adam:<lr_frac>,<decay>' → ('adam', (lr_frac, decay)); 'mix' · 'mix:<lr_frac>,<decay>' → ('mix', …)
    (16-6 보정: 재시작마다 APGD → Adam 교대, Adam 매개변수는 adam과 같음). lr_frac > 0, 0 < decay ≤ 1."""
    s = "apgd" if spec is None else str(spec).strip()
    kind, _, val = s.partition(":")
    if kind == "apgd" and not val:
        return "apgd", None
    if kind not in ("adam", "mix"):
        raise ValueError(f"--attack-step: expected 'apgd', 'adam:<lr_frac>,<decay>' or 'mix:<lr_frac>,<decay>', got {spec!r}")
    if not val:
        return kind, ADAM_DEFAULT
    parts = [p.strip() for p in val.split(",")]
    if len(parts) != 2:
        raise ValueError(f"--attack-step {kind}: expected '{kind}:<lr_frac>,<decay>', got {spec!r}")
    lr_frac, decay = float(parts[0]), float(parts[1])
    if not lr_frac > 0 or not 0 < decay <= 1:
        raise ValueError(f"--attack-step {kind}: need lr_frac > 0 and 0 < decay <= 1, got {spec!r}")
    return kind, (lr_frac, decay)


class AdamStep(Attack):
    name = "adam"

    BETAS = (0.9, 0.999)
    EPS = 1e-8
    _STATE_KEYS = ("x", "g", "U", "t", "xb", "Ub", "tb", "exp_avg", "exp_avg_sq", "lr")

    def __init__(
        self,
        steps: int = 100,
        restarts: int = 1,
        seed: int = 0,
        samples: int = 20000,
        lr_frac: float = ADAM_DEFAULT[0],
        decay: float = ADAM_DEFAULT[1],
        lattice=None,
    ):
        super().__init__(restarts, seed, samples, lattice)
        self.steps, self.lr_frac, self.decay = steps, float(lr_frac), float(decay)
        self.step_spec = f"adam:{self.lr_frac:g},{self.decay:g}"

    def _run_batch(self, problem, x0, lo, hi, gen, deadline, state=None, max_steps=None):
        """Attack._run_batch 계약. state(끊긴 재시작): _STATE_KEYS + step(마친 스텝 번호)·reason — 주면 x0는 무시하고 step + 1부터 잇는다
        (같은 steps·lr_frac·decay로 이어야 한다). 끊김 규칙은 Apgd와 같다: 마감(U ≤ 0 없이, k < steps) → reason "time", 이 호출의 스텝 수가
        max_steps에 닿으면(k < steps) → reason "max_steps"."""
        b1, b2 = self.BETAS
        if state is None:
            x = x0.clone()
            g, U, t = grad_of(problem, x)
            xb, Ub, tb = x.clone(), U.clone(), t.clone()
            exp_avg, exp_avg_sq = torch.zeros_like(x), torch.zeros_like(x)
            lr = ((hi - lo) / 2 * self.lr_frac).expand_as(x).clone()  # lr = ε × lr_frac, ε = 반폭(성분별)
            k_start = 1
        else:
            x, g, U, t, xb, Ub, tb, exp_avg, exp_avg_sq, lr = (state[n] for n in self._STATE_KEYS)
            k_start = state["step"] + 1

        def snapshot(k, reason):
            vals = (x, g, U, t, xb, Ub, tb, exp_avg, exp_avg_sq, lr)
            return {**dict(zip(self._STATE_KEYS, vals)), "step": k, "reason": reason}

        steps = 0
        for k in range(k_start, self.steps + 1):
            steps += 1
            exp_avg = b1 * exp_avg + (1 - b1) * g
            exp_avg_sq = b2 * exp_avg_sq + (1 - b2) * g * g
            upd = (exp_avg / (1 - b1**k)) / ((exp_avg_sq / (1 - b2**k)).sqrt() + self.EPS)
            x = project(x - lr * upd, (lo, hi))
            lr = lr * self.decay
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


class MixStep(Attack):
    """16-6 보정(DECISIONS -179): 시간 예산 재시작마다 보폭 규칙을 **APGD → Adam → APGD …** 로 교대하는 공격(`--attack-step mix[:<lr_frac>,<decay>]`).
    근거(#16-6 G4): Adam 단독은 soundnessbench에서 U를 1/36로 내리지만(#16-sb46) safenlp 1건은 APGD가 8스텝에 찾은 반례를 못 찾았다(sat 손실 1) —
    첫 재시작을 APGD로 두면 종전 sat을 그대로 유지하고(같은 시작점·같은 규칙), 둘째부터 Adam이 섞인다.

    보장하는 것: 재시작 r(0부터)의 보폭 규칙 = ORDER[r % 2]; 각 재시작의 연산은 Apgd·AdamStep의 `_run_batch`와 같다(하위 객체에 위임 — 끊긴
      재시작의 state에 "rule"을 넣어 resume도 같은 규칙으로). 고정 재시작 모드(time_s None, 한 배치)는 ORDER[0] = APGD 한 규칙.
    보장하지 않는 것: APGD 단독·Adam 단독과의 비트 일치(재시작 수가 다르면 난수열이 같아도 결과가 다름) · 수렴."""

    name = "mix"
    ORDER = ("apgd", "adam")

    def __init__(
        self,
        steps: int = 100,
        restarts: int = 1,
        seed: int = 0,
        samples: int = 20000,
        lr_frac: float = ADAM_DEFAULT[0],
        decay: float = ADAM_DEFAULT[1],
        lattice=None,
    ):
        from nn_verifier.attack.apgd import Apgd

        super().__init__(restarts, seed, samples, lattice)
        self._apgd = Apgd(steps=steps, restarts=restarts, seed=seed, samples=samples)
        self._adam = AdamStep(steps=steps, restarts=restarts, seed=seed, samples=samples, lr_frac=lr_frac, decay=decay)
        self.lr_frac, self.decay = float(lr_frac), float(decay)
        self.step_spec = f"mix:{self.lr_frac:g},{self.decay:g}"
        self._r = 0

    @property
    def steps(self) -> int:
        return self._apgd.steps

    @steps.setter
    def steps(self, v: int) -> None:  # _candidates의 copy.copy(attack); la.steps = k — 하위 객체도 같이(사본에서만, __copy__)
        self._apgd.steps = self._adam.steps = int(v)

    def __copy__(self):
        import copy

        new = object.__new__(type(self))
        new.__dict__.update(self.__dict__)
        new._apgd, new._adam = copy.copy(self._apgd), copy.copy(self._adam)
        return new

    def run(self, problem, domain=None, time_s=None, patience: int = 20, state=None, max_steps=None):
        if state is None:
            self._r = 0  # 새 실행: 첫 재시작 = APGD(종전 sat 유지)
        return super().run(problem, domain, time_s=time_s, patience=patience, state=state, max_steps=max_steps)

    def _run_batch(self, problem, x0, lo, hi, gen, deadline, state=None, max_steps=None):
        if state is None:
            kind = self.ORDER[self._r % len(self.ORDER)]
            self._r += 1
        else:
            kind = state.get("rule", self.ORDER[0])
        impl = self._apgd if kind == "apgd" else self._adam
        impl.last_stats = {}
        xb, Ub, tb, bs = impl._run_batch(problem, x0, lo, hi, gen, deadline, state=state, max_steps=max_steps)
        self.last_stats["steps"] = impl.last_stats.get("steps", 0)
        if bs is not None:
            bs["rule"] = kind
        self.last_stats["rules"] = self.last_stats.get("rules", {})
        self.last_stats["rules"][kind] = self.last_stats["rules"].get(kind, 0) + (1 if state is None else 0)
        return xb, Ub, tb, bs
