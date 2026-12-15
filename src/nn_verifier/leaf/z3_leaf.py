"""Z3Leaf — 잎 정확 판정(SMT, QF_LRA + If): 조각에서 위반 항이 성립하는 점이 있는지 정확한 유리수 산술로 묻는다(순서 9d, 표 B-3).

보장하는 것: 호출 시간은 time_s + 0.5 s 안에 끝난다(소프트 timeout이 안 지켜지면 ctx.interrupt(), 결과 unknown → None); 변수 x ∈ box_for(조각), 가중치·상자·명세 계수는 float(32/64) 값을 정확한 유리수로 옮기고, 불안정 ReLU는 If(z ≥ 0, z, 0),
  분할 조건은 부등식, 목표 = ∨ₖ ∧ᵢ (Cₖᵢ·y − dₖᵢ ≤ 0)(m = maxᵢ의 위반, 개발 규칙 §2-4). unsat → BoundResult(L=+inf, exact=True)
  (optimize=True면 L = 정확한 min m을 아래로 반올림한 float), sat → x_star(유리수 모델 → float64, recheck는 호출자) · L=−inf
  (optimize=True면 정확한 min m ≤ 0). 시간 상한(z3 timeout) 초과·unknown → None(적용 안 함).
보장하지 않는 것: 중간 구간(float32 + 여유)이 맞다는 전제 밖의 정확성(안정 분류가 그 구간을 씀), float32 실행에서의 위반(x_star는 후보),
  큰 망에서의 시간(불안정 수가 늘면 지수적 — applicable의 max_unstable로 막는다).
"""

from __future__ import annotations

import math
import threading
import time
from fractions import Fraction

import numpy as np

from nn_verifier.abstraction.base import BoundResult, Inter
from nn_verifier.leaf.common import LeafBase, encode
from nn_verifier.spec.types import Problem


HARD_LIMIT_SLACK_S = 0.5  # z3 소프트 timeout(ms) 뒤에도 끝나지 않으면 이만큼 뒤에 ctx.interrupt() — 순서 9d 결함(-89) 수정


def _check_hard(engine, limit_s: float | None):
    """engine.check()를 돌리되 limit_s + HARD_LIMIT_SLACK_S 초 뒤에는 타이머 스레드가 engine.ctx.interrupt()로 강제 중단한다(결과 unknown).
    z3의 `set("timeout")`은 소프트 상한이라 긴 Real 산술에서 지켜지지 않는 경우가 실측됐다(1_1 prop_1 호출 1회 15,410 s, DECISIONS -89)."""
    if limit_s is None:
        return engine.check()
    timer = threading.Timer(float(limit_s) + HARD_LIMIT_SLACK_S, engine.ctx.interrupt)
    timer.daemon = True
    timer.start()
    try:
        return engine.check()
    finally:
        timer.cancel()


def _qf(f: Fraction):
    import z3

    return z3.RealVal(f"{f.numerator}/{f.denominator}") if f.denominator != 1 else z3.RealVal(f.numerator)


def _q(v: float):
    """float(32/64) 값 → 정확히 같은 유리수 z3 상수."""
    return _qf(Fraction(float(v)))


def _floor_float(f: Fraction) -> float:
    """유리수 → 그 수 이하의 가장 가까운 float64(하한으로 쓰기 위해 아래로 반올림)."""
    x = float(f)
    return x if Fraction(x) <= f else math.nextafter(x, -math.inf)


def _as_fraction(v) -> Fraction | None:
    try:
        return Fraction(v.as_fraction())
    except Exception:  # 무한소(ε)가 섞인 값 등 — 쓰지 않는다
        return None


class _Z3Backend:
    def __init__(self, hints: bool = True):
        self.cons: list = []
        self.nz = 0
        self.hints = hints

    def inputs(self, lo: np.ndarray, hi: np.ndarray) -> list:
        import z3

        xs = [z3.Real(f"x{i}") for i in range(lo.size)]
        for x, a, b in zip(xs, lo, hi):
            self.cons += [x >= _q(a), x <= _q(b)]
        self.xs = xs
        return xs

    def affine(self, src: list, cols: np.ndarray, coefs: np.ndarray, const: float):
        import z3

        terms = [_q(c) * src[int(i)] for i, c in zip(cols, coefs)]
        e = z3.Sum(terms) if terms else z3.RealVal(0)
        return e + _q(const) if const != 0.0 else e

    def relu(self, z, l: float, u: float, sign: int | None):
        import z3

        v = z3.Real(f"z{self.nz}")
        self.nz += 1
        self.cons.append(v == z)
        if sign is not None:
            self.cons.append(v >= 0 if sign > 0 else v <= 0)
        if l >= 0:
            return v
        if u <= 0:
            return z3.RealVal(0)
        h = z3.Real(f"h{self.nz - 1}")
        self.cons.append(h == z3.If(v >= 0, v, z3.RealVal(0)))
        if self.hints:  # 함의된 선형 사실(조각 구간 l ≤ z ≤ u와 삼각 완화) — 탐색 가지치기용
            fl, fu = Fraction(float(l)), Fraction(float(u))
            lam = fu / (fu - fl)
            self.cons += [v >= _qf(fl), v <= _qf(fu), h >= 0, h >= v, h <= _qf(lam) * v - _qf(lam * fl)]
        return h

    def add(self, a, b):
        return a + b


class Z3Leaf(LeafBase):
    """Z3Leaf(max_unstable=40).applicable(domain, br) · .bound(problem, domain, inter) -> BoundResult(exact=True, x_star) (표 B-3).
    time_s: 호출 하나의 z3 시간 상한(None = 없음; 루프는 남은 예산과의 min을 넘긴다). leaf_eps: 루프가 증명으로 읽는 문턱(L > leaf_eps).
    optimize: True면 z3 Optimize로 항별 min t (t ≥ Cᵢ·y − dᵢ)를 구해 L = 정확한 min m(아래로 반올림) — 사양 예 1의 L = 0.10 재현용,
    False(기본)면 위반 가능성만 묻는다(unsat → L = +inf)."""

    name = "z3"

    def __init__(self, max_unstable: int = 40, time_s: float | None = None, leaf_eps: float = 1e-6, optimize: bool = False, hints: bool = True):
        super().__init__(max_unstable, time_s, leaf_eps)
        self.optimize, self.hints = bool(optimize), bool(hints)
        import z3  # noqa: F401  — 없으면 여기서 ImportError

    def config(self) -> dict:
        return {**super().config(), "optimize": self.optimize, "hints": self.hints}

    def bound(self, problem: Problem, domain, inter: Inter | None, time_s: float | None = None) -> BoundResult | None:
        import z3

        t0 = time.perf_counter()
        self._ensure(problem, inter)
        piece = self.piece(domain, inter)
        be = _Z3Backend(self.hints)
        xs, ys = encode(problem, domain, piece, be)
        limit = self.time_s if time_s is None else time_s
        ms = None if limit is None else max(1, int(limit * 1000))
        self._limit_s = limit
        self.last = {"time_s": 0.0, "result": None, "unstable": self.unstable(piece)}
        try:
            if self.optimize:
                return self._optimize(problem, domain, be, xs, ys, ms)
            viol = []
            for o in problem.objectives:
                rows = [z3.Sum([_q(c) * ys[j] for j, c in enumerate(o.C[i]) if c != 0.0] or [z3.RealVal(0)]) - _q(o.d[i]) <= 0 for i in range(o.rows)]
                viol.append(z3.And(rows))
            s = z3.Solver()
            if ms is not None:
                s.set("timeout", ms)
            s.add(*be.cons)
            s.add(z3.Or(viol))
            r = _check_hard(s, self._limit_s)  # 소프트 timeout + 강제 중단(-89)
            self.last["result"] = str(r)
            if r == z3.unsat:
                return BoundResult(L=math.inf, exact=True)
            if r == z3.sat:
                return BoundResult(L=-math.inf, exact=True, x_star=self._model_x(s.model(), xs, problem, domain))
            return None  # unknown(시간 상한 등) → 적용 안 함
        finally:
            self.last["time_s"] = time.perf_counter() - t0

    def _model_x(self, m, xs, problem, domain) -> np.ndarray:
        from nn_verifier.abstraction.base import box_for

        box = box_for(domain, problem)
        x = np.array([float(_as_fraction(m.eval(v, model_completion=True)) or 0.0) for v in xs], dtype=np.float64)
        return np.clip(x, box.lo, box.hi)

    def _optimize(self, problem, domain, be, xs, ys, ms) -> BoundResult | None:
        import z3

        best_L, best_x = math.inf, None
        for k, o in enumerate(problem.objectives):
            opt = z3.Optimize()
            if ms is not None:
                opt.set("timeout", ms)
            opt.add(*be.cons)
            t = z3.Real(f"t{k}")
            for i in range(o.rows):
                opt.add(t >= z3.Sum([_q(c) * ys[j] for j, c in enumerate(o.C[i]) if c != 0.0] or [z3.RealVal(0)]) - _q(o.d[i]))
            h = opt.minimize(t)
            r = _check_hard(opt, getattr(self, "_limit_s", None))
            if r == z3.unsat:  # 조각이 비었음(분할 조건 모순)
                continue
            if r != z3.sat:
                self.last["result"] = str(r)
                return None
            lo = _as_fraction(opt.lower(h))
            if lo is None:  # 무한/무한소 — 정확값을 못 얻음
                self.last["result"] = "unknown"
                return None
            Lk = _floor_float(lo)
            if Lk < best_L:
                best_L = Lk
                if lo <= 0:
                    best_x = self._model_x(opt.model(), xs, problem, domain)
        self.last["result"] = "sat" if best_L <= 0 else "unsat"
        self.last["L_exact"] = best_L
        return BoundResult(L=best_L, exact=True, x_star=best_x)
