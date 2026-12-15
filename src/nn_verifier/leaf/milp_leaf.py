"""MilpLeaf — 잎 정확 판정(MILP, 빅M, OR-Tools pywraplp; backend highs|scip|gurobi)(순서 9d, 표 B-3).

보장하는 것: 변수 x ∈ box_for(조각), 층별 선형 등식, 불안정 ReLU는 이진 변수 a와 빅M(M = 조각 구간 l·u, Inter에서): h ≥ z, h ≥ 0,
  h ≤ z − l(1 − a), h ≤ u·a; 분할 조건은 부등식; 항 k마다 t ≥ Cₖᵢ·y − dₖᵢ ∀i, minimize t. 결과 L = minₖ(dual bound)
  (BestBound; 정수 변수가 없으면 LP 최적값), x_star = t* ≤ 0인 항의 해(후보 — recheck는 호출자). 증명은 L > leaf_eps일 때만(루프).
  시간 상한 초과로 판정을 못 내면 None(적용 안 함). 빈 조각(INFEASIBLE)은 L = +inf.
보장하지 않는 것: 정확 산술 — 솔버는 float64 + 허용오차(실행 가능성·정수성·간격)라 leaf_eps 여유로만 막는다(scope.arithmetic에 기록);
  중간 구간(float32 + 여유)이 맞다는 전제(빅M·안정 분류가 그 구간을 씀); gurobi는 gurobipy가 있을 때만(없으면 LeafUnavailable).
"""

from __future__ import annotations

import contextlib
import importlib.util
import math
import os
import sys
import time

import numpy as np

from nn_verifier.abstraction.base import BoundResult, Inter, box_for
from nn_verifier.leaf.common import LeafBase, LeafUnavailable, encode
from nn_verifier.spec.types import Problem

BACKENDS = {"highs": "HIGHS", "scip": "SCIP", "gurobi": "GUROBI"}


@contextlib.contextmanager
def _quiet_stdout():
    """C 수준 stdout(fd 1)을 잠시 버린다 — HiGHS가 솔버를 만들 때마다 찍는 배너("Running HiGHS …")가 실행 로그를 덮지 않게."""
    try:
        sys.stdout.flush()
        fd = sys.stdout.fileno()
    except (AttributeError, OSError, ValueError):  # pytest 캡처 등 fd가 없는 stdout
        fd = 1
    try:
        saved = os.dup(fd)
    except OSError:
        yield
        return
    try:
        with open(os.devnull, "w") as dn:
            os.dup2(dn.fileno(), fd)
            yield
    finally:
        os.dup2(saved, fd)
        os.close(saved)


def _create(backend: str):
    from ortools.linear_solver import pywraplp

    if backend not in BACKENDS:
        raise ValueError(f"backend must be one of {sorted(BACKENDS)}, got {backend!r}")
    if backend == "gurobi" and importlib.util.find_spec("gurobipy") is None:
        raise LeafUnavailable("backend 'gurobi' needs gurobipy (pip 제한 라이선스) — not installed")
    with _quiet_stdout():
        s = pywraplp.Solver.CreateSolver(BACKENDS[backend])
    if s is None:
        raise LeafUnavailable(f"ortools could not create solver {BACKENDS[backend]!r}")
    s.SuppressOutput()
    return s


class _MilpBackend:
    def __init__(self, solver):
        self.s = solver
        self.binaries = 0
        self.inf = solver.infinity()

    def inputs(self, lo: np.ndarray, hi: np.ndarray) -> list:
        self.xs = [self.s.NumVar(float(a), float(b), f"x{i}") for i, (a, b) in enumerate(zip(lo, hi))]
        return self.xs

    def affine(self, src: list, cols: np.ndarray, coefs: np.ndarray, const: float):
        lin, cst = [], float(const)
        for i, c in zip(cols, coefs):
            e = src[int(i)]
            if isinstance(e, float):  # 상수(안정 비활성 뉴런의 0 등)는 상수항으로
                cst += float(c) * e
            else:
                lin.append(float(c) * e)
        return self.s.Sum(lin) + cst if lin else cst

    def relu(self, z, l: float, u: float, sign: int | None):
        s = self.s
        if isinstance(z, float):  # 상수 입력(앞 층이 모두 0 등)
            v = z
        else:
            v = s.NumVar(-self.inf, self.inf, "")
            s.Add(v == z)
        if sign is not None and not isinstance(v, float):
            s.Add(v >= 0.0 if sign > 0 else v <= 0.0)
        if l >= 0:
            return v
        if u <= 0:
            return 0.0
        if isinstance(v, float):
            return max(v, 0.0)
        h = s.NumVar(0.0, float(u), "")
        a = s.BoolVar("")
        self.binaries += 1
        s.Add(h >= v)
        s.Add(h <= v - float(l) * (1 - a))
        s.Add(h <= float(u) * a)
        return h

    def add(self, a, b):
        return a + b


class MilpLeaf(LeafBase):
    """MilpLeaf(backend='highs').bound(problem, domain, inter) -> BoundResult(exact=True, x_star, L=dual_bound) (표 B-3).
    max_unstable·time_s·leaf_eps는 Z3Leaf와 같다. backend: 'highs'(기본) | 'scip' | 'gurobi'(gurobipy 있을 때만)."""

    name = "milp"

    def __init__(self, backend: str = "highs", max_unstable: int = 40, time_s: float | None = None, leaf_eps: float = 1e-6):
        super().__init__(max_unstable, time_s, leaf_eps)
        self.backend = str(backend)
        _create(self.backend)  # 지금 만들 수 있는지 확인(없으면 LeafUnavailable)

    def config(self) -> dict:
        return {**super().config(), "backend": self.backend}

    def bound(self, problem: Problem, domain, inter: Inter | None, time_s: float | None = None) -> BoundResult | None:
        from ortools.linear_solver import pywraplp

        t0 = time.perf_counter()
        self._ensure(problem, inter)
        piece = self.piece(domain, inter)
        s = _create(self.backend)
        be = _MilpBackend(s)
        xs, ys = encode(problem, domain, piece, be)
        limit = self.time_s if time_s is None else time_s
        self.last = {"time_s": 0.0, "status": [], "t_star": None, "dual": None, "binaries": be.binaries, "unstable": self.unstable(piece)}
        try:
            ts = []
            for k, o in enumerate(problem.objectives):
                t = s.NumVar(-be.inf, be.inf, f"t{k}")
                for i in range(o.rows):
                    nz = np.flatnonzero(o.C[i])
                    rhs = be.affine(ys, nz, o.C[i][nz], -float(o.d[i]))
                    s.Add(t >= rhs)
                ts.append(t)
            duals, tstars = [], []
            for k, t in enumerate(ts):
                obj = s.Objective()
                obj.Clear()
                obj.SetCoefficient(t, 1.0)
                obj.SetMinimization()
                if limit is not None:
                    left = limit - (time.perf_counter() - t0)
                    if left <= 0:
                        return None
                    s.SetTimeLimit(max(1, int(left * 1000)))
                with _quiet_stdout():  # HiGHS 배너는 Solve에서도 찍힌다
                    st = s.Solve()
                self.last["status"].append(int(st))
                if st == pywraplp.Solver.INFEASIBLE:
                    duals.append(math.inf)
                    tstars.append(math.inf)
                    continue
                if st not in (pywraplp.Solver.OPTIMAL, pywraplp.Solver.FEASIBLE):
                    return None  # 시간 상한·비정상 → 적용 안 함
                tv = float(obj.Value())
                bb = float(obj.BestBound()) if be.binaries else tv
                if st == pywraplp.Solver.FEASIBLE and not be.binaries:
                    bb = -math.inf  # LP가 최적이 아니면 하한 없음
                bb = min(bb, tv)  # dual bound ≤ 현 해(솔버 보고값 정리)
                duals.append(bb)
                tstars.append(tv)
                if tv <= 0.0:  # 위반 후보 — 해를 돌려준다(recheck는 루프)
                    box = box_for(domain, problem)
                    x = np.clip(np.array([v.solution_value() for v in xs], dtype=np.float64), box.lo, box.hi)
                    self.last.update(t_star=min(tstars), dual=min(duals))
                    return BoundResult(L=min(duals), exact=True, x_star=x)
                if st == pywraplp.Solver.FEASIBLE and bb <= self.leaf_eps:
                    return None  # 시간 상한으로 판정 못 함
            self.last.update(t_star=min(tstars), dual=min(duals))
            return BoundResult(L=min(duals), exact=True)
        finally:
            self.last["time_s"] = time.perf_counter() - t0
