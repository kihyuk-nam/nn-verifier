"""명세 자료형: Box(입력 상자), Objective(C, d) — m(y) = maxᵢ(Cᵢ·y − dᵢ), Problem.

보장하는 것: Objective의 의미는 05 §2.1대로 "행 중 최댓값"이다 — verified ⇔ ∀x: m(y(x)) > 0,
  위반 항 T ⇔ 모든 행 Cᵢ·y − dᵢ ≤ 0. violated()는 이 논리곱을 그대로 검사한다.
보장하지 않는 것: 명세가 VNN-LIB 원문과 같은지(파서의 몫), float32 출력에서의 경계 판정(atol은 호출자가 정한다).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Callable

import numpy as np

if TYPE_CHECKING:
    from nn_verifier.model.graph import Graph


@dataclass
class Box:
    lo: np.ndarray  # 평탄화된 입력 차원, 폭 0 허용
    hi: np.ndarray

    def __post_init__(self):
        self.lo = np.asarray(self.lo, dtype=np.float64).ravel()
        self.hi = np.asarray(self.hi, dtype=np.float64).ravel()
        if self.lo.shape != self.hi.shape:
            raise ValueError("lo/hi shape mismatch")
        if np.any(self.lo > self.hi):
            raise ValueError("empty box: lo > hi")

    @property
    def center(self) -> np.ndarray:
        return (self.lo + self.hi) / 2

    @property
    def radius(self) -> np.ndarray:
        return (self.hi - self.lo) / 2

    def contains(self, x: np.ndarray, atol: float = 0.0) -> bool:
        x = np.asarray(x).ravel()
        return bool(np.all(x >= self.lo - atol) and np.all(x <= self.hi + atol))

    def subset_of(self, other: "Box") -> bool:
        return bool(np.all(self.lo >= other.lo) and np.all(self.hi <= other.hi))


@dataclass
class Objective:
    C: np.ndarray  # (rows, out_dim)
    d: np.ndarray  # (rows,)
    # m(y) = max_i (C_i·y − d_i).  verified ⇔ ∀x: m(y(x)) > 0 ; 위반 항 T ⇔ 모든 행 ≤ 0  (05 §2.1)

    def __post_init__(self):
        self.C = np.atleast_2d(np.asarray(self.C, dtype=np.float64))
        self.d = np.asarray(self.d, dtype=np.float64).ravel()
        if self.C.shape[0] != self.d.shape[0]:
            raise ValueError("C rows and d length differ")

    @property
    def rows(self) -> int:
        return self.C.shape[0]

    def row_values(self, y) -> np.ndarray:
        """행별 Cᵢ·y − dᵢ. y가 (N, out)이면 (N, rows)."""
        y = np.asarray(y, dtype=np.float64)
        y2 = y.reshape(-1, self.C.shape[1])
        v = y2 @ self.C.T - self.d
        return v[0] if y.size == self.C.shape[1] else v

    def value(self, y) -> float | np.ndarray:
        """m(y) = maxᵢ(Cᵢ·y − dᵢ). y가 배치면 배열."""
        return np.max(self.row_values(y), axis=-1)

    def violated(self, y, atol: float = 0.0) -> bool:
        """위반 항 T(논리곱)가 성립하는가: 모든 행 Cᵢ·y − dᵢ ≤ atol."""
        return bool(np.all(self.row_values(y) <= atol))


@dataclass
class Problem:
    graph: "Graph"
    input_set: Box
    objectives: list[Objective]  # 논리합의 항별 Objective (순서 3에서 정규화)
    id: str = ""
    # 반례 입력 규칙(DECISIONS 제안 -212): "legacy"(기본 = 종전, 입력 상대 허용오차 1e-6) | "strict"(입력 허용오차 0 — result.cex_point·recheck).
    # verify(cex_input=)가 dataclasses.replace로만 바꾼다. 하위 조각은 같은 Problem을 쓰므로 반례 검사 전체에 같은 규칙이 적용된다.
    cex_input: str = "legacy"
    # 반례 추가 검사(HANDOFF-20 20-4, --v2-strict-recheck): None(기본 = 종전) | post_check(x32, y) → bool. result.recheck가 상자·위반 항 검사를
    # 통과한 뒤에만 부르고 False면 반례가 아니다(반례를 줄이기만 함). run_instance가 2.0 명세에서 spec.vnnlib2.StrictEvaluator를 단다.
    # 비교(eq)·repr·refines에 들어가지 않는다.
    post_check: Callable[[np.ndarray, np.ndarray], bool] | None = field(default=None, compare=False, repr=False)

    def refines(self, other: "Problem") -> bool:
        """self가 other의 정제인가: 같은 모델 해시, self 상자 ⊆ other 상자, 목적 동일. (테스트는 순서 5)"""
        if self.graph.hash != other.graph.hash or len(self.objectives) != len(other.objectives):
            return False
        if not self.input_set.subset_of(other.input_set):
            return False
        return all(
            a.C.shape == b.C.shape and np.array_equal(a.C, b.C) and np.array_equal(a.d, b.d) for a, b in zip(self.objectives, other.objectives)
        )
