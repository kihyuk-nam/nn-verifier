"""BaB 자료구조: Split(layer, neuron, sign) · Domain(box, splits, L, U, alpha, beta, depth, inter, input_splits).

보장하는 것: Split.layer는 graph.order에서 몇 번째 Relu 노드인지(0부터), neuron은 그 Relu 입력 텐서를 평탄화한 색인,
  sign=+1은 z ≥ 0, −1은 z ≤ 0 (HANDOFF-02 §4.1, DECISIONS). Split은 불변·해시 가능(β dict의 키).
  Domain.box는 조각의 입력 상자(입력 분할 InputBisect가 반분한 것; 활성 분할만 쓰면 뿌리 상자 그대로, HANDOFF-05 §2.1).
  Domain.inter는 조각 자신의 중간 구간(입력 분할 자식에서 prepare를 다시 돌린 것) — None이면 부모/뿌리 것을 쓴다(H5-5 얇은 사본 구조의
  첫 형태; 조회는 abstraction/base.inter_for 한 곳). input_splits는 (축, lo, hi) 이력이고 활성 분할 이력 splits와 공존한다.
  x_best/U_best는 후보점 검사(DECISIONS -69)가 조각에서 본 최선점 — 자식은 물려받아 자기 상자로 투영한다.
  inter_override(순서 8d)는 조각 안에서만 성립하는 재조인 구간의 얇은 사본이고 기준 Inter와 교집합으로만 쓰인다(base.inter_for).
  DomainBatch(순서 10-1)는 조각 K개를 한 번의 배치 하한(CrownAbstraction.bound_batch)에 넘기는 묶음이고 None 원소는 뿌리(상자 =
  problem.input_set, 분할 없음)를 뜻한다(bound(problem, None, inter)와 같은 의미).
보장하지 않는 것: 재조이기의 실행 시점·범위(bab의 retighten 설정이 정함)·조각 상자의 정규화(폭 0 축은 나누지 않음).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from nn_verifier.spec.types import Box


@dataclass(frozen=True)
class Split:
    layer: int
    neuron: int
    sign: int  # +1: z ≥ 0, −1: z ≤ 0


@dataclass
class Domain:
    box: Box
    splits: list[Split] = field(default_factory=list)
    L: float = float("-inf")
    U: float = float("inf")
    alpha: Any = None  # ReLU 입력 텐서 이름 → α 배열(부모에게서 물려받음)
    beta: Any = None  # {Split: β ≥ 0}
    depth: int = 0
    id: int = 0
    inter: Any = None  # Inter | None — 조각 자신의 중간 구간(입력 분할 자식), None이면 부모/뿌리 것(HANDOFF-05 §2.1, H5-5)
    input_splits: list[tuple[int, float, float]] = field(default_factory=list)  # 입력 분할 이력 [(axis, lo, hi)]
    x_best: Any = None  # np.ndarray | None — 이 조각(또는 조상)에서 본 최선점(U 최소, 후보점 검사 -69; 자식은 자기 상자로 투영해 이어받음)
    U_best: float = float("inf")
    # 순서 8d: 조각별 부분 재조이기의 얇은 사본 — 텐서 이름 → (평탄 색인, l, u). 기준(inter 또는 뿌리 Inter) 위에 inter_for가 교집합으로
    # 덧씌운다. 활성 분할 자식은 dict를 얕게 복사해 물려받고(그 위에서 더 조임), 입력 분할 자식은 None(새 Inter를 처음부터 만들므로).
    # 규약: 제자리 수정 금지, 새 dict로 바꿔 끼운다(inter_cache 무효화가 `is` 비교).
    inter_override: dict | None = None
    inter_cache: Any = field(default=None, repr=False, compare=False)  # (기준 Inter, override dict, 덧씌운 Inter) — base.inter_for 전용


@dataclass
class DomainBatch:
    """조각 K개의 배치(순서 10-1, HANDOFF-10 §2.1·사양 batching-10-1 §1). domains[k]가 None이면 뿌리 조각.
    inter_alpha: **H-11 F10-R용 예약** — 조각별 중간 구간 α 자리(조각 k → 중간 α | None). 지금은 필드만 있고 아무 코드도 읽지 않는다."""

    domains: list[Domain | None]
    inter_alpha: list[Any | None] | None = None

    @property
    def K(self) -> int:
        return len(self.domains)
