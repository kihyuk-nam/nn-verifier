"""잎 정확 판정(순서 9d): Z3Leaf(SMT) · MilpLeaf(MILP, OR-Tools) · make_leaf(문자열 → 객체).

보장하는 것: 잎이 낸 증명은 L > leaf_eps일 때만, 반례는 recheck를 통과할 때만 쓰인다(bab 루프가 강제). 지원 연산은 LEAF_OPS뿐이다.
보장하지 않는 것: 시간(불안정 수에 지수적) — 적용 조건 max_unstable·시간 상한 time_s로만 막는다.
"""

from __future__ import annotations

from nn_verifier.leaf.common import LeafBase, LeafUnavailable
from nn_verifier.leaf.milp_leaf import MilpLeaf
from nn_verifier.leaf.z3_leaf import Z3Leaf
from nn_verifier.model.support import LEAF_OPS

LEAF_NAMES = ("none", "z3", "milp")


def make_leaf(
    name: str | None, max_unstable: int = 40, time_s: float | None = None, backend: str = "highs", leaf_eps: float = 1e-6
) -> LeafBase | None:
    """'none'·None → None, 'z3' → Z3Leaf, 'milp' → MilpLeaf(backend). backend는 milp에서만 쓴다."""
    if name is None or name == "none":
        return None
    if name == "z3":
        return Z3Leaf(max_unstable=max_unstable, time_s=time_s, leaf_eps=leaf_eps)
    if name == "milp":
        return MilpLeaf(backend=backend, max_unstable=max_unstable, time_s=time_s, leaf_eps=leaf_eps)
    raise ValueError(f"leaf must be one of {LEAF_NAMES}, got {name!r}")


__all__ = ["LEAF_NAMES", "LEAF_OPS", "LeafBase", "LeafUnavailable", "MilpLeaf", "Z3Leaf", "make_leaf"]
