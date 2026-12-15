"""재사용 산출물과 훅(뼈대): SpecNode · SpecTree · spec_tree(tree) · prune · observed_scores · ConflictStore. 구현은 6단계.

보장하는 것: spec_tree(tree)는 verify()의 트리를 SpecTree로 옮기고 dict로 직렬화한다; 잎의 분할 조건 논리합이 뿌리 조각을 덮는다
  (분할은 z ≥ 0 ∨ z ≤ 0이므로 구성상 참 — test_spec_tree_cover가 표본으로 확인).
보장하지 않는 것: IVAN 재사용(prune·observed_scores·leaves는 시그니처와 최소 동작만), 충돌 절 재사용(ConflictStore는 항상 '포함 아님').
"""

from __future__ import annotations

from dataclasses import dataclass, field

from nn_verifier.bab.domain import Split
from nn_verifier.spec.types import Box


@dataclass
class SpecNode:
    id: int
    box: Box | None
    splits: list[Split]
    L: float | None
    status: str
    children: list[int] = field(default_factory=list)


class SpecTree:
    def __init__(self, nodes: dict[int, SpecNode], root: int, query_id: str = "", model_hash: str = ""):
        self.nodes, self.root, self.query_id, self.model_hash = nodes, root, query_id, model_hash

    def leaves(self) -> list[SpecNode]:
        return [n for n in self.nodes.values() if not n.children]

    def to_dict(self) -> dict:
        return {
            "root": self.root,
            "query_id": self.query_id,
            "model_hash": self.model_hash,
            "nodes": [
                {"id": n.id, "splits": [(s.layer, s.neuron, s.sign) for s in n.splits], "L": n.L, "status": n.status, "children": list(n.children)}
                for n in self.nodes.values()
            ],
        }


def spec_tree(tree: list[dict], query_id: str = "", model_hash: str = "", box: Box | None = None) -> SpecTree:
    """노드의 상자: 입력 분할 조각은 트리 노드에 기록된 자기 상자(HANDOFF-05 §2.1), 나머지는 box(뿌리 상자)."""
    nodes = {
        n["id"]: SpecNode(
            n["id"], Box(*n["box"]) if n.get("box") else box, [Split(*s) for s in n["splits"]], n["L"], n["status"], list(n["children"])
        )
        for n in tree
    }
    return SpecTree(nodes, 0, query_id, model_hash)


def prune(t: SpecTree, theta: float = 0.0) -> SpecTree:
    """IVAN 가지치기 훅(6단계). 지금은 트리를 그대로 돌려준다."""
    return t


def observed_scores(t: SpecTree) -> dict:
    """IVAN 관측 점수 훅(6단계). 지금은 빈 dict."""
    return {}


class ConflictStore:
    """충돌 절 저장소(6단계). 지금은 절을 모으기만 하고 subsumed/implied는 항상 '없음'."""

    def __init__(self):
        self.clauses: list[tuple[str, Box, frozenset[Split]]] = []

    def add(self, problem_id: str, box: Box, splits) -> None:
        self.clauses.append((problem_id, box, frozenset(splits)))

    def subsumed(self, domain) -> bool:
        return False

    def implied(self, domain) -> list[Split]:
        return []

    def inherit(self, problem) -> "ConflictStore":
        return self
