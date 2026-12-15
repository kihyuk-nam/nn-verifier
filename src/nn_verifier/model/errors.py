"""Support-matrix exceptions. Moved out of support.py in HANDOFF-17 17-1 to break the import cycle graph → support → ops → base → graph.

Guarantees: support.py re-exports these classes (Unsupported, ForwardOnly), so class identity is unchanged.
Does not guarantee: anything about which op raises them. That is check_support and graph.apply_node.
"""

from __future__ import annotations


class Unsupported(Exception):
    """지원 행렬 밖의 op. prepare()가 잡아 Result(ERROR, reason='unsupported_op')로 바꾼다."""

    def __init__(self, op: str, node: str, detail: str = ""):
        self.op, self.node, self.detail = op, node, detail
        super().__init__(f"unsupported_op: {op} (node {node!r}){' — ' + detail if detail else ''}")


class ForwardOnly(Exception):
    """HANDOFF-14 14-3: 행이 없는 op가 전부 FORWARD_ONLY_OPS인 그래프. run이 잡아 attack-only 모드(attack → recheck → falsified,
    아니면 unknown(reason 'no_abstraction'))로 돈다. op·node·detail = 그래프 순서상 첫 forward-only 노드, ops = 그래프에 든
    forward-only op 이름 전부(graph.order 순, 중복 없음)."""

    def __init__(self, op: str, node: str, detail: str = "", ops: list[str] | None = None):
        self.op, self.node, self.detail = op, node, detail
        self.ops = list(ops) if ops else [op]
        super().__init__(f"forward_only: {self.ops} (first node {node!r}){' — ' + detail if detail else ''}")
