"""잎 정확 판정 공통부(순서 9d): 적용 조건(조각 구간의 불안정 ReLU 수), 그래프 → 백엔드 식 변환(encode), 지원 연산 LEAF_OPS.

보장하는 것: encode는 조각 = {x ∈ box_for(domain) : 분할 조건(Split 부호)} 위에서 Graph의 순전파(float32 가중치 값 그대로를 실수로 본
  모델)를 백엔드 식으로 옮긴다 — 선형 op의 계수는 float32 가중치를 float64로 옮긴 값(정확히 같은 수), ReLU는 조각 구간이 l ≥ 0이면
  항등, u ≤ 0이면 0, 그 밖은 백엔드의 정확한 ReLU 표현(Z3 If · MILP 빅M). 분할 조건은 부등식으로 넣는다.
보장하지 않는 것: 중간 구간(Inter, float32 + 여유)의 건전성 — 안정 뉴런 분류와 빅M 값은 그 구간을 믿는다(추상화와 같은 전제);
  onnxruntime의 float32 실행과의 일치(반례는 recheck로만 확정); LEAF_OPS 밖 연산(Conv·Pool·Pad 등은 applicable = False).
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from nn_verifier.abstraction.base import BoundResult, Inter, box_for, inter_for, relu_inputs
from nn_verifier.model.support import LEAF_OPS
from nn_verifier.spec.types import Problem

# 불안정 수 구간(stats.leaf.unstable_hist 키): "0", "1-5", "6-10", "11-20", "21-40", "41-80", "81-160", ">160"
HIST_EDGES = (0, 5, 10, 20, 40, 80, 160)


def hist_key(n: int) -> str:
    if n <= 0:
        return "0"
    lo = 1
    for hi in HIST_EDGES[1:]:
        if n <= hi:
            return f"{lo}-{hi}"
        lo = hi + 1
    return f">{HIST_EDGES[-1]}"


class LeafUnavailable(RuntimeError):
    """요청한 잎 백엔드를 쓸 수 없음(gurobipy 없음, ortools가 솔버를 만들지 못함 등)."""


def graph_ok(graph) -> bool:
    """모든 노드가 LEAF_OPS이고 모양이 추론돼 있으며 Add2 두 입력·Affine 입출력 모양이 같은가(브로드캐스트로 커지는 경우 제외)."""
    for n in graph.order:
        node = graph.nodes[n]
        if node.op not in LEAF_OPS or n not in graph.shapes:
            return False
        if node.op == "Add2" and graph.shapes[node.inputs[0]] != graph.shapes[node.inputs[1]]:
            return False
        if node.op == "Affine" and graph.shapes[node.inputs[0]] != graph.shapes[n]:
            return False
    return True


def affine_terms(node, graph) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """선형 op(Gemm·MatMul·Affine) → 출력 원소(평탄)마다 (입력 평탄 색인, 계수, 상수). 계수·상수는 float32 값을 float64로 옮긴 것(같은 수).
    Gemm·MatMul은 마지막 축에 W (out, in)를 곱한다(앞 축은 위치마다 반복), Affine은 원소별 scale·shift(입력 모양으로 브로드캐스트)."""
    p = node.params
    in_shape = tuple(graph.shapes[node.inputs[0]])
    out: list[tuple[np.ndarray, np.ndarray, float]] = []
    if node.op in ("Gemm", "MatMul"):
        W = np.asarray(p["W"], dtype=np.float64)
        b = np.asarray(p["b"], dtype=np.float64).ravel()
        n_in = W.shape[1]
        if in_shape[-1] != n_in:
            raise ValueError(f"{node.op} input last axis {in_shape[-1]} != W in {n_in}")
        P = int(np.prod(in_shape[:-1], dtype=np.int64))
        rows = []
        for j in range(W.shape[0]):
            nz = np.flatnonzero(W[j])
            rows.append((nz, W[j, nz]))
        for pos in range(P):
            for j, (nz, cf) in enumerate(rows):
                out.append((pos * n_in + nz, cf, float(b[j])))
        return out
    if node.op == "Affine":
        sc = np.broadcast_to(np.asarray(p["scale"], dtype=np.float64), in_shape).ravel()
        sh = np.broadcast_to(np.asarray(p["shift"], dtype=np.float64), in_shape).ravel()
        for e in range(sc.size):
            if sc[e] == 0.0:
                out.append((np.zeros(0, np.int64), np.zeros(0), float(sh[e])))
            else:
                out.append((np.array([e]), sc[e : e + 1], float(sh[e])))
        return out
    raise ValueError(f"not an affine op: {node.op}")


class Backend(Protocol):
    def inputs(self, lo: np.ndarray, hi: np.ndarray) -> list: ...
    def affine(self, src: list, cols: np.ndarray, coefs: np.ndarray, const: float) -> Any: ...
    def relu(self, z: Any, l: float, u: float, sign: int | None) -> Any: ...
    def add(self, a: Any, b: Any) -> Any: ...


def encode(problem: Problem, domain, piece: Inter, be: Backend) -> tuple[list, list]:
    """조각을 백엔드 be에 옮긴다 → (입력 식 목록, 출력 식 목록(평탄)). piece = apply_splits(inter_for(domain, inter), g, splits)."""
    g = problem.graph
    box = box_for(domain, problem)
    sign = {(s.layer, s.neuron): int(s.sign) for s in (getattr(domain, "splits", None) or [])}
    vals: dict[str, list] = {g.input_name: be.inputs(box.lo, box.hi)}
    k = 0
    for n in g.order:
        node = g.nodes[n]
        if node.op == "Relu":
            t = node.inputs[0]
            l, u = (np.asarray(a, dtype=np.float64).ravel() for a in piece.bounds[t])
            src = vals[t]
            vals[n] = [be.relu(src[j], float(l[j]), float(u[j]), sign.get((k, j))) for j in range(len(src))]
            k += 1
        elif node.op in ("Flatten", "Reshape"):
            vals[n] = vals[node.inputs[0]]  # 배치 1, 행 우선 — 평탄 순서 그대로
        elif node.op == "Add2":
            a, b = vals[node.inputs[0]], vals[node.inputs[1]]
            vals[n] = [be.add(x, y) for x, y in zip(a, b)]
        else:
            src = vals[node.inputs[0]]
            vals[n] = [be.affine(src, cols, cf, c) for cols, cf, c in affine_terms(node, g)]
    return vals[g.input_name], vals[g.output_name]


class LeafBase:
    """잎 판정의 공통 틀: bind(problem, inter)로 뿌리 문제·중간 구간을 받고, applicable(domain, br)는 조각 구간의 불안정 ReLU 수
    (원뿔 안·밖 모두) ≤ max_unstable인지 본다(그래프에 LEAF_OPS 밖 연산이 있으면 False). bound는 하위 클래스."""

    name = "leaf"

    def __init__(self, max_unstable: int = 40, time_s: float | None = None, leaf_eps: float = 1e-6):
        self.max_unstable, self.leaf_eps = int(max_unstable), float(leaf_eps)
        self.time_s = None if time_s is None else float(time_s)
        self._problem: Problem | None = None
        self._inter: Inter | None = None
        self._ops_ok: bool | None = None
        self.last_unstable: int | None = None
        self.last: dict = {}

    def bind(self, problem: Problem, inter: Inter) -> None:
        self._problem, self._inter = problem, inter
        self._ops_ok = graph_ok(problem.graph)

    def config(self) -> dict:
        return {"name": self.name, "max_unstable": self.max_unstable, "time_s": self.time_s, "leaf_eps": self.leaf_eps}

    def piece(self, domain, inter: Inter | None = None) -> Inter:
        from nn_verifier.abstraction.crown import apply_splits

        base = inter_for(domain, inter if inter is not None else self._inter)
        return apply_splits(base, self._problem.graph, getattr(domain, "splits", None) or [])

    def unstable(self, piece: Inter) -> int:
        n = 0
        for t in relu_inputs(self._problem.graph):
            l, u = piece.bounds[t]
            n += int(((l < 0) & (u > 0)).sum())
        return n

    def applicable(self, domain, br: BoundResult | None = None) -> bool:
        if self._problem is None:
            raise RuntimeError(f"{type(self).__name__}.bind(problem, inter) must be called before applicable()")
        self.last_unstable = None
        if not self._ops_ok:
            return False
        self.last_unstable = self.unstable(self.piece(domain))
        return self.last_unstable <= self.max_unstable

    def _ensure(self, problem: Problem, inter: Inter | None) -> None:
        if self._problem is None or self._problem.graph is not problem.graph:
            self.bind(problem, inter)

    def bound(self, problem: Problem, domain, inter: Inter | None, time_s: float | None = None) -> BoundResult | None:
        raise NotImplementedError
