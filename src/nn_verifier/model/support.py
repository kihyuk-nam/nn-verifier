"""지원 행렬 SUPPORT[(abstraction, op)]와 check_support().

보장하는 것: SUPPORT에 True로 적힌 op만 통과시키고, 그 외 op(행이 없는 op 포함)는 Unsupported 예외로 알린다. 단 HANDOFF-14 14-3:
  행이 없는 op가 모두 FORWARD_ONLY_OPS(Sign·Softmax·Upsample, H-18 18-1′ Pow·Resize — forward 평가만 있고 완화 없음; MaxPool은 18-2부터 재작성 op)이면
  ForwardOnly 예외로 알린다
  (그래프에 FORWARD_ONLY도 아니고 행도 없는 op가 하나라도 있으면 Unsupported가 이긴다 — attack-only를 지원 밖 망에 주장하지 않음).
  FORWARD_ONLY_OPS는 SUPPORT에 행이 없다 — 그 망에서 verified는 나올 수 없다(개발 규칙 §2-1, §7 H-14 해석).
보장하지 않는 것: 표가 실제 구현과 맞는지는 이 모듈이 아니라 tests/test_support_matrix.py가 검사한다. 잎(z3·milp) 행은 선형 op + Relu만(H-18 18-1: + LeakyRelu — 펼친 노드가 Relu·Affine·Add2)
  (Sigmoid 행 없음 — 정확 판정 불가 op; ConvTranspose 행 없음 — Conv와 같이 잎 계수 변환 미구현). ForwardOnly를 받은 쪽이 실제로
  attack-only로 도는지(검증 경로를 부르지 않는지)는 run·prepare의 몫.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

__all__ = [
    "Unsupported",
    "ForwardOnly",
    "ABSTRACTIONS",
    "LEAVES",
    "SUPPORTED_OPS",
    "PARTIAL_OPS",
    "FORWARD_ONLY_OPS",
    "LEAF_OPS",
    "SUPPORT",
    "check_support",
]

if TYPE_CHECKING:
    from nn_verifier.model.graph import Graph


from nn_verifier.model.errors import ForwardOnly, Unsupported  # 17-1: 예외 클래스는 errors.py(순환 import 해소), 여기서 재수출
from nn_verifier.abstraction.ops.catalog import REGISTRY  # 17-1 R1: 연산 핸들러 등록 — 아래 표는 등록 정보에서 만든다

ABSTRACTIONS = ("ibp", "crown", "zono")
LEAVES = ("z3", "milp")

# graph.py가 만드는 정규화된 op 이름. Affine = 상수 피연산자 Sub/Div/Mul/Add, Add2 = 두 변수 입력 Add(잔차).
# F1-A: 순수 선택/재배치(Slice·Gather 상수 색인·Transpose)와 모양 op(Squeeze·Unsqueeze) — 잎(LEAF_OPS)에는 넣지 않는다.
# F1-B: Concat(변수 입력만, axis ≥ 1), MatMulLeft(상수 2-D W @ 변수 x, x rank ≥ 3). BatchNormalization(추론 모드)은 앞 Conv/Gemm/MatMul에
# 접히거나 Affine으로, Shape(변수)는 상수로, Cast(float 계열)는 별칭으로 적재되어 노드 이름이 따로 없다.
# HANDOFF-14 14-1: Sigmoid(비선형 활성 — IBP σ(l)·σ(u), CROWN 접선·현 완화, zono DeepZ). ONNX Tanh는 적재에서
# Affine(×2) ∘ Sigmoid ∘ Affine(×2, −1)로 바뀌어(tanh(x) = 2σ(2x) − 1) 노드 이름이 따로 없다. 잎(LEAF_OPS)에는 넣지 않는다 —
# z3·milp를 켜고 Sigmoid 망을 주면 prepare가 시작 전에 Result(ERROR, unsupported_op).
# HANDOFF-14 14-2: ConvTranspose(2-D, group 1, dilation 1, pads·output_padding — 선형 op; 뒤 BN은 적재에서 W[:, c]에 접힘).
# 잎(LEAF_OPS)에는 넣지 않는다(Conv와 같음) — z3·milp를 켜고 ConvTranspose 망을 주면 Result(ERROR, unsupported_op).
# 17-1 R1: every op of the table is registered (ops/*.py, catalog order). _ORDER fixes the table order;
# SUPPORTED_OPS = the registered ops with all three engines, in that order.
# HANDOFF-18 18-1: LeakyRelu = rewrite op (OpSpec kind "rewrite"): load_graph → model.lower.lower expands it into
# Relu · Affine · Affine · Add2 (a·z + (1 − a)·ReLU(z)), so the abstraction sees only registered rule ops. Its row is True because
# every rewritten node has the row. check_support rejects a rewrite node that was NOT expanded (graph loaded with lower=False).
# HANDOFF-18 18-2: MaxPool = rewrite op (running max r <- r + ReLU(x - r) over kernel offsets: Slice · Affine · Add2 · Relu · Pad · Add2,
# ops/maxpool.py). Leaf row False: Slice and Pad have no leaf row, so a leaf run on a lowered MaxPool graph is Unsupported (Slice).
_ORDER = (
    "Gemm",
    "MatMul",
    "Conv",
    "Relu",
    "Flatten",
    "Reshape",
    "Affine",
    "Add2",
    "AveragePool",
    "GlobalAveragePool",
    "Pad",
    "Slice",
    "Gather",
    "Transpose",
    "Squeeze",
    "Unsqueeze",
    "Concat",
    "MatMulLeft",
    "Sigmoid",
    "ConvTranspose",
    "LeakyRelu",
    "MaxPool",
)
_full = [n for n, sp in REGISTRY.items() if sp.kind != "forward_only" and set(sp.engines) == set(ABSTRACTIONS)]
assert set(_full) <= set(_ORDER), (_full, _ORDER)
SUPPORTED_OPS = tuple(n for n in _ORDER if n in REGISTRY and set(REGISTRY[n].engines) == set(ABSTRACTIONS))
assert len(SUPPORTED_OPS) == len(_ORDER), ("17-1 R1: an op of the table is not registered", SUPPORTED_OPS)

# HANDOFF-14 14-3: forward 평가(graph.run)만 있는 op — SUPPORTED_OPS·SUPPORT에 넣지 않는다(완화 없음 → verified 불가).
# Sign = torch.sign + straight-through estimator(backward 항등), Softmax(axis), Upsample(nearest, 정수 scales).
# 17-1 R1: from the registry (OpSpec.kind == "forward_only"), catalog order Sign·Softmax·Upsample (MaxPool was forward-only from
# 14-3 until 18-1 and is a rewrite op since 18-2 — see _ORDER).
# HANDOFF-18 18-1′: + Pow(variable base, constant exponent) · Resize(nearest·asymmetric·floor, integer scales) —
# collins_aerospace_benchmark attack-only (relaxations planned in 18-3). LeakyRelu was forward-only in 18-1′ and is a rewrite op since
# 18-1 (see _ORDER). The literal below is a guard (an op added or dropped by accident stops the import), not an op branch.
FORWARD_ONLY_OPS = tuple(n for n, sp in REGISTRY.items() if sp.kind == "forward_only")
assert set(FORWARD_ONLY_OPS) == {"Sign", "Softmax", "Upsample", "Pow", "Resize"}, (
    "17-1 R1 · 18-1′ · 18-1 · 18-2: forward-only ops changed",
    FORWARD_ONLY_OPS,
)

SUPPORT: dict[tuple[str, str], bool] = {(e, op): True for e in ABSTRACTIONS for op in SUPPORTED_OPS}
# HANDOFF-16-ext 16e-3: Mul2 = 두 변수 입력 원소별 곱(같은 모양) — IBP 구간 곱(네 꼭짓점 min/max), CROWN McCormick 고정 평면(H16e-3).
# ibp·crown만(zono·잎 행 없음 → False; SUPPORTED_OPS에는 넣지 않는다 — 그 표는 ABSTRACTIONS 전부의 공통 op). ONNX Sub(var,var)는 적재에서
# Add2(x, Affine(−1)·y), Neg는 Affine(−1), ReduceSum(rank 2, 마지막 축, keepdims 1)은 Gemm(W = 1행)으로 바뀌어 노드 이름이 따로 없다.
PARTIAL_OPS: dict[str, tuple[str, ...]] = {s.name: s.engines for s in REGISTRY.values() if 0 < len(s.engines) < len(ABSTRACTIONS)}
SUPPORT.update({(e, op): True for op, es in PARTIAL_OPS.items() for e in es})
# 잎(z3·milp, 순서 9d): 구현한 선형 op(정확 계수로 옮길 수 있는 것)와 Relu만. Conv·AveragePool·GlobalAveragePool·Pad는 행이 없다(False) —
# leaf를 켜고 그런 망을 주면 prepare가 시작 전에 Result(ERROR, unsupported_op). Add2·Affine은 입출력 모양이 같을 때만(leaf.common.graph_ok).
# 17-1 R1: built from the registry (OpSpec.leaf) in _ORDER order. The set is the pre-R1 literal (Gemm, MatMul, Affine, Add2, Relu,
# Flatten, Reshape); nothing depends on the tuple order. HANDOFF-18 18-1: + LeakyRelu (its rewritten nodes Relu · Affine · Add2 are leaf ops).
LEAF_OPS = tuple(n for n in _ORDER if REGISTRY[n].leaf)
assert set(LEAF_OPS) == {"Gemm", "MatMul", "Affine", "Add2", "Relu", "Flatten", "Reshape", "LeakyRelu"}, (
    "17-1 R1 · 18-1: leaf ops changed",
    LEAF_OPS,
)
assert all(sp.name in LEAF_OPS for sp in REGISTRY.values() if sp.leaf), "17-1 R1: a registered leaf op is outside _ORDER"
SUPPORT.update({(e, op): True for e in LEAVES for op in LEAF_OPS})


def _name(x: Any) -> str:
    return x if isinstance(x, str) else getattr(x, "name")


def check_support(graph: "Graph", abstraction_name: Any, leaf_name: Any | None = None) -> None:
    """graph의 모든 노드가 (abstraction, op)와 (leaf, op) 행에서 True인지 검사. 위반 시 Unsupported.

    IBP는 모든 추상화의 중간 구간 생산자이므로 항상 함께 검사한다.
    HANDOFF-14 14-3: 행이 없는 노드의 op가 FORWARD_ONLY_OPS면 기록하고 계속, 아니면 곧바로 Unsupported(순서와 무관하게 Unsupported가
    ForwardOnly보다 우선). 끝까지 Unsupported가 없고 forward-only 노드가 있었으면 ForwardOnly. 잎(leaf)을 켜도 같은 규칙 — 나머지 op가
    잎 행까지 모두 통과할 때만 ForwardOnly(잎 행이 없는 Conv 등이 있으면 Unsupported).
    HANDOFF-18 18-1: 재작성 op(OpSpec kind "rewrite")가 펼쳐지지 않은 채 남아 있으면(load_graph(lower=False)) Unsupported — 완화 규칙은
    펼친 노드에만 있으므로 원 그래프를 추상화에 넘기면 안 된다(op 이름 분기 아님, kind 검사).
    """
    names = ["ibp", _name(abstraction_name)]
    if leaf_name is not None:
        names.append(_name(leaf_name))
    first: tuple[str, str, str] | None = None
    ops: list[str] = []
    for nname in graph.order:
        node = graph.nodes[nname]
        spec = REGISTRY.get(node.op)
        if spec is not None and spec.kind == "rewrite":
            raise Unsupported(node.op, node.params.get("onnx_name", nname), "rewrite op not lowered (load_graph(lower=True) / model.lower.lower)")
        for e in names:
            if not SUPPORT.get((e, node.op), False):
                if node.op in FORWARD_ONLY_OPS:
                    if first is None:
                        first = (node.op, node.params.get("onnx_name", nname), f"forward-only op (no abstraction row for ({e!r}, {node.op!r}))")
                    if node.op not in ops:
                        ops.append(node.op)
                    break
                raise Unsupported(node.op, node.params.get("onnx_name", nname), node.params.get("detail", f"no SUPPORT row for ({e!r}, {node.op!r})"))
    if first is not None:
        raise ForwardOnly(*first, ops=ops)
