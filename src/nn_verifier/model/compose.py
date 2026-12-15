"""나란히 합성(side-by-side composition, HANDOFF-16-ext 16e-1): 여러 ONNX 망 + 식 출력 → 입력 1개·출력 1개 합성 ONNX.

보장하는 것: 공통 입력 X_c [1, n_in′](float32)에서 망마다 상수 선택 행렬 MatMul(0/1, 열마다 1이 하나라 float32에서도 값 그대로) +
  Reshape로 그 망의 선언 입력을 만들고, 망 노드·텐서 이름에 `<망>__` 접두를 붙여 원 그래프를 그대로 잇는다. 출력은 망 출력(Flatten)
  → 식 출력([1,1], Gemm·Add·Mul 표준 op) 순서로 Concat(axis 1)한 Y_c [1, n_out′] 하나. 표준 op만 쓰므로 onnxruntime recheck가
  원 망 의미 그대로 성립한다(test_compose_two_nets_forward로 대조). opset은 max(13, 망 opset)이고, 망 opset < 13이면
  의미가 opset 사이에 같은 op 목록(_OPSET_SAFE) 밖이면 UnsupportedSpec.
보장하지 않는 것: 범용 곱 그래프(product graph) 생성 — 망끼리 은닉층을 공유·비교하는 구성은 없다(개발 규칙 §7). 하위 그래프
  (If·Loop)를 가진 망, 출력이 2개 이상인 망은 거부한다.

Basis
  Literature: none (project design, HANDOFF-16-ext 16e-1 / EXPERIMENTS #16e-0).
  Our variant: side-by-side composition. A constant 0/1 selection MatMul feeds each network from the common input.
  Reference code: none.
  History: HANDOFF-16-ext 16e-1.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from nn_verifier.spec.vnnlib import UnsupportedSpec

# opset 8~12 → 13으로 올려도 의미가 같은 op(이 저장소 2.0 벤치마크의 망 op: Sub·Flatten·MatMul·Add·Relu·Gemm)
_OPSET_SAFE = {
    "Sub",
    "Add",
    "Mul",
    "Div",
    "Neg",
    "Flatten",
    "MatMul",
    "Gemm",
    "Relu",
    "Sigmoid",
    "Tanh",
    "Identity",
    "Constant",
    "Reshape",
    "Concat",
    "Transpose",
}
COMPOSE_OPSET = 13


@dataclass
class NetPart:
    """합성에 넣을 망 하나. sel[j] = 망 입력 평탄 좌표 j가 읽을 X_c 좌표."""

    name: str
    model: onnx.ModelProto
    sel: list[int]
    in_shape: list[int]
    out_size: int


@dataclass
class ExprNode:
    """식 트리. kind ∈ lin(w_x: X_c 계수, w_y: 망 출력 연결 계수, c) · scale(k, a) · add(args) · mul(args)."""

    kind: str
    k: float = 0.0
    args: list["ExprNode"] = field(default_factory=list)
    w_x: dict[int, float] = field(default_factory=dict)
    w_y: dict[int, float] = field(default_factory=dict)
    c: float = 0.0


def _rename_net(net: NetPart, nodes: list, inits: list, x_c: str, opset: int) -> str:
    """망 노드를 접두어로 옮겨 nodes·inits에 덧붙이고, Flatten한 출력 텐서 이름을 돌려준다."""
    g = net.model.graph
    p = f"{net.name}__"
    init_names = {t.name for t in g.initializer}
    real = [i for i in g.input if i.name not in init_names]
    if len(real) != 1:
        raise UnsupportedSpec(f"net {net.name}: exactly one variable input expected, got {[i.name for i in real]}")
    if len(g.output) != 1:
        raise UnsupportedSpec(f"net {net.name}: exactly one output expected, got {len(g.output)}")
    if opset < COMPOSE_OPSET:
        bad = sorted({n.op_type for n in g.node if n.op_type not in _OPSET_SAFE})
        if bad:
            raise UnsupportedSpec(f"net {net.name}: opset {opset} ops {bad} not known to be opset-13 compatible")
    n_in = int(np.prod(net.in_shape))
    S = np.zeros((max(net.sel) + 1 if net.sel else 0, n_in), np.float32)
    for j, i in enumerate(net.sel):
        S[i, j] = 1.0
    inits.append(numpy_helper.from_array(S, p + "_sel"))  # 행 수는 compose()가 n_in′로 맞춘다(아래)
    inits.append(numpy_helper.from_array(np.array(net.in_shape, np.int64), p + "_shape"))
    nodes.append(helper.make_node("MatMul", [x_c, p + "_sel"], [p + "_selected"], name=p + "_select"))
    nodes.append(helper.make_node("Reshape", [p + "_selected", p + "_shape"], [p + real[0].name], name=p + "_reshape"))
    for t in g.initializer:
        t2 = onnx.TensorProto()
        t2.CopyFrom(t)
        t2.name = p + t.name
        inits.append(t2)
    for n in g.node:
        if any(a.type in (onnx.AttributeProto.GRAPH, onnx.AttributeProto.GRAPHS) for a in n.attribute):
            raise UnsupportedSpec(f"net {net.name}: node {n.name} has a subgraph")
        n2 = onnx.NodeProto()
        n2.CopyFrom(n)
        n2.ClearField("input")
        n2.ClearField("output")
        n2.input.extend([p + i if i else "" for i in n.input])
        n2.output.extend([p + o if o else "" for o in n.output])
        n2.name = p + (n.name or f"node{len(nodes)}")
        nodes.append(n2)
    out = p + g.output[0].name
    nodes.append(helper.make_node("Flatten", [out], [p + "_flat"], axis=1, name=p + "_flatten"))
    return p + "_flat"


def compose(nets: list[NetPart], n_in: int, exprs: list[ExprNode]) -> onnx.ModelProto:
    """합성 ONNX. 입력 X_c [1, n_in], 출력 Y_c [1, Σ out_size + len(exprs)]."""
    nodes: list = []
    inits: list = []
    x_c = "X_c"
    opset = max([COMPOSE_OPSET] + [next((o.version for o in n.model.opset_import if o.domain in ("", "ai.onnx")), 0) for n in nets])
    flats = []
    for net in nets:
        net_opset = next((o.version for o in net.model.opset_import if o.domain in ("", "ai.onnx")), 0)
        k0 = len(inits)
        flats.append(_rename_net(net, nodes, inits, x_c, net_opset))
        S = numpy_helper.to_array(inits[k0])  # 선택 행렬 행 수를 n_in으로
        full = np.zeros((n_in, S.shape[1]), np.float32)
        full[: S.shape[0]] = S
        inits[k0] = numpy_helper.from_array(full, inits[k0].name)
    n_y = sum(n.out_size for n in nets)
    cnt = [0]
    v_name: list[str] = []

    def fresh(s: str) -> str:
        cnt[0] += 1
        return f"expr__{s}{cnt[0]}"

    def v_tensor() -> str:  # [X_c ; 망 출력들] — 식이 Y를 읽을 때만 만든다
        if not v_name:
            nodes.append(helper.make_node("Concat", [x_c] + flats, ["expr__V"], axis=1, name="expr__concat_V"))
            v_name.append("expr__V")
        return v_name[0]

    def const(val: float) -> str:
        nm = fresh("c")
        inits.append(numpy_helper.from_array(np.array([val], np.float32), nm))
        return nm

    def emit(e: ExprNode) -> str:
        if e.kind == "lin":
            if e.w_y:
                src, width = v_tensor(), n_in + n_y
                off = n_in
            else:
                src, width, off = x_c, n_in, 0
            W = np.zeros((width, 1), np.float32)
            for i, a in e.w_x.items():
                W[i, 0] += a
            for j, a in e.w_y.items():
                W[off + j, 0] += a
            wn, out = fresh("W"), fresh("lin")
            inits.append(numpy_helper.from_array(W, wn))
            nodes.append(helper.make_node("Gemm", [src, wn, const(e.c)], [out], name=out))
            return out
        if e.kind == "scale":
            a = emit(e.args[0])
            out = fresh("scale")
            nodes.append(helper.make_node("Mul", [a, const(e.k)], [out], name=out))
            return out
        if e.kind in ("add", "mul"):
            op = "Add" if e.kind == "add" else "Mul"
            cur = emit(e.args[0])
            for a in e.args[1:]:
                b = emit(a)
                out = fresh(e.kind)
                nodes.append(helper.make_node(op, [cur, b], [out], name=out))
                cur = out
            return cur
        raise ValueError(f"unknown expr kind {e.kind}")

    outs = flats + [emit(e) for e in exprs]
    n_out = n_y + len(exprs)
    if len(outs) == 1:
        nodes.append(helper.make_node("Identity", outs, ["Y_c"], name="out_identity"))
    else:
        nodes.append(helper.make_node("Concat", outs, ["Y_c"], axis=1, name="out_concat"))
    graph = helper.make_graph(
        nodes,
        "composite",
        [helper.make_tensor_value_info(x_c, TensorProto.FLOAT, [1, n_in])],
        [helper.make_tensor_value_info("Y_c", TensorProto.FLOAT, [1, n_out])],
        initializer=inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)], producer_name="nn_verifier.compose")
    model.ir_version = 8
    onnx.checker.check_model(model)
    return model
