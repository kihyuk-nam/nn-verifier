"""테스트용 소형 ONNX 생성·onnxruntime 실행 도우미."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def make_model(nodes, inits: dict[str, np.ndarray], in_shape, out_name="y", opset=13, in_name="x") -> onnx.ModelProto:
    g = helper.make_graph(
        nodes,
        "t",
        [helper.make_tensor_value_info(in_name, TensorProto.FLOAT, list(in_shape))],
        [helper.make_tensor_value_info(out_name, TensorProto.FLOAT, None)],
        [numpy_helper.from_array(np.asarray(v, np.float32), k) for k, v in inits.items()],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 7  # 출력 모양을 적지 않으므로 onnx.checker는 거부한다 — 검증은 onnxruntime 세션 생성이 맡는다
    return m


def save(model: onnx.ModelProto, path: Path) -> Path:
    onnx.save(model, path)
    return path


def ort_run(path, x: np.ndarray) -> np.ndarray:
    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    return sess.run(None, {inp.name: x.astype(np.float32)})[0]


def const_node(name: str, value) -> onnx.NodeProto:
    arr = np.asarray(value)
    return helper.make_node("Constant", [], [name], value=numpy_helper.from_array(arr, name + "_v"))


def coverage_net(opset: int, seed: int = 0, relu: bool = True) -> onnx.ModelProto:
    """SUPPORTED_OPS 전부(14-2 뒤 20종)를 포함하는 DAG(잔차 Add 2곳, 비대칭 Pad·Conv pad, pad 있는 AvgPool, Identity·Dropout·Constant;
    순서 9-C F1 가지: c2 → Transpose → Slice → Squeeze → MatMulLeft(W @ x) → Gather(중복 색인) → Unsqueeze → Concat(자기 자신) → Reshape → Gemm;
    HANDOFF-14 14-1: F1 가지 MatMulLeft 뒤 Sigmoid, Gemm(H2) 앞 Tanh(적재 뒤 Affine·Sigmoid·Affine) — 새 가중치 없음(난수 순서 불변);
    HANDOFF-14 14-2: Conv(c) 뒤·Relu 앞 ConvTranspose(4→4, k 3, stride 2, 비대칭 pads (t,l,b,r) = (1,2,2,1) — 모양 [1,4,2,2] 유지;
    가중치 WT·bT는 inits 끝에 뽑아 앞 가중치 값 불변)).
    입력 [1,3,8,8] → 출력 [1,3]. relu=False면 Relu·Sigmoid·Tanh 자리에 Identity(순수 선형 망 — 되밀기 전치 규칙의 정확성 검사용)."""
    act = "Relu" if relu else "Identity"
    sig, tanh = ("Sigmoid", "Tanh") if relu else ("Identity", "Identity")
    r = np.random.default_rng(seed)
    w = lambda *s: r.normal(0, 0.5, s).astype(np.float32)
    inits = {
        "mean": w(1, 3, 1, 1),
        "std": np.abs(w(1, 3, 1, 1)) + 0.5,
        "WA": w(4, 3, 3, 3),
        "bA": w(4),
        "WB": w(4, 3, 1, 1),
        "bB": w(4),
        "WC": w(4, 4, 3, 3),
        "bC": w(4),
        "M": w(16, 4),
        "mb": w(4),
        "G": w(4, 3),
        "gb": w(3),
        "two": np.float32(2.0),
        "WL": w(3, 2),
        "H2": w(4, 18),
        "h2b": w(4),
        "WT": w(4, 4, 3, 3),
        "bT": w(4),
    }  # 14-2: ConvTranspose(끝에 뽑음)
    pad_hw = [0, 0, 0, 1, 0, 0, 1, 0]  # H 앞 0·뒤 1, W 앞 1·뒤 0  (N,C,H,W begin / end)
    nodes = [
        helper.make_node("Sub", ["x", "mean"], ["n0"]),
        helper.make_node("Div", ["n0", "std"], ["n"]),
        helper.make_node("Conv", ["n", "WA", "bA"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Conv", ["n", "WB", "bB"], ["b"], kernel_shape=[1, 1]),
        helper.make_node("Add", ["a", "b"], ["s"]),
        helper.make_node(act, ["s"], ["r"]),
    ]
    if opset < 11:
        nodes.append(helper.make_node("Pad", ["r"], ["p"], mode="constant", pads=pad_hw, value=0.0))
    else:
        nodes += [const_node("padv", np.array(pad_hw, np.int64)), helper.make_node("Pad", ["r", "padv"], ["p"])]
    nodes += [
        helper.make_node("AveragePool", ["p"], ["q"], kernel_shape=[2, 2], strides=[2, 2], pads=[1, 1, 0, 0]),
        helper.make_node("Identity", ["q"], ["q2"]),
        helper.make_node("Conv", ["q2", "WC", "bC"], ["c"], kernel_shape=[3, 3], strides=[2, 2], pads=[0, 0, 1, 1]),
        # 14-2: [1,4,2,2] → 전체 (2−1)·2 + 3 = 5 → 자르기 H 1:3·W 2:4 → [1,4,2,2]
        helper.make_node("ConvTranspose", ["c", "WT", "bT"], ["ct"], kernel_shape=[3, 3], strides=[2, 2], pads=[1, 2, 2, 1]),
        helper.make_node(act, ["ct"], ["c2"]),
        helper.make_node("GlobalAveragePool", ["c2"], ["g"]),
        helper.make_node("Flatten", ["g"], ["gf"], axis=1),
        const_node("shp", np.array([1, -1], np.int64)),
        helper.make_node("Reshape", ["c2", "shp"], ["cr"]),
        helper.make_node("MatMul", ["cr", "M"], ["mm"]),
        helper.make_node("Add", ["mm", "mb"], ["m"]),
        helper.make_node("Add", ["gf", "m"], ["t0"]),
        # F1 가지(순서 9-C): c2 [1,4,2,2] → tr [1,2,2,4] → sl [1,1,2,4] → sq [1,2,4] → ml = WL(3,2) @ sq [1,3,4] → ga [1,3,3] → un [1,1,3,3]
        #   → cc = Concat(un, un, axis 1) [1,2,3,3] → cr2 [1,18] → h2 [1,4] → t = t0 + h2
        helper.make_node("Transpose", ["c2"], ["tr"], perm=[0, 2, 3, 1]),
    ]
    if opset < 10:
        nodes.append(helper.make_node("Slice", ["tr"], ["sl"], axes=[1], starts=[1], ends=[2]))
    else:
        nodes += [
            const_node("sl_s", np.array([1], np.int64)),
            const_node("sl_e", np.array([2], np.int64)),
            const_node("sl_a", np.array([1], np.int64)),
            helper.make_node("Slice", ["tr", "sl_s", "sl_e", "sl_a"], ["sl"]),
        ]
    if opset < 13:
        nodes.append(helper.make_node("Squeeze", ["sl"], ["sq"], axes=[1]))
    else:
        nodes += [const_node("sq_a", np.array([1], np.int64)), helper.make_node("Squeeze", ["sl", "sq_a"], ["sq"])]
    nodes += [
        helper.make_node("MatMul", ["WL", "sq"], ["ml0"]),
        helper.make_node(sig, ["ml0"], ["ml"]),  # 14-1: Sigmoid
        const_node("ga_i", np.array([0, 0, 3], np.int64)),
        helper.make_node("Gather", ["ml", "ga_i"], ["ga"], axis=2),
    ]
    if opset < 13:
        nodes.append(helper.make_node("Unsqueeze", ["ga"], ["un"], axes=[1]))
    else:
        nodes += [const_node("un_a", np.array([1], np.int64)), helper.make_node("Unsqueeze", ["ga", "un_a"], ["un"])]
    nodes += [
        helper.make_node("Concat", ["un", "un"], ["cc"], axis=1),
        const_node("shp2", np.array([1, -1], np.int64)),
        helper.make_node("Reshape", ["cc", "shp2"], ["cr2"]),
        helper.make_node(tanh, ["cr2"], ["cr2t"]),  # 14-1: Tanh(적재 뒤 Affine·Sigmoid·Affine)
        helper.make_node("Gemm", ["cr2t", "H2", "h2b"], ["h2"], transB=1),
        helper.make_node("Add", ["t0", "h2"], ["t"]),
        helper.make_node("Dropout", ["t"], ["t2"]),
        helper.make_node("Gemm", ["t2", "G", "gb"], ["y0"]),
        helper.make_node("Mul", ["y0", "two"], ["y"]),
    ]
    return make_model(nodes, inits, [1, 3, 8, 8], opset=opset)


def sigmoid_net(
    seed: int = 0, n_in: int = 2, hidden: tuple[int, ...] = (8,), n_out: int = 2, act: str = "Sigmoid"
) -> tuple[onnx.ModelProto, list[tuple[np.ndarray, np.ndarray]]]:
    """HANDOFF-14 14-1: Gemm → act → … → Gemm 사슬(act = "Sigmoid" | "Tanh" | "Relu"). 기본 2 → 8 → 2, hidden=(8, 8)이면 은닉 2층.
    반환 (모델, [(W, b)…]). 텐서 이름: z{i}(act 전), h{i}, y. 가중치 N(0, 1.5²)·편향 N(0, 0.5²) — 포화·변곡 구간이 함께 나오게."""
    r = np.random.default_rng(seed)
    dims = [n_in, *hidden, n_out]
    layers, nodes, inits, prev = [], [], {}, "x"
    for i in range(len(dims) - 1):
        W = r.normal(0, 1.5, (dims[i + 1], dims[i])).astype(np.float32)
        b = r.normal(0, 0.5, dims[i + 1]).astype(np.float32)
        layers.append((W, b))
        inits[f"W{i}"], inits[f"b{i}"] = W, b
        last = i == len(dims) - 2
        z = "y" if last else f"z{i}"
        nodes.append(helper.make_node("Gemm", [prev, f"W{i}", f"b{i}"], [z], transB=1))
        if not last:
            nodes.append(helper.make_node(act, [z], [f"h{i}"]))
            prev = f"h{i}"
    return make_model(nodes, inits, [1, n_in]), layers


def tanh_net(seed: int = 0, n_in: int = 2, hidden: tuple[int, ...] = (8,), n_out: int = 2):
    """sigmoid_net과 같은 사슬에 Tanh(적재 뒤 Affine(2x) → Sigmoid → Affine(2s − 1))."""
    return sigmoid_net(seed, n_in, hidden, n_out, act="Tanh")


def leakyrelu_net(seed: int = 0, alpha: float = 0.1, n_in: int = 2, hidden: tuple[int, ...] = (6, 6), n_out: int = 2):
    """HANDOFF-18 18-1: Gemm → LeakyRelu(alpha) → Gemm → LeakyRelu(alpha) → Gemm(기본 2 → 6 → 6 → 2). 반환 (모델, [(W, b)…]).
    텐서 이름: z{i}(LeakyRelu 전), h{i}, y. 가중치 N(0, 1)·편향 N(0, 0.5²) — 상자 안에서 불안정 뉴런이 나오게."""
    r = np.random.default_rng(seed)
    dims = [n_in, *hidden, n_out]
    layers, nodes, inits, prev = [], [], {}, "x"
    for i in range(len(dims) - 1):
        W = r.normal(0, 1.0, (dims[i + 1], dims[i])).astype(np.float32)
        b = r.normal(0, 0.5, dims[i + 1]).astype(np.float32)
        layers.append((W, b))
        inits[f"W{i}"], inits[f"b{i}"] = W, b
        last = i == len(dims) - 2
        z = "y" if last else f"z{i}"
        nodes.append(helper.make_node("Gemm", [prev, f"W{i}", f"b{i}"], [z], transB=1))
        if not last:
            nodes.append(helper.make_node("LeakyRelu", [z], [f"h{i}"], alpha=float(alpha)))
            prev = f"h{i}"
    return make_model(nodes, inits, [1, n_in]), layers


def convT_out(h: int, k: int, s: int, p0: int, p1: int, op: int) -> int:
    """ONNX ConvTranspose 출력 길이(dilation 1): (h − 1)·s − p0 − p1 + k + op."""
    return (h - 1) * s - p0 - p1 + k + op


def convT_net(
    seed: int = 0,
    in_shape: tuple = (1, 2, 3, 3),
    stride: int | tuple = 1,
    pads: tuple = (0, 0, 0, 0),
    output_padding: tuple | None = None,
    bn: bool = False,
    c_out: int = 3,
    k: int = 3,
    group: int = 1,
    dilations: tuple | None = None,
    bias: bool = True,
    opset: int = 9,
) -> onnx.ModelProto:
    """HANDOFF-14 14-2: x → ConvTranspose(C_in → c_out, k×k, stride, pads (t,l,b,r), output_padding) → [BatchNormalization(추론 모드,
    scale·B·mean·var 상수, opset 9 꼴 — cgan2026과 같음)] → Relu → Flatten → Gemm(2 출력). 텐서 이름: ct(ConvTranspose 출력), bn, h, f, y.
    group·dilations는 거부 검사용(그때 W는 (C_in, c_out // group, k, k))."""
    r = np.random.default_rng(seed)
    s = (stride, stride) if isinstance(stride, int) else tuple(stride)
    op_ = (0, 0) if output_padding is None else tuple(output_padding)
    t, l, b_, rr = pads
    _, c_in, h, w = in_shape
    ho, wo = convT_out(h, k, s[0], t, b_, op_[0]), convT_out(w, k, s[1], l, rr, op_[1])
    inits = {
        "W": r.normal(0, 0.5, (c_in, c_out // group, k, k)),
        "b": r.normal(0, 0.5, c_out),
        "G": r.normal(0, 0.5, (2, c_out * ho * wo)),
        "gb": r.normal(0, 0.5, 2),
    }
    attrs = {"kernel_shape": [k, k], "strides": list(s), "pads": list(pads)}
    if output_padding is not None:
        attrs["output_padding"] = list(op_)
    if group != 1:
        attrs["group"] = group
    if dilations is not None:
        attrs["dilations"] = list(dilations)
    nodes = [helper.make_node("ConvTranspose", ["x", "W", "b"] if bias else ["x", "W"], ["ct"], **attrs)]
    if not bias:
        del inits["b"]
    prev = "ct"
    if bn:
        inits.update(
            {
                "bn_s": r.normal(1, 0.3, c_out),
                "bn_b": r.normal(0, 0.3, c_out),
                "bn_m": r.normal(0, 0.3, c_out),
                "bn_v": np.abs(r.normal(1, 0.3, c_out)) + 0.1,
            }
        )
        nodes.append(helper.make_node("BatchNormalization", ["ct", "bn_s", "bn_b", "bn_m", "bn_v"], ["bn"], epsilon=1e-5))
        prev = "bn"
    nodes += [
        helper.make_node("Relu", [prev], ["h"]),
        helper.make_node("Flatten", ["h"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "G", "gb"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, list(in_shape), opset=opset)


# ---------------------------------------------------------------- HANDOFF-14 14-3: forward-only op 망(Sign·Softmax·MaxPool·Upsample)


def sign_net(
    seed: int = 0, n_in: int = 4, hidden: int = 6, n_out: int = 3, act: str = "Sign", extra_op: str | None = None, opset: int = 15
) -> onnx.ModelProto:
    """x [1, n_in] → Gemm → act → Add(상수) → act → [extra_op] → Gemm → y [1, n_out] (traffic_signs의 Sign → Add → Sign 꼴).
    act = "Identity"면 같은 가중치의 선형 망(STE 기울기 비교용). extra_op(예 "Elu"; 18-1′ 전에는 "LeakyRelu")는 forward-only op 뒤에 끼운다 — 지원 밖
    op가 순서상 나중에 와도 Unsupported가 이기는지 보는 용도. 텐서 이름: z(첫 Gemm), s1, a, s2, [e], y."""
    r = np.random.default_rng(seed)
    inits = {
        "W0": r.normal(0, 1, (hidden, n_in)),
        "b0": r.normal(0, 0.5, hidden),
        "k": r.normal(0, 0.5, hidden),
        "W1": r.normal(0, 1, (n_out, hidden)),
        "b1": r.normal(0, 0.5, n_out),
    }
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z"], transB=1),
        helper.make_node(act, ["z"], ["s1"]),
        helper.make_node("Add", ["s1", "k"], ["a"]),
        helper.make_node(act, ["a"], ["s2"]),
    ]
    last = "s2"
    if extra_op is not None:
        nodes.append(helper.make_node(extra_op, ["s2"], ["e"], **({"alpha": 0.1} if extra_op == "LeakyRelu" else {})))
        last = "e"
    nodes.append(helper.make_node("Gemm", [last, "W1", "b1"], ["y"], transB=1))
    return make_model(nodes, inits, [1, n_in], opset=opset)


def softmax_net(seed: int = 0, opset: int = 13, axis: int | None = None) -> onnx.ModelProto:
    """x [1, 4] → Gemm(6) → Relu → Gemm(6) → Reshape [1, 2, 3] → Softmax(axis; None이면 속성 없음 — opset ≥ 13 기본 −1,
    opset < 13 기본 1 + 2-D 강제 의미: [1, 2, 3]을 [1, 6]으로 펴서 softmax) → y [1, 2, 3]. rank 3이라 두 기본 규칙의 결과가 다르다."""
    r = np.random.default_rng(seed)
    inits = {"W0": r.normal(0, 1, (6, 4)), "b0": r.normal(0, 0.5, 6), "W1": r.normal(0, 1, (6, 6)), "b1": r.normal(0, 0.5, 6)}
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["h"]),
        helper.make_node("Gemm", ["h", "W1", "b1"], ["o"], transB=1),
        const_node("shp", np.array([1, 2, 3], np.int64)),
        helper.make_node("Reshape", ["o", "shp"], ["o3"]),
        helper.make_node("Softmax", ["o3"], ["y"], **({} if axis is None else {"axis": axis})),
    ]
    return make_model(nodes, inits, [1, 4], opset=opset)


def maxpool_net(
    seed: int = 0, kernel: tuple = (2, 2), strides: tuple | None = (2, 2), pads: tuple | None = None, extra: dict | None = None, opset: int = 13
) -> onnx.ModelProto:
    """x [1, 2, 6, 6] → Conv(2→3, k 3, pads 1) [1, 3, 6, 6] → MaxPool(kernel, strides, pads (t, l, b, r), extra 속성) → Relu → Flatten
    → Gemm(2). strides·pads가 None이면 속성 없음(ONNX 기본 1·0). extra(예 {"ceil_mode": 1})는 거부 검사용. 텐서 이름: c, p, h, f, y."""
    r = np.random.default_rng(seed)
    attrs = {"kernel_shape": list(kernel), **(extra or {})}
    if strides is not None:
        attrs["strides"] = list(strides)
    if pads is not None:
        attrs["pads"] = list(pads)
    s = strides or (1, 1)
    t, l, b_, rr = pads or (0, 0, 0, 0)
    ceil = bool((extra or {}).get("ceil_mode", 0))
    out = lambda n, k, s_: (-(-(n - k) // s_) if ceil else (n - k) // s_) + 1  # ONNX MaxPool 출력 길이(dilation 1)
    ho, wo = out(6 + t + b_, kernel[0], s[0]), out(6 + l + rr, kernel[1], s[1])
    inits = {"W": r.normal(0, 0.5, (3, 2, 3, 3)), "b": r.normal(0, 0.5, 3), "G": r.normal(0, 0.5, (2, 3 * ho * wo)), "gb": r.normal(0, 0.5, 2)}
    nodes = [
        helper.make_node("Conv", ["x", "W", "b"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("MaxPool", ["c"], ["p"], **attrs),
        helper.make_node("Relu", ["p"], ["h"]),
        helper.make_node("Flatten", ["h"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "G", "gb"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, [1, 2, 6, 6], opset=opset)


def upsample_net(
    seed: int = 0, scales: tuple = (1, 1, 2, 2), mode: str = "nearest", scales_as: str = "init", bn: bool = True, opset: int = 9
) -> onnx.ModelProto:
    """cgan2026 upsample 꼴: x [1, 4] → Gemm(18) → Reshape [1, 2, 3, 3] → Upsample(mode, scales) → [BatchNormalization(추론 모드)] →
    Conv(2→3, k 3, pads 1) → Relu → Flatten → Gemm(2). scales_as: "init"(initializer 둘째 입력, opset 9 — cgan과 같음) ·
    "const"(Constant 노드 둘째 입력) · "attr"(속성 — opset 7 꼴, 이때 opset 7로 만든다). BN은 Upsample 바로 뒤라 접히지 않고 Affine으로
    남는다(모양 추론이 Upsample을 지나야 채널 축 모양이 정해짐). 텐서 이름: z, r, u, bn, c, h, f, y."""
    r = np.random.default_rng(seed)
    ho, wo = 3 * int(scales[2]), 3 * int(scales[3])
    inits = {
        "W0": r.normal(0, 1, (18, 4)),
        "b0": r.normal(0, 0.5, 18),
        "Wc": r.normal(0, 0.5, (3, 2, 3, 3)),
        "bc": r.normal(0, 0.5, 3),
        "G": r.normal(0, 0.5, (2, 3 * ho * wo)),
        "gb": r.normal(0, 0.5, 2),
    }
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z"], transB=1),
        const_node("shp", np.array([1, 2, 3, 3], np.int64)),
        helper.make_node("Reshape", ["z", "shp"], ["r"]),
    ]
    if scales_as == "attr":
        opset = 7
        nodes.append(helper.make_node("Upsample", ["r"], ["u"], mode=mode, scales=[float(v) for v in scales]))
    else:
        if scales_as == "init":
            inits["sc"] = np.asarray(scales, np.float32)
        else:
            nodes.append(const_node("sc", np.asarray(scales, np.float32)))
        nodes.append(helper.make_node("Upsample", ["r", "sc"], ["u"], mode=mode))
    prev = "u"
    if bn:
        inits.update(
            {"bn_s": r.normal(1, 0.3, 2), "bn_b": r.normal(0, 0.3, 2), "bn_m": r.normal(0, 0.3, 2), "bn_v": np.abs(r.normal(1, 0.3, 2)) + 0.1}
        )
        nodes.append(helper.make_node("BatchNormalization", ["u", "bn_s", "bn_b", "bn_m", "bn_v"], ["bn"], epsilon=1e-5))
        prev = "bn"
    nodes += [
        helper.make_node("Conv", [prev, "Wc", "bc"], ["c"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c"], ["h"]),
        helper.make_node("Flatten", ["h"], ["f"], axis=1),
        helper.make_node("Gemm", ["f", "G", "gb"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, [1, 4], opset=opset)


def nhwc_bnn_net(seed: int = 0) -> onnx.ModelProto:
    """traffic_signs_recognition_2023 꼴(opset 15): x NHWC [1, 8, 8, 3] → Transpose [0,3,1,2] → Conv(3→4, k 3, pads 없음) [1,4,6,6] →
    MaxPool 2×2/2 [1,4,3,3] → BatchNormalization → Transpose [0,2,3,1] [1,3,3,4] → Sign → Add(상수) → Sign → Reshape [1, −1] (36) →
    MatMul(x @ W (36, 5)) → Softmax(속성 없음 → −1) → y [1, 5]."""
    r = np.random.default_rng(seed)
    inits = {
        "W": r.normal(0, 0.5, (4, 3, 3, 3)),
        "b": r.normal(0, 0.5, 4),
        "bn_s": r.normal(1, 0.3, 4),
        "bn_b": r.normal(0, 0.3, 4),
        "bn_m": r.normal(0, 0.3, 4),
        "bn_v": np.abs(r.normal(1, 0.3, 4)) + 0.1,
        "k": r.normal(0, 0.5, (1, 1, 1, 4)),
        "M": r.normal(0, 0.5, (36, 5)),
    }
    nodes = [
        helper.make_node("Transpose", ["x"], ["t0"], perm=[0, 3, 1, 2]),
        helper.make_node("Conv", ["t0", "W", "b"], ["c"], kernel_shape=[3, 3]),
        helper.make_node("MaxPool", ["c"], ["p"], kernel_shape=[2, 2], strides=[2, 2]),
        helper.make_node("BatchNormalization", ["p", "bn_s", "bn_b", "bn_m", "bn_v"], ["bn"], epsilon=1e-3),
        helper.make_node("Transpose", ["bn"], ["t1"], perm=[0, 2, 3, 1]),
        helper.make_node("Sign", ["t1"], ["s1"]),
        helper.make_node("Add", ["s1", "k"], ["a"]),
        helper.make_node("Sign", ["a"], ["s2"]),
        const_node("shp", np.array([1, -1], np.int64)),
        helper.make_node("Reshape", ["s2", "shp"], ["f"]),
        helper.make_node("MatMul", ["f", "M"], ["o"]),
        helper.make_node("Softmax", ["o"], ["y"]),
    ]
    return make_model(nodes, inits, [1, 8, 8, 3], opset=15)


def single_op_net(op: str) -> onnx.ModelProto:
    """지원 밖 op 하나가 든 소형 망."""
    if op == "MaxPool":
        nodes = [helper.make_node("Relu", ["x"], ["h"]), helper.make_node("MaxPool", ["h"], ["y"], kernel_shape=[2, 2], strides=[2, 2])]
        return make_model(nodes, {}, [1, 1, 4, 4])
    if op == "MatMulVar":
        nodes = [helper.make_node("Relu", ["x"], ["h"]), helper.make_node("MatMul", ["x", "h"], ["y"])]
        return make_model(nodes, {}, [1, 4, 4])
    W = np.eye(4, dtype=np.float32)
    extra = {"alpha": 0.1} if op == "LeakyRelu" else {}
    nodes = [helper.make_node("Gemm", ["x", "W"], ["z"]), helper.make_node(op, ["z"], ["y"], **extra)]
    return make_model(nodes, {"W": W}, [1, 4])


# ---------------------------------------------------------------- 무작위 소형 망 (test_sound_grid · test_lp_dominates_crown)


def random_chain_net(rng: np.random.Generator) -> tuple[onnx.ModelProto, list[tuple[np.ndarray, np.ndarray]], int]:
    """입력 2~4, 은닉 3~8, 은닉층 2~3의 Gemm-Relu 사슬. 반환 (모델, [(W, b)…], 출력 차원). 텐서 이름: z{i}(Relu 전), h{i}, y."""
    n_in, n_layers, n_out = int(rng.integers(2, 5)), int(rng.integers(2, 4)), int(rng.integers(1, 4))
    dims = [n_in] + [int(rng.integers(3, 9)) for _ in range(n_layers)] + [n_out]
    layers, nodes, inits, prev = [], [], {}, "x"
    for i in range(len(dims) - 1):
        W = rng.normal(0, 1, (dims[i + 1], dims[i])).astype(np.float32)
        b = rng.normal(0, 0.5, dims[i + 1]).astype(np.float32)
        layers.append((W, b))
        inits[f"W{i}"], inits[f"b{i}"] = W, b
        last = i == len(dims) - 2
        z = "y" if last else f"z{i}"
        nodes.append(helper.make_node("Gemm", [prev, f"W{i}", f"b{i}"], [z], transB=1))
        if not last:
            nodes.append(helper.make_node("Relu", [z], [f"h{i}"]))
            prev = f"h{i}"
    return make_model(nodes, inits, [1, n_in]), layers, n_out


def random_dag_net(rng: np.random.Generator) -> tuple[onnx.ModelProto, int]:
    """입력 [1,1,2,2](4차원) 소형 DAG: (정규화 Sub/Div) → Conv 3×3 ∥ Conv 1×1 → Add2 → Relu → Pad → AvgPool
    → (잔차 블록: Conv → Relu → Add2) → (Flatten | GlobalAveragePool) → Gemm → Relu → Gemm."""
    c, n_out, h = int(rng.integers(2, 4)), int(rng.integers(1, 3)), int(rng.integers(3, 7))
    w = lambda *s: rng.normal(0, 1, s).astype(np.float32)
    inits = {"WA": w(c, 1, 3, 3), "bA": w(c), "WB": w(c, 1, 1, 1), "bB": w(c)}
    nodes, x = [], "x"
    if rng.random() < 0.5:
        inits["mean"], inits["std"] = w(1, 1, 1, 1), np.abs(w(1, 1, 1, 1)) + 0.5
        nodes += [helper.make_node("Sub", ["x", "mean"], ["n0"]), helper.make_node("Div", ["n0", "std"], ["n"])]
        x = "n"
    nodes += [
        helper.make_node("Conv", [x, "WA", "bA"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Conv", [x, "WB", "bB"], ["b"], kernel_shape=[1, 1]),
        helper.make_node("Add", ["a", "b"], ["s"]),
        helper.make_node("Relu", ["s"], ["r"]),
    ]
    if rng.random() < 0.5:  # Pad(뒤 1) + AvgPool k2 s1 → 2×2
        nodes += [
            const_node("padv", np.array([0, 0, 0, 0, 0, 0, 1, 1], np.int64)),
            helper.make_node("Pad", ["r", "padv"], ["p"]),
            helper.make_node("AveragePool", ["p"], ["q"], kernel_shape=[2, 2], strides=[1, 1]),
        ]
        hw = 4
    else:  # pad 있는 AvgPool(count_include_pad=0) k2 s2 → 1×1
        nodes += [helper.make_node("AveragePool", ["r"], ["q"], kernel_shape=[2, 2], strides=[2, 2], pads=[1, 1, 0, 0])]
        hw = 1
    cur = "q"
    if rng.random() < 0.5:  # 항등 지름길 잔차 블록
        inits["WR"], inits["bR"] = w(c, c, 3, 3) * 0.5, w(c)
        nodes += [
            helper.make_node("Conv", ["q", "WR", "bR"], ["rc"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
            helper.make_node("Relu", ["rc"], ["rr"]),
            helper.make_node("Add", ["q", "rr"], ["res"]),
        ]
        cur = "res"
    if rng.random() < 0.3:
        nodes += [helper.make_node("GlobalAveragePool", [cur], ["gp"]), helper.make_node("Flatten", ["gp"], ["f"])]
        flat = c
    else:
        nodes += [helper.make_node("Flatten", [cur], ["f"])]
        flat = c * hw
    inits.update({"G1": w(h, flat), "g1": w(h), "G2": w(n_out, h), "g2": w(n_out)})
    nodes += [
        helper.make_node("Gemm", ["f", "G1", "g1"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["hz"]),
        helper.make_node("Gemm", ["hz", "G2", "g2"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, [1, 1, 2, 2]), n_out
