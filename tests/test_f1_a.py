"""순서 9-C F1-A — 선택·모양 op(Slice · Gather 상수 색인 · Transpose · Squeeze · Unsqueeze)의 순전파·전치(되밀기)·원뿔·영향권·건전성.

(1) 건전성: op를 끼운 무작위 소형 망(종류마다 20개) × ε 3개에서 표본 최소 m ≥ L − 1e-5·(1+|m|)
    (IbpAbstraction·CrownAbstraction·ZonoAbstraction × inter ∈ {ibp, crown, zono}) — 위반 0.
(2) onnxruntime 대조: Graph.forward(배치 8) = ort_run(한 점씩), rtol 1e-4·atol 1e-5 (opset 9·11·13), 그리고 numpy 기준 구현과 대조.
(3) 전치 검산: op 하나짜리 망에서 Λ_in·x + c = C·f(x) − d (float64, 1e-9).
(4) cone_mask ⊇ 실제 비영 패턴(입력·ReLU 출력), op 하나짜리 망에서는 같음. receptive_next ⊇ 섭동으로 잰 실제 의존(오류 없음).
(5) 지원 밖 변형(변수 색인 Gather, 배치 축 대상, axes 없는 Squeeze, 잎 + 새 op)은 prepare가 Result(ERROR, unsupported_op)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from onnx import helper

from _nets import const_node, make_model, ort_run, save
from test_sound_grid import _samples, _tol
from nn_verifier.abstraction.base import DTYPE, Inter, backward, cone_mask, relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.model.graph import apply_node, load_graph, receptive_next
from nn_verifier.model.support import ABSTRACTIONS
from nn_verifier.prepare import prepare
from nn_verifier.result import Result, Status
from nn_verifier.spec.types import Box, Objective, Problem

I64_MAX, I64_MIN = 2**63 - 1, -(2**63)
ENVS = (IbpAbstraction(), CrownAbstraction(), ZonoAbstraction())
INTERS = ("ibp", "crown", "zono")
KINDS = ("slice", "gather", "transpose", "squeeze")  # squeeze 망은 Unsqueeze·Squeeze를 둘 다 담는다
OPS_OF = {"slice": {"Slice"}, "gather": {"Gather"}, "transpose": {"Transpose"}, "squeeze": {"Squeeze", "Unsqueeze"}}


def _i64(name: str, v) -> object:
    return const_node(name, np.asarray(v, dtype=np.int64))


def _w(rng, *s) -> np.ndarray:
    return rng.normal(0, 1, s).astype(np.float32)


# ---------------------------------------------------------------- 무작위 망 생성기 (_nets.random_chain_net·random_dag_net 변형)


def _rand_slice(rng, shape: tuple, axes_pool: list[int], opset: int, neg_ok: bool):
    """shape의 axes_pool 축 일부에 대한 무작위 Slice 인자(비지 않음). 반환 (starts, ends, axes(표기), steps, numpy 색인 튜플)."""
    k = int(rng.integers(1, len(axes_pool) + 1))
    axes = sorted(rng.choice(axes_pool, size=k, replace=False).tolist())
    starts, ends, steps, sl = [], [], [], [slice(None)] * len(shape)
    for ax in axes:
        dim = shape[ax]
        while True:
            sp = int(rng.choice([1, 2, -1, -2])) if opset >= 10 else 1
            st = int(rng.integers(-dim - 1, dim + 2)) if neg_ok else int(rng.integers(0, dim + 1))
            en = int(rng.integers(-dim - 2, dim + 2)) if neg_ok else int(rng.integers(0, dim + 2))
            if rng.random() < 0.2:
                en = I64_MAX if sp > 0 else (I64_MIN if neg_ok else en)
            if len(range(dim)[slice(st, en, sp)]) >= 1:
                break
        starts.append(st), ends.append(en), steps.append(sp)
        sl[ax] = slice(st, en, sp)
    shown = [a - len(shape) if neg_ok and rng.random() < 0.5 else a for a in axes]
    return starts, ends, shown, steps, tuple(sl)


def _slice_node(name_in: str, name_out: str, starts, ends, axes, steps, opset: int, tag: str) -> list:
    if opset < 10:
        return [helper.make_node("Slice", [name_in], [name_out], starts=starts, ends=ends, axes=axes)]
    return [
        _i64(f"{tag}st", starts),
        _i64(f"{tag}en", ends),
        _i64(f"{tag}ax", axes),
        _i64(f"{tag}sp", steps),
        helper.make_node("Slice", [name_in, f"{tag}st", f"{tag}en", f"{tag}ax", f"{tag}sp"], [name_out]),
    ]


def _conv_head(rng, c: int, inits: dict) -> list:
    """입력 [1,1,3,3] → Conv 3×3 pad 1 (c 채널) → Relu → r (N,c,3,3)."""
    inits["WA"], inits["bA"] = _w(rng, c, 1, 3, 3), _w(rng, c)
    return [helper.make_node("Conv", ["x", "WA", "bA"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]), helper.make_node("Relu", ["a"], ["r"])]


def _tail(rng, src: str, flat: int, n_out: int, inits: dict, flatten: bool = True) -> list:
    """src → (Flatten) → Gemm → Relu → Gemm → y."""
    h = int(rng.integers(3, 7))
    inits.update({"G1": _w(rng, h, flat), "g1": _w(rng, h), "G2": _w(rng, n_out, h), "g2": _w(rng, n_out)})
    nodes = [helper.make_node("Flatten", [src], ["f"])] if flatten else []
    return nodes + [
        helper.make_node("Gemm", ["f" if flatten else src, "G1", "g1"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["hz"]),
        helper.make_node("Gemm", ["hz", "G2", "g2"], ["y"], transB=1),
    ]


def net_slice(rng, opset: int = 13):
    """[1,1,3,3] → Conv → Relu → (반: 채널 앞 k개 ∥ 채널 역순 k개(음수 step) → Add2) → 무작위 Slice(채널·높이·너비, 음수 step) → Flatten → Gemm → Relu → Gemm."""
    neg_ok = opset >= 11
    c, n_out, inits = int(rng.integers(3, 5)), int(rng.integers(1, 3)), {}
    nodes, cur, shape = _conv_head(rng, c, inits), "r", (1, c, 3, 3)
    if opset >= 10 and rng.random() < 0.5:  # DAG: r를 두 Slice가 소비하고 Add2로 합류
        k = int(rng.integers(1, c))
        nodes += _slice_node("r", "s1", [0], [k], [1], [1], opset, "p")
        nodes += _slice_node("r", "s2", [-1], [-k - 1], [1], [-1], opset, "q")
        nodes += [helper.make_node("Add", ["s1", "s2"], ["t"])]
        cur, shape = "t", (1, k, 3, 3)
    starts, ends, axes, steps, sl = _rand_slice(rng, shape, [1, 2, 3], opset, neg_ok)
    nodes += _slice_node(cur, "sl", starts, ends, axes, steps, opset, "m")
    flat = int(np.zeros(shape)[sl].size)
    return make_model(nodes + _tail(rng, "sl", flat, n_out, inits), inits, [1, 1, 3, 3], opset=opset), n_out


def net_gather(rng, opset: int = 13):
    """[1,1,3,3] → Conv → Relu → Gather(축 1~3, 색인 모양 스칼라·1-D·2-D, 중복·음수 색인) → Flatten → Gemm → Relu → Gemm,
    또는 [1,n] → Gemm → Relu → Gather(축 1) → Gemm → Relu → Gemm."""
    neg_ok = opset >= 11
    n_out, inits = int(rng.integers(1, 3)), {}
    if rng.random() < 0.7:
        c = int(rng.integers(2, 5))
        nodes, shape, in_shape = _conv_head(rng, c, inits), (1, c, 3, 3), [1, 1, 3, 3]
        ax = int(rng.integers(1, 4))
        ishape = [(), (int(rng.integers(1, 5)),), (int(rng.integers(1, 3)), int(rng.integers(1, 4)))][int(rng.integers(0, 3))]
    else:
        n_in, m = int(rng.integers(2, 5)), int(rng.integers(3, 7))
        inits["W0"], inits["b0"] = _w(rng, m, n_in), _w(rng, m)
        nodes = [helper.make_node("Gemm", ["x", "W0", "b0"], ["a"], transB=1), helper.make_node("Relu", ["a"], ["r"])]
        shape, in_shape, ax, ishape = (1, m), [1, n_in], 1, (int(rng.integers(1, 7)),)
    dim = shape[ax]
    ind = rng.integers(-dim if neg_ok else 0, dim, size=ishape).astype(np.int64)
    axis = ax - len(shape) if neg_ok and rng.random() < 0.5 else ax
    nodes += [_i64("gi", ind), helper.make_node("Gather", ["r", "gi"], ["ga"], axis=axis)]
    flat = int(np.take(np.zeros(shape), ind, axis=ax).size)
    flatten = len(shape) == 4
    return make_model(nodes + _tail(rng, "ga", flat, n_out, inits, flatten), inits, in_shape, opset=opset), n_out


def net_transpose(rng, opset: int = 13):
    """[1,1,3,3] → Conv → Relu → Transpose(perm[0]=0, 나머지 무작위) → Flatten → …, 또는 [1,n] → Gemm → Reshape [1,a,b] → Relu
    → Transpose [0,2,1] → Flatten → …"""
    n_out, inits = int(rng.integers(1, 3)), {}
    if rng.random() < 0.6:
        c = int(rng.integers(2, 5))
        nodes, flat = _conv_head(rng, c, inits), c * 9
        perm = [0] + (rng.permutation(3) + 1).tolist()
        in_shape = [1, 1, 3, 3]
    else:
        n_in, a, b = int(rng.integers(2, 5)), int(rng.integers(2, 4)), int(rng.integers(2, 4))
        inits["W0"], inits["b0"] = _w(rng, a * b, n_in), _w(rng, a * b)
        nodes = [
            helper.make_node("Gemm", ["x", "W0", "b0"], ["a0"], transB=1),
            _i64("shp", [1, a, b]),
            helper.make_node("Reshape", ["a0", "shp"], ["a"]),
            helper.make_node("Relu", ["a"], ["r"]),
        ]
        flat, perm, in_shape = a * b, [0, 2, 1], [1, n_in]
    nodes += [helper.make_node("Transpose", ["r"], ["tr"], perm=perm)]
    return make_model(nodes + _tail(rng, "tr", flat, n_out, inits), inits, in_shape, opset=opset), n_out


def _axes_nodes(op: str, src: str, out: str, axes: list[int], opset: int, tag: str) -> list:
    if opset < 13:
        return [helper.make_node(op, [src], [out], axes=axes)]
    return [_i64(tag, axes), helper.make_node(op, [src, tag], [out])]


def net_squeeze(rng, opset: int = 13):
    """Unsqueeze·Squeeze 왕복: [1,n] → Gemm → Relu → Unsqueeze(무작위 축) → (Relu) → Squeeze(같은 축, 다른 표기) → Gemm → Relu → Gemm,
    또는 [1,1,3,3] → Conv(1채널) → Relu → Squeeze [1] → Unsqueeze [-1 | 1] → Flatten → Gemm → Relu → Gemm."""
    neg_ok = opset >= 11
    n_out, inits = int(rng.integers(1, 3)), {}
    if rng.random() < 0.6:
        n_in, m = int(rng.integers(2, 5)), int(rng.integers(3, 7))
        inits["W0"], inits["b0"] = _w(rng, m, n_in), _w(rng, m)
        nodes = [helper.make_node("Gemm", ["x", "W0", "b0"], ["a"], transB=1), helper.make_node("Relu", ["a"], ["r"])]
        k = int(rng.integers(1, 3))
        out_rank = 2 + k
        pos = sorted(rng.choice(np.arange(1, out_rank), size=k, replace=False).tolist())  # 배치 축 0 제외
        show = lambda ax: [a - out_rank if neg_ok and rng.random() < 0.5 else a for a in ax]
        nodes += _axes_nodes("Unsqueeze", "r", "u", show(pos), opset, "ua")
        mid = "u"
        if rng.random() < 0.5:
            nodes += [helper.make_node("Relu", ["u"], ["u2"])]
            mid = "u2"
        nodes += _axes_nodes("Squeeze", mid, "sq", show(pos), opset, "sa")
        return make_model(nodes + _tail(rng, "sq", m, n_out, inits, flatten=False), inits, [1, n_in], opset=opset), n_out
    inits["WA"], inits["bA"] = _w(rng, 1, 1, 3, 3), _w(rng, 1)
    nodes = [helper.make_node("Conv", ["x", "WA", "bA"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]), helper.make_node("Relu", ["a"], ["r"])]
    nodes += _axes_nodes("Squeeze", "r", "sq", [-3 if neg_ok else 1], opset, "sa")
    nodes += _axes_nodes("Unsqueeze", "sq", "u", [int(rng.choice([-1, 1, 2])) if neg_ok else int(rng.choice([1, 2, 3]))], opset, "ua")
    return make_model(nodes + _tail(rng, "u", 9, n_out, inits), inits, [1, 1, 3, 3], opset=opset), n_out


GEN = {"slice": net_slice, "gather": net_gather, "transpose": net_transpose, "squeeze": net_squeeze}


# ---------------------------------------------------------------- (1) 건전성


def test_f1a_sound_grid(tmp_path):
    rng = np.random.default_rng(20261002)
    failures, n_checks, gaps = [], 0, {}
    for kind in KINDS:
        for net_id in range(20):
            model, n_out = GEN[kind](rng)
            g = load_graph(save(model, tmp_path / f"{kind}{net_id}.onnx"))
            assert OPS_OF[kind] <= {g.nodes[n].op for n in g.order}, (kind, net_id)
            rows = int(rng.integers(1, 4))
            obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
            for eps in (0.05, 0.25, 1.0):
                c = rng.uniform(-1, 1, g.input_dim)
                box = Box(c - eps, c + eps)
                m_min = float(obj.value(g.forward(_samples(box, rng))).min())
                for inter_kind in INTERS:
                    problem, inter = prepare(Problem(g, box, [obj], f"{kind}{net_id}"), "crown", inter=inter_kind)
                    for env in ENVS:
                        L = env.bound(problem, None, inter).L
                        n_checks += 1
                        gaps.setdefault(f"{kind}/{inter_kind}/{env.name}", []).append(m_min - L)
                        if not np.isfinite(L) or m_min < L - _tol(m_min):
                            failures.append(f"{kind} net {net_id} eps={eps} inter={inter_kind} {env.name}: sampled min {m_min:.6g} < L {L:.6g}")
    print(f"\n{n_checks} checks; median gap (min − L): " + ", ".join(f"{k} {np.median(v):.3g}" for k, v in gaps.items()))
    assert n_checks == len(KINDS) * 20 * 3 * len(INTERS) * len(ENVS)
    assert not failures, "\n".join(failures)


# ---------------------------------------------------------------- (2) onnxruntime 대조


@pytest.mark.parametrize("opset", [9, 11, 13])
@pytest.mark.parametrize("kind", KINDS)
def test_f1a_vs_ort(tmp_path, kind, opset):
    rng = np.random.default_rng(100 + opset)
    for net_id in range(6):
        path = save(GEN[kind](rng, opset)[0], tmp_path / f"{kind}{net_id}.onnx")
        g = load_graph(path)
        assert OPS_OF[kind] <= {g.nodes[n].op for n in g.order}
        xs = rng.normal(size=(8, *g.input_shape[1:])).astype(np.float32)
        ref = np.concatenate([ort_run(path, x[None]) for x in xs])
        np.testing.assert_allclose(g.forward(xs), ref, rtol=1e-4, atol=1e-5)


def _unit(op_nodes: list, in_shape, opset: int = 13):
    return make_model(op_nodes, {}, in_shape, opset=opset)


# 단일 op 망: (이름, 노드, 입력 모양, opset, numpy 기준 구현)
UNIT = [
    (
        "slice_neg_step",
        [
            _i64("st", [3, -1, 0]),
            _i64("en", [I64_MIN, 0, 99]),
            _i64("ax", [1, -1, 2]),
            _i64("sp", [-2, -1, 2]),
            helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["y"]),
        ],
        [1, 4, 3, 5],
        13,
        lambda x: x[:, 3::-2, 0:99:2, -1:0:-1],
    ),
    (
        "slice_skip_axes_input",
        [_i64("st", [0, 3]), _i64("en", [I64_MAX, 0]), _i64("sp", [1, -1]), helper.make_node("Slice", ["x", "st", "en", "", "sp"], ["y"])],
        [1, 4, 3, 5],
        13,
        lambda x: x[:, 3:0:-1],
    ),  # axes 빈 이름(생략 = 축 0,1) + steps: 자리로 읽기, 배치 축 전체 slice는 항등
    (
        "slice_batch_full",
        [_i64("st", [0, 1]), _i64("en", [I64_MAX, 3]), _i64("ax", [0, 2]), helper.make_node("Slice", ["x", "st", "en", "ax"], ["y"])],
        [1, 4, 3, 5],
        13,
        lambda x: x[:, :, 1:3],
    ),  # 배치 축 전체 slice는 항등(흔한 내보내기 꼴)
    (
        "slice_opset9",
        [helper.make_node("Slice", ["x"], ["y"], starts=[1, 0], ends=[3, 2], axes=[1, 3])],
        [1, 4, 3, 5],
        9,
        lambda x: x[:, 1:3, :, 0:2],
    ),
    (
        "gather_dup_2d",
        [_i64("gi", [[0, -1], [1, 1]]), helper.make_node("Gather", ["x", "gi"], ["y"], axis=2)],
        [1, 4, 3, 5],
        13,
        lambda x: np.take(x, np.array([[0, 2], [1, 1]]), axis=2),
    ),
    ("gather_scalar", [_i64("gi", 2), helper.make_node("Gather", ["x", "gi"], ["y"], axis=-1)], [1, 4, 3, 5], 13, lambda x: x[..., 2]),
    ("transpose", [helper.make_node("Transpose", ["x"], ["y"], perm=[0, 3, 1, 2])], [1, 4, 3, 5], 13, lambda x: np.transpose(x, (0, 3, 1, 2))),
    ("unsqueeze", [_i64("ua", [1, -1]), helper.make_node("Unsqueeze", ["x", "ua"], ["y"])], [1, 4, 3], 13, lambda x: x[:, None, :, :, None]),
    ("squeeze", [_i64("sa", [-2]), helper.make_node("Squeeze", ["x", "sa"], ["y"])], [1, 4, 1, 5], 13, lambda x: x[:, :, 0, :]),
    ("squeeze_opset11_attr", [helper.make_node("Squeeze", ["x"], ["y"], axes=[2])], [1, 4, 1, 5], 11, lambda x: x[:, :, 0, :]),
    ("unsqueeze_opset11_attr", [helper.make_node("Unsqueeze", ["x"], ["y"], axes=[-1])], [1, 4, 3], 11, lambda x: x[..., None]),
    (
        "chain_all",
        [
            _i64("st", [-1]),
            _i64("en", [I64_MIN]),
            _i64("ax", [1]),
            _i64("sp", [-1]),
            helper.make_node("Slice", ["x", "st", "en", "ax", "sp"], ["s"]),
            _i64("gi", [4, 0, 4]),
            helper.make_node("Gather", ["s", "gi"], ["g"], axis=3),
            helper.make_node("Transpose", ["g"], ["t"], perm=[0, 2, 3, 1]),
            _i64("ua", [2]),
            helper.make_node("Unsqueeze", ["t", "ua"], ["u"]),
            _i64("sa", [2]),
            helper.make_node("Squeeze", ["u", "sa"], ["y"]),
        ],
        [1, 4, 3, 5],
        13,
        lambda x: np.transpose(np.take(x[:, ::-1], [4, 0, 4], axis=3), (0, 2, 3, 1)),
    ),
]
UNIT_OK = [u for u in UNIT if u[4] is not None]


@pytest.mark.parametrize("name,nodes,in_shape,opset,ref", UNIT_OK, ids=[u[0] for u in UNIT_OK])
def test_f1a_unit_forward(tmp_path, name, nodes, in_shape, opset, ref):
    """op 하나짜리 망: Graph.forward(배치 8) = onnxruntime(한 점씩) = numpy 기준 구현."""
    path = save(_unit(nodes, in_shape, opset), tmp_path / f"{name}.onnx")
    g = load_graph(path)
    xs = np.random.default_rng(7).normal(size=(8, *in_shape[1:])).astype(np.float32)
    out = g.forward(xs)
    ort = np.concatenate([ort_run(path, x[None]) for x in xs])
    np.testing.assert_allclose(out, ort, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(out, ref(xs))
    assert g.output_shape == ref(xs[:1]).shape


# ---------------------------------------------------------------- (3) 전치 검산 · (4) 원뿔


@pytest.mark.parametrize("name,nodes,in_shape,opset,ref", UNIT_OK, ids=[u[0] for u in UNIT_OK])
def test_f1a_adjoint_and_cone(tmp_path, name, nodes, in_shape, opset, ref):
    """⟨Λ_out, f(x)⟩ − d = ⟨Λ_in, x⟩ + c (float64, 1e-9) — backward를 op 망에 호출. C의 일부 열을 0으로 두고
    cone_mask[입력] = (Λ_in ≠ 0)(선택 op는 정확한 0 패턴; ⊇는 보장, 같음은 일반 위치 값에서)."""
    g = load_graph(save(_unit(nodes, in_shape, opset), tmp_path / f"{name}.onnx"))
    rng = np.random.default_rng(11)
    out_dim = int(np.prod(g.output_shape))
    C = rng.normal(size=(5, out_dim)) * (rng.random(out_dim) < 0.6)
    d = rng.normal(size=5)
    lam, const = backward(g, C, d, Inter({}))
    assert lam.shape == (5, *g.input_shape[1:])
    xs = torch.as_tensor(rng.normal(size=(16, *g.input_shape[1:])), dtype=DTYPE)
    y = g.run(xs).reshape(16, -1).numpy()
    lhs = (lam.reshape(5, -1) @ xs.reshape(16, -1).T).T.numpy() + const.numpy()
    np.testing.assert_allclose(lhs, y @ C.T - d, rtol=1e-9, atol=1e-9)
    # 같은 Λ를 float32 되밀기(dtype 옵션)로도
    lam32, _ = backward(g, C, d, Inter({}), dtype=torch.float32)
    np.testing.assert_allclose(lam32.numpy(), lam.numpy(), rtol=1e-6, atol=1e-6)
    m = cone_mask(g, C)[g.input_name]
    nz = (lam.numpy() != 0).any(0).reshape(m.shape)
    assert np.all(m >= nz) and np.array_equal(m, nz)


@pytest.mark.parametrize("kind", KINDS)
def test_f1a_cone_and_receptive(tmp_path, kind):
    """op를 끼운 Relu 망: (a) cone_mask ⊇ 되밀기 Λ의 비영 패턴(입력·각 ReLU 출력, IBP 중간 구간), (b) receptive_next가 모든 ReLU 입력·
    모든 색인에서 오류 없이 돌고, 다음 ReLU 입력에 대한 섭동 의존(선형 구간이라 정확)을 빠짐없이 포함."""
    rng = np.random.default_rng(31)
    for net_id in range(8):
        model, n_out = GEN[kind](rng)
        g = load_graph(save(model, tmp_path / f"{kind}{net_id}.onnx"))
        c = rng.uniform(-1, 1, g.input_dim)
        box = Box(c - 0.3, c + 0.3)
        C = rng.normal(size=(3, n_out)) * (rng.random(n_out) < 0.7)
        C[0, 0] = 1.0
        problem, inter = prepare(Problem(g, box, [Objective(C, np.zeros(3))], "t"), "crown", inter="ibp")
        masks = cone_mask(g, C)
        rec = {t: None for t in relu_inputs(g)}
        lam, _ = backward(g, C, np.zeros(3), inter, record=rec)
        nz_in = (lam.numpy() != 0).any(0).reshape(g.input_shape)
        assert np.all(masks.get(g.input_name, np.zeros_like(nz_in)) >= nz_in)
        relu_out = {g.nodes[n].inputs[0]: n for n in g.order if g.nodes[n].op == "Relu"}
        for t, L in rec.items():
            if L is None:
                continue
            nz = (L.numpy() != 0).any(0).reshape(g.shapes[t])
            assert np.all(masks.get(relu_out[t], np.zeros_like(nz)) >= nz), (kind, net_id, t)
        # (b) receptive_next
        x = torch.as_tensor(rng.uniform(-1, 1, (1, *g.input_shape[1:])), dtype=torch.float64)
        base = g.run(x, keep_all=True)
        for t in relu_inputs(g):
            numel = int(np.prod(g.shapes[t]))
            allnxt = receptive_next(g, t, np.arange(numel))
            for tn, ix in allnxt.items():
                assert ix.size == 0 or (ix.min() >= 0 and ix.max() < int(np.prod(g.shapes[tn])))
            for j in range(numel):
                got = receptive_next(g, t, j)
                for tn, dep in _perturb_dep(g, base, t, j).items():
                    assert set(dep) <= set(got.get(tn, [])), (kind, net_id, t, j, tn)


def _perturb_dep(g, base: dict, t: str, j: int) -> dict[str, np.ndarray]:
    """ReLU 입력 t의 ReLU 출력 원소 j를 1만큼 섭동해 다음 ReLU 입력들의 변화 자리(다음 ReLU 너머로는 전파하지 않음)."""
    starts = [n for n in g.order if g.nodes[n].op == "Relu" and g.nodes[n].inputs[0] == t]
    pert = dict(base)
    for s in starts:
        v = base[s].clone().reshape(-1)
        v[j] += 1.0
        pert[s] = v.reshape(base[s].shape)
    out: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for n in g.order:
            node = g.nodes[n]
            if n in starts:
                continue
            if node.op == "Relu":
                if node.inputs[0] != t:
                    diff = (pert[node.inputs[0]] - base[node.inputs[0]]).reshape(-1).abs().numpy()
                    if (diff > 1e-12).any():
                        out[node.inputs[0]] = np.flatnonzero(diff > 1e-12)
                continue
            pert[n] = apply_node(node, [pert[i] for i in node.inputs])
    return out


# ---------------------------------------------------------------- (5) 지원 밖 변형


def _unsupported_cases():
    h = helper.make_node("Relu", ["x"], ["h"])
    return [
        # 변수 색인 Gather: 색인이 변수 텐서(ORT는 형 검사에서 거부하지만 적재·지원 검사가 대상)
        ("Gather(var indices)", [h, helper.make_node("Gather", ["x", "h"], ["y"], axis=1)], [1, 4], 13),
        ("Gather(batch axis)", [h, _i64("gi", [0]), helper.make_node("Gather", ["h", "gi"], ["y"], axis=0)], [1, 4], 13),
        ("Gather(batch axis)", [h, _i64("gi", 0), helper.make_node("Gather", ["h", "gi"], ["y"], axis=-2)], [1, 4], 13),
        (
            "Slice(batch axis)",
            [h, _i64("st", [1]), _i64("en", [2]), _i64("ax", [0]), helper.make_node("Slice", ["h", "st", "en", "ax"], ["y"])],
            [1, 4],
            13,
        ),
        (
            "Slice(batch axis)",
            [
                h,
                _i64("st", [1, 1]),
                _i64("en", [-1, I64_MAX]),  # axes 생략 = 0, 1 → 축 0을 일부만
                helper.make_node("Slice", ["h", "st", "en"], ["y"]),
            ],
            [1, 4],
            13,
        ),
        ("Slice(var params)", [h, _i64("en", [2]), helper.make_node("Slice", ["h", "h", "en"], ["y"])], [1, 4], 13),
        ("Transpose(batch axis)", [h, helper.make_node("Transpose", ["h"], ["y"], perm=[1, 0, 2])], [1, 4, 3], 13),
        ("Transpose(batch axis)", [h, helper.make_node("Transpose", ["h"], ["y"])], [1, 4, 3], 13),
        ("Squeeze(batch axis)", [h, _i64("sa", [0]), helper.make_node("Squeeze", ["h", "sa"], ["y"])], [1, 4], 13),
        ("Squeeze(no axes)", [h, helper.make_node("Squeeze", ["h"], ["y"])], [1, 4, 1], 13),
        ("Unsqueeze(batch axis)", [h, _i64("ua", [0]), helper.make_node("Unsqueeze", ["h", "ua"], ["y"])], [1, 4], 13),
        ("Unsqueeze(batch axis)", [h, helper.make_node("Unsqueeze", ["h"], ["y"], axes=[-3])], [1, 4], 11),
        (
            "Slice(vector model)",
            [h, _i64("st", [1]), _i64("en", [3]), _i64("ax", [0]), helper.make_node("Slice", ["h", "st", "en", "ax"], ["y"])],
            [4],
            13,
        ),
    ]


def _problem(g) -> Problem:
    try:
        m = int(np.prod(g.output_shape[1:]))
    except KeyError:
        m = 1
    n = g.input_dim
    return Problem(g, Box(-np.ones(n), np.ones(n)), [Objective(np.ones((1, m)), [0.0])], id="t")


@pytest.mark.parametrize("case", range(len(_unsupported_cases())))
@pytest.mark.parametrize("abstraction", ABSTRACTIONS)
def test_f1a_unsupported_is_error_result(tmp_path, case, abstraction):
    expected, nodes, in_shape, opset = _unsupported_cases()[case]
    g = load_graph(save(_unit(nodes, in_shape, opset), tmp_path / f"u{case}.onnx"))  # 적재 자체는 예외 없이
    r = prepare(_problem(g), abstraction, None)
    assert isinstance(r, Result) and r.status is Status.ERROR and r.reason == "unsupported_op", r
    assert r.payload["op"] == expected and r.payload["node"]
    assert r.to_vnncomp() == "error"


LEAF_CASES = {
    "Slice": [_i64("st", [1]), _i64("en", [3]), _i64("ax", [1]), helper.make_node("Slice", ["h", "st", "en", "ax"], ["s"])],
    "Gather": [_i64("gi", [0, 2]), helper.make_node("Gather", ["h", "gi"], ["s"], axis=1)],
    "Transpose": [helper.make_node("Transpose", ["h"], ["s"], perm=[0, 1])],
    "Unsqueeze": [_i64("ua", [1]), helper.make_node("Unsqueeze", ["h", "ua"], ["u"]), helper.make_node("Flatten", ["u"], ["s"])],
}


@pytest.mark.parametrize("op", sorted(LEAF_CASES))
@pytest.mark.parametrize("leaf", ["z3", "milp"])
def test_f1a_leaf_rejects_new_ops(tmp_path, leaf, op):
    """잎(z3·milp)은 새 op 행이 없다(LEAF_OPS 그대로) — 잎 + (Gemm·Relu·새 op·Gemm) 망은 시작 전에 Result(ERROR, unsupported_op),
    잎 없이는 통과."""
    nodes = [
        helper.make_node("Gemm", ["x", "W", "b"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["h"]),
        *LEAF_CASES[op],
        helper.make_node("Gemm", ["s", "V", "c"], ["y"], transB=1),
    ]
    k = 2 if op == "Gather" else (2 if op == "Slice" else 4)
    rng = np.random.default_rng(1)
    inits = {"W": _w(rng, 4, 3), "b": _w(rng, 4), "V": _w(rng, 2, k), "c": _w(rng, 2)}
    g = load_graph(save(make_model(nodes, inits, [1, 3]), tmp_path / "s.onnx"))
    assert isinstance(prepare(_problem(g), "crown", None), tuple)
    r = prepare(_problem(g), "crown", leaf)
    assert isinstance(r, Result) and r.reason == "unsupported_op" and r.payload["op"] == op
