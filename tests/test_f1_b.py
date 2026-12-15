"""순서 9-C F1-B — BatchNormalization 접기 · Concat · MatMulLeft(const W @ var x) · MatMul x@W(x rank ≥ 3) · Shape 상수 접기 · Cast.

test_f1_b_sound: op마다 무작위 소형 망 20개 × ε 3개에서 표본(입력 2차원 201² 격자, 그 밖 20,000점 + 꼭짓점) 최소 m ≥ L − 1e-5·(1+|m|)
  — IBP·CROWN·zono 추상화 × inter ∈ {ibp, crown, zono}, 위반 0 (test_sound_grid와 같은 규약).
test_f1_b_vs_ort: 같은 망들의 Graph.forward(배치 8)가 onnxruntime과 rtol 1e-4·atol 1e-5 안(BN 접기 결과 포함).
test_f1_b_adjoint: 그 op 하나(또는 선형 몇 개)짜리 망에서 ⟨C, y(x)⟩ − d = ⟨Λ_in, x⟩ + c (float64, 1e-9), 그리고 BACKWARD 규칙 직접 호출.
test_f1_b_cone_and_receptive: cone_mask ⊇ 실제 Λ ≠ 0(ReLU 출력에 걸린 Λ·입력 Λ), receptive_next ⊇ 실제 야코비안 비영(일반 위치에선 같음).
test_f1_b_unsupported: 지원 밖 변형은 prepare가 Result(ERROR, unsupported_op).
"""

from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
import pytest
import torch
from onnx import TensorProto, helper

from _nets import make_model, ort_run, save
from nn_verifier.abstraction.base import BACKWARD, DTYPE, Inter, backward, cone_mask
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.model.graph import load_graph, receptive_next
from nn_verifier.model.support import ABSTRACTIONS
from nn_verifier.prepare import prepare
from nn_verifier.result import Result, Status
from nn_verifier.spec.types import Box, Objective, Problem

EPS = (0.05, 0.25, 1.0)
ENVS = (IbpAbstraction(), CrownAbstraction(), ZonoAbstraction())
INTERS = ("ibp", "crown", "zono")
N_NETS = 20


def _i64(name: str, v) -> helper.TensorProto:
    return helper.make_node("Constant", [], [name], value=helper.make_tensor(name + "_v", TensorProto.INT64, np.shape(v), np.ravel(v).tolist()))


def _bn_params(rng, c: int, tag: str) -> dict:
    return {
        f"s{tag}": rng.normal(0, 1, c),
        f"b{tag}": rng.normal(0, 0.5, c),
        f"m{tag}": rng.normal(0, 0.5, c),
        f"v{tag}": np.abs(rng.normal(0, 1, c)) + 0.1,
    }


def _bn(x: str, y: str, tag: str, rng, opset: int) -> helper.NodeProto:
    kw = {"epsilon": float(rng.choice([1e-5, 1e-3]))}
    if opset >= 15:
        kw["training_mode"] = 0
    return helper.make_node("BatchNormalization", [x, f"s{tag}", f"b{tag}", f"m{tag}", f"v{tag}"], [y], **kw)


# ---------------------------------------------------------------- 무작위 소형 망 (op별)


def bn_net(rng):
    """x[N,1,2,2] → Conv → BN(접힘) → Relu → Conv → BN(Conv 출력 소비자 2개 → Affine) → Add2 → Relu → Flatten → Gemm → BN(접힘, rank 2)
    → Relu → Gemm. 반환 (모델, 출력 차원)."""
    opset = int(rng.choice([9, 13, 15]))
    c, h, n_out = int(rng.integers(2, 4)), int(rng.integers(3, 7)), int(rng.integers(1, 3))
    w = lambda *s: rng.normal(0, 1, s)
    inits = {"WA": w(c, 1, 3, 3), "bA": w(c), "WB": w(c, c, 3, 3) * 0.5, "G1": w(h, 4 * c), "g1": w(h), "G2": w(n_out, h), "g2": w(n_out)}
    for tag, cc in (("1", c), ("2", c), ("3", h)):
        inits.update(_bn_params(rng, cc, tag))
    convB = ["r", "WB", "bB"] if rng.random() < 0.5 else ["r", "WB"]
    if len(convB) == 3:
        inits["bB"] = w(c)
    nodes = [
        helper.make_node("Conv", ["x", "WA", "bA"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        _bn("a", "bn1", "1", rng, opset),
        helper.make_node("Relu", ["bn1"], ["r"]),
        helper.make_node("Conv", convB, ["t"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        _bn("t", "bn2", "2", rng, opset),
        helper.make_node("Add", ["t", "bn2"], ["s"]),
        helper.make_node("Relu", ["s"], ["rs"]),
        helper.make_node("Flatten", ["rs"], ["f"]),
        helper.make_node("Gemm", ["f", "G1", "g1"], ["z"], transB=1),
        _bn("z", "bn3", "3", rng, opset),
        helper.make_node("Relu", ["bn3"], ["hz"]),
        helper.make_node("Gemm", ["hz", "G2", "g2"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, ["N", 1, 2, 2], opset=opset), n_out


def concat_net(rng):
    """x[N,1,2,2] → Conv 3×3 (→ Relu 절반) ∥ Conv 1×1 → Concat(axis 1·2·3·−1, 가끔 입력 3개·중복) → Relu → Flatten → Gemm → Relu → Gemm."""
    axis = int(rng.choice([1, 1, 2, 3, -1]))
    c1 = int(rng.integers(1, 4))
    c2 = int(rng.integers(1, 4)) if axis == 1 else c1
    h, n_out = int(rng.integers(3, 7)), int(rng.integers(1, 3))
    w = lambda *s: rng.normal(0, 1, s)
    inits = {"WA": w(c1, 1, 3, 3), "bA": w(c1), "WB": w(c2, 1, 1, 1), "bB": w(c2)}
    nodes = [
        helper.make_node("Conv", ["x", "WA", "bA"], ["a"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Conv", ["x", "WB", "bB"], ["b"], kernel_shape=[1, 1]),
    ]
    first = "a"
    if rng.random() < 0.5:
        nodes.append(helper.make_node("Relu", ["a"], ["ra"]))
        first = "ra"
    cat_in = [first, "b"] + ([first] if rng.random() < 0.3 else [])
    sizes = {first: c1, "b": c2}
    n_cat = sum(sizes[i] for i in cat_in) * 4 if axis == 1 else len(cat_in) * c1 * 4
    inits.update({"G1": w(h, n_cat), "g1": w(h), "G2": w(n_out, h), "g2": w(n_out)})
    nodes += [
        helper.make_node("Concat", cat_in, ["cat"], axis=axis),
        helper.make_node("Relu", ["cat"], ["r"]),
        helper.make_node("Flatten", ["r"], ["f"]),
        helper.make_node("Gemm", ["f", "G1", "g1"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["hz"]),
        helper.make_node("Gemm", ["hz", "G2", "g2"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, ["N", 1, 2, 2], opset=13), n_out


def matmul_left_net(rng):
    """x[N,k,m] 또는 [N,1,k,m] → MatMul(W1 (n,k), x) (MatMulLeft) → (+ 상수 (n,1) 절반) → Relu → MatMul(·, W2 (m,p))(x@W, rank ≥ 3)
    → Relu → Flatten → Gemm."""
    k, m = int(rng.integers(2, 5)), int(rng.integers(1, 4))
    n, p, n_out = int(rng.integers(2, 5)), int(rng.integers(1, 4)), int(rng.integers(1, 3))
    rank4 = rng.random() < 0.3
    w = lambda *s: rng.normal(0, 1, s)
    inits = {"W1": w(n, k), "W2": w(m, p), "G": w(n_out, (n * p)), "g": w(n_out)}
    nodes = [helper.make_node("MatMul", ["W1", "x"], ["mm"])]
    cur = "mm"
    if rng.random() < 0.5:
        inits["c1"] = w(n, 1)
        nodes.append(helper.make_node("Add", ["mm", "c1"], ["mmb"]))
        cur = "mmb"
    nodes += [
        helper.make_node("Relu", [cur], ["r1"]),
        helper.make_node("MatMul", ["r1", "W2"], ["s"]),
        helper.make_node("Relu", ["s"], ["r2"]),
        helper.make_node("Flatten", ["r2"], ["f"]),
        helper.make_node("Gemm", ["f", "G", "g"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, ["N", 1, k, m] if rank4 else ["N", k, m], opset=13), n_out


def shape_net(rng):
    """x[N,1,2,2] → Cast(FLOAT) → Shape → Gather(0) → Unsqueeze → Concat([b, −1]) → Reshape(x) (vit 식 체인: Reshape 하나만 남음)
    → Gemm → Relu → Cast(DOUBLE) → Cast(FLOAT) → Gemm. 절반은 opset 15 Shape(start=1) → ReduceProd → Concat([−1, 4]) 변형."""
    h, n_out = int(rng.integers(3, 7)), int(rng.integers(1, 3))
    w = lambda *s: rng.normal(0, 1, s)
    inits = {"G1": w(h, 4), "g1": w(h), "G2": w(n_out, h), "g2": w(n_out)}
    nodes = [helper.make_node("Cast", ["x"], ["xc"], to=TensorProto.FLOAT)]
    if rng.random() < 0.5:
        opset = 13
        nodes += [
            helper.make_node("Shape", ["xc"], ["sh"]),
            _i64("i0", 0),
            helper.make_node("Gather", ["sh", "i0"], ["b0"], axis=0),
            _i64("ax", [0]),
            helper.make_node("Unsqueeze", ["b0", "ax"], ["b1"]),
            _i64("m1", [-1]),
            helper.make_node("Concat", ["b1", "m1"], ["tgt"], axis=0),
        ]
    else:
        opset = 15
        nodes += [
            helper.make_node("Shape", ["xc"], ["sh"], start=1),
            helper.make_node("ReduceProd", ["sh"], ["pr"], axes=[0], keepdims=1),
            _i64("m1", [-1]),
            helper.make_node("Concat", ["m1", "pr"], ["tgt"], axis=0),
        ]
    nodes += [
        helper.make_node("Reshape", ["xc", "tgt"], ["f"]),
        helper.make_node("Gemm", ["f", "G1", "g1"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["hz"]),
        helper.make_node("Cast", ["hz"], ["hd"], to=TensorProto.DOUBLE),
        helper.make_node("Cast", ["hd"], ["hf"], to=TensorProto.FLOAT),
        helper.make_node("Gemm", ["hf", "G2", "g2"], ["y"], transB=1),
    ]
    return make_model(nodes, inits, ["N", 1, 2, 2], opset=opset), n_out


KINDS = {"bn": bn_net, "concat": concat_net, "matmul_left": matmul_left_net, "shape_cast": shape_net}


def _expect_structure(kind: str, g) -> None:
    ops = Counter(g.nodes[n].op for n in g.order)
    if kind == "bn":
        assert ops == Counter({"Conv": 2, "Relu": 3, "Affine": 1, "Add2": 1, "Flatten": 1, "Gemm": 2}), ops
        assert g.nodes["bn1"].op == "Conv" and g.nodes["bn1"].params["has_bias"] and "a" not in g.nodes
        assert g.nodes["bn3"].op == "Gemm" and "z" not in g.nodes and "a" not in g.shapes and "z" not in g.shapes
        assert g.nodes["bn2"].op == "Affine" and g.nodes["bn2"].params["scale"].shape == (g.shapes["t"][1], 1, 1)
    elif kind == "concat":
        assert ops["Concat"] == 1 and g.nodes["cat"].params["axis"] >= 1
    elif kind == "matmul_left":
        assert ops["MatMulLeft"] == 1 and ops["MatMul"] == 1 and len(g.shapes["s"]) >= 3
    else:
        assert [g.nodes[n].op for n in g.order] == ["Reshape", "Gemm", "Relu", "Gemm"], [g.nodes[n].op for n in g.order]
    assert set(g.shapes) == {g.input_name, *g.order}


def _samples(box: Box, rng) -> np.ndarray:
    n = box.lo.size
    if n == 2:
        g0, g1 = (np.linspace(box.lo[i], box.hi[i], 201) for i in range(2))
        return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)
    corners = np.array(list(itertools.product(*zip(box.lo, box.hi))))
    return np.concatenate([rng.uniform(box.lo, box.hi, (20000, n)), corners])


def _tol(v: float) -> float:
    return 1e-5 * (1 + abs(v))


@pytest.mark.parametrize("kind", list(KINDS))
def test_f1_b_sound(tmp_path, kind):
    rng = np.random.default_rng({"bn": 901, "concat": 902, "matmul_left": 903, "shape_cast": 904}[kind])
    failures, gaps, n_checks = [], {f"{i}/{e.name}": [] for i in INTERS for e in ENVS}, 0
    for net_id in range(N_NETS):
        model, n_out = KINDS[kind](rng)
        g = load_graph(save(model, tmp_path / f"{kind}{net_id}.onnx"))
        _expect_structure(kind, g)
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        for eps in EPS:
            c = rng.uniform(-1, 1, g.input_dim)
            box = Box(c - eps, c + eps)
            m_min = float(obj.value(g.forward(_samples(box, rng))).min())
            for inter_kind in INTERS:
                out = prepare(Problem(g, box, [obj], f"{kind}{net_id}"), "crown", inter=inter_kind)
                assert isinstance(out, tuple), out
                problem, inter = out
                for env in ENVS:
                    L = env.bound(problem, None, inter).L
                    n_checks += 1
                    gaps[f"{inter_kind}/{env.name}"].append(m_min - L)
                    if not np.isfinite(L) or m_min < L - _tol(m_min):
                        failures.append(f"{kind} net {net_id} eps={eps} inter={inter_kind} {env.name}: sampled min {m_min:.6g} < L {L:.6g}")
    print(f"\n{kind}: {n_checks} checks; median gap (min − L): " + ", ".join(f"{k} {np.median(v):.3g}" for k, v in gaps.items()))
    assert not failures, "\n".join(failures)


@pytest.mark.parametrize("kind", list(KINDS))
def test_f1_b_vs_ort(tmp_path, kind):
    rng = np.random.default_rng(77)
    worst = 0.0
    for net_id in range(N_NETS):
        model, _ = KINDS[kind](rng)
        path = save(model, tmp_path / f"{kind}{net_id}.onnx")
        g = load_graph(path)
        xs = rng.normal(size=(8, *g.input_shape[1:])).astype(np.float32)
        ours, ref = g.forward(xs), ort_run(path, xs)
        assert ours.shape == ref.shape
        np.testing.assert_allclose(ours, ref, rtol=1e-4, atol=1e-5)
        worst = max(worst, float(np.max(np.abs(ours - ref) / (1e-5 + np.abs(ref)))))
    print(f"\n{kind}: {N_NETS} nets × batch 8, max rel diff vs onnxruntime {worst:.2e}")


# ---------------------------------------------------------------- 전치 검산


def _linear_nets(rng):
    """(이름, 모델, 입력 모양, 출력 차원) — Relu 없는 선형 망: op 하나짜리 + 접기·다중 입력 조합."""
    w = lambda *s: rng.normal(0, 1, s)
    bn = {**_bn_params(rng, 3, "1")}
    yield ("matmul_left_r3", make_model([helper.make_node("MatMul", ["W", "x"], ["y"])], {"W": w(5, 4)}, [1, 4, 3]), 15)
    yield ("matmul_left_r4", make_model([helper.make_node("MatMul", ["W", "x"], ["y"])], {"W": w(2, 3)}, [1, 2, 3, 2]), 8)
    yield ("matmul_xw_r3", make_model([helper.make_node("MatMul", ["x", "W"], ["y"])], {"W": w(3, 4)}, [1, 2, 3]), 8)
    yield ("bn_affine", make_model([_bn("x", "y", "1", rng, 13)], bn, [1, 3, 2, 2]), 12)
    yield ("bn_affine_r2", make_model([_bn("x", "y", "1", rng, 13)], bn, [1, 3]), 3)
    yield (
        "conv_bn_fold",
        make_model(
            [helper.make_node("Conv", ["x", "WA"], ["a"], kernel_shape=[2, 2]), _bn("a", "y", "1", rng, 13)],
            {"WA": w(3, 2, 2, 2), **bn},
            [1, 2, 3, 3],
        ),
        12,
    )
    yield (
        "gemm_bn_fold",
        make_model(
            [helper.make_node("Gemm", ["x", "G", "g"], ["a"], transB=1), _bn("a", "y", "1", rng, 13)], {"G": w(3, 4), "g": w(3), **bn}, [1, 4]
        ),
        3,
    )
    yield ("concat_self", make_model([helper.make_node("Concat", ["x", "x"], ["y"], axis=2)], {}, [1, 2, 3]), 12)
    yield (
        "concat_branches",
        make_model(
            [
                helper.make_node("MatMul", ["W", "x"], ["a"]),
                helper.make_node("Mul", ["x", "k"], ["b"]),
                helper.make_node("Concat", ["a", "b", "a"], ["y"], axis=-2),
            ],
            {"W": w(2, 3), "k": w(1, 2)},
            [1, 3, 2],
        ),
        14,
    )


def test_f1_b_adjoint(tmp_path):
    rng = np.random.default_rng(11)
    for name, model, out_dim in _linear_nets(rng):
        g = load_graph(save(model, tmp_path / f"{name}.onnx"))
        assert int(np.prod(g.output_shape[1:])) == out_dim, (name, g.output_shape)
        if "fold" in name:
            assert len(g.order) == 1 and g.order[0] == "y" and g.nodes["y"].params["folded_bn"], name
        C, d = rng.normal(size=(4, out_dim)), rng.normal(size=4)
        lam, const = backward(g, C, d, Inter({}))
        xs = torch.as_tensor(rng.normal(size=(16, *g.input_shape[1:])), dtype=DTYPE)
        y = g.run(xs).reshape(16, -1).numpy()
        lhs = (lam.reshape(4, -1) @ xs.reshape(16, -1).T).T.numpy() + const.numpy()
        np.testing.assert_allclose(lhs, y @ C.T - d, rtol=1e-9, atol=1e-9, err_msg=name)
    # BACKWARD 규칙 직접: 독립 입력들 x_i에 대해 ⟨Λ_out, f(x_1, …)⟩ = Σ⟨Λ_i, x_i⟩ + c (Concat 3입력)
    g = load_graph(save(next(m for n, m, _ in _linear_nets(np.random.default_rng(1)) if n == "concat_branches"), tmp_path / "cb.onnx"))
    node = g.nodes["y"]
    xs = [torch.as_tensor(rng.normal(size=(1, *g.shapes[i][1:])), dtype=DTYPE) for i in node.inputs]
    from nn_verifier.model.graph import apply_node

    y = apply_node(node, xs)
    lam_out = torch.as_tensor(rng.normal(size=(5, *y.shape[1:])), dtype=DTYPE)
    outs, c = BACKWARD["Concat"](node, lam_out, Inter({}), g, {})
    lhs = (lam_out.reshape(5, -1) @ y.reshape(-1)).numpy()
    rhs = sum((li.reshape(5, -1) @ xi.reshape(-1)) for li, xi in zip(outs, xs)).numpy() + c.numpy()
    np.testing.assert_allclose(lhs, rhs, rtol=1e-9, atol=1e-9)


# ---------------------------------------------------------------- cone_mask · receptive_next


def _sparsify(model, rng, frac=0.4):
    """가중치(2-D 이상 초기값)의 일부를 0으로 — 원뿔·영향권이 자명(전부 True)하지 않게."""
    from onnx import numpy_helper

    for t in model.graph.initializer:
        a = numpy_helper.to_array(t)
        if a.ndim >= 2 and a.dtype == np.float32:
            a = np.where(rng.random(a.shape) < frac, 0.0, a).astype(np.float32)
            t.CopyFrom(numpy_helper.from_array(a, t.name))
    return model


def test_f1_b_cone_and_receptive(tmp_path):
    rng = np.random.default_rng(21)
    n_nontrivial = 0
    for kind in ("concat", "matmul_left", "bn"):
        for net_id in range(8):
            model, n_out = KINDS[kind](rng)
            g = load_graph(save(_sparsify(model, rng), tmp_path / f"{kind}{net_id}.onnx"))
            C = rng.normal(size=(2, n_out))
            C[:, rng.random(n_out) < 0.5] = 0.0
            if not C.any():
                C[0, 0] = 1.0
            mask = cone_mask(g, C)
            c0 = rng.uniform(-1, 1, g.input_dim)
            _, inter = prepare(Problem(g, Box(c0 - 0.3, c0 + 0.3), [Objective(C, np.zeros(2))], "c"), "crown", inter="ibp")
            record = {g.nodes[n].inputs[0]: None for n in g.order if g.nodes[n].op == "Relu"}
            lam, _ = backward(g, C, np.zeros(2), inter, record=record)
            checks = [(g.input_name, lam)] + [(t, v) for t, v in record.items() if v is not None]
            for t, L in checks:
                nz = (L != 0).any(0).numpy().reshape(g.shapes[t])
                assert not np.any(nz & ~mask[t]), (kind, net_id, t)
                n_nontrivial += int(not mask[t].all())
            # receptive_next: 그래프 입력의 원소 j → 다음 ReLU 입력의 실제 의존(선형 구간이라 야코비안 비영 = 의존)
            relu_in = [g.nodes[n].inputs[0] for n in g.order if g.nodes[n].op == "Relu"]
            for t in [g.input_name] + relu_in:
                got = receptive_next(g, t, np.arange(int(np.prod(g.shapes[t]))))
                assert all(k in g.shapes for k in got)
            x0 = torch.as_tensor(rng.normal(size=(1, *g.input_shape[1:])), dtype=DTYPE)
            for j in range(g.input_dim):
                got = receptive_next(g, g.input_name, j)
                xp = x0.clone().reshape(-1)
                xp[j] += 1.0
                v0 = g.run(x0, keep_all=True)
                v1 = g.run(xp.reshape(x0.shape), keep_all=True)
                first = relu_in[0]  # 입력에서 다음 ReLU 입력까지는 선형(모든 망에서 첫 ReLU 앞에 ReLU 없음)
                dep = np.flatnonzero(np.abs((v1[first] - v0[first]).numpy().ravel()) > 1e-12)
                assert set(dep) <= set(got.get(first, [])), (kind, net_id, j, dep, got)
    assert n_nontrivial > 0


# ---------------------------------------------------------------- 지원 밖 변형 · 1-D 벡터 모델


def _unsupported_models():
    w = lambda *s: np.random.default_rng(0).normal(0, 1, s)
    bn = _bn_params(np.random.default_rng(0), 2, "1")
    bn_in = ["x", "s1", "b1", "m1", "v1"]
    yield (
        "BatchNormalization(training)",
        make_model([helper.make_node("BatchNormalization", bn_in, ["y"], training_mode=1)], bn, [1, 2, 2, 2], opset=15),
    )
    yield (
        "BatchNormalization(training)",
        make_model([helper.make_node("BatchNormalization", bn_in, ["y", "rm", "rv"], training_mode=1)], bn, [1, 2, 2, 2], opset=15),
    )
    yield "Concat(const input)", make_model([helper.make_node("Concat", ["x", "c"], ["y"], axis=1)], {"c": w(1, 2)}, [1, 2])
    yield "Concat(axis 0)", make_model([helper.make_node("Concat", ["x", "x"], ["y"], axis=0)], {}, [1, 2])
    yield "Concat(axis 0)", make_model([helper.make_node("Concat", ["x", "x"], ["y"], axis=-3)], {}, [1, 2, 2])
    yield (
        "Cast(non-float)",
        make_model(
            [helper.make_node("Cast", ["x"], ["xi"], to=TensorProto.INT64), helper.make_node("Cast", ["xi"], ["y"], to=TensorProto.FLOAT)], {}, [1, 2]
        ),
    )
    yield "MatMul(const×var)", make_model([helper.make_node("MatMul", ["W", "x"], ["y"])], {"W": w(3, 1)}, [1, 4])
    yield "MatMul(const×var)", make_model([helper.make_node("MatMul", ["W", "x"], ["y"])], {"W": w(2, 3, 4)}, [1, 4, 2])


def _problem(graph) -> Problem:
    n = graph.input_dim
    try:
        m = int(np.prod(graph.output_shape[1:]))
    except KeyError:
        m = 1
    return Problem(graph, Box(-np.ones(n), np.ones(n)), [Objective(np.ones((1, m)), [0.0])], id="t")


@pytest.mark.parametrize("abstraction", ABSTRACTIONS)
def test_f1_b_unsupported(tmp_path, abstraction):
    for k, (expected, model) in enumerate(_unsupported_models()):
        g = load_graph(save(model, tmp_path / f"u{k}.onnx"))  # 적재 자체는 예외 없이
        r = prepare(_problem(g), abstraction, None)
        assert isinstance(r, Result), (expected, r)
        assert r.status is Status.ERROR and r.reason == "unsupported_op"
        assert r.payload["op"] == expected and r.payload["node"], (expected, r.payload)


def test_f1_b_vector_model_shape(tmp_path):
    """1-D 벡터 입력(test_nano 형태, vec_mode): Shape(입력)은 ONNX 선언 모양 [4]로 접히고(Cast·Add 상수로 이어짐) onnxruntime과 같다;
    중간 텐서의 Shape는 접지 않는다(지원 밖 'Shape')."""
    rng = np.random.default_rng(5)
    W = rng.normal(size=(3, 4))
    nodes = [
        helper.make_node("MatMul", ["W", "x"], ["a"]),
        helper.make_node("Shape", ["x"], ["sh"]),
        helper.make_node("Cast", ["sh"], ["shf"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["a", "shf"], ["y"]),
    ]
    path = save(make_model(nodes, {"W": W}, [4]), tmp_path / "vec.onnx")
    g = load_graph(path)
    assert g.input_shape == (1, 4) and g.onnx_input_shape == (4,)
    assert [g.nodes[n].op for n in g.order] == ["MatMul", "Affine"]
    x = rng.normal(size=4).astype(np.float32)
    np.testing.assert_allclose(g.forward(x).ravel(), ort_run(path, x).ravel(), rtol=1e-5, atol=1e-6)
    nodes2 = [
        helper.make_node("MatMul", ["W", "x"], ["a"]),
        helper.make_node("Shape", ["a"], ["sh"]),
        helper.make_node("Cast", ["sh"], ["shf"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["a", "shf"], ["y"]),
    ]
    g2 = load_graph(save(make_model(nodes2, {"W": W}, [4]), tmp_path / "vec2.onnx"))
    r = prepare(_problem(g2), "crown", None)
    assert isinstance(r, Result) and r.payload["op"] == "Shape"
