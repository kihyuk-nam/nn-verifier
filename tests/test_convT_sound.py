"""순서 14-2 — ConvTranspose 건전성(개발 규칙 §2-3): (1) `_back_convT`가 순전파의 정확한 전치(adjoint)다 — ⟨Λ, y(x)⟩의 x 기울기(autograd)와
비트 수준 일치(stride·대칭/비대칭 pads·output_padding 조합) (2) toy ConvTranspose 망(ConvT-Relu-ConvT-Relu-Gemm, BN 접기 포함)에서
IBP·CROWN(α 0·5)·zono L ≤ 격자·표본 최소 — test_convT_sound_grid."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from onnx import helper

from _nets import make_model, save
from nn_verifier.abstraction.base import BACKWARD
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.model.graph import Node, load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem


class _G:
    """_back_convT가 읽는 것은 graph.shapes뿐."""

    def __init__(self, shapes):
        self.shapes = shapes


@pytest.mark.parametrize(
    "stride,pads,opad",
    [
        ((1, 1), (0, 0, 0, 0), (0, 0)),
        ((2, 2), (0, 0, 0, 0), (0, 0)),
        ((2, 2), (1, 1, 1, 1), (0, 0)),
        ((2, 2), (1, 0, 0, 1), (1, 1)),
        ((3, 2), (0, 2, 1, 0), (2, 1)),
        ((1, 1), (1, 1, 1, 1), (0, 0)),
    ],
)
def test_back_convT_adjoint(stride, pads, opad):
    rng = np.random.default_rng(142)
    cin, cout, k = 3, 2, 3
    H, Wd = 4, 5
    W = rng.normal(size=(cin, cout, k, k)).astype(np.float32)
    b = rng.normal(size=cout).astype(np.float32)
    t, l, b_, r = pads

    def fwd(x):
        full = F.conv_transpose2d(
            x, torch.as_tensor(W, dtype=torch.float64), torch.as_tensor(b, dtype=torch.float64), stride=stride, output_padding=opad
        )
        return full[..., t : full.shape[2] - b_, l : full.shape[3] - r]

    x = torch.as_tensor(rng.normal(size=(1, cin, H, Wd)), dtype=torch.float64).requires_grad_(True)
    y = fwd(x)
    R = 4
    lam = torch.as_tensor(rng.normal(size=(R, *y.shape[1:])), dtype=torch.float64)
    node = Node("y", "ConvTranspose", ["x"], {"W": W, "b": b, "has_bias": True, "strides": stride, "pads": pads, "output_padding": opad})
    outs, const = BACKWARD["ConvTranspose"](node, lam, None, _G({"x": (1, cin, H, Wd), "y": tuple(y.shape)}), {})
    lam_in = outs[0]
    assert lam_in.shape == (R, cin, H, Wd)
    for i in range(R):
        (g,) = torch.autograd.grad((lam[i] * y[0]).sum(), x, retain_graph=True)
        assert torch.allclose(lam_in[i], g[0], rtol=1e-12, atol=1e-12), (stride, pads, opad, i)
        # 상수항: Λ·y(x) = Λ_in·x + const
        assert abs(float((lam[i] * y[0]).sum()) - float((lam_in[i] * x[0]).sum() + const[i])) < 1e-9


def convT_chain(rng: np.random.Generator, in_shape, layers, n_out: int, bn: bool):
    """ConvTranspose(+BN)-Relu 사슬 뒤 Flatten-Gemm. layers = [(cout, k, stride, pads(t,l,b,r), output_padding)]."""
    nodes, inits, prev = [], {}, "x"
    c = in_shape[1]
    for i, (cout, k, s, pads, op) in enumerate(layers):
        W = rng.normal(0, 0.7, (c, cout, k, k)).astype(np.float32)
        b = rng.normal(0, 0.3, cout).astype(np.float32)
        inits[f"W{i}"], inits[f"b{i}"] = W, b
        attrs = dict(kernel_shape=[k, k], strides=list(s), pads=list(pads))
        if any(op):
            attrs["output_padding"] = list(op)
        z = f"z{i}"
        nodes.append(helper.make_node("ConvTranspose", [prev, f"W{i}", f"b{i}"], [z], **attrs))
        if bn:
            sc, B, mean, var = (
                rng.uniform(0.5, 1.5, cout).astype(np.float32),
                rng.normal(0, 0.3, cout).astype(np.float32),
                rng.normal(0, 0.3, cout).astype(np.float32),
                rng.uniform(0.5, 2.0, cout).astype(np.float32),
            )
            inits.update({f"s{i}": sc, f"B{i}": B, f"m{i}": mean, f"v{i}": var})
            nodes.append(helper.make_node("BatchNormalization", [z, f"s{i}", f"B{i}", f"m{i}", f"v{i}"], [f"bn{i}"], epsilon=1e-5))
            z = f"bn{i}"
        nodes.append(helper.make_node("Relu", [z], [f"h{i}"]))
        prev, c = f"h{i}", cout
    nodes.append(helper.make_node("Flatten", [prev], ["f"], axis=1))
    # 마지막 Gemm 크기는 적재 뒤 모양으로 정하기 어려우므로 onnx shape inference 대신 직접 계산
    H, Wd = in_shape[2], in_shape[3]
    for cout, k, s, pads, op in layers:
        H = (H - 1) * s[0] - pads[0] - pads[2] + k + op[0]
        Wd = (Wd - 1) * s[1] - pads[1] - pads[3] + k + op[1]
    n_in = c * H * Wd
    Wg = rng.normal(0, 1 / np.sqrt(n_in), (n_out, n_in)).astype(np.float32)
    bg = rng.normal(0, 0.2, n_out).astype(np.float32)
    inits["Wg"], inits["bg"] = Wg, bg
    nodes.append(helper.make_node("Gemm", ["f", "Wg", "bg"], ["y"], transB=1))
    return make_model(nodes, inits, list(in_shape), opset=9)


@pytest.mark.parametrize("bn", [False, True])
def test_convT_sound_grid(tmp_path, bn):
    rng = np.random.default_rng(1420)
    failures, gaps, n = [], [], 0
    cfgs = [
        ((1, 2, 3, 3), [(3, 3, (2, 2), (0, 0, 0, 0), (0, 0)), (2, 3, (1, 1), (1, 1, 1, 1), (0, 0))]),
        ((1, 1, 2, 2), [(2, 4, (2, 2), (1, 1, 1, 1), (0, 0)), (2, 3, (2, 2), (1, 0, 0, 1), (1, 1))]),
        ((1, 2, 2, 3), [(2, 3, (1, 1), (0, 0, 0, 0), (0, 0))]),
    ]
    for ci, (in_shape, layers) in enumerate(cfgs):
        for rep in range(3):
            model = convT_chain(rng, in_shape, layers, 2, bn)
            g = load_graph(save(model, tmp_path / f"ct{ci}_{rep}_{bn}.onnx"))
            ops = [g.nodes[x].op for x in g.order]
            assert ops.count("ConvTranspose") == len(layers) and ("Affine" not in ops), ops  # BN은 ConvTranspose에 접힌다
            obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
            for eps in (0.05, 0.3, 1.0):
                c = rng.uniform(-1, 1, g.input_dim)
                box = Box(c - eps, c + eps)
                xs = rng.uniform(box.lo, box.hi, (20000, g.input_dim))
                m_min = float(obj.value(g.forward(xs)).min())
                for inter_kind in ("ibp", "crown", "zono"):
                    problem, inter = prepare(Problem(g, box, [obj], f"ct{ci}"), "crown", inter=inter_kind)
                    for env in (IbpAbstraction(), CrownAbstraction(alpha_iters=0), CrownAbstraction(alpha_iters=5), ZonoAbstraction()):
                        L = env.bound(problem, None, inter).L
                        n += 1
                        gaps.append(m_min - L)
                        assert np.isfinite(L)
                        if m_min < L - 1e-6 * (1 + abs(m_min)):
                            failures.append(f"cfg {ci} rep {rep} bn={bn} eps={eps} inter={inter_kind} {env.name}: min {m_min:.6g} < L {L:.6g}")
    print(f"\n{n} checks; median gap {np.median(gaps):.3g}")
    assert not failures, "\n".join(failures)
