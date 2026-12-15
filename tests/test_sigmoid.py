"""HANDOFF-14 14-1 — Sigmoid·Tanh 적재·순전파·zono(DeepZ)·분할 규칙.

test_tanh_as_sigmoid: ONNX Tanh → Affine(2x) → Sigmoid → Affine(2s − 1) 세 노드(params orig "Tanh"), 순전파 = torch.tanh ≤ 1e-6
  = onnxruntime(무작위 점, 포화 구간 포함).
test_deepz_sigmoid_band: _deepz_sigmoid의 띠 λz + c0 ± e가 [l, u] 안의 조밀 표본에서 σ(z)를 덮는다(볼록·오목·변곡 걸침·폭 0).
test_zono_sigmoid_sound: sigmoid_net·tanh_net(은닉 1·2층), ε 0.1·0.5 — ZonoAbstraction DeepZ(fold False)·fold True 하한 L ≤ 표본
  최소(201² 격자 + 5000점), 모든 텐서 구간 ⊇ 표본 값. inter = None(조노토프 구간만)과 IBP 중간 구간 두 가지.
test_split_effective_dim: 선언 792·실질 8(폭 > 0) 상자 → effective_input_dim = 8 → resolve_split("auto") = InputBisect(verify 경로
  scope["split_input_dim"]); ReLU 0개 망은 activation도 InputBisect(fallback_reason "no_relu", scope["split_fallback"]).
test_split_no_relu_verify: ReLU 0개 선형 망 + 논리합 2행(각 행 최소 < 0, max > 0) — 종전(ActivationSplit 객체)은 unknown
  no_split_candidates, 문자열 규칙은 입력 분할로 바뀌어 verified(bab_exhausted). Sigmoid 망에서도 같은 후퇴(scope).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from onnx import helper

from _nets import make_model, ort_run, save, sigmoid_net, tanh_net
from nn_verifier.abstraction.base import combine_rows, relu_inputs, stack_objectives
from nn_verifier.abstraction.zono import ZonoAbstraction, _deepz_sigmoid
from nn_verifier.bab import ActivationSplit, Budget, InputBisect, resolve_split, verify
from nn_verifier.bab.split import AUTO_INPUT_DIM, effective_input_dim
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Status
from nn_verifier.spec.types import Box, Objective, Problem


def _tol(v):
    return 1e-5 * (1 + np.abs(v))  # float32 순전파 표본 vs float64 하한(test_sound_grid와 같은 규약)


# ---------------------------------------------------------------- 적재·순전파


def test_tanh_as_sigmoid(tmp_path):
    # (a) 단독 Tanh: x [1,6] → Tanh → y
    m = make_model([helper.make_node("Tanh", ["x"], ["y"])], {}, [1, 6])
    path = save(m, tmp_path / "tanh1.onnx")
    g = load_graph(path)
    assert [g.nodes[n].op for n in g.order] == ["Affine", "Sigmoid", "Affine"]
    a1, s, a2 = (g.nodes[n] for n in g.order)
    assert a1.name == "y__x2" and s.name == "y__sig" and a2.name == "y" and g.output_name == "y"
    assert a1.inputs == ["x"] and s.inputs == ["y__x2"] and a2.inputs == ["y__sig"]
    assert a1.params["orig"] == a2.params["orig"] == "Tanh" and "orig" not in s.params
    assert float(a1.params["scale"]) == 2.0 and float(a1.params["shift"]) == 0.0
    assert float(a2.params["scale"]) == 2.0 and float(a2.params["shift"]) == -1.0
    assert all(a.params["scale"].dtype == np.float32 for a in (a1, a2))
    assert {n.params["onnx_name"] for n in (a1, s, a2)} == {"y"}
    assert g.shapes["y__x2"] == g.shapes["y__sig"] == g.shapes["y"] == (1, 6)
    rng = np.random.default_rng(0)
    xs = np.concatenate([rng.normal(0, 2, (500, 6)), rng.uniform(-12, 12, (200, 6)), np.array([[0.0, 1e-4, -1e-4, 20.0, -20.0, 0.5]])]).astype(
        np.float32
    )
    ours = g.forward(xs)
    ref = torch.tanh(torch.from_numpy(xs)).numpy()
    assert np.abs(ours - ref).max() <= 1e-6, np.abs(ours - ref).max()
    ort = np.concatenate([ort_run(path, x[None]) for x in xs[:100]])
    assert np.abs(ours[:100] - ort).max() <= 1e-6
    # (b) Gemm → Tanh → Gemm(→ 은닉 2층): 은닉 값 = torch.tanh(앞 텐서), 출력 = onnxruntime
    for hidden in ((8,), (8, 8)):
        model, layers = tanh_net(seed=3, hidden=hidden)
        path = save(model, tmp_path / f"tanh_net{len(hidden)}.onnx")
        g = load_graph(path)
        assert [g.nodes[n].op for n in g.order] == ["Gemm", "Affine", "Sigmoid", "Affine"] * len(hidden) + ["Gemm"]
        assert relu_inputs(g) == []
        x = rng.uniform(-2, 2, (300, 2)).astype(np.float32)
        with torch.no_grad():
            vals = g.run(torch.from_numpy(x), keep_all=True)
        for i in range(len(hidden)):
            assert torch.abs(vals[f"h{i}"] - torch.tanh(vals[f"z{i}"])).max().item() <= 1e-6
        ort = np.concatenate([ort_run(path, xi[None]) for xi in x[:50]])
        np.testing.assert_allclose(g.forward(x[:50]), ort, rtol=1e-5, atol=1e-5)


def test_sigmoid_forward_vs_ort(tmp_path):
    model, _ = sigmoid_net(seed=1, hidden=(8, 8))
    path = save(model, tmp_path / "sig.onnx")
    g = load_graph(path)
    assert [g.nodes[n].op for n in g.order] == ["Gemm", "Sigmoid", "Gemm", "Sigmoid", "Gemm"]
    x = np.random.default_rng(1).uniform(-3, 3, (50, 2)).astype(np.float32)
    ort = np.concatenate([ort_run(path, xi[None]) for xi in x])
    np.testing.assert_allclose(g.forward(x), ort, rtol=1e-5, atol=1e-6)


# ---------------------------------------------------------------- zono DeepZ Sigmoid


def test_deepz_sigmoid_band():
    rng = np.random.default_rng(7)
    cases = [(-6.0, -1.0), (-3.0, -2.9), (1.0, 5.0), (0.2, 0.3), (-2.0, 3.0), (-0.1, 0.1), (-8.0, 8.0), (-40.0, 1.0), (0.5, 0.5), (-1.5, -1.5)]
    cases += [tuple(sorted(rng.normal(0, 4, 2))) for _ in range(200)]
    l = torch.tensor([c[0] for c in cases], dtype=torch.float64)
    u = torch.tensor([c[1] for c in cases], dtype=torch.float64)
    lam, c0, e = _deepz_sigmoid(l, u)
    assert (e >= 0).all() and (lam > 0).all()
    assert (e[l == u] == 0).all()
    t = torch.linspace(0, 1, 2001, dtype=torch.float64)[:, None]
    z = l + t * (u - l)  # (2001, n)
    s = torch.sigmoid(z)
    lin = lam * z + c0
    viol = torch.maximum(s - (lin + e), (lin - e) - s)
    assert viol.max().item() <= 1e-12, viol.max().item()


def _nets(tmp_path):
    out = []
    for kind, fn in (("sig", sigmoid_net), ("tanh", tanh_net)):
        for hidden in ((8,), (8, 8)):
            model, _ = fn(seed=11, hidden=hidden)
            out.append((f"{kind}{len(hidden)}", load_graph(save(model, tmp_path / f"{kind}{len(hidden)}.onnx"))))
    return out


def _fold_L(problem, out) -> float:
    C, d, term = stack_objectives(problem)
    Ct = torch.as_tensor(C, dtype=torch.float64)
    c, G, r = out["c"].reshape(-1), out["G"].reshape(out["G"].shape[0], -1).to(torch.float64), out["r"].reshape(-1)
    L_rows = (Ct @ c - torch.as_tensor(d, dtype=torch.float64) - (G @ Ct.T).abs().sum(0) - Ct.abs() @ r).numpy()
    return combine_rows(L_rows, term)


@pytest.mark.parametrize("inter_kind", ["none", "ibp"])
def test_zono_sigmoid_sound(tmp_path, inter_kind):
    rng = np.random.default_rng(20261026)
    lines = []
    for name, g in _nets(tmp_path):
        for eps in (0.1, 0.5):
            c = rng.uniform(-1, 1, 2)
            obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
            box = Box(c - eps, c + eps)
            problem = Problem(g, box, [obj], f"{name}-{eps}")
            if inter_kind == "ibp":
                from nn_verifier.abstraction.ibp import IbpAbstraction

                inter = IbpAbstraction().intermediate(problem)
                for n in g.order:  # IBP Sigmoid = (σ(l), σ(u)) — 단조(base.interval_forward의 14-1 분기)
                    if g.nodes[n].op == "Sigmoid":
                        li, ui = inter.bounds[g.nodes[n].inputs[0]]
                        lo_, hi_ = inter.bounds[n]
                        assert np.allclose(lo_, 1 / (1 + np.exp(-li)), rtol=0, atol=1e-12), (name, n)
                        assert np.allclose(hi_, 1 / (1 + np.exp(-ui)), rtol=0, atol=1e-12), (name, n)
            else:
                inter = None
            g0, g1 = (np.linspace(box.lo[i], box.hi[i], 201) for i in range(2))
            xs = np.concatenate([np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2), rng.uniform(box.lo, box.hi, (5000, 2))])
            m = obj.value(g.forward(xs))
            m_min = float(np.min(m))
            zono = ZonoAbstraction()
            L_dz = zono.bound(problem, None, inter).L
            out_f = zono._forward(problem, inter, fold=True, collect=True)
            L_f = _fold_L(problem, out_f)
            lines.append(f"{name} eps {eps}: min {m_min:.5f} DeepZ L {L_dz:.5f} fold L {L_f:.5f}")
            for tag, L in (("deepz", L_dz), ("fold", L_f)):
                assert np.isfinite(L) and L <= m_min + _tol(m_min), (name, eps, tag, m_min, L)
            # 모든 텐서의 구간 ⊇ 표본 값(fold·DeepZ 둘 다)
            out_d = zono._forward(problem, inter, fold=False, collect=True)
            with torch.no_grad():
                vals = g.run(torch.from_numpy(xs.astype(np.float32)), keep_all=True)
            for tag, out in (("fold", out_f), ("deepz", out_d)):
                for t, (l, u) in out["bounds"].items():
                    v = vals[t].reshape(len(xs), -1).double().numpy()
                    lo, hi = l.reshape(-1).cpu().numpy(), u.reshape(-1).cpu().numpy()
                    assert (v >= lo - _tol(lo)).all() and (v <= hi + _tol(hi)).all(), (name, eps, tag, t)
            # Sigmoid 입력은 eager 구간 계산 대상(act_inputs) — segs에 기록
            sig_in = [g.nodes[n].inputs[0] for n in g.order if g.nodes[n].op == "Sigmoid"]
            assert [s["tensor"] for s in zono._forward(problem, inter)["segs"]] == sig_in
    print("\n" + "\n".join(lines))


# ---------------------------------------------------------------- 분할 규칙


def _relu_wide_net(tmp_path, n_in: int = 792):
    r = np.random.default_rng(2)
    W1, b1 = r.normal(0, 0.1, (6, n_in)).astype(np.float32), r.normal(0, 0.1, 6).astype(np.float32)
    W2, b2 = r.normal(0, 1, (2, 6)).astype(np.float32), r.normal(0, 0.1, 2).astype(np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["h"]),
        helper.make_node("Gemm", ["h", "W2", "b2"], ["y"], transB=1),
    ]
    return load_graph(save(make_model(nodes, {"W1": W1, "b1": b1, "W2": W2, "b2": b2}, [1, n_in]), tmp_path / "wide.onnx"))


def test_split_effective_dim(tmp_path):
    rng = np.random.default_rng(3)
    lo = rng.uniform(-1, 1, 792)
    hi = lo.copy()
    var = rng.choice(792, 8, replace=False)
    hi[var] += 0.05
    box = Box(lo, hi)
    assert effective_input_dim(box) == 8 and box.lo.size == 792
    assert isinstance(resolve_split("auto", effective_input_dim(box)), InputBisect)
    assert isinstance(resolve_split("auto", box.lo.size), ActivationSplit)  # 선언 차원으로는 종전대로 activation
    full = Box(lo, lo + 0.05)
    assert effective_input_dim(full) == 792  # 모든 폭 > 0 → 선언 차원과 같다(종전 결과)
    assert isinstance(resolve_split("auto", effective_input_dim(Box(lo[:5], lo[:5] + 1))), InputBisect)
    assert isinstance(resolve_split("auto", AUTO_INPUT_DIM + 1), ActivationSplit)
    # verify 경로: ReLU 망(선언 792, 실질 8) split="auto" → input_bisect, scope에 선언·실질 차원
    g = _relu_wide_net(tmp_path)
    obj = Objective(np.array([[1.0, -1.0]]), np.array([-1e3]))  # 쉬운 목적(뿌리에서 끝나도 scope는 같다)
    r = verify(Problem(g, box, [obj], "wide"), split="auto", attack=None, inter="ibp", budget=Budget(30, 200))
    assert r.scope["split"] == "input_bisect" and r.scope["split_rule"] == "auto"
    assert r.scope["split_input_dim"] == {"declared": 792, "effective": 8} and "split_fallback" not in r.scope
    r_full = verify(Problem(g, full, [obj], "wide-full"), split="auto", attack=None, inter="ibp", budget=Budget(30, 200))
    assert r_full.scope["split"] == "activation_split" and "split_input_dim" not in r_full.scope  # 종전 그대로
    # ReLU 0개 망: activation(None·auto→activation 포함)이 InputBisect로 후퇴, ReLU 망은 그대로
    gs = load_graph(save(sigmoid_net()[0], tmp_path / "sig.onnx"))
    for rule, dim in (("activation", 2), (None, 2), ("auto", 100)):
        s = resolve_split(rule, dim, graph=gs)
        assert isinstance(s, InputBisect) and s.fallback_reason == "no_relu", rule
    assert resolve_split("input", 2, graph=gs).fallback_reason is None
    assert isinstance(resolve_split("activation", 2, graph=g), ActivationSplit)
    assert isinstance(resolve_split("activation", 2), ActivationSplit)  # graph 없음 = 종전


def _linear_or_problem(tmp_path) -> Problem:
    """y = (x, −x), x ∈ [−1, 1], m = max(y1 + 0.5, y2 + 0.5) ≥ 0.5 > 0 — 행마다 최소 −0.5라 뿌리 L = −0.5(논리합 max의 한계)."""
    nodes = [helper.make_node("Gemm", ["x", "W", "b"], ["y"], transB=1)]
    model = make_model(nodes, {"W": np.array([[1.0], [-1.0]]), "b": np.zeros(2)}, [1, 1])
    g = load_graph(save(model, tmp_path / "lin_or.onnx"))
    return Problem(g, Box(np.array([-1.0]), np.array([1.0])), [Objective(np.eye(2), np.array([-0.5, -0.5]))], "lin_or")


def test_split_no_relu_verify(tmp_path):
    p = _linear_or_problem(tmp_path)
    old = verify(p, split=ActivationSplit(), attack=None, inter="ibp", budget=Budget(30, 200))
    assert old.status is Status.UNKNOWN and old.reason == "no_split_candidates"  # ReLU 0개 + 활성 분할 = 종전 동작
    for rule in ("activation", None, "auto"):
        r = verify(p, split=rule, attack=None, inter="ibp", budget=Budget(30, 200))
        assert r.status is Status.VERIFIED and r.reason == "bab_exhausted", (rule, r.status, r.reason)
        assert r.scope["split"] == "input_bisect"
        # auto는 입력 차원 1 ≤ AUTO_INPUT_DIM이라 처음부터 input(후퇴 아님) — 후퇴 표시는 activation 규칙일 때만
        assert r.scope.get("split_fallback") == (None if rule == "auto" else "no_relu"), rule


def test_split_no_relu_sigmoid_verify(tmp_path):
    """Sigmoid 망(ReLU 0개)도 같은 후퇴 — IBP(interval_forward)·CROWN(_back_act)의 Sigmoid 규칙이 있어야 돈다."""
    gs = load_graph(save(sigmoid_net(seed=5)[0], tmp_path / "sig.onnx"))
    c = np.array([0.1, -0.2])
    y0 = gs.forward(c)[0]
    obj = Objective(np.array([[1.0, 0.0]]), np.array([float(y0[0]) - 10.0]))  # 쉬운 목적
    r = verify(Problem(gs, Box(c - 0.1, c + 0.1), [obj], "sig"), split="activation", attack=None, inter="ibp", budget=Budget(30, 200))
    assert r.status is Status.VERIFIED
    assert r.scope["split"] == "input_bisect" and r.scope["split_fallback"] == "no_relu"
