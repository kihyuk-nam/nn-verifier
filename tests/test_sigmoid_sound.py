"""순서 14-1 — Sigmoid 완화의 건전성(개발 규칙 §2-3): (1) sigmoid_relaxation의 두 선이 구간 전체에서 σ를 감싼다(볼록·오목·혼합·폭 0, 임의 α)
(2) toy Sigmoid 망(Gemm-Sigmoid 사슬)에서 CROWN L ≤ 격자·표본 최소(α 0회·5회, IBP·CROWN 중간 구간) — test_sigmoid_sound_grid
(3) K = 2 InterStack 되밀기 = 조각별 되밀기(배치 등가)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from onnx import helper

from _nets import make_model, save
from nn_verifier.abstraction.base import Inter, InterStack, backward, sigmoid_relaxation, stack_objectives, act_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem


def sigmoid_chain(rng: np.random.Generator, n_in: int, hidden: list[int], n_out: int, scale: float = 1.0):
    """Gemm-Sigmoid 사슬(은닉층마다 Sigmoid) ONNX."""
    dims = [n_in] + hidden + [n_out]
    nodes, inits, prev = [], {}, "x"
    for i in range(len(dims) - 1):
        W = (scale * rng.normal(0, 1, (dims[i + 1], dims[i]))).astype(np.float32)
        b = rng.normal(0, 0.5, dims[i + 1]).astype(np.float32)
        inits[f"W{i}"], inits[f"b{i}"] = W, b
        last = i == len(dims) - 2
        z = "y" if last else f"z{i}"
        nodes.append(helper.make_node("Gemm", [prev, f"W{i}", f"b{i}"], [z], transB=1))
        if not last:
            nodes.append(helper.make_node("Sigmoid", [z], [f"h{i}"]))
            prev = f"h{i}"
    return make_model(nodes, inits, [1, n_in])


def test_sigmoid_relaxation_sound():
    rng = np.random.default_rng(141)
    n = 20000
    l = torch.as_tensor(rng.uniform(-12, 12, n))
    u = l + torch.as_tensor(rng.uniform(0, 12, n))
    u[:500] = l[:500]  # 폭 0
    l[500:1000] = -torch.as_tensor(rng.uniform(0, 8, 500))
    u[500:1000] = torch.as_tensor(rng.uniform(0, 8, 500))  # 혼합
    u[1000:1500] = -torch.as_tensor(rng.uniform(0, 8, 500))
    l[1000:1500] = u[1000:1500] - torch.as_tensor(rng.uniform(0, 6, 500))  # 볼록
    l[1500:2000] = torch.as_tensor(rng.uniform(0, 8, 500))
    u[1500:2000] = l[1500:2000] + torch.as_tensor(rng.uniform(0, 6, 500))  # 오목
    grid = torch.linspace(0, 1, 257, dtype=torch.float64)
    for alpha in (0.5, torch.zeros(n, dtype=torch.float64), torch.ones(n, dtype=torch.float64), torch.as_tensor(rng.uniform(0, 1, n))):
        lam_lo, icpt_lo, lam_up, icpt_up = sigmoid_relaxation(l, u, alpha)
        assert torch.isfinite(lam_lo).all() and torch.isfinite(icpt_lo).all() and torch.isfinite(lam_up).all() and torch.isfinite(icpt_up).all()
        z = l[:, None] + grid[None, :] * (u - l)[:, None]  # (n, 257) 구간 전체
        s = torch.sigmoid(z)
        lo = lam_lo[:, None] * z + icpt_lo[:, None]
        up = lam_up[:, None] * z + icpt_up[:, None]
        tol = 1e-12
        assert float((lo - s).max()) <= tol, float((lo - s).max())
        assert float((s - up).max()) <= tol, float((s - up).max())
    # 기본 α = 0.5: 혼합 구간에서 끝점 통과 접선·현이 σ에 닿는다(느슨하지 않음) — 하한은 (u, σ(u))·상한은 (l, σ(l))에서 간격 ≈ 0
    lam_lo, icpt_lo, lam_up, icpt_up = sigmoid_relaxation(l[500:1000], u[500:1000], 0.5)
    su, sl = torch.sigmoid(u[500:1000]), torch.sigmoid(l[500:1000])
    assert float((su - (lam_lo * u[500:1000] + icpt_lo)).abs().max()) < 1e-9
    assert float(((lam_up * l[500:1000] + icpt_up) - sl).abs().max()) < 1e-9


def _samples(box: Box, rng, n=20000):
    xs = rng.uniform(box.lo, box.hi, (n, box.lo.size))
    if box.lo.size == 2:  # 2-D는 201×201 격자도
        g = np.linspace(0, 1, 201)
        gx, gy = np.meshgrid(box.lo[0] + g * (box.hi[0] - box.lo[0]), box.lo[1] + g * (box.hi[1] - box.lo[1]))
        xs = np.vstack([xs, np.stack([gx.ravel(), gy.ravel()], 1)])
    return xs


@pytest.mark.parametrize("inter_kind", ["ibp", "crown"])
def test_sigmoid_sound_grid(tmp_path, inter_kind):
    rng = np.random.default_rng(1414)
    failures, gaps, n_checks = [], [], 0
    for net_id in range(30):
        n_in = int(rng.integers(2, 5))
        hidden = [int(rng.integers(3, 9)) for _ in range(int(rng.integers(1, 4)))]
        n_out = int(rng.integers(1, 4))
        model = sigmoid_chain(rng, n_in, hidden, n_out, scale=float(rng.choice([0.5, 1.0, 3.0])))
        g = load_graph(save(model, tmp_path / f"sig{net_id}.onnx"))
        assert [g.nodes[n].op for n in g.order].count("Sigmoid") == len(hidden)
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        for eps in (0.05, 0.3, 1.0, 3.0):
            c = rng.uniform(-1, 1, n_in)
            box = Box(c - eps, c + eps)
            m_min = float(obj.value(g.forward(_samples(box, rng))).min())
            problem, inter = prepare(Problem(g, box, [obj], f"sig{net_id}"), "crown", inter=inter_kind)
            for env in (IbpAbstraction(), CrownAbstraction(alpha_iters=0), CrownAbstraction(alpha_iters=5)):
                L = env.bound(problem, None, inter).L
                n_checks += 1
                gaps.append(m_min - L)
                assert np.isfinite(L)
                if m_min < L - 1e-6 * (1 + abs(m_min)):
                    failures.append(
                        f"net {net_id} eps={eps} inter={inter_kind} {env.name} a{getattr(env, 'alpha_iters', '')}: min {m_min:.6g} < L {L:.6g}"
                    )
    print(f"\n{n_checks} checks; median gap {np.median(gaps):.3g}, max gap {np.max(gaps):.3g}")
    assert not failures, "\n".join(failures)


def test_sigmoid_alpha_improves(tmp_path):
    """α 5회가 α 0회(CROWN 기본 접점)보다 나쁘지 않다(행별 최선 유지) — 평균적으로는 좋아진다."""
    rng = np.random.default_rng(77)
    better, worse = 0, 0
    for net_id in range(10):
        model = sigmoid_chain(rng, 3, [6, 6], 2, scale=2.0)
        g = load_graph(save(model, tmp_path / f"a{net_id}.onnx"))
        obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
        c = rng.uniform(-1, 1, 3)
        problem, inter = prepare(Problem(g, Box(c - 1.0, c + 1.0), [obj], "a"), "crown")
        L0 = CrownAbstraction(alpha_iters=0).bound(problem, None, inter).L
        L5 = CrownAbstraction(alpha_iters=5).bound(problem, None, inter).L
        assert L5 >= L0 - 1e-12, (net_id, L0, L5)
        better += L5 > L0 + 1e-12
        worse += L5 < L0 - 1e-12
    assert worse == 0 and better >= 5, (better, worse)


def test_sigmoid_batch_equivalence(tmp_path):
    """K = 2 InterStack 되밀기(조각별 구간·α)가 조각별 K = 1 되밀기와 같은 값(배치 등가, 순서 10-1 규칙의 Sigmoid 확장)."""
    rng = np.random.default_rng(99)
    model = sigmoid_chain(rng, 3, [5, 4], 2)
    g = load_graph(save(model, tmp_path / "b.onnx"))
    obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
    c = rng.uniform(-1, 1, 3)
    problem, inter = prepare(Problem(g, Box(c - 1.0, c + 1.0), [obj], "b"), "crown")
    names = act_inputs(g)
    assert len(names) == 2
    C, d, _ = stack_objectives(problem)
    pieces = [Inter({t: (l * 0.9, u * 0.9) for t, (l, u) in inter.bounds.items()}), inter]
    alpha = {t: torch.as_tensor(rng.uniform(0, 1, (2, *g.shapes[t][1:]))) for t in names}
    lam2, c2 = backward(g, C, d, InterStack.of(pieces, names), alpha=alpha)
    for k in range(2):
        lam1, c1 = backward(g, C, d, pieces[k], alpha={t: alpha[t][k] for t in names})
        R = C.shape[0]
        assert torch.allclose(lam2[k * R : (k + 1) * R], lam1, rtol=1e-12, atol=1e-12)
        assert torch.allclose(c2[k * R : (k + 1) * R], c1, rtol=1e-12, atol=1e-12)
