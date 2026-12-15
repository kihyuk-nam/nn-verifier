"""순서 2 — 삼각 완화 LP(같은 IBP 중간 구간) ≥ CROWN(α=0). 사슬 망 30개 + toy(LP = −0.05)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import linprog

from _nets import random_chain_net, save
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem


def triangle_lp(layers, inter, box: Box, obj: Objective, znames: list[str] | None = None) -> float:
    """min t  s.t. t ≥ Cᵢ·y − dᵢ, z₁ = W₁x + b₁, zₖ₊₁ = Wₖ₊₁hₖ + b, y = W_L h + b,
    h = 0 (u ≤ 0) | h = z (l ≥ 0) | h ≥ 0, h ≥ z, h ≤ λ(z − l) (불안정), x ∈ box.  변수 순서 [x, (z,h)…, y, t]."""
    dims = [layers[0][0].shape[1]] + [W.shape[0] for W, _ in layers]
    n_hidden = len(layers) - 1
    off, pos = {}, 0
    off["x"], pos = pos, pos + dims[0]
    for k in range(n_hidden):
        off[f"z{k}"], pos = pos, pos + dims[k + 1]
        off[f"h{k}"], pos = pos, pos + dims[k + 1]
    off["y"], pos = pos, pos + dims[-1]
    off["t"], nv = pos, pos + 1
    A_eq, b_eq, A_ub, b_ub = [], [], [], []

    def row():
        return np.zeros(nv)

    for k, (W, b) in enumerate(layers):  # 선형층 등식
        src = "x" if k == 0 else f"h{k - 1}"
        dst = "y" if k == n_hidden else f"z{k}"
        for j in range(W.shape[0]):
            r = row()
            r[off[dst] + j] = 1.0
            r[off[src] : off[src] + W.shape[1]] -= W[j].astype(np.float64)
            A_eq.append(r)
            b_eq.append(float(b[j]))
    for k in range(n_hidden):  # ReLU 삼각 완화
        l, u = (a.ravel() for a in inter.bounds[(znames or [f"z{i}" for i in range(n_hidden)])[k]])
        for j in range(dims[k + 1]):
            zi, hi = off[f"z{k}"] + j, off[f"h{k}"] + j
            if u[j] <= 0:
                r = row()
                r[hi] = 1
                A_eq.append(r)
                b_eq.append(0.0)
            elif l[j] >= 0:
                r = row()
                r[hi] = 1
                r[zi] = -1
                A_eq.append(r)
                b_eq.append(0.0)
            else:
                lam = u[j] / (u[j] - l[j])
                r = row()
                r[hi] = -1
                A_ub.append(r)
                b_ub.append(0.0)  # h ≥ 0
                r = row()
                r[zi] = 1
                r[hi] = -1
                A_ub.append(r)
                b_ub.append(0.0)  # h ≥ z
                r = row()
                r[hi] = 1
                r[zi] = -lam
                A_ub.append(r)
                b_ub.append(-lam * l[j])  # h ≤ λ(z−l)
    for i in range(obj.rows):  # t ≥ Cᵢ·y − dᵢ
        r = row()
        r[off["y"] : off["y"] + dims[-1]] = obj.C[i]
        r[off["t"]] = -1
        A_ub.append(r)
        b_ub.append(float(obj.d[i]))
    bounds = [(None, None)] * nv
    for j in range(dims[0]):
        bounds[off["x"] + j] = (box.lo[j], box.hi[j])
    cost = row()
    cost[off["t"]] = 1
    res = linprog(cost, A_ub=np.array(A_ub), b_ub=b_ub, A_eq=np.array(A_eq), b_eq=b_eq, bounds=bounds, method="highs")
    assert res.status == 0, res.message
    return float(res.fun)


def test_lp_dominates_crown(tmp_path):
    rng = np.random.default_rng(7)
    rows_out = []
    for net_id in range(30):
        model, layers, n_out = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"c{net_id}.onnx"))
        c, eps = rng.uniform(-1, 1, g.input_dim), float(rng.choice([0.05, 0.25, 1.0]))
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        problem, inter = prepare(
            Problem(g, Box(c - eps, c + eps), [obj], f"c{net_id}"), "crown", inter="ibp"
        )  # 사양 §4.3·§5 수치는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
        L_crown = CrownAbstraction(alpha_iters=0).bound(problem, None, inter).L
        L_lp = triangle_lp(layers, inter, problem.input_set, obj)
        rows_out.append((net_id, L_lp, L_crown))
        assert L_lp >= L_crown - 1e-6, f"net {net_id}: LP {L_lp} < CROWN {L_crown}"
    gaps = np.array([a - b for _, a, b in rows_out])
    print(f"\n30 nets: LP − CROWN  min {gaps.min():.3g}, median {np.median(gaps):.3g}, max {gaps.max():.3g}")


def test_lp_toy(toy_graph, toy_paths):
    from nn_verifier.spec.vnnlib import load_box

    obj = Objective([[1.0]], [0.0])
    problem, inter = prepare(Problem(toy_graph, load_box(toy_paths[1], 2), [obj], "toy"), "crown", inter="ibp")
    layers = [
        (toy_graph.nodes["z"].params["W"], toy_graph.nodes["z"].params["b"]),
        (toy_graph.nodes["y"].params["W"], toy_graph.nodes["y"].params["b"]),
    ]
    assert triangle_lp(layers, inter, problem.input_set, obj, ["z"]) == pytest.approx(-0.05, abs=1e-6)
