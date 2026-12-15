"""순서 4 — α 최적화(최종 목적만): 무작위 사슬 망 30개에서 CROWN(α=0) ≤ α-CROWN(alpha_iters=20) ≤ LP + 1e-6; toy는 α와 무관하게 −0.05."""

from __future__ import annotations

import numpy as np
import pytest

from _nets import random_chain_net, save
from test_lp_dominates_crown import triangle_lp
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem


def test_alpha_crown(tmp_path):
    rng = np.random.default_rng(11)
    gains = []
    for net_id in range(30):
        model, layers, n_out = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"a{net_id}.onnx"))
        c, eps = rng.uniform(-1, 1, g.input_dim), float(rng.choice([0.05, 0.25, 1.0]))
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        problem, inter = prepare(
            Problem(g, Box(c - eps, c + eps), [obj], f"a{net_id}"), "crown", inter="ibp"
        )  # 사양 §4.3·§5 수치는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
        L0 = CrownAbstraction(alpha_iters=0).bound(problem, None, inter).L
        br = CrownAbstraction(alpha_iters=20).bound(problem, None, inter)
        L_lp = triangle_lp(layers, inter, problem.input_set, obj)
        assert L0 - 1e-9 <= br.L, f"net {net_id}: α-CROWN {br.L} < CROWN {L0}"
        assert br.L <= L_lp + 1e-6, f"net {net_id}: α-CROWN {br.L} > LP {L_lp}"
        assert all(0.0 <= a.min() and a.max() <= 1.0 for a in br.alpha.values())
        gains.append((br.L - L0, L_lp - L0))
    gains = np.array(gains)
    print(
        f"\n30 nets: α gain (α-CROWN − CROWN) median {np.median(gains[:, 0]):.3g}, LP gap (LP − CROWN) median {np.median(gains[:, 1]):.3g}; "
        f"α closed {100 * np.mean(gains[:, 0] / np.maximum(gains[:, 1], 1e-12)):.0f}% of the gap on average"
    )


def test_alpha_crown_toy(toy_problem):
    problem, inter = prepare(toy_problem, "crown", inter="ibp")
    for it in (0, 20):
        br = CrownAbstraction(alpha_iters=it).bound(problem, None, inter)
        assert br.L == pytest.approx(-0.05, abs=1e-6)
