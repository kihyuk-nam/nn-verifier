"""순서 4 — 격자 대조: 무작위 소형 사슬 망 30개(입력 2), ε ∈ {0.25, 1.0}, 예산 10 s. VERIFIED면 격자 201² 최소 m > 0,
FALSIFIED면 반례가 recheck 통과. 잘못된 인증 0건이 절대 조건. test_sat → FALSIFIED, test_unsat → VERIFIED 또는 UNKNOWN/TIMEOUT."""

from __future__ import annotations

from collections import Counter

import numpy as np

from _nets import random_chain_net, save
from conftest import testbench_problem as tb_problem
from nn_verifier.attack import Pgd
from nn_verifier.bab import Budget, verify
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Counterexample, Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem


def _grid_min(problem: Problem) -> float:
    box = problem.input_set
    g0, g1 = (np.linspace(box.lo[i], box.hi[i], 201) for i in range(2))
    xs = np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)
    y = problem.graph.forward(xs)
    return float(np.min([o.value(y) for o in problem.objectives], axis=0).min())


def test_bab_sound(tmp_path):
    rng = np.random.default_rng(20260928)
    counts, wrong, n_nets = Counter(), [], 0
    while n_nets < 30:
        model, layers, n_out = random_chain_net(rng)
        if layers[0][0].shape[1] != 2:
            continue
        n_nets += 1
        g = load_graph(save(model, tmp_path / f"n{n_nets}.onnx"))
        for eps in (0.25, 1.0):
            c = rng.uniform(-1, 1, 2)
            rows = int(rng.integers(1, 3))
            obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
            p = Problem(g, Box(c - eps, c + eps), [obj], f"n{n_nets}_eps{eps}")
            r = verify(p, abstraction=CrownAbstraction(beta_iters=10), attack=Pgd(steps=50, restarts=3), budget=Budget(10, 2000))
            counts[r.status.value] += 1
            gm = _grid_min(p)
            if r.status is Status.VERIFIED and gm <= 0:
                wrong.append((p.id, r.reason, gm))
            if r.status is Status.FALSIFIED:
                cx = Counterexample.from_dict(r.payload["counterexample"])
                ok, _, _ = recheck(p, cx.x)
                assert ok, p.id
    print(f"\n60 problems: {dict(counts)}")
    assert not wrong, f"WRONG CERTIFICATION: {wrong}"


def test_bab_test_sat_unsat(test_dir):
    ps = tb_problem(test_dir, "test_sat")
    r = verify(ps, attack=Pgd(step_frac=0.01), budget=Budget(60))
    assert r.status is Status.FALSIFIED and r.to_vnncomp() == "sat"
    assert recheck(ps, Counterexample.from_dict(r.payload["counterexample"]).x)[0]
    pu = tb_problem(test_dir, "test_unsat")
    r = verify(pu, abstraction=CrownAbstraction(beta_iters=20), attack=Pgd(step_frac=0.01), budget=Budget(60, 5000))
    print(
        f"\ntest_unsat: {r.status} {r.reason} domains {r.payload['stats']['domains']} depth {r.payload['stats']['max_depth']} "
        f"L_root {r.payload['bound']['L_root']:.5f} time {r.time_s:.1f}s"
    )
    assert r.status is not Status.FALSIFIED, "test_unsat falsified — soundness bug"
    assert r.status in (Status.VERIFIED, Status.UNKNOWN, Status.TIMEOUT)
