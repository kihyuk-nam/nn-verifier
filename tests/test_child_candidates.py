"""순서 8b′(DECISIONS -69) — 하위 조각 후보점 검사: (1) 어파인 망(ReLU 없음)에서는 하한의 꼭짓점이 정확한 최소점이라 반례가 있으면 후보점이
반드시 찾는다(reason "candidate", recheck 통과); (2) child_mode="attack"은 이전 방식과 같다(toy 조각 5, 결과 동일); (3) 부모 최선점은 자식
상자 안으로 투영되어 이어진다; (4) ACAS 1_9 prop_7(정답 sat, 8b 186에서 timeout)을 후보점 검사가 30 s 안에 falsified로 끝낸다(실측 근거)."""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper

from _nets import make_model, save
from conftest import benchmark_dir
from nn_verifier.attack import Apgd, Pgd
from nn_verifier.bab import Budget, Domain, InputBisect, verify
from nn_verifier.bab.loop import _candidates
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.result import Counterexample, Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem
from nn_verifier.spec.vnnlib import load_cases


def _affine_problem(tmp_path) -> Problem:
    """y = W x + b (2 → 1), 상자 [−1, 1]²: m(y) = y − d. 중심에서 m > 0, 꼭짓점 (−1, −1)에서 m < 0 → 반례는 있지만 표본 없이는 안 보임."""
    W = np.array([[0.6, 0.5]], dtype=np.float32)
    b = np.array([1.0], dtype=np.float32)
    nodes = [helper.make_node("Gemm", ["x", "W", "b"], ["y"], transB=1)]
    model = make_model(nodes, {"W": W, "b": b}, [1, 2], out_name="y")
    g = load_graph(save(model, tmp_path / "affine.onnx"))
    # m = y − 0.05: 중심 y = 1.0 → m = 0.95 > 0; 꼭짓점 (−1, −1) y = −0.1 → m = −0.15 < 0
    return Problem(g, Box([-1.0, -1.0], [1.0, 1.0]), [Objective(np.array([[1.0]]), np.array([0.05]))], "affine")


def test_child_candidates_affine(tmp_path):
    p = _affine_problem(tmp_path)
    r = verify(
        p, split="input", abstraction=CrownAbstraction(beta_iters=0), attack=None, inter="ibp", budget=Budget(30, 100), child_mode="candidates"
    )
    assert r.status is Status.FALSIFIED and r.reason == "candidate"
    cx = Counterexample.from_dict(r.payload["counterexample"])
    ok, _, _ = recheck(p, cx.x)
    assert ok and p.input_set.contains(cx.x)
    st = r.payload["attack"]["candidates"]
    assert st["hits"] == 1 and st["rejected"] == 0 and st["checked"] >= 2 and st["steps"] == 0
    assert r.scope["child_mode"] == "candidates" and r.scope["child_steps"] == 0
    # 이전 방식(attack)은 공격 객체가 없으면 하위 조각에서 반례를 못 찾고 계속 나눈다 → max_domains에 걸려 UNKNOWN(verified 아님)
    ra = verify(p, split="input", abstraction=CrownAbstraction(beta_iters=0), attack=None, inter="ibp", budget=Budget(30, 100), child_mode="attack")
    assert ra.status is not Status.VERIFIED and ra.status is not Status.FALSIFIED


def test_child_candidates_toy_same(toy_problem):
    """toy는 unsat(활성 분할 조각 5). 후보점 검사는 조각 수·판정을 바꾸지 않고, attack 모드는 이전과 같다."""
    rc = verify(
        toy_problem,
        abstraction=CrownAbstraction(beta_iters=20),
        attack=Pgd(steps=20, restarts=1, samples=0),
        inter="ibp",
        budget=Budget(60, 5000),
        child_mode="candidates",
    )
    ra = verify(
        toy_problem,
        abstraction=CrownAbstraction(beta_iters=20),
        attack=Pgd(steps=20, restarts=1, samples=0),
        inter="ibp",
        budget=Budget(60, 5000),
        child_mode="attack",
    )
    assert rc.status is ra.status is Status.VERIFIED and rc.reason == ra.reason == "bab_exhausted"
    assert rc.payload["stats"]["domains"] == ra.payload["stats"]["domains"] == 5
    assert rc.payload["attack"]["candidates"]["hits"] == 0 and "candidates" not in ra.payload["attack"]
    assert ra.payload["attack"]["runs"] > rc.payload["attack"]["runs"]  # attack 모드만 하위 조각에서 공격을 돌린다


def test_child_candidates_inherit(toy_problem):
    """부모 최선점이 자식 상자 밖이면 투영된다; 후보점 검사 뒤 자식의 x_best는 자기 상자 안."""
    problem, inter = prepare(toy_problem, "crown", inter="crown")
    env = CrownAbstraction()
    root = Domain(problem.input_set, [])
    root.x_best, root.U_best = np.array([0.25, 0.25]), 0.5  # 상자 모서리 점
    br = env.bound(problem, root, inter)
    kids = InputBisect(
        prepare_kw={"inter": "crown", "cone": True, "batch": 512, "inter_dtype": "float32", "inter_layers": None, "abstraction": "crown"}
    ).children(root, br, problem, inter)
    for k in kids:
        assert k.x_best is not None and k.box.contains(k.x_best)
        cb = env.bound(problem, k, inter)
        stats = {"checked": 0, "hits": 0, "rejected": 0, "steps": 0, "U_best": float("inf"), "time_s": 0.0}
        import torch

        cex = _candidates(problem, k, cb, Apgd(seed=0, samples=0), 3, stats, torch.Generator().manual_seed(0))
        assert cex is None and stats["checked"] == 3 and stats["steps"] == 3 and k.box.contains(k.x_best) and k.U_best < float("inf")


def test_child_candidates_acas():
    d = benchmark_dir("acasxu_2023")
    if d is None:
        pytest.skip("acasxu_2023 not downloaded")
    g = load_graph(d / "onnx" / "ACASXU_run2a_1_9_batch_2000.onnx.gz")
    p = load_cases(d / "vnnlib" / "prop_7.vnnlib.gz", g)[0]
    r = verify(
        p,
        split="auto",
        abstraction=CrownAbstraction(beta_iters=20),
        attack=Apgd(seed=0, samples=20000),
        inter="crown",
        budget=Budget(60, 100000),
        child_mode="candidates",
        child_steps=0,
    )
    print(
        f"\n1_9 prop_7 candidates: {r.status.value} {r.reason} domains {r.payload['stats']['domains']} time {r.time_s:.1f}s "
        f"candidates {r.payload['attack']['candidates']}"
    )
    assert r.status is Status.FALSIFIED and r.reason == "candidate"
    assert recheck(p, Counterexample.from_dict(r.payload["counterexample"]).x)[0]
