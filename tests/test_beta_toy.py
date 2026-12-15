"""순서 4 — toy에서 β 고정값 대입 L(HANDOFF-02 §4.3 표, 1e-6), β 최적화 L ∈ [β=0 값, 참 최소]·> 0, α는 toy에 영향 없음,
verify(toy) = VERIFIED(bab_exhausted)·분할 2회."""

from __future__ import annotations

import pytest

from nn_verifier.attack import Pgd
from nn_verifier.bab import ActivationSplit, Budget, Domain, MinLowerBoundFirst, Split, verify
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.prepare import prepare
from nn_verifier.result import Status

# (분할 목록, 고정 β, 기대 L, 참 최소)
TABLE = [
    ([], {}, -0.05, 0.10),
    ([Split(0, 0, -1)], {Split(0, 0, -1): 0.7}, 0.44, 0.50),
    ([Split(0, 0, +1)], {Split(0, 0, +1): 0.0}, -0.05, 0.10),
    ([Split(0, 0, +1), Split(0, 1, -1)], {Split(0, 0, +1): 0.0, Split(0, 1, -1): 1.0}, 0.50, 0.50),
    ([Split(0, 0, +1), Split(0, 1, +1)], {Split(0, 0, +1): 0.0, Split(0, 1, +1): 0.0}, 0.10, 0.10),
]


@pytest.mark.parametrize("splits,beta,expected,true_min", TABLE)
@pytest.mark.parametrize("alpha_iters", [0, 20])
def test_beta_toy(toy_problem, splits, beta, expected, true_min, alpha_iters):
    problem, inter = prepare(toy_problem, "crown", inter="ibp")  # 사양 §4.3·§5 수치는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
    d = Domain(problem.input_set, splits, beta=beta)
    br = CrownAbstraction(alpha_iters=alpha_iters, beta_iters=0).bound(problem, d, inter)  # β 고정 대입 경로
    assert br.L == pytest.approx(expected, abs=1e-6)
    assert br.L <= true_min + 1e-6
    assert all(v >= 0 for v in br.beta.values())


@pytest.mark.parametrize("splits,beta,expected,true_min", TABLE[1:])
def test_beta_toy_optimized(toy_problem, splits, beta, expected, true_min):
    problem, inter = prepare(toy_problem, "crown", inter="ibp")
    d = Domain(problem.input_set, splits, beta={s: 0.0 for s in splits})
    env = CrownAbstraction(alpha_iters=0, beta_iters=20)
    L0 = CrownAbstraction(beta_iters=0).bound(problem, d, inter).L  # β = 0 값
    br = env.bound(problem, d, inter)
    print(f"\nsplits {splits}: β=0 L {L0:.4f}, optimized L {br.L:.4f} (fixed-β table {expected}), β {br.beta}")
    assert L0 - 1e-9 <= br.L <= true_min + 1e-6
    if expected > 0:  # z₁ ≥ 0 조각은 β로 개선되지 않는다(−0.05, 표대로) — 더 나눠야 함
        assert br.L > 0 and br.L == pytest.approx(expected, abs=1e-3)
    else:
        assert br.L == pytest.approx(expected, abs=1e-6)
    assert all(v >= 0 for v in br.beta.values())


def test_toy_verify_bab(toy_problem):
    r = verify(
        toy_problem, MinLowerBoundFirst(), ActivationSplit(), CrownAbstraction(beta_iters=20), None, Pgd(), Budget(timeout_s=30), inter="ibp"
    )  # §4.3 표(분할 2회)는 IBP 중간 구간 기준
    print(
        f"\ntoy verify: {r.status} {r.reason} domains {r.payload['stats']['domains']} tree {len(r.payload['tree'])} "
        f"L_root {r.payload['bound']['L_root']:.4f} time {r.time_s:.3f}s"
    )
    assert r.status is Status.VERIFIED and r.reason == "bab_exhausted"
    assert r.to_vnncomp() == "unsat"
    n_split = sum(1 for n in r.payload["tree"] if n["status"] == "split")
    assert n_split == 2 and len(r.payload["tree"]) == 5  # 뿌리 + z₁ 분할 2 + (z₁≥0) 아래 z₂ 분할 2
    assert r.payload["tree"][1]["splits"] == [(0, 0, 1)] or r.payload["tree"][2]["splits"] == [(0, 0, 1)]
    assert r.payload["bound"]["L_root"] == pytest.approx(-0.05, abs=1e-6)
    assert r.payload["attack"]["U_best"] == pytest.approx(0.10, abs=1e-4)
