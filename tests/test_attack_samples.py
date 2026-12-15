"""순서 6d — DECISIONS -54(무작위 표본 최선점 시작)·-55(하위 조각 공격 예산 축소):
(a) test_sat에서 표본이 곧 후보(stop found_sample, recheck 통과) (b) ACAS 3_2 prop_2(경사 공격이 놓치던 경계 사례, #6c)를 표본 시작으로
찾는다 (c) 표본 평가는 time_s의 30 %를 넘지 않는다 (d) samples=0이면 이전 동작 (e) verify의 하위 조각 공격 예산이 min(0.2 s, 남은×0.02)·
patience 3으로 payload에 기록되고 하위 공격 시간 비중이 뿌리 제외 50 % 미만."""

from __future__ import annotations

import time

import pytest

from conftest import acas_problem, testbench_problem as tb_problem
from nn_verifier.attack import Apgd, Fgsm, Pgd
from nn_verifier.bab import Budget, verify
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.result import Status, recheck


@pytest.mark.parametrize("attack", [Fgsm(), Pgd(), Apgd()])
def test_attack_samples_test_sat(test_dir, attack):
    p = tb_problem(test_dir, "test_sat")
    cand, _ = attack.run(p, time_s=5.0)
    st = attack.last_stats
    assert cand is not None and st["stop"] == "found_sample" and st["samples"] >= 1 and st["restarts"] == 0
    assert recheck(p, cand.x)[0]


@pytest.mark.parametrize("attack", [Pgd(), Apgd()])
def test_attack_samples_boundary_case(acas_dir, attack):
    """3_2 prop_2: 정답 sat(m ≈ −4e-4), #6c에서 세 공격 모두 놓침; 무작위 2만 점은 #3에서 잡음."""
    p = acas_problem(acas_dir, "3_2", 2)
    cand, _ = attack.run(p, time_s=10.0)
    st = attack.last_stats
    print(f"\n{attack.name} 3_2 prop_2: stop {st['stop']}, samples {st['samples']}, sample_U_min {st.get('sample_U_min')}, U {st['U_best']:.6f}")
    assert cand is not None, st
    assert recheck(p, cand.x)[0]


def test_attack_samples_time_cap(toy_problem):
    a = Apgd(samples=10**7)  # 다 평가하면 수십 초 — 30 % 상한이 끊어야 한다
    t0 = time.perf_counter()
    a.run(toy_problem, time_s=1.0, patience=10**9)
    dt = time.perf_counter() - t0
    st = a.last_stats
    assert st["sample_time_s"] <= 0.3 * 1.0 + 0.1 and st["samples"] < 10**7 and 0.9 <= dt <= 1.3


def test_attack_samples_off(toy_problem):
    a = Pgd(samples=0)
    a.run(toy_problem, time_s=0.3)
    assert a.last_stats["samples"] == 0 and a.last_stats["stop"] in ("patience", "time")


def test_child_attack_budget(test_dir):
    """test_unsat 20 s: 하위 조각 공격 예산 min(0.05 s, 남은×0.02)·patience 1(순서 7a 확정, DECISIONS -56; 6d까지는 0.2 s·3) —
    공격 시간이 뿌리 예산(2 s) + 하위 조각 수 × 0.1 s 이하, 조각 수가 순서 6b 설정(≈ 23조각/20 s)보다 많다."""
    pu = tb_problem(test_dir, "test_unsat")
    r = verify(pu, abstraction=CrownAbstraction(beta_iters=20), attack=Apgd(), budget=Budget(20, 5000))
    a = r.payload["attack"]
    st = r.payload["stats"]
    print(
        f"\ntest_unsat 20 s: {r.status} domains {st['domains']} attack {a['time_s']:.1f}s / {st['time_s']:.1f}s, "
        f"stops {a['stops']}, child_budget {a['child_budget']}"
    )
    assert r.status is not Status.FALSIFIED
    assert a["child_budget"] == {"max_s": 0.05, "frac": 0.02, "patience": 1}
    assert a["time_s"] <= 2.0 + 0.5 + 0.1 * (a["runs"] - 1)
    assert st["domains"] >= 40
