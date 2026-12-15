"""순서 6a — 공격 시간 예산 재시작(H3-3): (a) time_s=0.5에서 경과 시간이 0.5 s + 한 스텝 이내 (b) test_unsat에서 patience로
조기 종료하고 후보 없음 (c) 같은 seed면 같은 결과(patience 종료는 결정적). PGD 기본 step_frac = 0.01."""

from __future__ import annotations

import time

import numpy as np
import pytest

from conftest import testbench_problem as tb_problem
from nn_verifier.attack import Apgd, Fgsm, Pgd


def test_pgd_default_step():
    assert Pgd().step_frac == 0.01


@pytest.mark.parametrize("attack", [Fgsm(), Pgd(), Apgd()])
def test_attack_budget_time(toy_problem, attack):
    """(a) 마감 준수: patience를 무한으로 두면 시간이 유일한 종료 조건 — 0.5 s 근처에서 끝난다(초과는 한 스텝 + 오버헤드)."""
    t0 = time.perf_counter()
    cand, _ = attack.run(toy_problem, time_s=0.5, patience=10**9)
    dt = time.perf_counter() - t0
    st = attack.last_stats
    print(f"\n{attack.name}: {dt:.3f}s, restarts {st['restarts']}, steps {st['steps']}, stop {st['stop']}, U_best {st['U_best']:.4f}")
    assert cand is None and st["stop"] == "time" and st["restarts"] >= 2
    assert 0.45 <= dt <= 0.5 + 0.25


@pytest.mark.parametrize("attack", [Fgsm(), Pgd(), Apgd()])
def test_attack_budget_patience(test_dir, attack):
    """(b) test_unsat(반례 없음): 20회 연속 무개선이면 시간(20 s)이 남아도 멈추고 후보는 없다."""
    p = tb_problem(test_dir, "test_unsat")
    t0 = time.perf_counter()
    cand, _ = attack.run(p, time_s=20.0, patience=20)
    dt = time.perf_counter() - t0
    st = attack.last_stats
    print(f"\n{attack.name} test_unsat: {dt:.2f}s, restarts {st['restarts']}, stop {st['stop']}, U_best {st['U_best']:.5f}")
    assert cand is None and st["U_best"] > 0
    assert st["stop"] == "patience" and dt < 20.0 and st["restarts"] >= 21


@pytest.mark.parametrize("attack_cls", [Fgsm, Pgd, Apgd])
def test_attack_budget_seed(toy_problem, attack_cls):
    """(c) 같은 seed → 같은 시작점 열 → patience 종료면 재시작 수·x·U가 같다(toy는 중심에서 참 최소 0.10에 도달)."""
    runs = []
    for _ in range(2):
        a = attack_cls(seed=7)
        a.run(toy_problem, time_s=30.0, patience=5)
        runs.append((a.last_stats["restarts"], a.last_stats["stop"], a.best.x.copy(), a.best.U))
    assert runs[0][1] == runs[1][1] == "patience"
    assert runs[0][0] == runs[1][0] >= 6  # patience 5 → 최소 1 + 5회
    assert np.array_equal(runs[0][2], runs[1][2]) and runs[0][3] == runs[1][3]
    print(f"\n{attack_cls.name}: restarts {runs[0][0]}, U {runs[0][3]:.6f}")


def test_attack_budget_stats_fixed(toy_problem):
    """time_s=None이면 기존 동작(고정 재시작 묶음), stop == 'fixed'."""
    a = Pgd(restarts=3)
    a.run(toy_problem)
    assert a.last_stats["stop"] == "fixed" and a.last_stats["restarts"] == 3 + 1  # 표본 최선점 시작 1 포함(-54)
