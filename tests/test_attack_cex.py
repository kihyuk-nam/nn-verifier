"""순서 3 — 반례: test_sat에서 세 공격 모두, ACAS Xu 2_1·5_9 prop_2에서 PGD·APGD가 recheck를 통과한 반례를 낸다;
test_unsat에서는 후보가 나와도 recheck에서 떨어져 FALSIFIED가 되지 않는다."""

from __future__ import annotations

import pytest

from conftest import acas_problem, testbench_problem as tb_problem
from nn_verifier.attack import Apgd, Fgsm, Pgd
from nn_verifier.result import recheck


@pytest.mark.parametrize("attack", [Fgsm(), Pgd(), Apgd()])
def test_attack_cex_test_sat(test_dir, attack):
    p = tb_problem(test_dir, "test_sat")
    cand, _ = attack.run(p)
    assert cand is not None and cand.U <= 0
    ok, k, y = recheck(p, cand.x)
    assert ok and k == 0
    print(f"\n{attack.name} test_sat: U {cand.U:.5f}, steps {attack.last_stats.get('steps')}, {attack.last_stats['time_s']:.2f}s")


@pytest.mark.parametrize("net", ["2_1", "5_9"])
@pytest.mark.parametrize("attack", [Pgd(step_frac=0.01), Apgd()])
def test_attack_cex_acas_prop2(acas_dir, net, attack):
    """PGD는 step_frac=0.01 — 기본 0.1은 2_1에서 상자 모서리(U=+0.00184)에 갇힌다(EXPERIMENTS #3, DECISIONS)."""
    p = acas_problem(acas_dir, net, 2)
    cand, _ = attack.run(p)
    assert cand is not None, f"{attack.name} found no candidate on {net} (best U {attack.best.U})"
    ok, k, y = recheck(p, cand.x)
    assert ok and k == 0
    print(f"\n{attack.name} ACAS {net} prop_2: U {cand.U:.5f}, steps {attack.last_stats.get('steps')}")


@pytest.mark.parametrize("attack", [Fgsm(restarts=5), Pgd(), Apgd(restarts=5)])
def test_attack_no_false_cex_test_unsat(test_dir, attack):
    p = tb_problem(test_dir, "test_unsat")
    cand, _ = attack.run(p)
    if cand is not None:  # 후보가 나오더라도 recheck를 통과하면 안 된다
        ok, _, _ = recheck(p, cand.x)
        assert not ok
    print(f"\n{attack.name} test_unsat: best U {attack.best.U:.5f}")
