"""순서 13-4 F9b-3 (b) — CrownAbstraction.bound_batch(rows="decisive")·loop.BOUND_ROWS 비트 동일.

보장하는 것: (1) test_bound_batch_rows_decisive_values — 무작위 소형 망(test_batch_equivalence의 _problem·_domains), K ∈ {1, 4, 8},
  설정 α0β0·α5β5·α5β5 child-α 1 × opt_dtype float64·float32에서 rows="decisive"와 rows="all"(기본)의 L·L_rows·alpha·beta가 비트 동일,
  A_dec == A_all[row:row+1]·lam_relu_dec[t] == lam_all[t][row:row+1](np.array_equal), row == decisive_row(L_rows, term), A·lam_relu
  사본이 독립(.base is None), last_history·last_opt_final_splits 동일; slim_bound(all 결과, row)와도 같은 숫자.
  (2) test_bound_rows_bab_identical — verify 결과(판정·reason·bound·tree·stats, 시간 키 외)가 BOUND_ROWS "decisive"와 "all"((a)만)에서 같다:
  toy(활성 분할), test_unsat(활성 분할 K = 1·K = 4), ACAS 1_1 prop_3(입력 분할), cand_extra "rows"(전체 행 유지 — rows 인자 없이 부름).
  decisive 경로가 실제로 rows="decisive"로 불렸는지도 확인(공허한 비교 아님). (3) test_bound_rows_final_split_on_oom — 최종 float64 평가
  OOM 주입(분할 경로; F9b-4부터 final_chunk_div = 1로 배치 전체 chunk에서 시작) + rows="decisive": 같은 분할 경로의 rows="all"과 비트 동일(그 행), 주입 없는 decisive와 상대 1e-12 이내.
보장하지 않는 것: 메모리 피크 수치(#13-4-f9b3 (b) 실측), CUDA 경로(장치 위 1행 .cpu()는 같은 식 — cpu에서만 시험).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import nn_verifier.bab.loop as loop
from test_batch_equivalence import TOL, _domains, _problem, _rel
from test_bound_slim import _acas, _run, _view
from test_oom_retry import _arm
from conftest import benchmark_dir
from conftest import testbench_problem as tb_problem
from nn_verifier.abstraction.base import decisive_row, slim_bound, stack_objectives
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab.domain import DomainBatch

torch.set_num_threads(2)

SETTINGS = {
    "a0b0": dict(alpha_iters=0, beta_iters=0),
    "a5b5": dict(alpha_iters=5, beta_iters=5),
    "a5b5_child1": dict(alpha_iters=5, beta_iters=5, alpha_child_iters=1),
}


def _check_pair(dec, full, term) -> None:
    """dec(rows="decisive")와 full(rows="all")이 같은 숫자인지(비트)."""
    assert dec.L == full.L
    assert np.array_equal(dec.L_rows, full.L_rows)
    assert dec.alpha.keys() == full.alpha.keys() and all(np.array_equal(dec.alpha[t], full.alpha[t]) for t in dec.alpha)
    assert dec.beta == full.beta
    assert full.row is None and dec.row == decisive_row(full.L_rows, term)
    r = dec.row
    assert dec.A.shape == (1, full.A.shape[1]) and dec.A.base is None
    assert np.array_equal(dec.A, full.A[r : r + 1])
    assert dec.lam_relu.keys() == full.lam_relu.keys() and dec.lam_relu
    for t, v in dec.lam_relu.items():
        assert v.shape == (1,) + full.lam_relu[t].shape[1:] and v.base is None, t
        assert np.array_equal(v, full.lam_relu[t][r : r + 1]), t
    sl = slim_bound(full, r)  # (a) 경로가 보관할 사본과도 같은 숫자
    assert sl.row == dec.row and np.array_equal(sl.A, dec.A)
    assert all(np.array_equal(sl.lam_relu[t], dec.lam_relu[t]) for t in dec.lam_relu)


def test_bound_batch_rows_decisive_values(tmp_path):
    rng = np.random.default_rng(20261022)
    cases = []
    for i in range(6):
        problem, inter = _problem(rng, tmp_path, i)
        root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        cases.append((problem, inter, [None] + _domains(rng, problem, inter, root, n=8)))
    n = 0
    for problem, inter, doms in cases:
        term = stack_objectives(problem)[2]
        for K in (1, 4, 8):
            sub = doms[:K] if K > 1 else doms[1:2]
            for kw in SETTINGS.values():
                for odt in (torch.float64, torch.float32):
                    env = CrownAbstraction(opt_dtype=odt, **kw)
                    full = env.bound_batch(problem, DomainBatch(sub), inter)
                    h_full, s_full = list(env.last_history), env.last_opt_final_splits
                    dec = env.bound_batch(problem, DomainBatch(sub), inter, rows="decisive")
                    assert (
                        env.last_history == h_full and env.last_opt_final_splits == s_full == env.last_opt_final_chunks
                    )  # F9b-4: OOM 없으면 명목 chunk 수
                    assert len(dec) == len(full) == K
                    for a, b in zip(dec, full):
                        _check_pair(a, b, term)
                        n += 1
    print(f"\nrows='decisive' vs 'all': {n} BoundResults bit-identical (6 nets x K 1/4/8 x 3 settings x 2 opt_dtype)")
    with pytest.raises(ValueError):
        CrownAbstraction().bound_batch(cases[0][0], DomainBatch([None]), cases[0][1], rows="some")


def _spy(monkeypatch):
    """bound_batch 호출의 rows 인자 기록(없으면 "all")."""
    calls = []
    bb0 = CrownAbstraction.bound_batch

    def bb(self, problem, batch, inter=None, **kw):
        calls.append(kw.get("rows", "all"))
        return bb0(self, problem, batch, inter, **kw)

    monkeypatch.setattr(CrownAbstraction, "bound_batch", bb)
    return calls


def _cases(toy_problem):
    cases = [
        ("toy", toy_problem, dict(inter="ibp", split="activation", budget=(30, 5000), attack="pgd"), "decisive"),
        ("toy/rows", toy_problem, dict(inter="ibp", split="activation", budget=(30, 5000), attack="pgd", cand_extra={"rows"}), "all"),
    ]
    d = benchmark_dir("test")
    if d is not None:
        pu = tb_problem(d, "test_unsat")
        cases += [
            ("test_unsat/activation", pu, dict(split="activation", budget=(60, 120), attack=None), "decisive"),
            ("test_unsat/activation/K4", pu, dict(split="activation", budget=(60, 120), attack=None, batch_k=4), "decisive"),
        ]
    pa = _acas()
    if pa is not None:
        cases.append(("acas_1_1_p3/input", pa, dict(split="input", budget=(120, 300), attack=None), "decisive"))
    return cases


def test_bound_rows_bab_identical(toy_problem, monkeypatch):
    calls = _spy(monkeypatch)
    monkeypatch.setattr(loop, "SLIM_BOUND", True)
    seen = []
    for name, p, kw, expect in _cases(toy_problem):
        views = []
        for mode in ("decisive", "all"):
            monkeypatch.setattr(loop, "BOUND_ROWS", mode)
            calls.clear()
            views.append(_view(_run(p, kw)))
            child = calls[1:]  # 0번 = 뿌리 bound(K = 1, 전체 행)
            assert calls and calls[0] == "all", name
            assert child, f"{name}: no child bound_batch call"
            assert set(child) == {expect if mode == "decisive" else "all"}, (name, mode, set(child))
        assert views[0] == views[1], name
        seen.append((name, views[0]["status"], views[0]["reason"], views[0]["stats"].get("domains")))
    print("\n" + "\n".join(map(str, seen)))
    assert seen[0][1] == "verified" and seen[0][3] > 1


def test_bound_rows_final_split_on_oom(tmp_path, monkeypatch):
    rng = np.random.default_rng(20261023)
    worst, n = 0.0, 0
    for i in range(3):
        problem, inter = _problem(rng, tmp_path, i)
        root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        doms = _domains(rng, problem, inter, root, n=8)
        term = stack_objectives(problem)[2]
        # F9b-4: final_chunk_div = 1(배치 전체가 한 chunk) — OOM 분할 경로를 종전과 같은 모양([8] → [4, 4])으로 시험
        env = CrownAbstraction(opt_dtype=torch.float32, alpha_iters=5, beta_iters=5, final_chunk_div=1)
        ref = env.bound_batch(problem, DomainBatch(doms), inter, rows="decisive")  # 주입 없음
        assert env.last_opt_final_splits == 1
        _arm(monkeypatch, {8})
        dec = env.bound_batch(problem, DomainBatch(doms), inter, rows="decisive")
        assert env.last_opt_final_splits == 2
        _arm(monkeypatch, {8})
        full = env.bound_batch(problem, DomainBatch(doms), inter)
        assert env.last_opt_final_splits == 2
        monkeypatch.undo()
        for a, b, r in zip(dec, full, ref):
            _check_pair(a, b, term)  # 같은 분할 경로: 그 행과 비트 동일
            assert a.row == r.row and a.beta == r.beta
            assert all(np.array_equal(a.alpha[t], r.alpha[t]) for t in a.alpha)
            worst = max(
                worst,
                _rel(np.array([a.L]), np.array([r.L])),
                _rel(a.L_rows, r.L_rows),
                _rel(a.A, r.A),
                *(_rel(a.lam_relu[t], r.lam_relu[t]) for t in a.lam_relu),
            )
            n += 1
    print(f"\nrows='decisive' with final f64 OOM split: {n} domains, max rel vs unsplit decisive {worst:.3e}")
    assert worst <= TOL
