"""순서 13-4 F9b-2 — CUDA OOM 재시도 경로(DECISIONS -130 (a)(b)(c)). CPU에서 torch.OutOfMemoryError를 monkeypatch로 주입해 확인한다.

보장하는 것: (1) test_oom_halving_outside_except — bab.bound_many의 K 반감 재시도가 except 블록 밖에서 돈다(재시도 안의 bound_batch에서
  sys.exc_info()가 비어 있음; 종전 코드는 이 단언에서 실패), 중첩 반감(K 4 → 2 → 1) 횟수·k_effective가 기대값이고 판정·reason·L_root가
  주입 없는 K = 1 실행과 같고, 중첩 반감 뒤에도 배치의 자식이 하나도 빠지지 않는다(종전 코드의 조각 누락 결함 회귀 시험). 조각 1개에서
  OOM이면 그대로 올린다. (2) test_final_f64_split_on_oom — opt_dtype = float32 bound_batch의 최종 float64
  평가가 K 배치에서 OOM이면 같은 α·β로 조각 범위를 반씩 나눠 평가하고(last_opt_final_splits = 2, 중첩이면 3), 모든 BoundResult 필드가 주입
  없는 실행과 float64 상대 1e-12 이내(α·β는 동일), 쪼갠 결과가 격자(조각 조건을 만족하는 점) 최소값 이하(test_sound_grid 여유), 주입이
  없으면 last_opt_final_splits = 1이고 감싸지 않은 실행과 비트 동일, 1개 조각에서도 OOM이면 올린다. F9b-4 (a)부터 최종 평가는 항상 chunk
  (기본 K/4)라 이 시험은 final_chunk_div = 1(chunk = 배치 전체)로 같은 모양을 재현한다(기본 chunk의 OOM은 test_bound_final_chunks).
보장하지 않는 것: 실제 CUDA OOM에서 메모리가 풀린다는 것(cpu 환경 — 주입은 제어 흐름만 확인; 실측은 Colab 13-4 3단계).
"""

from __future__ import annotations

import sys

import numpy as np
import pytest
import torch

import nn_verifier.abstraction.crown as crown_mod
from test_batch_equivalence import TOL, _domains, _problem, _rel
from test_batch_loop import _problems
from test_opt_dtype import _forward_all, _same
from test_sound_grid import _samples, _tol
from nn_verifier.abstraction.base import box_for, inter_k, relu_inputs, stack_objectives
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import Budget, verify
from nn_verifier.bab.domain import DomainBatch

torch.set_num_threads(2)

_REAL_BACKWARD = crown_mod.backward  # 감싸기 전 원본(_arm을 여러 번 불러도 겹쳐 감싸지 않게)


# ---------------------------------------------------------------- (a) bab.bound_many 반감 재시도


def _verify(p, k):
    return verify(p, abstraction=CrownAbstraction(beta_iters=10), attack=None, budget=Budget(60, 200), split="input", batch_k=k)


def test_oom_halving_outside_except(tmp_path, monkeypatch):
    # test_batch_loop의 경계 근처 명세 5번째(입력 분할로 49 조각 BaB, 배치 크기 1·2·4·…): K = 4 배치가 생긴다
    p = _problems(np.random.default_rng(20261012), tmp_path, 5)[4]
    ref = _verify(p, 1)  # 주입 없음, K = 1(test_batch_k1_identical로 종전과 비트 동일)
    assert ref.status.value == "verified" and ref.payload["stats"]["domains"] > 10

    real = CrownAbstraction.bound_batch
    calls, state = [], {"phase": 0}

    def fake(self, problem, batch, inter=None, **kw):
        n = len(batch.domains)
        calls.append(n)
        # 첫 K ≥ 4 배치에서 OOM → (반감 K = 2) 그 재시도의 첫 K ≥ 2 배치에서 또 OOM → (K = 1) 이후는 정상
        if (state["phase"] == 0 and n >= 4) or (state["phase"] == 1 and n >= 2):
            state["phase"] += 1
            raise torch.OutOfMemoryError("injected CUDA out of memory")
        assert sys.exc_info()[0] is None, "bound_batch called inside an except block (OOM retry not outside except)"
        return real(self, problem, batch, inter, **kw)

    monkeypatch.setattr(CrownAbstraction, "bound_batch", fake)
    r = _verify(p, 4)
    b = r.payload["stats"]["batch"]
    print(f"\nbatch sizes: {calls[:12]} … ({len(calls)} calls); stats.batch = {b}")
    assert state["phase"] == 2
    i4 = calls.index(4)  # 4 (OOM) → 2 (OOM) → 1, 1 → 2(둘째 반쪽, 바깥 루프의 K = 2 구간)
    assert calls[i4 : i4 + 5] == [4, 2, 1, 1, 2]
    assert max(calls[i4 + 5 :], default=1) == 1  # 반감된 K = 1이 끝까지 유지
    assert b["oom_halvings"] == 2 and b["k_effective"] == 1 and b["k"] == 4
    # 중첩 반감 뒤에도 배치의 모든 자식이 하한을 받는다(종전 코드는 바깥 루프가 줄어든 K로 잘라 [4, 2, 1, 1, 1]·자식 1개 누락)
    assert all(nd["L"] is not None for nd in r.payload["tree"] if nd["status"] != "subsumed")
    assert (r.status, r.reason) == (ref.status, ref.reason)
    assert r.payload["bound"]["L_root"] == ref.payload["bound"]["L_root"]

    # K = 1에서 OOM → 그대로 올린다(뿌리 다음 첫 자식 배치)
    seen = {"n": 0}

    def fake1(self, problem, batch, inter=None, **kw):
        seen["n"] += 1
        if seen["n"] == 2:
            raise torch.OutOfMemoryError("injected CUDA out of memory at K = 1")
        return real(self, problem, batch, inter, **kw)

    monkeypatch.setattr(CrownAbstraction, "bound_batch", fake1)
    with pytest.raises(torch.OutOfMemoryError):
        _verify(p, 1)


# ---------------------------------------------------------------- (b) bound_batch 최종 float64 평가 분할


def _arm(monkeypatch, fail_k: set[int], always: bool = False):
    """crown.backward를 감싼다: float64 되밀기에서 조각 수(inter K)가 fail_k에 있으면 그 K마다 첫 번째만 OOM(always면 매번).
    반환 기록 목록(float64 호출의 K)."""
    real = _REAL_BACKWARD
    log, fired = [], set()

    def wrapped(graph, C, d, inter, record=None, **opts):
        if opts.get("dtype") is torch.float64:
            k = inter_k(inter)
            log.append(k)
            if k in fail_k and (always or k not in fired):
                fired.add(k)
                raise torch.OutOfMemoryError(f"injected CUDA out of memory (final float64, K = {k})")
        return real(graph, C, d, inter, record=record, **opts)

    monkeypatch.setattr(crown_mod, "backward", wrapped)
    return log


def _close(a, b) -> float:
    """BoundResult 두 개의 최대 상대차(L·L_rows·A·lam_relu) — α·β는 같은 값이어야 함(쪼개도 평가에 쓰는 α·β는 그대로)."""
    assert a.alpha.keys() == b.alpha.keys() and all(np.array_equal(a.alpha[t], b.alpha[t]) for t in a.alpha)
    assert a.beta == b.beta
    assert a.lam_relu.keys() == b.lam_relu.keys()
    assert a.L_rows.shape == b.L_rows.shape and a.A.shape == b.A.shape
    r = max(_rel(np.array([a.L]), np.array([b.L])), _rel(a.L_rows, b.L_rows), _rel(a.A, b.A))
    for t in a.lam_relu:
        assert a.lam_relu[t].shape == b.lam_relu[t].shape
        r = max(r, _rel(a.lam_relu[t], b.lam_relu[t]))
    return r


def _grid_check(problem, d, br, rng, tag, fails) -> int:
    """조각 d(상자 = box_for, 분할 조건 필터)의 격자·표본 최소값 ≥ 보고 L_rows·L − 여유. 반환 검사 수(점이 없으면 0)."""
    g = problem.graph
    names = relu_inputs(g)
    X = _samples(box_for(d, problem), rng)
    Y, Z = _forward_all(g, X)
    keep = np.ones(len(X), bool)
    for s in d.splits:
        keep &= s.sign * Z[names[s.layer]][:, s.neuron] >= 0
    if not keep.any():
        return 0
    C, dd, term = stack_objectives(problem)
    rows = Y[keep] @ C.T - dd
    for i, (Li, mi) in enumerate(zip(br.L_rows, rows.min(0))):
        if mi < Li - _tol(mi):
            fails.append(f"{tag} row {i}: grid min {mi:.6g} < L_row {Li:.6g}")
    m = np.min([np.max(rows[:, term == k], 1) for k in np.unique(term)], 0)
    if m.min() < br.L - _tol(m.min()):
        fails.append(f"{tag}: grid min m {m.min():.6g} < L {br.L:.6g}")
    return 1


def test_final_f64_split_on_oom(tmp_path, monkeypatch):
    rng = np.random.default_rng(20261021)
    cases = []
    for i in range(4):
        problem, inter = _problem(rng, tmp_path, i)
        root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        cases.append((problem, inter, _domains(rng, problem, inter, root, n=8)))
    worst, n_grid, fails = 0.0, 0, []
    for ci, (problem, inter, doms) in enumerate(cases):
        K = len(doms)
        assert K == 8
        # F9b-4 (a): final_chunk_div = 1 → 배치 전체가 chunk 하나(종전 F9b-2 경로와 같은 연산)에서 OOM 반분을 시험
        env = CrownAbstraction(opt_dtype=torch.float32, alpha_iters=5, beta_iters=5, final_chunk_div=1)
        base = env.bound_batch(problem, DomainBatch(doms), inter)  # 감싸지 않은 현행 경로
        assert env.last_opt_final_splits == 1

        log = _arm(monkeypatch, set())  # 감쌌지만 주입 없음 → 비트 동일·쪼개지 않음
        same = env.bound_batch(problem, DomainBatch(doms), inter)
        assert env.last_opt_final_splits == 1 and log == [K]  # float64 되밀기는 최종 평가 1회뿐
        for a, b in zip(same, base):
            _same(a, b)

        log = _arm(monkeypatch, {K})  # K = 8 OOM → [0, 4)·[4, 8)
        split = env.bound_batch(problem, DomainBatch(doms), inter)
        assert env.last_opt_final_splits == 2 and log == [K, 4, 4], log
        assert len(split) == K
        for k, (a, b) in enumerate(zip(split, base)):
            worst = max(worst, _close(a, b))
            n_grid += _grid_check(problem, doms[k], a, rng, f"case {ci} dom {k}", fails)

        log = _arm(monkeypatch, {K, 4})  # 중첩: 8 OOM → [0, 4) OOM → [0, 2)·[2, 4), [4, 8)은 그 K = 4 첫 OOM 뒤라 통과
        nested = env.bound_batch(problem, DomainBatch(doms), inter)
        assert env.last_opt_final_splits == 3 and log == [K, 4, 2, 2, 4], log
        for a, b in zip(nested, base):
            worst = max(worst, _close(a, b))
        monkeypatch.undo()

    print(f"\nfinal float64 split on OOM: 4 nets x 8 domains, max rel vs unsplit {worst:.3e}, {n_grid} domains grid-checked, {len(fails)} violations")
    assert worst <= TOL
    assert n_grid >= 16
    assert not fails, "\n".join(fails[:20])

    # 1개 조각까지 쪼개도 OOM → 올린다
    problem, inter, doms = cases[0]
    env = CrownAbstraction(opt_dtype=torch.float32, alpha_iters=5, beta_iters=5, final_chunk_div=1)
    _arm(monkeypatch, {8, 4, 2, 1}, always=True)
    with pytest.raises(torch.OutOfMemoryError):
        env.bound_batch(problem, DomainBatch(doms), inter)
