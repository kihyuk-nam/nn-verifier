"""순서 13-4 F9b-5 (DECISIONS -144) — 최종 float64 평가 deadline(D1)과 OOM 반감 재귀 예산 검사(D3). 가짜 시계·가짜 OOM 주입(CPU).

보장하는 것: (1) test_final_eval_deadline_open — (a) bound_batch K = 8(chunk 2 × 4)에서 첫 chunk 뒤 시계가 deadline을 넘으면 앞 2개만
  BoundResult(주입 없는 실행과 비트 동일)·뒤 6개 None·last_bound_done 2, 시계가 안 넘으면 8개 전부 비트 동일; (b) bab(test_unsat activation K 4)에서
  첫 자식 배치의 최종 평가 도중 deadline → 미평가 자식이 트리 "open"·L None으로 큐에 남고(dump_open id 대조) 판정 timeout(verified 아님),
  stats.batch.final_eval_skipped ≥ 1·batches 1. (2) test_bab_deadline_identical_ext — deadline 미도달이면 supports_deadline 켬/끔 결과가 시간 키 외
  동일하고 final_eval_skipped·deadline_hits·opt_deadline_hit 키가 없으며 매 bound_batch에서 last_bound_done == K; deadline_cut=False(스위치 끔,
  -149)도 같은 결과·scope["deadline_cut"] = False(기본이면 키 없음). (3) test_oom_halving_deadline —
  가짜 OOM으로 K 4 → 2 반감 뒤 budget.timed_out이면 둘째 반쪽(K 2)을 부르지 않고 None 2개 → 열린 채 큐, 판정 timeout.
보장하지 않는 것: 실제 장치·부하에서의 overshoot 크기(가짜 시계 — 실측은 EXPERIMENTS #13-4-f9b5), CUDA OOM의 메모리 회수(제어 흐름만 확인).
"""

from __future__ import annotations

import time

import numpy as np
import pytest
import torch

import nn_verifier.abstraction.crown as crown_mod
import nn_verifier.bab.loop as loop_mod
from conftest import benchmark_dir
from conftest import testbench_problem as tb_problem
from test_batch_equivalence import _domains, _problem
from test_batch_loop import _problems
from test_bound_slim import _run, _view
from test_opt_dtype import _same
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import Budget, verify
from nn_verifier.bab.domain import DomainBatch

torch.set_num_threads(2)

_REAL_BACKWARD = crown_mod.backward
_REAL_PC = time.perf_counter


class _FakeTime:
    """time 모듈 대역: perf_counter만 flag["on"]이면 실제 + 1e7(deadline을 한참 넘김), 나머지는 실제 time 그대로."""

    def __init__(self, flag: dict):
        self.flag = flag

    def perf_counter(self) -> float:
        return _REAL_PC() + (1e7 if self.flag["on"] else 0.0)

    def __getattr__(self, name):
        return getattr(time, name)


def _arm_clock(monkeypatch, after: int | None, modules) -> dict:
    """crown.backward를 감싸 최종 float64 평가 chunk(record 있음·dtype float64) 호출 수를 세고, after번째 호출이 끝나면 가짜 시계를 켠다
    (after = None이면 켜지 않음). modules(crown·loop)의 time을 같은 _FakeTime으로 바꾼다. 반환 flag {"on", "n"}."""
    flag = {"on": False, "n": 0}

    def wrapped(graph, C, d, inter, record=None, **opts):
        r = _REAL_BACKWARD(graph, C, d, inter, record=record, **opts)
        if record is not None and opts.get("dtype") is torch.float64:
            flag["n"] += 1
            if after is not None and flag["n"] >= after:
                flag["on"] = True
        return r

    monkeypatch.setattr(crown_mod, "backward", wrapped)
    fake = _FakeTime(flag)
    for m in modules:
        monkeypatch.setattr(m, "time", fake)
    return flag


# ---------------------------------------------------------------- (1) 최종 평가 도중 deadline → 미평가 조각은 열린 채


def test_final_eval_deadline_open(tmp_path, monkeypatch):
    # (a) bound_batch 단위
    rng = np.random.default_rng(20261023)
    n_cases = 0
    for ci in range(2):
        problem, inter = _problem(rng, tmp_path, ci)
        root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        doms = _domains(rng, problem, inter, root, n=8)
        K = len(doms)
        assert K == 8
        env = CrownAbstraction(opt_dtype=torch.float32, alpha_iters=5, beta_iters=5)  # final_chunk_div 4 → chunk 2 × 4
        base = env.bound_batch(problem, DomainBatch(doms), inter)
        assert env.last_bound_done == K and all(b is not None for b in base)

        _arm_clock(monkeypatch, 1, [crown_mod])  # 첫 chunk의 float64 되밀기 뒤부터 시계가 deadline을 넘김
        cut = env.bound_batch(problem, DomainBatch(doms), inter, deadline=time.perf_counter() + 3600)
        assert len(cut) == K
        assert all(c is not None for c in cut[:2]) and all(c is None for c in cut[2:])
        assert env.last_bound_done == 2 and env.last_opt_final_chunks == 4
        assert env.last_opt_final_splits == 1  # 실제 chunk 평가 수(chunk [0, 2) 하나)
        assert not env.last_opt_deadline_hit  # α·β 반복은 deadline 전에 끝남
        for a, b in zip(cut[:2], base[:2]):
            _same(a, b)
        monkeypatch.undo()

        _arm_clock(monkeypatch, None, [crown_mod])  # 감쌌지만 시계는 안 넘김 → 8개 전부·비트 동일
        full = env.bound_batch(problem, DomainBatch(doms), inter, deadline=time.perf_counter() + 3600)
        assert env.last_bound_done == K and env.last_opt_final_splits == 4 and len(full) == K
        for a, b in zip(full, base):
            _same(a, b)
        monkeypatch.undo()
        n_cases += 1

    # (b) bab 단위: 뿌리 bound(chunk 1) + 첫 자식 배치 첫 chunk까지 실제 시간, 그 뒤 시계가 deadline을 넘김
    d = benchmark_dir("test")
    if d is None:
        pytest.skip("test benchmark not downloaded — see benchmarks/README.md (toy는 뿌리에서 verified라 부적합)")
    pu = tb_problem(d, "test_unsat")
    budget = Budget(60, 100000)
    flag = _arm_clock(monkeypatch, 2, [crown_mod, loop_mod])
    r = verify(pu, abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=budget, split="activation", batch_k=4, dump_open=1000)
    monkeypatch.undo()
    pl = r.payload
    b, st = pl["stats"]["batch"], pl["stats"]
    tree = pl["tree"]
    open_none = [nd["id"] for nd in tree if nd["L"] is None and nd["status"] == "open"]
    bank_ids = {od["id"] for od in pl.get("open_domains", [])}
    print(
        f"\n(a) {n_cases} nets x K 8: cut after chunk 1 -> 2 evaluated / 6 None; "
        f"(b) test_unsat K 4: {r.status.value}/{r.reason}, final-eval calls {flag['n']}, batches {b['batches']}, "
        f"final_eval_skipped {b.get('final_eval_skipped')}, queue {st['queue']}, open L-None nodes {len(open_none)}, "
        f"domains {st['domains']}, open_domains recorded {len(bank_ids)}"
    )
    assert r.status.value == "timeout" and r.status.value != "verified"
    skipped = b.get("final_eval_skipped", 0)
    assert skipped >= 1
    assert st["queue"] >= skipped
    assert len(open_none) >= skipped
    assert pl["open_summary"]["count"] == st["queue"] and len(bank_ids) == st["queue"]  # dump_open 1000 ≥ 큐 → 큐 전체 id
    assert set(open_none) <= bank_ids  # 미평가 node가 큐(bank)에 있음
    assert b["batches"] == 1
    n_evaluated = sum(1 for nd in tree if nd["L"] is not None)  # 뿌리 + 평가된 자식
    assert st["domains"] == n_evaluated  # budget.domains는 평가된 조각만


# ---------------------------------------------------------------- (2) 미도달이면 비트 동일(확장)


def _run_cut(problem, kw):
    """test_bound_slim._run과 같은 호출 + deadline_cut=False(F9b-5 스위치 끔 = bab이 deadline을 넘기지 않음)."""
    from test_bound_slim import Pgd

    to, md = kw["budget"]
    attack = Pgd(step_frac=0.01) if kw["attack"] == "pgd" else None
    return verify(
        problem,
        abstraction=CrownAbstraction(beta_iters=20),
        attack=attack,
        budget=Budget(to, md),
        split=kw["split"],
        inter=kw.get("inter", "crown"),
        batch_k=kw.get("batch_k", 1),
        cand_extra=kw.get("cand_extra"),
        deadline_cut=False,
    )


def test_bab_deadline_identical_ext(toy_problem, monkeypatch):
    cases = [("toy", toy_problem, dict(inter="ibp", split="activation", budget=(30, 5000), attack="pgd"))]
    d = benchmark_dir("test")
    if d is not None:
        pu = tb_problem(d, "test_unsat")
        cases += [
            ("test_unsat/activation", pu, dict(split="activation", budget=(60, 120), attack=None)),
            ("test_unsat/activation/K4", pu, dict(split="activation", budget=(60, 120), attack=None, batch_k=4)),
        ]
    real = CrownAbstraction.bound_batch
    seen, done_log = [], []

    def bb(self, problem, batch, inter=None, **k):
        r = real(self, problem, batch, inter, **k)
        done_log.append((len(batch.domains), self.last_bound_done, sum(x is None for x in r)))
        return r

    for name, problem, kw in cases:
        done_log.clear()
        monkeypatch.setattr(CrownAbstraction, "bound_batch", bb)
        on = _run(problem, kw)
        n_on = len(done_log)
        assert done_log and all(k == j and nn == 0 for k, j, nn in done_log), (name, done_log[:10])
        monkeypatch.setattr(CrownAbstraction, "supports_deadline", False)  # bab이 deadline을 넘기지 않음(= deadline=None)
        off = _run(problem, kw)
        monkeypatch.undo()
        cut_off = _run_cut(problem, kw)  # F9b-5 스위치(-149): deadline_cut=False = 위와 같은 결과
        assert _view(cut_off) == _view(off), name
        assert cut_off.scope.get("deadline_cut") is False and "deadline_cut" not in on.scope  # Result.scope(payload 아님)
        bs, bd = on.payload["stats"].get("batch", {}), on.payload.get("bound", {})
        assert "final_eval_skipped" not in bs and "deadline_hits" not in bs and "opt_deadline_hit" not in bd
        assert _view(on) == _view(off), name
        seen.append((name, on.status.value, on.reason, on.payload["stats"]["domains"], n_on))
    print("\n(name, status, reason, domains, bound_batch calls with last_bound_done == K)\n" + "\n".join(map(str, seen)))


# ---------------------------------------------------------------- (3) OOM 반감 재귀 중 예산 끝 → 둘째 반쪽 미평가


def test_oom_halving_deadline(tmp_path, monkeypatch):
    p = _problems(np.random.default_rng(20261012), tmp_path, 5)[4]  # test_oom_retry와 같은 문제(입력 분할, K = 4 배치가 생김)
    real = CrownAbstraction.bound_batch
    calls, flag = [], {"oom": False}

    def fake(self, problem, batch, inter=None, **kw):
        n = len(batch.domains)
        calls.append(n)
        if not flag["oom"] and n >= 4:
            flag["oom"] = True
            raise torch.OutOfMemoryError("injected CUDA out of memory")
        return real(self, problem, batch, inter, **kw)

    monkeypatch.setattr(CrownAbstraction, "bound_batch", fake)
    monkeypatch.setattr(Budget, "timed_out", property(lambda self: flag["oom"]))  # OOM 직후부터 예산 끝
    r = verify(p, abstraction=CrownAbstraction(beta_iters=10), attack=None, budget=Budget(60, 200), split="input", batch_k=4)
    monkeypatch.undo()
    pl = r.payload
    b, st = pl["stats"]["batch"], pl["stats"]
    open_none = [nd for nd in pl["tree"] if nd["L"] is None and nd["status"] == "open"]
    print(f"\nbatch sizes {calls}; stats.batch {b}; {r.status.value}/{r.reason}, queue {st['queue']}, open L-None nodes {len(open_none)}")
    assert flag["oom"]
    assert calls[-2:] == [4, 2]  # OOM 뒤 첫 조각(K 2)만 — 둘째 반쪽 호출 없음
    assert b["oom_halvings"] == 1 and b["k_effective"] == 2
    assert b["final_eval_skipped"] == 2
    assert r.status.value == "timeout" and r.status.value != "verified"
    assert len(open_none) >= 2
    assert st["queue"] >= 2
