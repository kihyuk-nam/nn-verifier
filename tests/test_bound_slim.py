"""순서 13-4 F9b-3 — 자식 BoundResult 얇은 보관(loop.SLIM_BOUND, base.slim_bound) 비트 동일·크기.

보장하는 것: (1) test_bound_slim_identical — SLIM_BOUND 켬/끔에서 verify 결과(판정·reason·bound·tree·stats, 시간 키 외)가 같다:
  toy(활성 분할), VNN-COMP test 벤치마크 test_unsat(활성 분할, K = 1·K = 4)·test_sat, ACAS Xu 한 인스턴스(입력 분할·활성 분할),
  cand_extra "upper"(α·β만 읽음). (2) test_bound_slim_size — 켬이면 br_of에 보관되는(= search.push에 넘어가는) 자식 BoundResult마다
  A·lam_relu[t]의 첫 축이 1, row가 decisive_row와 같고, 배열은 독립 사본(.base is None), A + lam_relu 바이트 ≤ 전체/R × 1.5;
  cand_extra "rows"면 A 전체 행을 그대로 둔다(row None).
보장하지 않는 것: 메모리 피크 수치(#13-4-f9b3 실측), bound_batch 안의 일시적 피크(바꾸지 않음), CUDA 경로.
"""

from __future__ import annotations

import json

import numpy as np
import torch

import nn_verifier.bab.loop as loop
from conftest import benchmark_dir
from conftest import testbench_problem as tb_problem
from nn_verifier.abstraction.base import decisive_row, stack_objectives
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.attack import Pgd
from nn_verifier.bab import Budget, verify
from nn_verifier.bab.search import MinLowerBoundFirst

torch.set_num_threads(2)


def _strip(o):
    """시간·메모리 키(…_s, …bytes…)를 재귀적으로 뺀 사본."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (isinstance(k, str) and (k.endswith("_s") or "bytes" in k))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _view(r) -> dict:
    pl = r.payload
    d = {
        "status": r.status.value,
        "reason": r.reason,
        "bound": _strip(pl.get("bound", {})),
        "tree": pl.get("tree"),
        "stats": _strip(pl.get("stats", {})),
        "attack": _strip(pl.get("attack", {})),
        "cex": pl.get("counterexample"),
    }
    return json.loads(json.dumps(d, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


def _acas():
    d = benchmark_dir("acasxu_2023")
    if d is None:
        return None
    from nn_verifier.model.graph import load_graph
    from nn_verifier.spec.vnnlib import load_cases

    g = load_graph(d / "onnx" / "ACASXU_run2a_1_1_batch_2000.onnx.gz")
    return load_cases(d / "vnnlib" / "prop_3.vnnlib.gz", g)[0]


def _cases(toy_problem):
    """(이름, Problem, verify 키워드) — 시간과 무관하게 끝나도록 max_domains로 자르고, 공격은 결정적인 것만(뿌리 공격 시간 상한 회피)."""
    cases = [
        ("toy", toy_problem, dict(inter="ibp", split="activation", budget=(30, 5000), attack="pgd")),
        ("toy/upper", toy_problem, dict(inter="ibp", split="activation", budget=(30, 5000), attack="pgd", cand_extra={"upper"})),
    ]
    d = benchmark_dir("test")
    if d is not None:
        pu, ps = tb_problem(d, "test_unsat"), tb_problem(d, "test_sat")
        cases += [
            ("test_unsat/activation", pu, dict(split="activation", budget=(60, 120), attack=None)),
            ("test_unsat/activation/K4", pu, dict(split="activation", budget=(60, 120), attack=None, batch_k=4)),
            ("test_sat", ps, dict(split="auto", budget=(30, 5000), attack="pgd")),
            ("test_sat/no_root_attack", ps, dict(split="activation", budget=(60, 500), attack=None)),
        ]  # 후보점(A 행) 경로로 반례
    pa = _acas()
    if pa is not None:
        cases += [
            ("acas_1_1_p3/input", pa, dict(split="input", budget=(120, 300), attack=None)),
            ("acas_1_1_p3/activation", pa, dict(split="activation", budget=(120, 150), attack=None)),
        ]
    return cases


def _run(problem, kw):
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
    )


def test_bound_slim_identical(toy_problem, monkeypatch):
    seen = []
    for name, p, kw in _cases(toy_problem):
        views = []
        for on in (True, False):
            monkeypatch.setattr(loop, "SLIM_BOUND", on)
            views.append(_view(_run(p, kw)))
        assert views[0] == views[1], name
        seen.append((name, views[0]["status"], views[0]["reason"], views[0]["stats"].get("domains")))
    print("\n" + "\n".join(map(str, seen)))
    assert seen[0][1] == "verified" and seen[0][3] > 1  # toy: BaB로 증명(공허하지 않은 비교)


def _capture(monkeypatch):
    """bound_batch 결과(전체)의 A + lam_relu 바이트를 조각 객체별로, push에 넘어간(= br_of 보관) cb를 목록으로."""
    full, stored = {}, []
    bb0 = CrownAbstraction.bound_batch

    def bb(self, problem, batch, inter=None, **kw):
        res = bb0(self, problem, batch, inter, **kw)
        for dm, r in zip(batch.domains, res):
            if dm is not None:
                full[id(dm)] = (
                    np.asarray(r.A).nbytes + sum(np.asarray(v).nbytes for v in (r.lam_relu or {}).values()),
                    int(np.size(r.L_rows)),
                    np.asarray(r.A).copy(),
                )
        return res

    monkeypatch.setattr(CrownAbstraction, "bound_batch", bb)
    push0 = MinLowerBoundFirst.push

    def push(self, bank, domain, br=None):
        if br is not None:
            stored.append((domain, br))
        return push0(self, bank, domain, br)

    monkeypatch.setattr(MinLowerBoundFirst, "push", push)
    return full, stored


def test_bound_slim_size(toy_problem, monkeypatch):
    d = benchmark_dir("test")
    p = tb_problem(d, "test_unsat") if d is not None else toy_problem
    term = stack_objectives(p)[2]
    full, stored = _capture(monkeypatch)
    monkeypatch.setattr(loop, "SLIM_BOUND", True)
    monkeypatch.setattr(loop, "BOUND_ROWS", "all")  # (a) 경로 크기 비교: bound_batch는 전체 행((b) decisive는 test_bound_rows)
    _run(p, dict(split="activation", budget=(60, 60), attack=None, inter="crown" if d is not None else "ibp"))
    assert stored, "no child BoundResult was stored"
    for dom, br in stored:
        assert br.row == decisive_row(br.L_rows, term)
        assert np.shape(br.A)[0] == 1 and np.asarray(br.A).base is None
        assert br.lam_relu, "crown child must carry lam_relu"
        for t, v in br.lam_relu.items():
            assert np.shape(v)[0] == 1 and v.base is None, t
        nb, R, A_full = full[id(dom)]
        slim_nb = np.asarray(br.A).nbytes + sum(v.nbytes for v in br.lam_relu.values())
        assert slim_nb <= nb / R * 1.5, (slim_nb, nb, R)
        np.testing.assert_array_equal(np.asarray(br.A)[0], A_full[br.row])  # 같은 숫자(사본일 뿐)
    # cand_extra "rows": A 전체 행이 필요 → 얇게 하지 않음
    stored.clear()
    _run(p, dict(split="activation", budget=(60, 20), attack=None, inter="crown" if d is not None else "ibp", cand_extra={"rows"}))
    assert stored
    for dom, br in stored:
        assert br.row is None and np.shape(br.A)[0] == full[id(dom)][1]
