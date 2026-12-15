"""HANDOFF-16 16-2 (b)(c′)(DECISIONS -157 (1)·-166 H16-6·-169 (2)) — 층별 tightening deadline 전달 + VERIFIED 직전 반례 우선 recheck.

보장하는 것: (1) test_prepare_deadline_default_identical — prepare(deadline=None)과 먼 미래 deadline의 Inter가 모든 텐서에서 비트 동일하고
  stats도 시간 키 외 동일·"deadline" 키 없음(무작위 사슬 20망); verify 기본(deadline 전달)과 deadline_cut=False의 결과(판정·bound·tree·stats)가
  toy에서 같다. (2) test_prepare_deadline_sound — 가짜 시계로 조이기를 층 k의 배치 사이에서 멈추면: (a) 처리한 원소는 끝까지 조인 값과 비트
  동일, 나머지 원소·뒤 층은 IBP 그대로(원소마다 둘 중 하나), 앞 층은 전부 끝까지 조인 값 (b) IBP ⊇ 멈춘 구간 ⊇ 끝까지 조인 구간 (c) 상자
  표본 4,000점의 모든 활성 입력 값이 멈춘 구간 안(위반 0) (d) 이미 지난 deadline이면 모든 층을 건너뛰어 IBP와 비트 동일·stats.deadline
  rows_skipped = 끝까지 조일 때의 행 수 합. (3) test_input_bisect_child_deadline — InputBisect.deadline이 지났으면 자식 Inter가 자식 상자의
  IBP와 같고 deadline_stats.hits = 2; None이면 종전과 같다. (4) test_verify_budget_exhausted_timeout — 예산이 거의 0인 verify가 예외 없이
  TIMEOUT(verified 아님)으로 끝나고 stats.inter.deadline 키가 있다. (5) test_candidate_recheck — recheck를 "위반"으로 바꾸면 toy의 VERIFIED가
  FALSIFIED "candidate_recheck"(반례 = 뿌리 공격 최선점, source "root", stats.candidate_recheck.replaced = verified/…)로 바뀌고, 공격이 없으면
  BaB 조각 후보점의 전역 최선점이 후보가 되어 source "bab"(domain·depth 기록; -173); 바꾸지 않으면 verified 그대로이며 payload에
  candidate_recheck 키가 없다(비트 동일).
보장하지 않는 것: 실제 부하에서의 overshoot 크기(실측은 EXPERIMENTS #16-2b cgan 2건), CUDA 경로, 하위 조각 후보점은 전역 최선점 하나만(조각별 전부가 아님).
"""

from __future__ import annotations

import time

import numpy as np
import torch

import nn_verifier.abstraction.crown as crown_mod
import nn_verifier.bab.loop as loop_mod
from _nets import random_chain_net, save
from nn_verifier.abstraction.base import act_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.attack import Pgd
from nn_verifier.bab import Budget, Domain, InputBisect, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.result import Status
from nn_verifier.spec.types import Box, Objective, Problem

torch.set_num_threads(2)

_REAL_PC = time.perf_counter


def _strip(o):
    """시간 키(…_s)를 재귀적으로 뺀 사본."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (isinstance(k, str) and k.endswith("_s"))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _problem(rng, tmp_path, i: int, min_layers: int = 2) -> Problem:
    """무작위 Gemm-ReLU 사슬 + 상자(폭 1~2) + 목적 행 1~2(값은 임의 — 조이기 검사에는 판정이 필요 없음)."""
    while True:
        model, layers, n_out = random_chain_net(rng)
        if len(layers) - 1 >= min_layers:
            break
    g = load_graph(save(model, tmp_path / f"pd{i}.onnx"))
    c = rng.uniform(-1, 1, g.input_dim)
    eps = float(rng.choice([0.5, 1.0]))
    rows = int(rng.integers(1, 3))
    C = rng.normal(size=(rows, n_out))
    return Problem(g, Box(c - eps, c + eps), [Objective(C, np.zeros(rows))], f"pd{i}")


class _FakeClock:
    """perf_counter 대역: 부를 때마다 step씩 앞으로(결정적). crown 모듈의 time만 바꾼다."""

    def __init__(self, step: float = 1.0):
        self.now, self.step = 0.0, step

    def perf_counter(self) -> float:
        self.now += self.step
        return self.now

    def __getattr__(self, name):
        return getattr(time, name)


# ---------------------------------------------------------------- (1) 미도달 = 비트 동일


def test_prepare_deadline_default_identical(tmp_path, toy_problem):
    rng = np.random.default_rng(20261103)
    for i in range(20):
        p = _problem(rng, tmp_path, i)
        a = prepare(p, "crown", None, inter="crown", batch=4)
        b = prepare(p, "crown", None, inter="crown", batch=4, deadline=_REAL_PC() + 1e6)
        assert isinstance(a, tuple) and isinstance(b, tuple)
        ia, ib = a[1], b[1]
        assert ia.bounds.keys() == ib.bounds.keys()
        for t in ia.bounds:
            assert np.array_equal(ia.bounds[t][0], ib.bounds[t][0]) and np.array_equal(ia.bounds[t][1], ib.bounds[t][1])
        assert _strip(ia.stats) == _strip(ib.stats) and "deadline" not in ib.stats

    # verify 수준: 기본(deadline 전달) vs deadline_cut=False — toy는 BaB로 증명(판정·bound·tree·stats 동일; 시간 키 제외)
    def run(cut):
        r = verify(toy_problem, abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=Budget(60, 5000), split="auto", deadline_cut=cut)
        return r.status, r.reason, _strip(r.payload.get("bound", {})), r.payload.get("tree"), _strip(r.payload.get("stats", {}))

    on, off = run(True), run(False)
    assert on == off and on[0] is Status.VERIFIED
    assert "deadline" not in on[4]["inter"] and "child_deadline_hits" not in on[4]["inter"]


# ---------------------------------------------------------------- (2) 멈춘 구간의 건전성·정확한 꼴


def _within(g, inter, xs: np.ndarray) -> int:
    """표본 xs의 활성 입력 값이 inter 구간 밖인 원소 수(float32 순전파; 허용 1e-6·(1+|b|))."""
    with torch.no_grad():
        vals = g.run(torch.as_tensor(xs.astype(np.float32)).reshape(len(xs), *g.input_shape[1:]), keep_all=True)
    bad = 0
    for t in act_inputs(g):
        v = vals[t].reshape(len(xs), -1).numpy().astype(np.float64)
        l, u = inter.bounds[t][0].reshape(-1), inter.bounds[t][1].reshape(-1)
        bad += int(((v < l - 1e-6 * (1 + np.abs(l))) | (v > u + 1e-6 * (1 + np.abs(u)))).sum())
    return bad


def test_prepare_deadline_sound(tmp_path, monkeypatch):
    rng = np.random.default_rng(20261104)
    checked_partial = 0
    for i in range(12):
        p = _problem(rng, tmp_path, 100 + i, min_layers=2)
        g = p.graph
        batch = 2
        _, full = prepare(p, "crown", None, inter="crown", batch=batch)
        _, ibp = prepare(p, "crown", None, inter="ibp")
        n_rows_full = sum(x["rows"] for x in full.stats["layers"])
        # (d) 이미 지난 deadline: 모든 층 건너뜀 → IBP와 비트 동일
        _, gone = prepare(p, "crown", None, inter="crown", batch=batch, deadline=_REAL_PC() - 1.0)
        for t in gone.bounds:
            assert np.array_equal(gone.bounds[t][0], ibp.bounds[t][0]) and np.array_equal(gone.bounds[t][1], ibp.bounds[t][1])
        assert gone.stats["deadline"]["hit"] and gone.stats["deadline"]["rows_skipped"] == n_rows_full
        assert all(x.get("deadline") for x in gone.stats["layers"] if not x.get("skipped") or x.get("deadline"))
        # 가짜 시계: 층 시작·배치마다 1씩 흐른다 → deadline N으로 멈추는 자리를 고정(여러 N)
        for N in (3, 5, 8, 12):
            clock = _FakeClock(1.0)
            monkeypatch.setattr(crown_mod, "time", clock)
            try:
                _, cut = prepare(p, "crown", None, inter="crown", batch=batch, deadline=float(N))
            finally:
                monkeypatch.setattr(crown_mod, "time", time)
            if "deadline" not in cut.stats:  # N이 커서 끝까지 조임 → full과 동일해야 함
                for t in cut.bounds:
                    assert np.array_equal(cut.bounds[t][0], full.bounds[t][0]) and np.array_equal(cut.bounds[t][1], full.bounds[t][1])
                continue
            kcut = cut.stats["deadline"]["layer"]
            names = act_inputs(g)
            for k, t in enumerate(names):
                cl, cu = cut.bounds[t]
                fl, fu = full.bounds[t]
                il, iu = ibp.bounds[t]
                # (b) 샌드위치: IBP ⊇ cut ⊇ full
                assert np.all(il <= cl) and np.all(cl <= fl) and np.all(fu <= cu) and np.all(cu <= iu)
                # (a) 원소마다 full 값 또는 IBP 값; 앞 층은 전부 full, 뒤 층은 전부 IBP
                each = ((cl == fl) & (cu == fu)) | ((cl == il) & (cu == iu))
                assert np.all(each), (i, N, k)
                if k < kcut:
                    assert np.array_equal(cl, fl) and np.array_equal(cu, fu)
                if k > kcut:
                    assert np.array_equal(cl, il) and np.array_equal(cu, iu)
            lk = cut.stats["layers"][kcut]
            if "deadline_rows_skipped" in lk:
                checked_partial += 1
                assert 0 < lk["rows"] and lk["rows"] + lk["deadline_rows_skipped"] == full.stats["layers"][kcut]["rows"]
            # (c) 표본 건전성
            xs = rng.uniform(p.input_set.lo, p.input_set.hi, (4000, g.input_dim))
            assert _within(g, cut, xs) == 0
    assert checked_partial >= 3  # 배치 사이에서 멈춘 경우를 실제로 봤다(공허하지 않게)


# ---------------------------------------------------------------- (3) InputBisect 자식 prepare


def test_input_bisect_child_deadline(tmp_path):
    rng = np.random.default_rng(20261105)
    p = _problem(rng, tmp_path, 200)
    _, inter = prepare(p, "crown", None, inter="crown", batch=4)
    env = CrownAbstraction(beta_iters=5)
    root = Domain(p.input_set, [])
    br = env.bound(p, root, inter)
    root.L = float(br.L)
    kw = {"inter": "crown", "cone": True, "batch": 4, "inter_dtype": "float32", "inter_layers": None, "abstraction": "crown"}
    plain = InputBisect(prepare_kw=dict(kw))
    kids0 = plain.children(root, br, p, inter)
    assert plain.deadline is None and plain.deadline_stats == {"hits": 0} and len(kids0) == 2
    late = InputBisect(prepare_kw=dict(kw))
    late.deadline = _REAL_PC() - 1.0  # 이미 지난 예산 → 자식 조이기는 IBP 그대로
    kids1 = late.children(root, br, p, inter)
    assert late.deadline_stats == {"hits": 2}
    for k0, k1 in zip(kids0, kids1):
        assert np.array_equal(k0.box.lo, k1.box.lo) and np.array_equal(k0.box.hi, k1.box.hi)
        _, ibp = prepare(Problem(p.graph, k1.box, p.objectives, p.id), "crown", None, inter="ibp")
        for t in ibp.bounds:
            assert np.array_equal(k1.inter.bounds[t][0], ibp.bounds[t][0]) and np.array_equal(k1.inter.bounds[t][1], ibp.bounds[t][1])
            assert np.all(k0.inter.bounds[t][0] >= k1.inter.bounds[t][0]) and np.all(k0.inter.bounds[t][1] <= k1.inter.bounds[t][1])
    future = InputBisect(prepare_kw=dict(kw))
    future.deadline = _REAL_PC() + 1e6
    kids2 = future.children(root, br, p, inter)
    assert future.deadline_stats == {"hits": 0}
    for k0, k2 in zip(kids0, kids2):
        for t in k0.inter.bounds:
            assert np.array_equal(k0.inter.bounds[t][0], k2.inter.bounds[t][0]) and np.array_equal(k0.inter.bounds[t][1], k2.inter.bounds[t][1])


# ---------------------------------------------------------------- (4) 예산 0에 가까운 verify


def test_verify_budget_exhausted_timeout(tmp_path):
    rng = np.random.default_rng(20261106)
    p = _problem(rng, tmp_path, 300)
    b = Budget(1e-3, 1000)
    time.sleep(0.01)  # 예산을 이미 넘긴 상태로 verify에 들어간다
    r = verify(p, abstraction=CrownAbstraction(beta_iters=5), attack=None, budget=b, split="activation")
    assert r.status is Status.TIMEOUT and r.status is not Status.VERIFIED
    assert r.payload["stats"]["inter"].get("deadline", {}).get("hit") is True


# ---------------------------------------------------------------- (5) VERIFIED 직전 반례 우선 recheck


def test_candidate_recheck(toy_problem, monkeypatch):
    def run():
        return verify(
            toy_problem,
            abstraction=CrownAbstraction(beta_iters=20),
            attack=Pgd(step_frac=0.01, steps=20, restarts=2),
            budget=Budget(60, 5000),
            split="auto",
        )

    base = run()
    assert base.status is Status.VERIFIED
    assert "candidate_recheck" not in base.payload["stats"] and "counterexample" not in base.payload
    real = loop_mod.recheck
    seen = {}

    def fake(problem, x, *a, **k):
        ok, kk, y = real(problem, x, *a, **k)
        seen["x"] = np.asarray(x, dtype=np.float64).copy()
        return True, 0, y  # 후보점을 "float32에서 위반"으로 바꿔 흐름을 본다

    monkeypatch.setattr(loop_mod, "recheck", fake)
    r = run()
    assert r.status is Status.FALSIFIED and r.reason == "candidate_recheck"
    cr = r.payload["stats"]["candidate_recheck"]
    assert cr["replaced"]["status"] == "verified" and cr["term"] == 0 and cr["U_best"] is not None and cr["U_best"] > 0
    ce = r.payload["counterexample"]
    assert np.allclose(np.array([float(v) for v in ce["x"]]), seen["x"].astype(np.float32).astype(np.float64))
    assert r.payload["tree"][0]["status"] == "candidate_falsified" and cr["source"] == "root"
    # (-173) 뿌리 공격이 없어도(attack=None) BaB 조각 후보점 검사(_candidates: 꼭짓점·중심)의 전역 최선점이 후보가 된다 → source "bab"
    seen.clear()
    r2 = verify(toy_problem, abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=Budget(60, 5000), split="activation")
    assert r2.status is Status.FALSIFIED and r2.reason == "candidate_recheck"
    cr2 = r2.payload["stats"]["candidate_recheck"]
    assert cr2["source"] == "bab" and cr2["domain"] is not None and cr2["depth"] >= 1 and cr2["U_best"] > 0
    monkeypatch.setattr(loop_mod, "recheck", real)
    r3 = verify(toy_problem, abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=Budget(60, 5000), split="activation")
    assert r3.status is Status.VERIFIED and "candidate_recheck" not in r3.payload["stats"]
