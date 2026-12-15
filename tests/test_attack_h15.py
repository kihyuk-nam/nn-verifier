"""HANDOFF-15 15-1 — Sign 망 공격 옵션(--ste·--attack-step·--attack-init)의 기본값 비트 동일·resume·꼭짓점.

보장하는 것: (1) test_ste_default_identical: graph.ste = None(기본·`--ste identity`)이면 Graph.run의 출력·입력 기울기가 종전 항등 STE
  (14-3 `_SignSTE`를 그대로 옮긴 기준 구현)와 비트 동일하고, 어떤 clip 모드도 순전파 값은 같다. clip 모드의 기울기 규칙(폭 안만 1)·
  `Sign→Add→Sign` 둘째 Sign 항등 통과·clip-ibp 첫 층 마스크(= interval_forward의 0 ∈ [l, u])·scope 키(기본이면 없음)도 본다.
  (2) test_adam_step_resume: AdamStep을 max_steps로 끊어 state로 이은 실행 = 한 번의 실행(최선점·U·스텝·재시작·종료 사유·grad_of 궤적),
  시간 예산·고정 재시작 모드, 그리고 마감(deadline 0)으로 매 스텝 끊긴 _run_batch 이어 달리기. (3) test_init_vertex_in_box: vertex 시작점은
  성분이 정확히 lo 또는 hi(폭 0 성분은 고정), 시간 예산 모드에서 r = 0은 종전(중심·표본 최선점), r ≥ 1은 꼭짓점.
보장하지 않는 것: 옵션의 공격 성능(측정은 15-1 T1 밤 체인).
"""

from __future__ import annotations

import hashlib

import numpy as np
import pytest
import torch
from onnx import helper

import nn_verifier.attack.adam as adam_mod
from _nets import make_model, save
from nn_verifier.attack import ATTACKS, AdamStep, Apgd, make_attack
from nn_verifier.attack.base import _box_t, objective
from nn_verifier.bab.loop import Budget, verify
from nn_verifier.model.graph import apply_node, load_graph
from nn_verifier.model.ste import set_ste, sign_roles
from nn_verifier.spec.types import Box, Objective, Problem


def _sign_net(seed: int = 0, n_in: int = 4, hidden: int = 8, n_out: int = 3):
    """Gemm → Sign → Add(0.1) → Sign → Gemm → Sign → Add(0.1) → Sign → Gemm (traffic_signs의 `Sign→Add→Sign` 쌍 두 개)."""
    rng = np.random.default_rng(seed)
    W0 = rng.normal(size=(hidden, n_in)).astype(np.float32)
    b0 = rng.normal(size=hidden).astype(np.float32)
    W1 = rng.normal(size=(hidden, hidden)).astype(np.float32)
    b1 = rng.normal(size=hidden).astype(np.float32)
    W2 = rng.normal(size=(n_out, hidden)).astype(np.float32)
    b2 = rng.normal(size=n_out).astype(np.float32)
    c = np.full(hidden, 0.1, np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z0"], transB=1),
        helper.make_node("Sign", ["z0"], ["s0"]),
        helper.make_node("Add", ["s0", "c"], ["a0"]),
        helper.make_node("Sign", ["a0"], ["t0"]),
        helper.make_node("Gemm", ["t0", "W1", "b1"], ["z1"], transB=1),
        helper.make_node("Sign", ["z1"], ["s1"]),
        helper.make_node("Add", ["s1", "c"], ["a1"]),
        helper.make_node("Sign", ["a1"], ["t1"]),
        helper.make_node("Gemm", ["t1", "W2", "b2"], ["y"], transB=1),
    ]
    return make_model(nodes, {"W0": W0, "b0": b0, "W1": W1, "b1": b1, "W2": W2, "b2": b2, "c": c}, [1, n_in], opset=15)


class _OldSTE(torch.autograd.Function):
    """HANDOFF-14 14-3의 `_SignSTE` 그대로(기준): forward sign, backward 기울기 그대로."""

    @staticmethod
    def forward(ctx, x):
        return torch.sign(x)

    @staticmethod
    def backward(ctx, g):
        return g


def _old_run(g, x):
    vals = {g.input_name: x}
    for n in g.order:
        node = g.nodes[n]
        vals[n] = _OldSTE.apply(vals[node.inputs[0]]) if node.op == "Sign" else apply_node(node, [vals[i] for i in node.inputs])
    return vals[g.output_name]


def _grad(run, x, w):
    x = x.clone().requires_grad_(True)
    y = run(x)
    (gx,) = torch.autograd.grad((y * w).sum(), x)
    return y.detach(), gx


def _sign_problem(g, lo, hi, C, d):
    return Problem(
        g, Box(np.full(g.input_dim, lo, float), np.full(g.input_dim, hi, float)), [Objective(np.asarray(C, float), np.asarray(d, float))], "h15"
    )


def test_ste_default_identical(tmp_path):
    g = load_graph(save(_sign_net(), tmp_path / "sign.onnx"))
    assert g.ste is None
    first, passthrough = sign_roles(g)
    signs = [n for n in g.order if g.nodes[n].op == "Sign"]
    assert len(signs) == 4 and len(first) == 1 and len(passthrough) == 2
    assert g.nodes[signs[0]].name in first and {signs[1], signs[3]} == set(passthrough)
    rng = np.random.default_rng(3)
    x = torch.as_tensor(rng.uniform(-2, 2, (64, g.input_dim)), dtype=torch.float32)
    w = torch.as_tensor(rng.normal(size=(64, 3)), dtype=torch.float32)
    y_ref, g_ref = _grad(lambda t: _old_run(g, t), x, w)
    y0, g0 = _grad(g.run, x, w)  # 기본(graph.ste None)
    assert torch.equal(y0, y_ref) and torch.equal(g0, g_ref)
    assert set_ste(g, "identity") is None and g.ste is None  # --ste identity = 기본
    y1, g1 = _grad(g.run, x, w)
    assert torch.equal(y1, y_ref) and torch.equal(g1, g_ref)
    # clip 모드: 순전파 값은 같고 기울기만 다르다
    box = Box(np.full(g.input_dim, -0.3), np.full(g.input_dim, 0.3))
    for spec in ("clip:0.5", "clip-median:0.1", "clip-ibp"):
        cfg = set_ste(g, spec)
        cfg.bind(box)
        y2, g2 = _grad(g.run, x, w)
        assert torch.equal(y2, y_ref), spec
        assert not torch.equal(g2, g_ref), spec
    # clip 규칙: 첫 Sign 입력 z0에서 |z0| > 폭이면 기울기 0 — 폭 0.5 clip으로 z0의 기울기를 직접 본다
    set_ste(g, "clip:0.5")
    z = torch.as_tensor(rng.uniform(-2, 2, (16, 8)), dtype=torch.float32).requires_grad_(True)
    s = g.ste.apply(g.nodes[signs[0]], z)
    (gz,) = torch.autograd.grad(s.sum(), z)
    assert torch.equal(gz, (z.detach().abs() <= 0.5).float())
    s = g.ste.apply(g.nodes[signs[1]], z)  # 둘째 Sign: 항등 통과
    (gz,) = torch.autograd.grad(s.sum(), z)
    assert torch.equal(gz, torch.ones_like(z))
    # clip-ibp 첫 층 마스크 = interval_forward의 0 ∈ [l, u]
    from nn_verifier.abstraction.base import interval_forward

    cfg = set_ste(g, "clip-ibp")
    cfg.bind(box)
    l, u = interval_forward(g, box).bounds[g.nodes[signs[0]].inputs[0]]
    np.testing.assert_array_equal(cfg._keep[signs[0]].numpy(), ((l <= 0) & (u >= 0)).astype(np.float32))
    assert 0 < cfg._keep[signs[0]].sum() < cfg._keep[signs[0]].numel()  # 이 상자에서는 일부만 뒤집힐 수 있다
    cfg.bind(box)
    assert len(cfg._cache) == 1  # 같은 상자는 캐시
    # scope: 기본이면 키 없음, 설정하면 기본이 아닌 값만
    p = _sign_problem(g, -1.0, 1.0, [[1.0, 0.0, 0.0]], [-1e6])  # 위반 불가 → attack-only unknown
    set_ste(g, "identity")
    r = verify(p, None, "auto", "crown", None, Apgd(seed=0, samples=50), Budget(0.5), inter="crown")
    assert not {"attack_ste", "attack_step", "attack_init"} & set(r.scope), sorted(r.scope)
    set_ste(g, "clip-ibp")
    r = verify(
        p, None, "auto", "crown", None, make_attack("apgd", seed=0, samples=50, step="adam:0.25,0.99", init="vertex"), Budget(0.5), inter="crown"
    )
    assert (r.scope["attack_ste"], r.scope["attack_step"], r.scope["attack_init"]) == ("clip-ibp", "adam:0.25,0.99", "vertex")
    assert r.scope["attack"] == "adam" and r.status.value == "unknown"
    set_ste(g, "identity")
    assert type(make_attack("apgd", seed=1, samples=5)) is ATTACKS["apgd"]


def _grad_log(monkeypatch) -> list:
    log = []
    real = adam_mod.grad_of

    def wrapped(problem, x):
        log.append(hashlib.sha1(x.detach().cpu().numpy().tobytes()).hexdigest())
        return real(problem, x)

    monkeypatch.setattr(adam_mod, "grad_of", wrapped)
    return log


def _chained(make, problem, k, time_s, patience):
    a = make()
    cand, st = a.run(problem, time_s=time_s, patience=patience, max_steps=k)
    legs = 1
    while not st.terminal:
        assert st.stop == "max_steps", st.stop
        assert st.batch is None or set(AdamStep._STATE_KEYS) | {"step", "reason"} == set(st.batch)
        cand, st2 = a.run(problem, time_s=time_s, patience=patience, state=st, max_steps=k)
        assert st2 is st
        legs += 1
        assert legs < 10000
    return cand, st, legs, dict(a.last_stats)


def test_adam_step_resume(toy_problem, tmp_path, monkeypatch):
    g = load_graph(save(_sign_net(seed=1), tmp_path / "sign.onnx"))
    set_ste(g, "clip-median:0.5")
    sign_p = _sign_problem(g, -1.0, 1.0, [[1.0, -1.0, 0.0]], [-50.0])  # 큰 여유: 반례 없음 → patience로 끝남
    log = _grad_log(monkeypatch)
    for pname, p in (("toy", toy_problem), ("sign", sign_p)):
        make = lambda: AdamStep(seed=7, samples=200, lr_frac=0.25, decay=0.99)  # noqa: E731
        for time_s, patience in ((1e4, 3), (None, 20)):
            a = make()
            log.clear()
            cand, st = a.run(p, time_s=time_s, patience=patience)
            ref, ref_log, ref_ls = (cand, st), list(log), dict(a.last_stats)
            assert st.terminal and st.stop in ("patience", "found", "found_sample", "fixed"), st.stop
            for k in (1, 7, 37, 100, 141):
                log.clear()
                c1, s1, legs, ls1 = _chained(make, p, k, time_s, patience)
                what = f"{pname} time_s={time_s} k={k}"
                assert (ref[0] is None) == (c1 is None), what
                np.testing.assert_array_equal(st.best.x, s1.best.x, err_msg=what)
                assert st.best.U == s1.best.U and st.steps == s1.steps and st.n_restarts == s1.n_restarts, what
                for key in ("steps", "restarts", "stop", "samples", "U_best"):
                    assert ref_ls.get(key) == ls1.get(key), (what, key)
                assert log == ref_log, (what, len(log), len(ref_log))
                if st.steps > k:
                    assert legs >= 2, what
    # 마감(deadline 0)으로 매 스텝 끊기는 _run_batch를 state로 끝까지 이은 결과 = deadline 없는 한 번
    lo, hi = _box_t(toy_problem.input_set)
    x0 = ((lo + hi) / 2)[None]
    a = AdamStep(seed=0, samples=0, steps=30)
    xb, Ub, tb, bs = a._run_batch(toy_problem, x0, lo, hi, None, None)
    assert bs is None
    b = AdamStep(seed=0, samples=0, steps=30)
    xc, Uc, tc, bs = b._run_batch(toy_problem, x0, lo, hi, None, 0.0)
    n = 1
    while bs is not None:
        assert bs["reason"] == "time" and bs["step"] == n
        xc, Uc, tc, bs = b._run_batch(toy_problem, None, lo, hi, None, 0.0, state=bs)
        n += 1
    assert torch.equal(xb, xc) and torch.equal(Ub, Uc) and torch.equal(tb, tc)
    # lr = ε × lr_frac(성분별 반폭)
    _, _, _, bs = AdamStep(seed=0, samples=0, steps=30)._run_batch(toy_problem, x0, lo, hi, None, None, max_steps=1)
    assert torch.allclose(bs["lr"], ((hi - lo) / 2 * 0.25 * 0.99).expand_as(x0))


def test_init_vertex_in_box(tmp_path):
    g = load_graph(save(_sign_net(seed=2), tmp_path / "sign.onnx"))
    lo = np.array([0.1, -0.7, 0.25, 0.25])
    hi = np.array([0.3, 0.9, 0.25, 0.6])  # 셋째 성분 폭 0
    p = Problem(g, Box(lo, hi), [Objective(np.asarray([[1.0, -1.0, 0.0]]), np.asarray([-1e6]))], "v")
    lo_t, hi_t = _box_t(p.input_set)
    a = Apgd(seed=3, samples=0, restarts=200)
    assert a.init == "sample"
    a.init = "vertex"
    xs = a._starts(p.input_set, torch.Generator().manual_seed(3))
    assert torch.equal(xs[0], (lo_t + hi_t) / 2)  # r = 0 = 중심(종전)
    v = xs[1:]
    assert bool(((v == lo_t) | (v == hi_t)).all())  # 성분이 정확히 lo 또는 hi
    assert bool((v >= lo_t).all() and (v <= hi_t).all())
    assert bool((v[:, 2] == lo_t[2]).all())  # 폭 0 성분 고정
    for j in (0, 1, 3):  # 양쪽 끝이 다 나온다
        assert bool((v[:, j] == lo_t[j]).any() and (v[:, j] == hi_t[j]).any())

    # 시간 예산 모드: r = 0은 종전(표본 없으면 중심, 있으면 표본 최선점), r ≥ 1은 꼭짓점
    class Rec(Apgd):
        def _run_batch(self, problem, x0, lo, hi, gen, deadline, state=None, max_steps=None):
            self.seen.append(x0.clone())
            U, t = objective(problem, x0)
            self.last_stats["steps"] = 0
            return x0, U.detach(), t, None

    for samples in (0, 100):
        r = Rec(seed=5, samples=samples)
        r.init, r.seen = "vertex", []
        r.run(p, time_s=1e4, patience=6)
        assert len(r.seen) >= 7
        if samples == 0:
            assert torch.equal(r.seen[0][0], (lo_t + hi_t) / 2)
        else:
            assert not bool(((r.seen[0][0] == lo_t) | (r.seen[0][0] == hi_t)).all())  # 표본 최선점(균등 표본)
        for x0 in r.seen[1:]:
            assert bool(((x0[0] == lo_t) | (x0[0] == hi_t)).all())
    # make_attack 경로와 잘못된 값
    assert make_attack("apgd", seed=0, samples=0, init="vertex").init == "vertex"
    with pytest.raises(ValueError):
        make_attack("apgd", init="corner")
    with pytest.raises(ValueError):
        make_attack("pgd", step="adam:0.25,0.99")


def test_ste_nograd_shortcut(tmp_path, monkeypatch):
    """15-2-fix(#15-2 ts 30 시간 2배): 기울기 없는 forward(표본 평가·recheck)는 폭(median)·IBP 마스크 계산 없이 값만 — torch.sign과
    같고 Tensor.median을 부르지 않는다. clip-ibp는 bind 없이도 기울기 없는 forward가 지나가야 한다(종전과 같음)."""
    g = load_graph(save(_sign_net(), tmp_path / "sign.onnx"))
    signs = [n for n in g.order if g.nodes[n].op == "Sign"]
    rng = np.random.default_rng(5)
    x = torch.as_tensor(rng.uniform(-2, 2, (32, g.input_dim)), dtype=torch.float32)
    y_ref = _old_run(g, x)

    def boom(*a, **k):
        raise AssertionError("Tensor.median called in a no-grad forward")

    monkeypatch.setattr(torch.Tensor, "median", boom)
    for spec in ("clip:0.5", "clip-median:0.1", "clip-ibp"):
        set_ste(g, spec)
        with torch.no_grad():
            y = g.run(x)
        assert torch.equal(y, y_ref), spec
        z = torch.as_tensor(rng.uniform(-2, 2, (4, 8)), dtype=torch.float32)
        for s in signs:  # 첫 층·항등 통과·깊은 층 전부 값은 sign
            assert torch.equal(g.ste.apply(g.nodes[s], z), torch.sign(z)), (spec, s)
    monkeypatch.undo()
    set_ste(g, "clip-median:0.1")  # 기울기 있는 forward는 종전대로 폭 계산(기울기가 기준과 달라진다)
    w = torch.as_tensor(rng.normal(size=(32, 3)), dtype=torch.float32)
    _, g_ref = _grad(lambda t: _old_run(g, t), x, w)
    y2, g2 = _grad(g.run, x, w)
    assert torch.equal(y2, y_ref) and not torch.equal(g2, g_ref)
