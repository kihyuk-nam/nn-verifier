"""순서 18-4 — deadline 빈틈 4곳 닫기(DECISIONS -191 (2)): 예산이 이미 끝났으면 뿌리 bound·조이기 첫 행 배치·중간 구간 α 반복·
attack 2단계·뿌리 국소 탐색을 더 돌리지 않는다(deadline_cut일 때만; 시계만 읽음).

보장하는 것: (1) test_root_bound_skipped — prepare 직후 예산이 끝나면 bound를 부르지 않고 TIMEOUT "timeout"·stats.deadline.root_bound_skipped·
  bound {}(증명·반증 없음); deadline_cut=False면 bound를 부른다(종전). (2) test_tighten_first_batch — 층 시작 검사 뒤·첫 행 배치 전에 예산이
  끝나면 그 층 backward 0회·구간 IBP 그대로·층 기록은 층 시작 건너뛰기와 같은 꼴(rows 0·skipped·deadline)·stats.deadline 행 합 일관·표본 건전;
  α 켬에서도 같음. (3) test_alpha_rows_deadline — _alpha_rows가 k번째 평가 뒤 멈추면 결과 = iters = k로 끝까지 돈 값(비트 동일)·≥ 반복 0·
  표본 건전·info 기록; deadline=None이면 인자 없는 호출과 비트 동일. (4) test_stage2_skipped — 남은 예산 0이면 2단계 run 없음·
  stage2_skipped_deadline; deadline_cut=False 또는 공격 몫만 0(인스턴스 예산 남음)이면 run 1회. (5) test_root_local_search_skipped — 남은 예산 0이면
  _local_search 없음·skipped_deadline; 예산이 남거나 deadline_cut=False면 부름. (6) test_ample_budget_identical — 예산이 넉넉하면 deadline_cut
  True/False가 판정·reason·bound·tree·stats·반례(시간 키 제외) 같음(verified toy, falsified test_sat, 2단계·국소 탐색 켬).
보장하지 않는 것: 실제 GPU 부하에서의 초과 시간 크기(Colab 실측 대상), CUDA 경로.
"""

from __future__ import annotations

import dataclasses
import time

import numpy as np
import torch

import nn_verifier.abstraction.crown as crown_mod
import nn_verifier.bab.loop as loop_mod
import nn_verifier.prepare as prepare_mod
from conftest import testbench_problem as tb_problem
from test_inter_alpha import _points, _preacts, _violations
from test_prepare_deadline import _problem, _strip
from nn_verifier.abstraction.base import act_inputs
from nn_verifier.abstraction.crown import CrownAbstraction, _alpha_rows, _alpha_tensors
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.attack import Apgd, Pgd
from nn_verifier.bab import Budget, verify
from nn_verifier.bab.loop import _new_attack_stats, _root_local_search, root_falsify, root_stage2
from nn_verifier.prepare import prepare
from nn_verifier.result import Status

torch.set_num_threads(2)

_REAL_PC = time.perf_counter


class _FlagTime:
    """time 모듈 대역: flag["on"]이면 perf_counter가 실제 + 1e7(어떤 deadline도 넘김)."""

    def __init__(self, flag: dict):
        self.flag = flag

    def perf_counter(self) -> float:
        return _REAL_PC() + (1e7 if self.flag["on"] else 0.0)

    def __getattr__(self, name):
        return getattr(time, name)


def _astats(attack):
    return _new_attack_stats(attack, 0.05, 0.02, 1, "candidates", 0, None)[0]


def _expired(timeout: float = 1e-6) -> Budget:
    b = Budget(timeout)
    time.sleep(0.01)
    assert b.remaining() == 0.0 and b.timed_out
    return b


# ---------------------------------------------------------------- (1) 뿌리 bound


def test_root_bound_skipped(toy_problem, monkeypatch):
    real_prepare = prepare_mod.prepare
    calls = []
    real_bound = CrownAbstraction.bound

    def spy_bound(self, *a, **k):
        calls.append(1)
        return real_bound(self, *a, **k)

    def run(cut):
        b = Budget(60, 5000)

        def expiring_prepare(*a, **k):  # 조이기는 예산 안에서 끝나고, 뿌리 하한 직전에 예산이 끝난다
            out = real_prepare(*a, **k)
            b.t0 -= 1e6
            return out

        monkeypatch.setattr(prepare_mod, "prepare", expiring_prepare)
        monkeypatch.setattr(CrownAbstraction, "bound", spy_bound)
        calls.clear()
        try:
            return verify(toy_problem, abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=b, split="auto", deadline_cut=cut), len(calls)
        finally:
            monkeypatch.undo()

    r, n = run(True)
    assert n == 0
    assert r.status is Status.TIMEOUT and r.reason == "timeout"
    st = r.payload["stats"]
    assert st["deadline"] == {"root_bound_skipped": True} and st["domains"] == 0 and st["queue"] == 1
    assert r.payload["bound"] == {} and "counterexample" not in r.payload
    assert r.payload["tree"][0]["status"] == "open" and r.payload["tree"][0]["L"] is None

    r_off, n_off = run(False)  # 종전: 예산이 끝나도 뿌리 하한을 한 번 구한다
    assert n_off == 1 and "deadline" not in r_off.payload["stats"] and "L_root" in r_off.payload["bound"]
    assert r_off.status is not Status.FALSIFIED


# ---------------------------------------------------------------- (2) 조이기 첫 행 배치


def _arm_at_layer(monkeypatch, which: int) -> dict:
    """crown.dataclasses.replace(g, output_name=t)(층 시작 검사 뒤·행 배치 루프 앞에 한 번) which번째 호출에서 시계를 넘긴다.
    crown.backward 호출을 텐서별로 센다(반환 flag {"on", "n", "bw"})."""
    flag = {"on": False, "n": 0, "bw": {}}
    real_dc = crown_mod.dataclasses
    real_bw = crown_mod.backward

    class _DC:
        def replace(self, obj, **k):
            if "output_name" in k:
                flag["n"] += 1
                if flag["n"] >= which:
                    flag["on"] = True
            return real_dc.replace(obj, **k)

        def __getattr__(self, name):
            return getattr(real_dc, name)

    def bw(graph, *a, **k):
        flag["bw"][graph.output_name] = flag["bw"].get(graph.output_name, 0) + 1
        return real_bw(graph, *a, **k)

    monkeypatch.setattr(crown_mod, "dataclasses", _DC())
    monkeypatch.setattr(crown_mod, "backward", bw)
    monkeypatch.setattr(crown_mod, "time", _FlagTime(flag))
    return flag


def test_tighten_first_batch(tmp_path, monkeypatch):
    rng = np.random.default_rng(20261111)
    seen = 0
    for i in range(8):
        p = _problem(rng, tmp_path, 400 + i, min_layers=2)
        g = p.graph
        _, ibp = prepare(p, "crown", None, inter="ibp")
        for alpha in (0, 3):
            kw = dict(inter="crown", batch=2, inter_alpha_iters=alpha)
            _, full = prepare(p, "crown", None, **kw)
            tightened = [x["layer"] for x in full.stats["layers"] if x.get("tightened")]
            if len(tightened) < 1:
                continue
            which = 2 if len(tightened) >= 2 else 1
            kcut = tightened[which - 1]
            flag = _arm_at_layer(monkeypatch, which)
            try:
                _, cut = prepare(p, "crown", None, deadline=_REAL_PC() + 3600, **kw)
            finally:
                monkeypatch.undo()
            names = act_inputs(g)
            t_cut = names[kcut]
            assert flag["bw"].get(t_cut, 0) == 0, (i, alpha)  # 이 층 backward 0회(종전: 첫 배치가 돎)
            assert cut.stats["deadline"]["layer"] == kcut
            lk = cut.stats["layers"][kcut]
            assert lk["rows"] == 0 and lk["skipped"] and lk["deadline"] and not lk["tightened"] and "deadline_rows_skipped" not in lk
            for k, t in enumerate(names):
                if k >= kcut:  # 이 층과 뒤 층은 IBP 그대로
                    assert np.array_equal(cut.bounds[t][0], ibp.bounds[t][0]) and np.array_equal(cut.bounds[t][1], ibp.bounds[t][1])
                else:  # 앞 층은 끝까지 조인 값
                    assert np.array_equal(cut.bounds[t][0], full.bounds[t][0]) and np.array_equal(cut.bounds[t][1], full.bounds[t][1])
            n_rows = sum(x["rows"] for x in full.stats["layers"] if x["layer"] >= kcut)
            assert cut.stats["deadline"]["rows_skipped"] == n_rows
            assert cut.stats["deadline"]["layers_skipped"] == sum(1 for x in full.stats["layers"] if x["layer"] >= kcut and x.get("tightened"))
            assert not _violations(g, cut, _preacts(g, _points(p.input_set, rng)))
            seen += 1
    assert seen >= 6


# ---------------------------------------------------------------- (3) _alpha_rows deadline


def _alpha_cases(tmp_path, rng, n=6):
    out = []
    i = 0
    while len(out) < n and i < 60:
        p = _problem(rng, tmp_path, 500 + i, min_layers=2)
        i += 1
        g = p.graph
        ibp = IbpAbstraction().intermediate(p)
        for k, t in enumerate(act_inputs(g)):
            a_names = _alpha_tensors(g, t, ibp.bounds)
            if k == 0 or not a_names:
                continue
            sub, numel = dataclasses.replace(g, output_name=t), int(np.prod(g.shapes[t]))
            j = np.arange(numel)
            Cm = np.zeros((2 * numel, numel))
            Cm[j, j], Cm[numel + j, j] = 1.0, -1.0
            out.append((p, g, t, sub, Cm, ibp, a_names))
            break
    return out


def test_alpha_rows_deadline(tmp_path, monkeypatch):
    rng = np.random.default_rng(20261112)
    cases = _alpha_cases(tmp_path, rng)
    assert len(cases) >= 4
    iters = 8
    for p, g, t, sub, Cm, ibp, a_names in cases:
        box = p.input_set
        args = (sub, Cm, ibp.bounds, box, a_names, g.shapes)
        b0, l0, _ = _alpha_rows(*args, iters, 0.1, "target", torch.float32)
        b1, l1, _ = _alpha_rows(*args, iters, 0.1, "target", torch.float32, deadline=None, info={})
        b2, l2, _ = _alpha_rows(*args, iters, 0.1, "target", torch.float32, deadline=_REAL_PC() + 3600)
        assert np.array_equal(b0, b1) and np.array_equal(l0, l1) and np.array_equal(b0, b2) and np.array_equal(l0, l2)
        for k in (1, 3):  # 평가 k+1번(반복 0..k) 뒤 시계가 넘어감 → 반복 k에서 멈춤
            flag = {"on": False, "n": 0}
            real_bw = crown_mod.backward

            def bw(*a, _k=k, _f=flag, _r=real_bw, **kk):
                out = _r(*a, **kk)
                _f["n"] += 1
                if _f["n"] >= _k + 1:
                    _f["on"] = True
                return out

            monkeypatch.setattr(crown_mod, "backward", bw)
            monkeypatch.setattr(crown_mod, "time", _FlagTime(flag))
            info: dict = {}
            try:
                bc, lc, _ = _alpha_rows(*args, iters, 0.1, "target", torch.float32, deadline=_REAL_PC() + 3600, info=info)
            finally:
                monkeypatch.undo()
            assert info == {"deadline_hit": True, "iters_done": k} and flag["n"] == k + 1
            bk, lk, _ = _alpha_rows(*args, k, 0.1, "target", torch.float32)  # 끝까지 k회 = 멈춘 결과(같은 궤적)
            assert np.array_equal(bc, bk) and np.array_equal(lc, l0) and (bc >= l0).all()
            # 표본 건전성: 행 Cm·z ≥ bc(float32 되밀기 — test_inter_alpha와 같은 허용)
            Z = _preacts(g, _points(box, rng))[t]
            vals = Z @ Cm.T
            assert (vals >= bc[None, :] - 1e-4 * (1 + np.abs(bc[None, :]))).all()


# ---------------------------------------------------------------- (4) attack 2단계


def test_stage2_skipped(toy_problem, monkeypatch):
    calls = []
    real = Apgd.run

    def wrapped(self, *a, **k):
        calls.append(k.get("state"))
        return real(self, *a, **k)

    monkeypatch.setattr(Apgd, "run", wrapped)

    def stage(budget, cut, stage1_s=None):
        a = Apgd(seed=0, samples=0)
        astats = _astats(a)
        pre = root_falsify(toy_problem, a, Budget(1e4), 0.1, astats, attack_stage1_frac=1e-9)  # 1단계가 시간으로 끊김(terminal 아님)
        assert pre.get("stage2") is True and not pre["state"].terminal
        if stage1_s is not None:
            astats["stage1_s"] = stage1_s
        calls.clear()
        root_stage2(toy_problem, a, budget, 0.1, astats, pre, deadline_cut=cut)
        return len(calls), astats

    n, st = stage(_expired(), True)
    assert n == 0 and st["stage2_skipped_deadline"] is True and st["skipped_stage2"] is False
    n, st = stage(_expired(), False)  # 종전: time_s = 0이어도 run 1회
    assert n == 1 and "stage2_skipped_deadline" not in st
    n, st = stage(Budget(1e4), True, stage1_s=1e9)  # 공격 몫만 0, 인스턴스 예산은 남음 → 종전대로 run 1회
    assert n == 1 and "stage2_skipped_deadline" not in st


# ---------------------------------------------------------------- (5) 뿌리 국소 탐색


def test_root_local_search_skipped(toy_problem, monkeypatch):
    calls = []
    real = loop_mod._local_search

    def spy(*a, **k):
        calls.append(1)
        return real(*a, **k)

    monkeypatch.setattr(loop_mod, "_local_search", spy)

    def run(budget, cut):
        out = {"cex": None, "reason": None, "x_best": None, "U_best": None, "lstats": None, "shallow": None}
        calls.clear()
        _root_local_search(toy_problem, out, budget, 0.1, True, 0.05, 64, None, deadline_cut=cut)
        return len(calls), out

    n, out = run(_expired(), True)
    assert n == 0 and out["lstats"]["skipped_deadline"] is True and out["cex"] is None and out["x_best"] is None
    n, out = run(_expired(), False)
    assert n == 1 and "skipped_deadline" not in out["lstats"]
    n, out = run(Budget(1e4), True)
    assert n == 1 and "skipped_deadline" not in out["lstats"]


# ---------------------------------------------------------------- (6) 예산 넉넉 → 종전과 같음


def test_ample_budget_identical(toy_problem, test_dir):
    def run(p, cut, md=5000, **kw):
        r = verify(p, budget=Budget(60, md), deadline_cut=cut, **kw)
        cex = r.payload.get("counterexample")
        st = _strip(r.payload.get("stats", {}))
        return r.status, r.reason, _strip(r.payload.get("bound", {})), r.payload.get("tree"), st, cex

    kw_v = dict(abstraction=CrownAbstraction(beta_iters=20), attack=Pgd(step_frac=0.01, steps=20, restarts=2), split="auto")
    on, off = run(toy_problem, True, **kw_v), run(toy_problem, False, **kw_v)
    assert on[0] is Status.VERIFIED and on == off and "deadline" not in on[4]
    sat = tb_problem(test_dir, "test_sat")
    for kw in (
        dict(attack=Apgd(seed=0)),
        dict(attack=Apgd(seed=0), attack_stage1_frac=0.2, local_search=True),
    ):
        on, off = run(sat, True, **kw), run(sat, False, **kw)
        assert on[0] is Status.FALSIFIED and on[:4] == off[:4] and on[5] == off[5]
        assert "stage2_skipped_deadline" not in (on[4].get("attack") or {})
    unsat = tb_problem(test_dir, "test_unsat")
    kw = dict(attack=Apgd(seed=0), attack_stage1_frac=0.2, local_search=True)
    on, off = run(unsat, True, md=40, **kw), run(unsat, False, md=40, **kw)  # max_domains로 결정적으로 멈춤(벽시계 timeout이 아님)
    assert on == off and "deadline" not in on[4] and "skipped_deadline" not in (on[4].get("local_search") or {})
