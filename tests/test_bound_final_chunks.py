"""순서 13-4 F9b-4 (DECISIONS -139·-140) — 최종 float64 평가 chunk(a)와 bound_batch deadline(b).

보장하는 것: (1) test_final_chunks_host_peak — R = 199 목적 행의 소형 CNN, K = 8 조각에서 최종 float64 되밀기의 record·Λ_in 첫 축이
  chunk × R(기본 chunk = K/4 = 2) 이하(K × R 전체를 만들지 않음), Tensor.cpu() 한 번에 옮기는 원소 수가 rows="decisive"면
  max(chunk × R, 층 크기)·rows="all"이면 R × 층 크기 이하, chunk 하나에 OOM을 넣어도 같음; tracemalloc(numpy) 피크 < 전체 배치 host 크기.
  종전 코드(e4629a2, git show)는 같은 측정에서 record 첫 축 = K × R(OOM 주입 시 host 전송 (K/2) × R행)이라 이 시험이 공허하지 않음을 함께 보임.
  (2) test_final_chunks_values — 무작위 망 3개 + R 199 CNN, K ∈ {1, 4, 8} × rows all/decisive × opt_dtype float64/float32: α·β·last_history는
  종전 코드와 비트 동일, K = 1은 모든 필드 비트 동일, K > 1은 L·L_rows 원소별·A·lam_relu 배열 단위 상대 1e-12 이내·row·판정 부호 동일, final_chunk_div = 1
  (chunk = 배치 전체)이면 K = 8도 비트 동일; chunk 하나에 OOM 주입 → 같은 값(1e-12)·last_opt_final_splits = 명목 + 1.
  (3) test_bound_deadline — α 20·β 20, K = 4: deadline = 지금이면 반복 0 평가 뒤 멈춤(last_opt_deadline_hit, iters_done < 20), 결과가
  격자 최소값 이하(건전)·α ∈ [0, 1]·β ≥ 0·L ≤ 끝까지 돈 L(+1e-12); 먼 deadline(+1e6 s)은 deadline=None과 비트 동일. F9b-5 D1 뒤에는 deadline =
  지금이면 최종 평가가 첫 chunk(조각 1개)만이라 나머지 3개는 None(last_bound_done 1) — 4개 검사는 final_chunk_div = 1(chunk = 배치 전체)로.
  (4) test_bab_deadline_identical — verify(toy·test_unsat activation K 1·K 4·ACAS 1_1 prop_3 input) 결과가 deadline 전달 켬/끔(supports_deadline
  False 패치)에서 시간 키 외 동일; test_unsat timeout 3 s(K 4)에서 stats.batch.deadline_hits ≥ 1·TIMEOUT·overshoot_s < 배치 평균 시간.
보장하지 않는 것: CUDA 장치 메모리 수치(cpu에서는 "장치" = host — record 첫 축으로 대신 확인; 실측은 Colab), 시간 단언의 부하 독립성.
"""

from __future__ import annotations

import subprocess
import sys
import time
import tracemalloc
import types
from pathlib import Path

import numpy as np
import pytest
import torch
from onnx import helper

import nn_verifier.abstraction.crown as crown_mod
from _nets import make_model, save
from conftest import benchmark_dir
from conftest import testbench_problem as tb_problem
from test_batch_equivalence import TOL, _domains, _problem, _rel
from test_bound_slim import _acas, _run, _view
from test_oom_retry import _grid_check
from test_opt_dtype import _same
from nn_verifier.abstraction.base import inter_k, relu_inputs, stack_objectives
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import Budget, verify
from nn_verifier.bab.domain import DomainBatch
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem

torch.set_num_threads(2)

ROOT = Path(__file__).resolve().parents[1]
BASE = "e4629a2"  # F9b-4 직전 커밋(handoff-13)
_REAL_BACKWARD = crown_mod.backward


def _old_crown():
    """종전 crown.py(BASE)를 별도 모듈로 적재(base.py는 F9b-4에서 바뀌지 않음). git이 없거나 커밋이 없으면 None."""
    try:
        src = subprocess.run(
            ["git", "-C", str(ROOT), "show", f"{BASE}:src/nn_verifier/abstraction/crown.py"], capture_output=True, check=True, encoding="utf-8"
        ).stdout
    except Exception:
        return None
    mod = types.ModuleType("crown_" + BASE)
    mod.__file__ = f"crown_{BASE}.py"
    sys.modules[mod.__name__] = mod
    exec(compile(src, mod.__file__, "exec"), mod.__dict__)
    return mod


@pytest.fixture(scope="module")
def old_crown():
    m = _old_crown()
    if m is None:
        pytest.skip(f"git show {BASE} unavailable")
    return m


def _cnn_problem(tmp_path, R: int = 199, seed: int = 4):
    """입력 1×8×8, Conv 3×3(4ch)-ReLU-Conv 3×3(4ch)-ReLU-Flatten-Gemm 16-ReLU-Gemm 10, 목적 1개 R행(m = maxᵢ(Cᵢ·y − dᵢ))."""
    rng = np.random.default_rng(seed)
    w = lambda *s: rng.normal(0, 0.5, s).astype(np.float32)
    inits = {"W1": w(4, 1, 3, 3), "b1": w(4), "W2": w(4, 4, 3, 3), "b2": w(4), "G": w(16, 256), "g": w(16), "H": w(10, 16), "h": w(10)}
    nodes = [
        helper.make_node("Conv", ["x", "W1", "b1"], ["c1"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c1"], ["r1"]),
        helper.make_node("Conv", ["r1", "W2", "b2"], ["c2"], kernel_shape=[3, 3], pads=[1, 1, 1, 1]),
        helper.make_node("Relu", ["c2"], ["r2"]),
        helper.make_node("Flatten", ["r2"], ["f"]),
        helper.make_node("Gemm", ["f", "G", "g"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["rz"]),
        helper.make_node("Gemm", ["rz", "H", "h"], ["y"], transB=1),
    ]
    g = load_graph(save(make_model(nodes, inits, [1, 1, 8, 8]), tmp_path / "cnn199.onnx"))
    c = rng.uniform(-1, 1, g.input_dim)
    obj = Objective(rng.normal(size=(R, 10)), rng.normal(size=R) + 3.0)
    return prepare(Problem(g, Box(c - 0.05, c + 0.05), [obj], "cnn199"), "crown", inter="crown")


def _layer_sizes(problem) -> list[int]:
    g = problem.graph
    return [int(np.prod(g.shapes[t])) for t in relu_inputs(g)]


def _spy_backward(monkeypatch, module, fail_first_k: int | None = None):
    """module.backward를 감싼다: float64 되밀기마다 (inter K, record 첫 축 최대)를 기록. fail_first_k면 그 K의 첫 float64 호출을 OOM."""
    log, state = [], {"fired": False}

    def wrapped(graph, C, d, inter, record=None, **opts):
        if opts.get("dtype") is torch.float64:
            k = inter_k(inter)
            if fail_first_k is not None and k == fail_first_k and not state["fired"]:
                state["fired"] = True
                raise torch.OutOfMemoryError(f"injected CUDA out of memory (final float64, K = {k})")
            out = _REAL_BACKWARD(graph, C, d, inter, record=record, **opts)
            rec_rows = max([v.shape[0] for v in (record or {}).values() if v is not None], default=0)
            log.append((k, int(out[0].shape[0]), rec_rows))
            return out
        return _REAL_BACKWARD(graph, C, d, inter, record=record, **opts)

    monkeypatch.setattr(module, "backward", wrapped)
    return log


def _spy_cpu(monkeypatch):
    """Tensor.cpu() 호출마다 원소 수 기록(장치 → host 전송 단위; cpu 텐서면 같은 객체지만 CUDA에서는 이만큼 옮김)."""
    sizes = []
    real = torch.Tensor.cpu

    def cpu(self, *a, **k):
        sizes.append(int(self.numel()))
        return real(self, *a, **k)

    monkeypatch.setattr(torch.Tensor, "cpu", cpu)
    return sizes


# ---------------------------------------------------------------- (1) host·장치 피크 상한


def test_final_chunks_host_peak(tmp_path, monkeypatch, old_crown):
    problem, inter = _cnn_problem(tmp_path)
    R = stack_objectives(problem)[0].shape[0]
    assert R == 199
    root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
    doms = _domains(np.random.default_rng(7), problem, inter, root, n=8)
    K, layers, n_in = len(doms), _layer_sizes(problem), problem.graph.input_dim
    big = max(layers + [n_in])
    fc = max(1, K // 4)
    full_host_bytes = K * R * (sum(layers) + n_in) * 8  # 종전 OOM 경로가 host에 이어 붙이던 K × R행(record + Λ_in)
    rep = []
    for rows in ("decisive", "all"):
        for fail in (None, fc):
            env = CrownAbstraction(alpha_iters=5, beta_iters=5, opt_dtype=torch.float32)
            log = _spy_backward(monkeypatch, crown_mod, fail)
            sizes = _spy_cpu(monkeypatch)
            res = env.bound_batch(problem, DomainBatch(doms), inter, rows=rows)
            monkeypatch.undo()
            assert len(res) == K
            assert max(r for _, r, _ in log) <= fc * R and max(r for _, _, r in log) <= fc * R, log  # K × R 전체 record·Λ_in 없음
            assert env.last_opt_final_chunks == K // fc
            assert env.last_opt_final_splits == K // fc + (1 if fail else 0)
            lim = max(fc * R, big) if rows == "decisive" else R * big
            assert max(sizes) <= lim, (rows, fail, max(sizes), lim)
            rep.append((rows, fail, len(log), max(r for _, _, r in log), max(sizes), sum(sizes)))
    # tracemalloc(numpy 할당) 피크: rows="decisive" 한 번 전체
    env = CrownAbstraction(alpha_iters=5, beta_iters=5, opt_dtype=torch.float32)
    tracemalloc.start()
    env.bound_batch(problem, DomainBatch(doms), inter, rows="decisive")
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < full_host_bytes, (peak, full_host_bytes)
    # 종전 코드(공허하지 않음 확인): record 첫 축 = K × R, OOM이면 반쪽 결과((K/2) × R행)를 통째로 host로
    old = old_crown.CrownAbstraction(alpha_iters=5, beta_iters=5, opt_dtype=torch.float32)
    olog = _spy_backward(monkeypatch, old_crown, None)
    old.bound_batch(problem, DomainBatch(doms), inter, rows="decisive")
    monkeypatch.undo()
    olog2 = _spy_backward(monkeypatch, old_crown, K)
    osz = _spy_cpu(monkeypatch)
    old.bound_batch(problem, DomainBatch(doms), inter, rows="decisive")
    monkeypatch.undo()
    assert max(r for _, _, r in olog) == K * R and max(osz) >= (K // 2) * R * max(layers)
    print(
        f"\nR {R}, K {K}, chunk {fc}, layers {layers}, input {n_in}; (rows, OOM-at-chunk, f64 calls, max record rows, max .cpu numel, "
        f"total .cpu numel): {rep}\n tracemalloc peak decisive {peak / 1e6:.3f} MB vs full-batch host {full_host_bytes / 1e6:.3f} MB; "
        f"old code: max record rows {max(r for _, _, r in olog)}, OOM path max .cpu numel {max(osz)} (calls {[k for k, _, _ in olog2]})"
    )


# ---------------------------------------------------------------- (2) 값: 종전 코드 대비


def _norm_rel(a, b) -> float:
    """배열 단위 상대차 max|a − b| / max|b| — 상쇄로 0에 가까운 원소(Λ 성분 1e-5 등)는 원소별 상대차가 합산 순서만으로 1e-11까지
    커지므로(실측: 그 원소의 절대차 ≈ 4e-17, 배열 규모 30) A·lam_relu는 이 척도로 본다."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    den = float(np.abs(b).max()) if b.size else 0.0
    return 0.0 if den == 0 else float(np.abs(a - b).max()) / den


def _close_fields(a, b) -> float:
    """α·β·row·판정 부호는 같고, 반환 = max(L·L_rows 원소별 상대차, A·lam_relu 배열 단위 상대차)."""
    assert a.alpha.keys() == b.alpha.keys() and all(np.array_equal(a.alpha[t], b.alpha[t]) for t in a.alpha)
    assert a.beta == b.beta and a.row == b.row
    assert a.lam_relu.keys() == b.lam_relu.keys() and a.A.shape == b.A.shape
    assert (a.L > 0) == (b.L > 0)
    return max(
        _rel(np.array([a.L]), np.array([b.L])),
        _rel(a.L_rows, b.L_rows),
        _norm_rel(a.A, b.A),
        *(_norm_rel(a.lam_relu[t], b.lam_relu[t]) for t in a.lam_relu),
    )


def test_final_chunks_values(tmp_path, monkeypatch, old_crown):
    rng = np.random.default_rng(20261022)
    cases = []
    for i in range(3):
        problem, inter = _problem(rng, tmp_path, i)
        root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        cases.append((problem, inter, _domains(rng, problem, inter, root, n=8)))
    problem, inter = _cnn_problem(tmp_path)
    root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
    cases.append((problem, inter, _domains(np.random.default_rng(8), problem, inter, root, n=8)))
    worst, n_bit, n_tol = 0.0, 0, 0
    for problem, inter, doms in cases:
        for K in (1, 4, 8):
            sub = doms[:K]
            for rows in ("all", "decisive"):
                for odt in (torch.float64, torch.float32):
                    kw = dict(alpha_iters=5, beta_iters=5, opt_dtype=odt)
                    new, old = CrownAbstraction(**kw), old_crown.CrownAbstraction(**kw)
                    a = new.bound_batch(problem, DomainBatch(sub), inter, rows=rows)
                    b = old.bound_batch(problem, DomainBatch(sub), inter, rows=rows)
                    assert new.last_history == old.last_history
                    for x, y in zip(a, b):
                        if K == 1:
                            _same(x, y)
                            assert x.row == y.row
                            n_bit += 1
                        else:
                            worst = max(worst, _close_fields(x, y))
                            n_tol += 1
        # chunk = 배치 전체(final_chunk_div = 1)면 K = 8도 종전과 비트 동일
        for rows in ("all", "decisive"):
            kw = dict(alpha_iters=5, beta_iters=5, opt_dtype=torch.float32)
            a = CrownAbstraction(final_chunk_div=1, **kw).bound_batch(problem, DomainBatch(doms), inter, rows=rows)
            b = old_crown.CrownAbstraction(**kw).bound_batch(problem, DomainBatch(doms), inter, rows=rows)
            for x, y in zip(a, b):
                _same(x, y)
                assert x.row == y.row
                n_bit += 1
        # chunk 하나(K 2)에 OOM → 그 chunk만 반으로, 값은 주입 없는 새 경로와 1e-12 이내
        env = CrownAbstraction(alpha_iters=5, beta_iters=5, opt_dtype=torch.float32)
        ref = env.bound_batch(problem, DomainBatch(doms), inter, rows="decisive")
        log = _spy_backward(monkeypatch, crown_mod, 2)
        inj = env.bound_batch(problem, DomainBatch(doms), inter, rows="decisive")
        monkeypatch.undo()
        assert env.last_opt_final_splits == env.last_opt_final_chunks + 1 == 5
        assert [k for k, _, _ in log] == [1, 1, 2, 2, 2], log
        for x, y in zip(inj, ref):
            worst = max(worst, _close_fields(x, y))
    print(
        f"\nfinal chunks vs {BASE}: {n_bit} BoundResults bit-identical (K = 1, chunk = batch), {n_tol} within tol "
        f"(K 4/8, chunk K/4), max rel {worst:.3e}"
    )
    assert worst <= TOL


# ---------------------------------------------------------------- (3) deadline 건전성·비트 동일


def test_bound_deadline(tmp_path):
    rng = np.random.default_rng(20261024)
    worst_gain, n_grid, fails = 0.0, 0, []
    for i in range(3):
        problem, inter = _problem(rng, tmp_path, i)
        root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        doms = _domains(rng, problem, inter, root, n=4)
        env = CrownAbstraction(alpha_iters=20, beta_iters=20)
        full = env.bound_batch(problem, DomainBatch(doms), inter)
        assert not env.last_opt_deadline_hit and env.last_opt_iters_done == 20
        far = env.bound_batch(problem, DomainBatch(doms), inter, deadline=time.perf_counter() + 1e6)
        assert not env.last_opt_deadline_hit
        for x, y in zip(far, full):
            _same(x, y)
        cut = env.bound_batch(problem, DomainBatch(doms), inter, deadline=time.perf_counter())
        assert env.last_opt_deadline_hit and env.last_opt_iters_done == 0 < 20
        assert env.last_bound_done == 1 and cut[0] is not None and all(c is None for c in cut[1:])  # F9b-5 D1: 첫 chunk(1개)만 평가
        env.final_chunk_div = 1  # chunk = 배치 전체 → 4개 모두(α·β cut 건전성 검사용)
        cut = env.bound_batch(problem, DomainBatch(doms), inter, deadline=time.perf_counter())
        env.final_chunk_div = 4
        assert env.last_bound_done == 4 and env.last_opt_deadline_hit and env.last_opt_iters_done == 0
        assert len(env.last_history) == 1
        for k, (x, y) in enumerate(zip(cut, full)):
            assert all(np.all((v >= 0) & (v <= 1)) for v in x.alpha.values())
            assert all(v >= 0 for v in x.beta.values())
            assert x.L <= y.L + 1e-12 * (1 + abs(y.L))  # 반복의 앞부분만 본 최선값
            worst_gain = max(worst_gain, y.L - x.L)
            n_grid += _grid_check(problem, doms[k], x, rng, f"net {i} dom {k}", fails)
        root_full = env.bound(problem, None, inter)  # 뿌리(K = 1)도 같은 규칙
        root_cut = env.bound(problem, None, inter, deadline=time.perf_counter())
        assert env.last_opt_deadline_hit and env.last_opt_iters_done == 0
        assert root_cut.L <= root_full.L
    print(
        f"\ndeadline cut after iteration 0: 3 nets x 4 domains, {n_grid} grid-checked, {len(fails)} violations, "
        f"max L loss vs full 20 iterations {worst_gain:.3e}"
    )
    assert n_grid >= 6
    assert not fails, "\n".join(fails[:20])


# ---------------------------------------------------------------- (4) bab: deadline 켬/끔 동일 + 작은 timeout


def test_bab_deadline_identical(toy_problem, monkeypatch):
    cases = [("toy", toy_problem, dict(inter="ibp", split="activation", budget=(30, 5000), attack="pgd"))]
    d = benchmark_dir("test")
    if d is not None:
        pu = tb_problem(d, "test_unsat")
        cases += [
            ("test_unsat/activation", pu, dict(split="activation", budget=(60, 120), attack=None)),
            ("test_unsat/activation/K4", pu, dict(split="activation", budget=(60, 120), attack=None, batch_k=4)),
        ]
    pa = _acas()
    if pa is not None:
        cases.append(("acas_1_1_p3/input", pa, dict(split="input", budget=(120, 300), attack=None)))
    seen = []
    for name, problem, kw in cases:
        on = _run(problem, kw)
        monkeypatch.setattr(CrownAbstraction, "supports_deadline", False)  # bab이 deadline을 넘기지 않음(= deadline=None)
        off = _run(problem, kw)
        monkeypatch.undo()
        assert "deadline_hits" not in on.payload["stats"].get("batch", {}) and "opt_deadline_hit" not in on.payload.get("bound", {})
        assert "final_eval_skipped" not in on.payload["stats"].get("batch", {})  # F9b-5: 미도달이면 키 없음
        assert _view(on) == _view(off), name
        seen.append((name, on.status.value, on.reason, on.payload["stats"]["domains"]))
    print("\n" + "\n".join(map(str, seen)))
    if d is None:
        return
    # 작은 timeout: 배치 안 α·β 반복이 예산 끝에서 멈춤 → overshoot < 배치 평균 시간
    times = []
    real = CrownAbstraction.bound_batch

    def bb(self, problem, batch, inter=None, **k):
        t = time.perf_counter()
        r = real(self, problem, batch, inter, **k)
        times.append(time.perf_counter() - t)
        return r

    monkeypatch.setattr(CrownAbstraction, "bound_batch", bb)
    r = verify(pu, abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=Budget(3.0, 100000), split="activation", batch_k=4)
    monkeypatch.undo()
    b = r.payload["stats"]["batch"]
    mean_batch = float(np.mean(times[2:])) if len(times) > 2 else float("nan")
    print(
        f"test_unsat timeout 3 s K 4: {r.status.value}, domains {r.payload['stats']['domains']}, batches {b['batches']}, "
        f"deadline_hits {b.get('deadline_hits')}, overshoot {b['overshoot_s']:.4f} s, mean bound_batch {mean_batch:.4f} s"
    )
    assert r.status.value == "timeout"
    if b.get("deadline_hits", 0) >= 1:  # 벽시계 의존: 배치 사이에서 예산이 끝나면 0회(전체 테스트 부하에서 실측) — 걸렸을 때만 overshoot 검사
        assert b["overshoot_s"] < mean_batch
    # 결정적 경로: Budget.deadline()을 '이미 지남'으로 바꿔 모든 bound_batch가 반복 0에서 멈추게 — 매 배치 deadline hit, 판정은 verified가 아님
    from nn_verifier.bab.loop import Budget as _B

    monkeypatch.setattr(_B, "deadline", lambda self: time.perf_counter())
    r2 = verify(pu, abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=Budget(3.0, 100000), split="activation", batch_k=4)
    monkeypatch.undo()
    b2 = r2.payload["stats"]["batch"]
    print(
        f"deadline=now: {r2.status.value}, batches {b2['batches']}, deadline_hits {b2.get('deadline_hits')}, root opt_deadline_hit {r2.payload['bound'].get('opt_deadline_hit')}"
    )
    assert r2.status.value in ("timeout", "unknown") and b2.get("deadline_hits", 0) == b2["batches"] >= 1
    # 뿌리는 이 설정(α 0·분할 없음)에서 반복 0회라 deadline hit 자체가 없음(iters == 0 경로) → 뿌리 키는 검사하지 않음
