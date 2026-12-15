"""순서 18-4(DECISIONS -189) — 원소 예산 상계(cap_batch)와 층별 조이기 OOM 반감 재시도.

보장하는 것: (1) cap_batch 산술(기본 예산 2^28, 조이기는 예산/2). (2) 작은 base.MEM_ELEMS로 상계를 걸면 층별 조이기(intermediate)의
  되밀기 행 수가 2·b_eff 이하이고, 중간 구간이 상계 없는 결과와 같으며(행은 독립 — allclose), 표본 점에서 건전하고, 층 stats에 batch_cap이
  남는다; 기본 예산에서는 batch_cap 키가 없다. (3) 표본 순전파(_sample_best)와 (4) 뿌리 국소 탐색(_local_search)의 묶음이 상계 이하이고
  평가 수·결과가 같다. (5) CUDA OOM 주입(cpu, monkeypatch)이면 같은 행을 반 묶음으로 다시 해 같은 구간을 내고 oom_halvings를 남기며,
  1행에서도 OOM이면 그대로 올린다.
보장하지 않는 것: 실제 GPU에서 메모리가 예산 안에 든다는 것(cpu 시험 — 묶음 크기·제어 흐름만 확인).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from onnx import helper

import nn_verifier.abstraction.base as base_mod
import nn_verifier.abstraction.crown as crown_mod
import nn_verifier.attack.base as attack_mod
from _nets import make_model, save
from test_sound_grid import _samples
from nn_verifier.abstraction.base import cap_batch, graph_max_numel
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.attack import Apgd
from nn_verifier.bab.loop import _local_search
from nn_verifier.model.graph import load_graph
from nn_verifier.spec.types import Box, Objective, Problem

torch.set_num_threads(2)

_REAL_BACKWARD = crown_mod.backward
_REAL_OBJECTIVE = attack_mod.objective


def _net(tmp_path, d=-0.5) -> Problem:
    """4 → 16 → 16 → 16 → 2 Gemm-Relu 사슬(상자 [−1, 1]⁴ — 뒤 층에 불안정 원소가 많다). 최대 활성 크기 16."""
    rng = np.random.default_rng(20261110)
    dims = [4, 16, 16, 16, 2]
    nodes, inits, prev = [], {}, "x"
    for i in range(len(dims) - 1):
        inits[f"W{i}"] = rng.normal(0, 1, (dims[i + 1], dims[i])).astype(np.float32)
        inits[f"b{i}"] = rng.normal(0, 0.3, dims[i + 1]).astype(np.float32)
        last = i == len(dims) - 2
        z = "y" if last else f"z{i}"
        nodes.append(helper.make_node("Gemm", [prev, f"W{i}", f"b{i}"], [z], transB=1))
        if not last:
            nodes.append(helper.make_node("Relu", [z], [f"h{i}"]))
            prev = f"h{i}"
    g = load_graph(save(make_model(nodes, inits, [1, 4]), tmp_path / "memcap.onnx"))
    obj = Objective(np.array([[1.0, -1.0]]), np.array([d]))
    return Problem(g, Box(-np.ones(4), np.ones(4)), [obj], "memcap")


def _spy_backward(rows: list, fail_over: int | None = None):
    def spy(graph, C, d, inter, record=None, **opts):
        n = int(np.asarray(C).shape[0])
        if fail_over is not None and n > fail_over:
            raise torch.OutOfMemoryError("injected CUDA out of memory")
        rows.append(n)
        return _REAL_BACKWARD(graph, C, d, inter, record=record, **opts)

    return spy


def _tighten(p, **kw):
    ibp = IbpAbstraction().intermediate(p)
    return CrownAbstraction().intermediate(p, ibp, **kw)


def _same_bounds(a, b, rtol, atol):
    assert a.bounds.keys() == b.bounds.keys()
    for t in a.bounds:
        for x, y in zip(a.bounds[t], b.bounds[t]):
            np.testing.assert_allclose(x, y, rtol=rtol, atol=atol)


def test_cap_batch_arithmetic(tmp_path):
    assert base_mod.MEM_ELEMS == 1 << 28
    assert cap_batch(512, 1 << 19) == 512
    assert cap_batch(512, (1 << 19) + 1) == 511
    assert cap_batch(512, 1 << 40) == 1
    assert cap_batch(512, 0) == 512
    assert cap_batch(512, 1 << 18, base_mod.MEM_ELEMS // 2) == 512
    assert cap_batch(512, 1 << 19, base_mod.MEM_ELEMS // 2) == 256
    assert graph_max_numel(_net(tmp_path).graph) == 16


def test_graph_max_numel_cached(tmp_path, monkeypatch):
    """domain마다 불려도 다시 세지 않는다(shapes 객체 단위 기억) — output_name만 바꾼 사본도 적중, 다른 그래프는 새로 센다."""
    import dataclasses

    g = _net(tmp_path).graph
    base_mod._NUMEL_CACHE.clear()
    assert graph_max_numel(g) == 16 and len(base_mod._NUMEL_CACHE) == 1
    calls = []
    monkeypatch.setattr(base_mod.np, "prod", lambda *a, **k: calls.append(1) or 1)
    assert graph_max_numel(g) == 16
    assert graph_max_numel(dataclasses.replace(g, output_name=g.order[0])) == 16
    assert calls == []
    g2 = dataclasses.replace(g, shapes=dict(g.shapes))  # 다른 shapes 객체 → 다시 센다(여기서는 가짜 prod = 1)
    assert graph_max_numel(g2) == 1 and calls


@pytest.mark.parametrize("mem, b_eff", [(64, 2), (32, 1)])
def test_tighten_cap(tmp_path, monkeypatch, mem, b_eff):
    p = _net(tmp_path)
    ref64 = _tighten(p, dtype=torch.float64, pad=0.0)
    ref32 = _tighten(p)
    assert all("batch_cap" not in s and "oom_halvings" not in s for s in ref32.stats["layers"])
    assert sum(s["rows"] for s in ref32.stats["layers"]) > 4 * b_eff  # 상계가 실제로 묶음을 쪼갠다

    monkeypatch.setattr(base_mod, "MEM_ELEMS", mem)
    rows: list[int] = []
    monkeypatch.setattr(crown_mod, "backward", _spy_backward(rows))
    cap64 = _tighten(p, dtype=torch.float64, pad=0.0)
    logs: list[dict] = []
    cap32 = _tighten(p, log=logs.append)
    assert rows and max(rows) <= 2 * b_eff
    tight = [s for s in cap32.stats["layers"] if s["tightened"]]
    assert tight and all(s["batch_cap"] == b_eff for s in tight)
    assert all(s.get("batch_cap") == b_eff for s in logs if s["tightened"])
    assert cap32.stats["batch"] == 512  # 명목 batch는 그대로
    _same_bounds(cap64, ref64, rtol=1e-12, atol=1e-12)
    _same_bounds(cap32, ref32, rtol=1e-5, atol=1e-6)

    # 건전성: 표본 점의 ReLU 입력 값이 조인 구간 안(float32 순전파 여유)
    x = _samples(p.input_set, np.random.default_rng(0)).astype(np.float32)
    with torch.no_grad():
        vals = p.graph.run(torch.from_numpy(x).reshape(-1, 4), keep_all=True)
    for inter in (cap32, cap64):
        for t, (lo, hi) in inter.bounds.items():
            if t not in vals or t == p.graph.input_name:
                continue
            v = vals[t].reshape(len(x), -1).double().numpy()
            tol = 1e-5 * (1 + np.abs(v))
            assert (v >= lo.reshape(1, -1) - tol).all() and (v <= hi.reshape(1, -1) + tol).all(), t


def test_tighten_oom_retry(tmp_path, monkeypatch):
    p = _net(tmp_path)
    ref = _tighten(p, dtype=torch.float64, pad=0.0, batch=8)
    rows: list[int] = []
    monkeypatch.setattr(crown_mod, "backward", _spy_backward(rows, fail_over=4))
    out = _tighten(p, dtype=torch.float64, pad=0.0, batch=8)
    assert rows and max(rows) <= 4
    tight = [s for s in out.stats["layers"] if s["tightened"] and s["rows"] > 4]
    assert tight and all(s["oom_halvings"] > 0 for s in tight)
    assert all("batch_cap" not in s for s in out.stats["layers"])
    _same_bounds(out, ref, rtol=1e-12, atol=1e-12)
    assert sum(s["rows"] for s in out.stats["layers"]) == sum(s["rows"] for s in ref.stats["layers"])


def test_tighten_oom_one_row_raises(tmp_path, monkeypatch):
    p = _net(tmp_path)
    monkeypatch.setattr(crown_mod, "backward", _spy_backward([], fail_over=0))
    with pytest.raises(torch.OutOfMemoryError):
        _tighten(p, dtype=torch.float64, pad=0.0, batch=8)


def _spy_objective(sizes: list):
    def spy(problem, x):
        sizes.append(int(x.shape[0]))
        return _REAL_OBJECTIVE(problem, x)

    return spy


def test_sample_cap(tmp_path, monkeypatch):
    p = _net(tmp_path, d=-1e6)  # U > 0 어디서나 → 표본을 끝까지 평가
    a = Apgd(samples=1000)
    lo, hi = attack_mod._box_t(p.input_set)
    x_ref, U_ref, _, n_ref = a._sample_best(p, lo, hi, torch.Generator().manual_seed(0), None)
    assert n_ref == 1000 and "sample_batch_cap" not in a.last_stats

    monkeypatch.setattr(base_mod, "MEM_ELEMS", 16 * 7)  # 표본 묶음 상계 7
    sizes: list[int] = []
    monkeypatch.setattr(attack_mod, "objective", _spy_objective(sizes))
    a = Apgd(samples=1000)
    x, U, t, n = a._sample_best(p, lo, hi, torch.Generator().manual_seed(0), None)
    assert a.last_stats["sample_batch_cap"] == 7
    assert max(sizes) <= 7 and sum(sizes) == 1000 and n == 1000
    assert bool(((x >= lo) & (x <= hi)).all())
    U_chk, _ = _REAL_OBJECTIVE(p, x[None])
    assert abs(float(U_chk[0]) - U) <= 1e-6 * (1 + abs(U))  # 같은 목적의 유효한 최선점
    assert np.isfinite(U_ref) and x_ref is not None


def test_local_search_cap(tmp_path, monkeypatch):
    p = _net(tmp_path, d=-1e6)  # 위반 없음 → stall로 결정적으로 멈춤(시간 상한 60 s는 안전장치)
    st_ref: dict = {}
    x_ref, U_ref = _local_search(p, None, 60.0, 512, st_ref, stall=4)
    assert "batch_cap" not in st_ref and st_ref["stop"] == "stall"

    n_max = max(graph_max_numel(p.graph), graph_max_numel(attack_mod.forward_graph(p.graph)))
    monkeypatch.setattr(base_mod, "MEM_ELEMS", n_max * 3)
    sizes: list[int] = []
    monkeypatch.setattr(attack_mod, "objective", _spy_objective(sizes))
    st: dict = {}
    x, U = _local_search(p, None, 60.0, 512, st, stall=4)
    assert st["batch_cap"] == 3 and max(sizes) <= 3
    assert st["stop"] == st_ref["stop"] and st["evals"] == st_ref["evals"] == sum(sizes)
    assert abs(U - U_ref) <= 1e-6 * (1 + abs(U_ref))
