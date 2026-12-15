"""순서 9c(HANDOFF-07 §5.1) — 분할 층 필터 ActivationSplit(layers) · verify(split_layers) · run.py --split-layers:
(a) layers=None(기본·명시·객체)은 종전과 판정·트리·L·stats 비트 동일, 입력 분할이면 무시(scope.split_layers_ignored)하고 결과 동일;
(b) layers={k}이면 9a의 layer_hist로 강제 확인 — 층 k 밖의 분할 자식 수 ≤ 2 × layer_fallback, fallback이 0이면 모든 분할이 층 k;
    last_scores는 거르기 전 전체 목록(층 k 밖 후보 포함 가능);
(c) 층 0 뉴런이 모두 안정인 망에서 split_layers={0} → 매 분할이 fallback(layer_fallback = 분할 횟수)이고 판정·트리·L은 None과 같다;
(d) 건전성: 강제 분할(층 0 / 마지막 층)로 verified면 격자 201² 최소 m > 0, 증명된 조각마다 조각 안 격자 점의 m ≥ L(잘못된 인증 0);
test_retighten_above_stats: 재조이기 B(next_layer_cone, every 1) + layers 지정에서 stats.retighten.unstable_above_before ≥ after ≥ 0
(누적), 재조이기를 끄면 stats.retighten 키 자체가 없다."""

from __future__ import annotations

from collections import Counter

import numpy as np
import torch
from onnx import helper

from _nets import make_model, random_chain_net, save
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import ActivationSplit, Budget, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Counterexample, Status, recheck
from nn_verifier.run import build_parser
from nn_verifier.spec.types import Box, Objective, Problem

B_CFG = {"scope": "next_layer_cone", "every_depth": 1}


def _problems(tmp_path, n: int, seed: int, n_in: int | None = None, min_layers: int = 2) -> list[Problem]:
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        model, layers, n_out = random_chain_net(rng)
        if (n_in is not None and layers[0][0].shape[1] != n_in) or len(layers) - 1 < min_layers:
            continue
        g = load_graph(save(model, tmp_path / f"l{seed}_{len(out)}.onnx"))
        k = layers[0][0].shape[1]
        c = rng.uniform(-1, 1, k)
        eps = float(rng.choice([0.5, 0.8, 1.0]))
        rows = int(rng.integers(1, 3))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows) - 0.5)
        out.append(Problem(g, Box(c - eps, c + eps), [obj], f"l{seed}_{len(out)}"))
    return out


def _run(p: Problem, max_domains: int = 40, **kw):
    return verify(p, abstraction=CrownAbstraction(beta_iters=5), attack=None, budget=Budget(120, max_domains), **kw)


def _strip(o, top: bool = True):
    if isinstance(o, dict):
        drop = {"time_s", "inter"} if top else {"time_s"}
        return {k: _strip(v, False) for k, v in o.items() if k not in drop}
    return o


def _digest(r) -> dict:
    p = r.payload
    bound = {k: v for k, v in (p.get("bound") or {}).items() if k != "root_bound_s"}
    return {"status": r.status, "reason": r.reason, "bound": bound, "tree": p.get("tree"), "stats": _strip(p.get("stats", {}))}


def _split_layers_of(r) -> list[int]:
    return [nd["splits"][-1][0] for nd in r.payload["tree"][1:]]


def test_split_layers(tmp_path):
    probs = _problems(tmp_path, 10, 20261010)
    # (a) None = 종전
    for p in probs[:6]:
        r0 = _run(p)
        r1 = _run(p, split_layers=None)
        r2 = _run(p, split=ActivationSplit(layers=None))
        r3 = _run(p, split="activation", split_layers=None)
        assert _digest(r0) == _digest(r1) == _digest(r2) == _digest(r3), p.id
        sp = r0.payload["stats"].get("split") or {}
        assert "layer_fallback" not in sp and r0.scope["split_layers"] is None and "split_layers_ignored" not in r0.scope
        ri0, ri1 = _run(p, split="input"), _run(p, split="input", split_layers={0})
        assert _digest(ri0) == _digest(ri1), p.id  # 입력 분할이면 무시
        assert ri1.scope["split_layers"] is None and ri1.scope["split_layers_ignored"] == [0]
    # (b) 층 강제 — layer_hist(9a)로 확인
    n_forced, n_fb, moved = 0, 0, 0
    for p in probs:
        n_layers = len(relu_inputs(p.graph))
        base = _run(p)
        for k in range(n_layers):
            r = _run(p, split_layers={k})
            assert r.scope["split_layers"] == [k]
            sp = r.payload["stats"].get("split")
            if sp is None:  # 뿌리에서 끝남
                assert r.reason in ("root_bound", "attack"), (p.id, r.reason)
                continue
            fb, hist = sp["layer_fallback"], sp["layer_hist"]
            assert sum(hist.values()) == sp["activation_splits"]
            outside = sum(c for j, c in hist.items() if j != k)
            assert outside <= 2 * fb, (p.id, k, hist, fb)
            if fb == 0:
                assert set(_split_layers_of(r)) <= {k}, (p.id, k, hist)
            n_forced += sp["activation_splits"] > 0
            n_fb += fb > 0
            moved += _split_layers_of(r) != _split_layers_of(base)
            # 판정 종류는 바뀔 수 있으나 반례는 recheck 통과, verified는 큐 소진·뿌리 증명뿐(정확성 원칙)
            if r.status is Status.FALSIFIED:
                assert recheck(p, Counterexample.from_dict(r.payload["counterexample"]).x)[0]
            if r.status is Status.VERIFIED:
                assert r.reason in ("root_bound", "bab_exhausted")
    print(f"\nforced runs with splits {n_forced}, with fallback {n_fb}, split sequence changed vs auto {moved}")
    assert n_forced >= 10 and moved >= 3 and n_fb >= 1


def _stable_first_layer_problem(tmp_path, seed: int) -> Problem:
    """층 0 뉴런이 상자 전체에서 활성(z₀ = W₀x + b₀ ≥ 4 − 0.4 > 0)인 Gemm-Relu-Gemm-Relu-Gemm 망 — 층 0에 분할 후보가 없다."""
    rng = np.random.default_rng(seed)
    h0, h1 = 5, 6
    W0 = (rng.uniform(-1, 1, (h0, 2)) * 0.2).astype(np.float32)
    b0 = np.full(h0, 4.0, np.float32)
    W1 = rng.normal(0, 1, (h1, h0)).astype(np.float32)
    W2, b2 = rng.normal(0, 1, (1, h1)).astype(np.float32), rng.normal(0, 0.5, 1).astype(np.float32)
    # 층 1이 불안정하도록 b1을 W1·h0(중심)에 맞춰 빼 준다
    h_center = np.maximum(W0 @ np.zeros(2) + b0, 0)
    b1 = (-(W1 @ h_center) + rng.normal(0, 0.3, h1)).astype(np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z0"], transB=1),
        helper.make_node("Relu", ["z0"], ["h0"]),
        helper.make_node("Gemm", ["h0", "W1", "b1"], ["z1"], transB=1),
        helper.make_node("Relu", ["z1"], ["h1"]),
        helper.make_node("Gemm", ["h1", "W2", "b2"], ["y"], transB=1),
    ]
    g = load_graph(save(make_model(nodes, {"W0": W0, "b0": b0, "W1": W1, "b1": b1, "W2": W2, "b2": b2}, [1, 2]), tmp_path / f"stable{seed}.onnx"))
    box = Box(np.full(2, -1.0), np.full(2, 1.0))
    xs = rng.uniform(-1, 1, (4000, 2))
    v = g.forward(xs).ravel()
    d = np.array([v.min() - 0.02 * (v.max() - v.min())])  # 빠듯하게 → 분할이 필요
    return Problem(g, box, [Objective(np.ones((1, 1)), d)], f"stable{seed}")


def test_split_layers_fallback(tmp_path):
    # (c) 층 0이 모두 안정 → 매 분할이 fallback, 결과는 None과 같다
    n_split = 0
    for seed in range(6):
        p = _stable_first_layer_problem(tmp_path, seed)
        r0, r1 = _run(p, 30), _run(p, 30, split_layers={0})
        d0, d1 = _digest(r0), _digest(r1)
        sp1 = d1["stats"].get("split")
        if sp1 is not None:
            fb = sp1.pop("layer_fallback")
            n_parents = len({nd["parent"] for nd in r1.payload["tree"][1:]})
            # 분할(부모) 하나마다 fallback 한 번(+1: 예산이 첫 자식에서 끝나 자식이 트리에 없는 마지막 분할)
            assert fb in (n_parents, n_parents + 1), (p.id, fb, n_parents)
            assert 0 not in sp1["layer_hist"], (p.id, sp1["layer_hist"])
            n_split += fb > 0
        assert d0 == d1, p.id
        assert r1.scope["split_layers"] == [0]
    print(f"\nfallback nets with splits {n_split}")
    assert n_split >= 3


def _grid(box: Box, n: int = 201) -> np.ndarray:
    g0, g1 = (np.linspace(box.lo[i], box.hi[i], n) for i in range(2))
    return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)


def test_split_layers_sound(tmp_path):
    # (d) 강제 분할의 건전성 — test_bab_sound 방식(입력 2, 격자 201²) + 증명된 조각마다 조각 안 격자 점의 m ≥ L
    counts, wrong, n_pieces = Counter(), [], 0
    for p in _problems(tmp_path, 12, 20261011, n_in=2):
        g = p.graph
        xs = _grid(p.input_set)
        mv = np.min([o.value(g.forward(xs)) for o in p.objectives], axis=0).reshape(-1)
        with torch.no_grad():
            vals = g.run(torch.as_tensor(xs.astype(np.float32)).reshape(len(xs), *g.input_shape[1:]), keep_all=True)
        names = relu_inputs(g)
        z = {k: vals[t].reshape(len(xs), -1).numpy().astype(np.float64) for k, t in enumerate(names)}
        for layers in ({0}, {len(names) - 1}):
            r = verify(p, abstraction=CrownAbstraction(beta_iters=10), attack=None, budget=Budget(10, 300), split_layers=layers)
            counts[r.status.value] += 1
            if r.status is Status.VERIFIED and mv.min() <= 0:
                wrong.append((p.id, sorted(layers), r.reason, float(mv.min())))
            if r.status is Status.FALSIFIED:
                assert recheck(p, Counterexample.from_dict(r.payload["counterexample"]).x)[0], p.id
            for nd in r.payload["tree"]:
                if nd["status"] != "proved" or nd["L"] is None:
                    continue
                m = np.ones(len(xs), dtype=bool)
                for lk, j, sg in nd["splits"]:
                    m &= (z[lk][:, j] >= 0) if sg > 0 else (z[lk][:, j] <= 0)
                if not m.any():
                    continue
                n_pieces += 1
                m_min = float(mv[m].min())
                if m_min < nd["L"] - 1e-5 * (1 + abs(m_min)):
                    wrong.append((p.id, sorted(layers), nd["id"], m_min, nd["L"]))
    print(f"\nforced-split soundness: {dict(counts)}, proved pieces checked {n_pieces}")
    assert not wrong, f"WRONG CERTIFICATION: {wrong[:10]}"
    assert counts["verified"] >= 3 and n_pieces >= 20


def test_retighten_above_stats(tmp_path):
    n_calls, n_drop = 0, 0
    for p in _problems(tmp_path, 8, 20261012, min_layers=3):
        r_off = _run(p, 40, split_layers={0})
        assert "retighten" not in r_off.payload["stats"]
        r = _run(p, 40, split_layers={0}, retighten=B_CFG)
        rs = r.payload["stats"].get("retighten")
        if rs is None:  # 뿌리에서 끝남
            continue
        before, after = rs["unstable_above_before"], rs["unstable_above_after"]
        assert before >= after >= 0, (p.id, rs)
        if rs["calls"] == 0:
            assert before == after == 0
        n_calls += rs["calls"]
        n_drop += before > after
    print(f"\nretighten calls {n_calls}, runs where above-unstable dropped {n_drop}")
    assert n_calls > 0 and n_drop >= 1


def test_split_layers_cli():
    ns = build_parser().parse_args(["a.onnx", "b.vnnlib", "--split-layers", "3,4", "--dump-open", "50"])
    assert ns.split_layers == {3, 4} and ns.dump_open == 50
    ns0 = build_parser().parse_args(["a.onnx", "b.vnnlib"])
    assert ns0.split_layers is None and ns0.dump_open == 0
