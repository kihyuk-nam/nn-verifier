"""순서 9d 결함 수정(DECISIONS -89): Z3Leaf의 시간 상한은 소프트 timeout(z3 `set("timeout")`)만으로는 지켜지지 않았다(1_1 prop_1 호출 1회
15,410 s 실측). 이제 time_s + 0.5 s 뒤 ctx.interrupt()로 강제 중단한다 — 뿌리 불안정이 많은(≈ 100) 소형 망에서 time_s=0.3이면 호출이
몇 초 안에 끝나고(결과 None = unknown, 또는 그 안에 끝났으면 BoundResult) 판정을 바꾸지 않는다. 시간 상한이 None이면 종전과 같다."""

from __future__ import annotations

import time

import numpy as np
from onnx import helper

from _nets import make_model, save
from nn_verifier.abstraction.base import BoundResult
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import Domain
from nn_verifier.leaf import Z3Leaf
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem

WALL_SLACK_S = 4.0  # 타이머 발화 + z3가 중단 요청을 받아들이는 시간 여유(실측: 1 s 안팎)


def _hard_net(tmp_path, seed: int = 7, n_in: int = 5, width: int = 40, depth: int = 3):
    rng = np.random.default_rng(seed)
    dims = [n_in] + [width] * depth + [2]
    nodes, inits, prev = [], {}, "x"
    for i in range(len(dims) - 1):
        inits[f"W{i}"] = rng.normal(0, 1.0, (dims[i + 1], dims[i])).astype(np.float32)
        inits[f"b{i}"] = rng.normal(0, 0.1, dims[i + 1]).astype(np.float32)
        last = i == len(dims) - 2
        z = "y" if last else f"z{i}"
        nodes.append(helper.make_node("Gemm", [prev, f"W{i}", f"b{i}"], [z], transB=1))
        if not last:
            nodes.append(helper.make_node("Relu", [z], [f"h{i}"]))
            prev = f"h{i}"
    g = load_graph(save(make_model(nodes, inits, [1, n_in]), tmp_path / "hard.onnx"))
    box = Box(-np.ones(n_in), np.ones(n_in))
    C = np.array([[1.0, -1.0]])
    d = np.array([0.0])  # m = y0 − y1
    return Problem(g, box, [Objective(C, d)], "hard")


def test_leaf_z3_hard_timeout(tmp_path):
    problem = _hard_net(tmp_path)
    pp, inter = prepare(problem, CrownAbstraction(), None)
    leaf = Z3Leaf(max_unstable=10_000, time_s=0.3)
    leaf.bind(pp, inter)
    root = Domain(pp.input_set, [], depth=0, id=0)
    assert leaf.applicable(root, None) and leaf.last_unstable >= 40, leaf.last_unstable  # 충분히 어려운 조각(불안정 ≥ 40)
    t0 = time.perf_counter()
    r = leaf.bound(pp, root, inter)
    dt = time.perf_counter() - t0
    assert dt <= 0.3 + 0.5 + WALL_SLACK_S, dt  # 강제 중단: 소프트 timeout이 안 지켜져도 time_s + 0.5 s + 여유 안
    assert r is None or isinstance(r, BoundResult)  # unknown → None(적용 안 함) 또는 그 안에 끝난 정확 결과
    if r is None:
        assert leaf.last["result"] == "unknown"
    print(f"\nunstable {leaf.last_unstable}, wall {dt:.2f} s, result {leaf.last['result']}")


def test_check_hard_interrupts_blocking_engine():
    """소프트 timeout을 무시하는 엔진(여기서는 interrupt()가 올 때까지 막히는 가짜)도 _check_hard가 limit + 0.5 s 뒤 interrupt()로 깨운다."""
    import threading
    from nn_verifier.leaf.z3_leaf import HARD_LIMIT_SLACK_S, _check_hard

    class _Ctx:
        def __init__(self):
            self.ev = threading.Event()
            self.calls = 0

        def interrupt(self):
            self.calls += 1
            self.ev.set()

    class _Engine:
        def __init__(self):
            self.ctx = _Ctx()

        def check(self):
            self.ctx.ev.wait(timeout=30.0)  # 소프트 timeout 무시 — interrupt()가 와야 끝남
            return "unknown" if self.ctx.ev.is_set() else "hung"

    e = _Engine()
    t0 = time.perf_counter()
    r = _check_hard(e, 0.2)
    dt = time.perf_counter() - t0
    assert r == "unknown" and e.ctx.calls == 1
    assert 0.2 + HARD_LIMIT_SLACK_S - 0.05 <= dt <= 0.2 + HARD_LIMIT_SLACK_S + 2.0, dt
    e2 = _Engine()
    e2.ctx.ev.set()  # 바로 끝나는 엔진: 타이머는 취소되고 interrupt()는 불리지 않는다
    assert _check_hard(e2, 5.0) == "unknown" and e2.ctx.calls == 0
    assert _check_hard(e2, None) == "unknown" and e2.ctx.calls == 0
