"""순서 7b — inter="crown"의 부분 조이기 `inter_layers`(HANDOFF-04 §3.2, H4-4): 은닉 3층 Gemm-Relu 사슬(ReLU 입력 z0·z1·z2)에서
(1) layers={1}이면 z2 구간 = IBP 구간(비트 동일), z1 구간 = 전부 조인 경우(F)의 z1과 비트 동일(같은 입력 구간에서 같은 계산)
(2) layers=None과 {1, 2}는 F와 전부 비트 동일 (3) 어느 부분 집합이든 표본 최소값 ≥ L(건전) (4) stats.layers[k].tightened·layers_sel 기록,
CLI `--inter-layers 3,4,5,6` 파싱."""

from __future__ import annotations

import itertools

import numpy as np

from _nets import random_chain_net, save
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.run import build_parser, parse_layers
from nn_verifier.spec.types import Box, Objective, Problem


def _three_layer_chain(rng, tmp_path, i):
    while True:  # 은닉 3층(ReLU 입력 3개)이 나올 때까지
        model, _, n_out = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"chain{i}.onnx"))
        if len(relu_inputs(g)) == 3:
            return g, n_out


def _min_sample(g, obj, box, rng):
    corners = np.array(list(itertools.product(*zip(box.lo, box.hi))))
    x = np.concatenate([rng.uniform(box.lo, box.hi, (20000, box.lo.size)), corners])
    return float(obj.value(g.forward(x)).min())


def test_inter_layers(tmp_path):
    rng = np.random.default_rng(7)
    env = CrownAbstraction()
    for i in range(6):
        g, n_out = _three_layer_chain(rng, tmp_path, i)
        names = relu_inputs(g)
        c = rng.uniform(-1, 1, g.input_dim)
        box = Box(c - 0.5, c + 0.5)
        obj = Objective(rng.normal(size=(2, n_out)), rng.normal(size=2))
        problem = Problem(g, box, [obj], f"chain{i}")
        _, ibp = prepare(problem, env, inter="ibp")
        _, full = prepare(problem, env, inter="crown")  # F(전부)
        _, none = prepare(problem, env, inter="crown", inter_layers=None)
        _, both = prepare(problem, env, inter="crown", inter_layers={1, 2})
        _, only1 = prepare(problem, env, inter="crown", inter_layers={1})
        _, only2 = prepare(problem, env, inter="crown", inter_layers={2})
        for t in names:  # (2) None·{1,2} = F 비트 동일
            for a, b, d in zip(full.bounds[t], none.bounds[t], both.bounds[t]):
                np.testing.assert_array_equal(a, b)
                np.testing.assert_array_equal(a, d)
        z0, z1, z2 = names
        for a, b in zip(only1.bounds[z2], ibp.bounds[z2]):  # (1) 지정 안 된 층 = IBP 비트 동일
            np.testing.assert_array_equal(a, b)
        for a, b in zip(only1.bounds[z1], full.bounds[z1]):  # (1) 지정된 층 = F와 같은 방식(같은 입력 구간)
            np.testing.assert_array_equal(a, b)
        for a, b in zip(only2.bounds[z1], ibp.bounds[z1]):
            np.testing.assert_array_equal(a, b)
        for a, b in zip(only1.bounds[z0], ibp.bounds[z0]):  # 0층은 항상 IBP(정확)
            np.testing.assert_array_equal(a, b)
        assert [x["tightened"] for x in full.stats["layers"]] == [False, True, True]  # (4)
        assert [x["tightened"] for x in only1.stats["layers"]] == [False, True, False]
        assert [x["tightened"] for x in only2.stats["layers"]] == [False, False, True]
        assert full.stats["layers_sel"] is None and only2.stats["layers_sel"] == [2]
        m_min = _min_sample(g, obj, box, rng)  # (3) 건전성
        for inter in (full, only1, only2, ibp):
            L = env.bound(problem, None, inter).L
            assert m_min >= L - 1e-5 * (1 + abs(m_min)), (i, inter.stats.get("layers_sel"), m_min, L)
        assert env.bound(problem, None, only2).L <= env.bound(problem, None, full).L + 1e-9  # 부분 조이기는 F보다 느슨하거나 같다
    assert parse_layers("3,4,5,6") == {3, 4, 5, 6} and parse_layers("") is None
    ns = build_parser().parse_args(["_onnx", "_vnnlib", "--inter-layers", "3,4,5,6"])
    assert ns.inter_layers == {3, 4, 5, 6}
    assert build_parser().parse_args(["_onnx", "_vnnlib"]).inter_layers is None
