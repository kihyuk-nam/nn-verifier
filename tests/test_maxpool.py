"""HANDOFF-18 18-2 — MaxPool 재작성(running max r ← r + ReLU(x − r), I-19)의 건전성(개발 규칙 §2-3)·지원 표·잎·STE 마스크.

test_maxpool_sound_grid: maxpool_net(Conv 2→3 → MaxPool → Relu → Flatten → Gemm 2) × (2×2/s2/p0, 3×3/s1/p1, 5×5/s1/p2, 3×3/s2/p1) ×
  seed 2개 × eps 2개 × 목적 2행 × 중간 구간 inter ∈ {ibp, crown}: 상자는 입력 72차원 중 2차원만 열림(나머지 폭 0) → 원 그래프
  (forward_graph — F.max_pool2d, −inf 패딩) 격자 201² 최소가 정확한 최소의 상계 ≥ L(ibp), L(crown α 0), L(crown α 5), L(zono)
  (허용 1e-5·(1 + |min|), test_sound_grid와 같음). 펼친 Relu 입력 중 불안정(l < 0 < u) 원소가 설정마다 있어야 한다(완화를 실제로 탐).
test_maxpool_support_rows: SUPPORT (ibp·crown·zono, MaxPool) True · 잎(z3·milp) 행 False · FORWARD_ONLY_OPS 밖 · LEAF_OPS 밖 ·
  traffic 꼴(nhwc_bnn_net: MaxPool + Sign + Softmax) 재작성 그래프 check_support → ForwardOnly, ops = [Sign, Softmax](MaxPool 빠짐) ·
  펼치지 않은 원 그래프는 Unsupported(MaxPool).
test_maxpool_pad_too_large_unsupported: kernel 3, pads 2(사방) — 모든 출력에서 유효한 오프셋(seed)이 없음 → 펼치지 않고
  'MaxPool(pad too large)' → Unsupported(원 그래프 forward는 그대로 ORT와 같음).
test_maxpool_leaf_unsupported: Relu → MaxPool 망 + 잎 z3·milp → check_support Unsupported(op Slice — 잎 행 없음, node = 원 MaxPool 이름),
  prepare → Result(ERROR, unsupported_op). 잎 없이는 통과.
test_maxpool_ste_mask_uses_source: traffic 꼴 망에서 clip-ibp 마스크(model.ste.ibp_keep)는 원 그래프로 계산 — 재작성 그래프에 set_ste한
  마스크 == 펼치지 않은 그래프의 마스크(18-2 전과 비트 동일, 골든 G2 traffic 5건 보호).
"""

from __future__ import annotations

import numpy as np
import pytest

from _nets import maxpool_net, nhwc_bnn_net, ort_run, save, single_op_net
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.model.graph import forward_graph, load_graph
from nn_verifier.model.ste import set_ste
from nn_verifier.model.support import (
    ABSTRACTIONS,
    FORWARD_ONLY_OPS,
    LEAF_OPS,
    LEAVES,
    SUPPORT,
    SUPPORTED_OPS,
    ForwardOnly,
    Unsupported,
    check_support,
)
from nn_verifier.prepare import prepare
from nn_verifier.result import Result, Status
from nn_verifier.spec.types import Box, Objective, Problem

# (kernel, strides, pads (t, l, b, r))
CONFIGS = [
    ((2, 2), (2, 2), (0, 0, 0, 0)),
    ((3, 3), (1, 1), (1, 1, 1, 1)),
    ((5, 5), (1, 1), (2, 2, 2, 2)),
    ((3, 3), (2, 2), (1, 1, 1, 1)),
]
# 열린 두 입력 차원(평탄 색인, 모양 [1, 2, 6, 6]): 채널 0 (2, 2) · 채널 1 (3, 3) — Conv 3×3을 거쳐 여러 MaxPool 창에 들어간다
OPEN = (0 * 36 + 2 * 6 + 2, 1 * 36 + 3 * 6 + 3)


def _tol(v: float) -> float:
    return 1e-5 * (1 + abs(v))  # 격자 float32 순전파 vs L float64 — test_sound_grid._tol과 같음


def _grid_points(box: Box) -> np.ndarray:
    g0, g1 = (np.linspace(box.lo[d], box.hi[d], 201) for d in OPEN)
    a, b = np.meshgrid(g0, g1)
    xs = np.tile(box.lo, (a.size, 1))
    xs[:, OPEN[0]], xs[:, OPEN[1]] = a.reshape(-1), b.reshape(-1)
    return xs.astype(np.float32)


def _grid_min(problem: Problem) -> float:
    """원 op(forward_graph = F.max_pool2d) 격자 201² 최소 m. 열린 차원이 2개뿐이라 격자 최소 ≥ 상자 최소(건전한 L은 그 아래)."""
    g = forward_graph(problem.graph)
    xs = _grid_points(problem.input_set)
    y = g.forward(xs.reshape(len(xs), *g.input_shape[1:]))
    return float(np.min([o.value(y) for o in problem.objectives], axis=0).min())


def test_maxpool_sound_grid(tmp_path):
    rng = np.random.default_rng(20261182)
    envs = (IbpAbstraction(), CrownAbstraction(alpha_iters=0), CrownAbstraction(alpha_iters=5), ZonoAbstraction())
    failures, gaps, n_checks, unstable = [], {}, 0, {}
    for ci, (k, s, pads) in enumerate(CONFIGS):
        for seed in range(2):
            g = load_graph(save(maxpool_net(30 + 10 * ci + seed, kernel=k, strides=s, pads=pads), tmp_path / f"mp{ci}_{seed}.onnx"))
            assert g.source is not None and "MaxPool" not in {g.nodes[n].op for n in g.order}
            d_names = [n for n in g.order if n.startswith("p__mp") and n.endswith("_d")]
            assert d_names, "no lowered ReLU input"
            for eps in (0.5, 1.5):
                c = rng.normal(0, 1, 72)
                lo, hi = c.copy(), c.copy()
                lo[list(OPEN)] -= eps
                hi[list(OPEN)] += eps
                box = Box(lo, hi)
                obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
                p = Problem(g, box, [obj], f"mp{k}{s}{pads}_s{seed}_e{eps}")
                m_min = _grid_min(p)
                for inter_kind in ("ibp", "crown"):
                    problem, inter = prepare(p, "crown", inter=inter_kind)
                    nu = sum(int(((inter.bounds[t][0] < 0) & (inter.bounds[t][1] > 0)).sum()) for t in d_names if t in inter.bounds)
                    unstable[ci] = unstable.get(ci, 0) + nu
                    for env in envs:
                        L = env.bound(problem, None, inter).L
                        tag = f"{inter_kind}/{env.name}{getattr(env, 'alpha_iters', '')}"
                        n_checks += 1
                        gaps.setdefault(tag, []).append(m_min - L)
                        assert np.isfinite(L), (p.id, tag)
                        if m_min < L - _tol(m_min):
                            failures.append(f"{p.id} {tag}: grid min {m_min:.6g} < L {L:.6g}")
    print(
        f"\n{n_checks} checks; unstable lowered ReLU elements per config {unstable}; median gap (min - L): "
        + ", ".join(f"{k} {np.median(v):.3g}" for k, v in gaps.items())
    )
    assert not failures, "\n".join(failures)
    assert all(unstable.get(ci, 0) > 0 for ci in range(len(CONFIGS))), f"a config never had an unstable lowered ReLU: {unstable}"


def test_maxpool_support_rows(tmp_path):
    assert all(SUPPORT.get((e, "MaxPool"), False) for e in ABSTRACTIONS)
    assert not any(SUPPORT.get((e, "MaxPool"), False) for e in LEAVES)
    assert "MaxPool" in SUPPORTED_OPS and "MaxPool" not in LEAF_OPS and "MaxPool" not in FORWARD_ONLY_OPS
    path = save(nhwc_bnn_net(3), tmp_path / "bnn.onnx")
    g = load_graph(path)
    assert "MaxPool" not in {g.nodes[n].op for n in g.order} and g.nodes["p"].params["orig"] == "MaxPool"
    for e in ABSTRACTIONS:
        with pytest.raises(ForwardOnly) as ei:
            check_support(g, e)
        assert ei.value.ops == ["Sign", "Softmax"] and ei.value.op == "Sign", ei.value.ops
    with pytest.raises(Unsupported) as eu:  # 펼치지 않은 원 그래프를 추상화에 넘기면 거부(재작성 op)
        check_support(load_graph(path, lower=False), "crown")
    assert eu.value.op == "MaxPool"


def test_maxpool_pad_too_large_unsupported(tmp_path):
    path = save(maxpool_net(5, kernel=(3, 3), strides=(1, 1), pads=(2, 2, 2, 2)), tmp_path / "big.onnx")
    g = load_graph(path)
    assert g.nodes["p"].op == "MaxPool(pad too large)" and "detail" in g.nodes["p"].params
    assert g.shapes["p"] == (1, 3, 8, 8)
    for e in ABSTRACTIONS:
        with pytest.raises(Unsupported) as ei:
            check_support(g, e)
        assert ei.value.op == "MaxPool(pad too large)" and not isinstance(ei.value, ForwardOnly)
    x = np.random.default_rng(1).normal(size=(1, 2, 6, 6)).astype(np.float32)
    np.testing.assert_allclose(forward_graph(g).forward(x), ort_run(path, x), rtol=1e-4, atol=1e-5)  # 원 forward는 그대로


def test_maxpool_leaf_unsupported(tmp_path):
    g = load_graph(save(single_op_net("MaxPool"), tmp_path / "mp.onnx"))  # Relu → MaxPool 2×2/2 [1, 1, 4, 4]
    for e in ABSTRACTIONS:
        check_support(g, e)  # 잎 없이는 통과
    problem = Problem(g, Box(-np.ones(16), np.ones(16)), [Objective(np.ones((1, 4)), [0.0])], id="mp_leaf")
    for leaf in LEAVES:
        with pytest.raises(Unsupported) as ei:
            check_support(g, "crown", leaf)
        assert ei.value.op == "Slice" and ei.value.node == "y" and not isinstance(ei.value, ForwardOnly)
        r = prepare(problem, "crown", leaf)
        assert isinstance(r, Result) and r.status is Status.ERROR and r.reason == "unsupported_op" and r.payload["op"] == "Slice"


def test_maxpool_ste_mask_uses_source(tmp_path):
    path = save(nhwc_bnn_net(7), tmp_path / "bnn.onnx")
    g, g0 = load_graph(path), load_graph(path, lower=False)
    assert g.source is not None and g0.source is None
    rng = np.random.default_rng(3)
    for eps in (0.05, 0.3):
        c = rng.uniform(0, 1, g.input_dim)
        box = Box(c - eps, c + eps)
        cfg, cfg0 = set_ste(g, "clip-ibp"), set_ste(g0, "clip-ibp")
        assert cfg._graph is g.source and g.source.ste is cfg
        cfg.bind(box)
        cfg0.bind(box)
        assert cfg._keep.keys() == cfg0._keep.keys() and cfg._keep
        for s in cfg._keep:
            assert np.array_equal(cfg._keep[s].numpy(), cfg0._keep[s].numpy()), (eps, s)
    set_ste(g, "identity")
