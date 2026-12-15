"""HANDOFF-18 18-1 — model/lower.lower: 재작성 op(OpSpec kind "rewrite")를 등록 op로 펼친 그래프(design docs/analysis/H18-rewrite-design.md §2·§3).

test_lower_identity_without_rewrite_ops: 재작성 op가 없는 망(random_chain_net·coverage_net)은 lower(g) is g, g.source is None,
  forward_graph(g) is g(→ 기존 경로 비트 동일).
test_lower_leakyrelu_nodes: LeakyRelu 하나 → 노드 4개(__lr_relu Relu · __lr_pos Affine(1 − a) · __lr_lin Affine(a) · 원 이름 Add2),
  params(float32 스칼라, orig "LeakyRelu", onnx_name), shapes, consumers, order 위상 순서, source = 원 그래프, forward_graph.
test_lower_leakyrelu_forward: alpha ∈ {0.1, 0.01, 0.0, 1.5} — 재작성 그래프 run ≈ 원 그래프 run(rtol·atol 1e-5, ulp 차이 허용),
  원 그래프 forward ≈ onnxruntime(rtol·atol 1e-5 — 비트 동일은 아님: torch·onnxruntime Gemm 합산 순서가 달라 상쇄 출력에서 1e-6급 차이, 실측).
test_lower_maxpool_nodes (18-2): MaxPool 설정 7개(2×2/s2/p0 · 3×3/s1/p1 · 5×5/s1/p2 · 3×3/s2/p1 · 비정방 2×3/(1,2)/(1,0,0,2) ·
  3×2/(2,1)/(0,1,1,0) · 1×1/s2) — 노드 수 = 1 + Σ(전 영역 비seed 오프셋 5 + 부분 영역 오프셋 7)(오프셋 영역은 여기서 전수 계산),
  op 수(Slice·Affine·Add2·Relu·Pad), 이름 접두 p__mp, 마지막 노드 = 원 이름(Add2, orig MaxPool, lowered_relus = C·Σ 비seed 영역 크기),
  Slice 범위가 입력 안·선택 원소 수 = 영역, Pad 합 = 출력 모양, 모든 새 텐서 모양 = apply_node 실행 모양, 위상 순서.
test_lower_maxpool_identical (18-2, 예약 이름): 같은 설정 — 재작성 그래프 run ≈ 원 그래프 run(F.max_pool2d) 무작위 200점,
  MaxPool 출력 p와 망 출력 y 모두 rtol·atol 1e-5(ulp 차이 허용), 원 그래프 forward ≈ onnxruntime(rtol 1e-4 · atol 1e-5 — 설계 §5의
  '비트 동일'은 Conv·Gemm 합산 순서 차이로 일반적으로 성립하지 않음, test_collins_forward와 같은 허용).
"""

from __future__ import annotations

import numpy as np
import pytest

import torch

from _nets import coverage_net, leakyrelu_net, maxpool_net, ort_run, random_chain_net, save
from nn_verifier.model.graph import forward_graph, load_graph
from nn_verifier.model.lower import lower


def test_lower_identity_without_rewrite_ops(tmp_path):
    rng = np.random.default_rng(18)
    models = [random_chain_net(rng)[0] for _ in range(3)] + [coverage_net(13)]
    for k, model in enumerate(models):
        g = load_graph(save(model, tmp_path / f"n{k}.onnx"))
        assert g.source is None
        assert lower(g) is g
        assert forward_graph(g) is g
        g0 = load_graph(tmp_path / f"n{k}.onnx", lower=False)
        assert g0.order == g.order and g0.source is None


def test_lower_leakyrelu_nodes(tmp_path):
    alpha = 0.1
    path = save(leakyrelu_net(0, alpha=alpha)[0], tmp_path / "lr.onnx")
    g0 = load_graph(path, lower=False)
    assert [g0.nodes[n].op for n in g0.order] == ["Gemm", "LeakyRelu", "Gemm", "LeakyRelu", "Gemm"]
    g = lower(g0)
    assert g is not g0 and g.source is g0 and forward_graph(g) is g0
    gl = load_graph(path)  # 기본 적재 = lower 적용
    assert gl.order == g.order and gl.source is not None
    for k in ("input_name", "input_shape", "output_name", "hash", "opset", "onnx_bytes", "onnx_input_shape", "path"):
        assert getattr(g, k) == getattr(g0, k), k
    assert [g.nodes[n].op for n in g.order].count("LeakyRelu") == 0
    for h, z in (("h0", "z0"), ("h1", "z1")):
        relu, pos, lin = f"{h}__lr_relu", f"{h}__lr_pos", f"{h}__lr_lin"
        nr, npos, nlin, nout = g.nodes[relu], g.nodes[pos], g.nodes[lin], g.nodes[h]
        assert (nr.op, nr.inputs) == ("Relu", [z])
        assert (npos.op, npos.inputs) == ("Affine", [relu])
        assert (nlin.op, nlin.inputs) == ("Affine", [z])
        assert (nout.op, nout.inputs) == ("Add2", [lin, pos])
        for nd in (npos, nlin):
            assert nd.params["orig"] == "LeakyRelu" and nd.params["scale"].dtype == np.float32 and nd.params["scale"].shape == ()
            assert nd.params["shift"].dtype == np.float32 and float(nd.params["shift"]) == 0.0
        assert float(nlin.params["scale"]) == float(np.float32(alpha))
        assert float(npos.params["scale"]) == float(np.float32(1.0 - alpha))  # 1 − a는 float64로 계산 뒤 float32 한 번
        oname = g0.nodes[h].params["onnx_name"]
        assert all(nd.params["onnx_name"] == oname for nd in (nr, npos, nlin, nout))
        for t in (relu, pos, lin, h):
            assert g.shapes[t] == g0.shapes[z]
        assert sorted(g.consumers[z]) == sorted([relu, lin])
        assert g.consumers[relu] == [pos] and g.consumers[pos] == [h] and g.consumers[lin] == [h]
    pos_of = {n: i for i, n in enumerate(g.order)}
    for n in g.order:  # 위상 순서: 입력이 먼저
        assert all(i == g.input_name or pos_of[i] < pos_of[n] for i in g.nodes[n].inputs)
    assert set(g.order) == set(g.nodes) and g.output_name == "y" and g.consumers["y"] == []
    assert g0.nodes["h0"].op == "LeakyRelu"  # 원 그래프는 바뀌지 않는다


@pytest.mark.parametrize("alpha", [0.1, 0.01, 0.0, 1.5])
def test_lower_leakyrelu_forward(tmp_path, alpha):
    path = save(leakyrelu_net(3, alpha=alpha)[0], tmp_path / "lr.onnx")
    g = load_graph(path)
    src = forward_graph(g)
    assert src is g.source and src is not g
    xs = np.random.default_rng(7).normal(0, 2.0, size=(200, 2)).astype(np.float32)
    y_low, y_src = g.forward(xs), src.forward(xs)
    np.testing.assert_allclose(y_low, y_src, rtol=1e-5, atol=1e-5)
    for x in xs[:20]:
        np.testing.assert_allclose(src.forward(x), ort_run(path, x[None]), rtol=1e-5, atol=1e-5)  # Gemm 합산 순서 차이(값 ~30에서 1e-6급)


# ---------------------------------------------------------------- 18-2 MaxPool
# (kernel, strides, pads (t, l, b, r)) — maxpool_net: MaxPool 입력 c [1, 3, 6, 6]
MP_CONFIGS = [
    ((2, 2), (2, 2), (0, 0, 0, 0)),
    ((3, 3), (1, 1), (1, 1, 1, 1)),
    ((5, 5), (1, 1), (2, 2, 2, 2)),
    ((3, 3), (2, 2), (1, 1, 1, 1)),
    ((2, 3), (1, 2), (1, 0, 0, 2)),
    ((3, 2), (2, 1), (0, 1, 1, 0)),
    ((1, 1), (2, 2), (0, 0, 0, 0)),
]


def _mp_regions(k, s, pads, H, W, Ho, Wo):
    """오프셋 (i, j) → 그 오프셋이 입력 안인 출력 위치 집합(전수). ops/maxpool.offset_range와 독립된 계산."""
    t, lp = pads[0], pads[1]
    reg = {}
    for i in range(k[0]):
        for j in range(k[1]):
            reg[(i, j)] = {(a, b) for a in range(Ho) for b in range(Wo) if 0 <= a * s[0] + i - t < H and 0 <= b * s[1] + j - lp < W}
    return reg


@pytest.mark.parametrize("cfg", MP_CONFIGS, ids=[f"k{c[0]}s{c[1]}p{c[2]}" for c in MP_CONFIGS])
def test_lower_maxpool_nodes(tmp_path, cfg):
    k, s, pads = cfg
    path = save(maxpool_net(1, kernel=k, strides=s, pads=pads), tmp_path / "mp.onnx")
    g0 = load_graph(path, lower=False)
    g = lower(g0)
    assert g.source is g0 and forward_graph(g) is g0 and g0.nodes["p"].op == "MaxPool"
    _, C, H, W = g0.shapes["c"]
    _, _, Ho, Wo = g0.shapes["p"]
    reg = _mp_regions(k, s, pads, H, W, Ho, Wo)
    every = {(a, b) for a in range(Ho) for b in range(Wo)}
    assert set().union(*reg.values()) == every  # 모든 출력 창에 입력 원소가 하나 이상(pads < kernel)
    seeds = [o for o in sorted(reg) if reg[o] == every]
    assert seeds, cfg
    rest = [o for o in sorted(reg) if reg[o] and o != seeds[0]]
    n_full = sum(1 for o in rest if reg[o] == every)
    n_part = len(rest) - n_full
    new = [n for n in g.order if n == "p" or n.startswith("p__mp")]
    assert len(new) == 1 + 5 * n_full + 7 * n_part, (cfg, len(new), n_full, n_part)
    ops = [g.nodes[n].op for n in new]
    assert ops.count("Relu") == len(rest) and ops.count("Pad") == n_part and ops.count("Affine") == len(rest)
    assert ops.count("Slice") == 1 + len(rest) + n_part and ops.count("Add2") == 2 * len(rest)
    assert set(g.order) - set(g0.order) == set(new) - {"p"}
    last = g.nodes["p"]
    assert last.params["orig"] == "MaxPool" and last.params["lowered_relus"] == C * sum(len(reg[o]) for o in rest)
    assert last.op == ("Add2" if rest else "Slice")
    oname = g0.nodes["p"].params["onnx_name"]
    with torch.no_grad():
        vals = g.run(torch.zeros(1, *g.input_shape[1:]), keep_all=True)
    for n in new:
        node = g.nodes[n]
        assert node.params["onnx_name"] == oname
        assert tuple(vals[n].shape) == tuple(g.shapes[n]), n  # 선언 모양 = 실행 모양
        if node.op == "Slice" and node.inputs == ["c"]:
            for ax, st, en, sp in zip(node.params["axes"], node.params["starts"], node.params["ends"], node.params["steps"]):
                dim = g0.shapes["c"][ax]
                assert 0 <= st <= en - 1 <= dim - 1 and sp == s[ax - 2], (n, node.params)
        if node.op == "Pad":
            pp = node.params["pads"]
            assert pp[0] == pp[1] == pp[4] == pp[5] == 0
            ins = g.shapes[node.inputs[0]]
            assert ins[2] + pp[2] + pp[6] == Ho and ins[3] + pp[3] + pp[7] == Wo
    pos = {n: i for i, n in enumerate(g.order)}
    for n in g.order:
        assert all(i == g.input_name or pos[i] < pos[n] for i in g.nodes[n].inputs)
    assert g.consumers["p"] == g0.consumers["p"]


@pytest.mark.parametrize("cfg", MP_CONFIGS, ids=[f"k{c[0]}s{c[1]}p{c[2]}" for c in MP_CONFIGS])
def test_lower_maxpool_identical(tmp_path, cfg):
    k, s, pads = cfg
    path = save(maxpool_net(2, kernel=k, strides=s, pads=pads), tmp_path / "mp.onnx")
    g = load_graph(path)
    src = forward_graph(g)
    assert src is g.source and src is not g
    xs = torch.as_tensor(np.random.default_rng(11).normal(0, 1.5, size=(200, 2, 6, 6)).astype(np.float32))
    with torch.no_grad():
        v_low, v_src = g.run(xs, keep_all=True), src.run(xs, keep_all=True)
    for t in ("p", "y"):
        np.testing.assert_allclose(v_low[t].numpy(), v_src[t].numpy(), rtol=1e-5, atol=1e-5, err_msg=t)
    for x in xs[:10].numpy():
        np.testing.assert_allclose(src.forward(x[None]), ort_run(path, x[None]), rtol=1e-4, atol=1e-5)
