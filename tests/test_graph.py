"""순서 1 — model/graph.py: toy·합성 DAG·TinyYOLO 적재와 순전파를 numpy 손계산·onnxruntime과 대조."""

from __future__ import annotations

import gzip
import time
from collections import Counter

import numpy as np
import pytest

from _nets import coverage_net, ort_run, save
from conftest import TINYYOLO_CENTER_LOGITS, TINYYOLO_IDX, TINYYOLO_ONNX, assert_platform_close, benchmark_dir
from nn_verifier.model.graph import load_graph

RTOL = 1e-4


def _toy_numpy(x: np.ndarray) -> np.ndarray:
    x1, x2 = x[:, 0], x[:, 1]
    return 1 - np.maximum(x1 + x2 + 0.2, 0) - np.maximum(x1 - x2 + 0.2, 0)


def test_toy_forward_matches_numpy_and_ort(toy_graph, toy_paths):
    """(a) toy 순전파 = numpy 손계산 = onnxruntime; x=(0.25,0)에서 m=0.10; 격자 401² 최소값 0.10."""
    xs = np.random.default_rng(0).uniform(-0.25, 0.25, (1000, 2)).astype(np.float32)
    ours = toy_graph.forward(xs).ravel()
    np.testing.assert_allclose(ours, _toy_numpy(xs.astype(np.float64)), atol=1e-6)
    ort = np.array([ort_run(toy_paths[0], x[None])[0, 0] for x in xs[:50]])
    np.testing.assert_allclose(ours[:50], ort, rtol=RTOL, atol=1e-6)
    assert toy_graph.forward(np.array([0.25, 0.0])).item() == pytest.approx(0.10, abs=1e-6)
    g = np.linspace(-0.25, 0.25, 401)
    grid = np.stack(np.meshgrid(g, g), -1).reshape(-1, 2)
    assert toy_graph.forward(grid).min() == pytest.approx(0.10, abs=1e-6)


def test_toy_structure(toy_graph):
    assert toy_graph.is_chain()
    assert [toy_graph.nodes[n].op for n in toy_graph.order] == ["Gemm", "Relu", "Gemm"]
    assert toy_graph.input_shape == (1, 2) and toy_graph.output_shape == (1, 1)
    np.testing.assert_array_equal(toy_graph.nodes["z"].params["W"], [[1, 1], [1, -1]])
    assert toy_graph.consumers[toy_graph.input_name] == ["z"]


def test_gz_transparent(toy_paths, toy_graph, tmp_path):
    gz = tmp_path / "toy2x2.onnx.gz"
    gz.write_bytes(gzip.compress(toy_paths[0].read_bytes()))
    g2 = load_graph(gz)
    assert g2.hash == toy_graph.hash  # 해시는 풀린 ONNX 바이트 기준
    x = np.array([0.1, -0.2])
    assert g2.forward(x).item() == pytest.approx(toy_graph.forward(x).item())


@pytest.mark.parametrize("opset", [9, 13])
def test_coverage_net_vs_ort(tmp_path, opset):
    """지원 op 18종이 모두 든 DAG(잔차 2 + F1 가지 합류, 비대칭 pad, pad 있는 AvgPool, Constant·Identity·Dropout)가 onnxruntime과 일치."""
    path = save(coverage_net(opset), tmp_path / f"cov{opset}.onnx")
    g = load_graph(path)
    ops = Counter(g.nodes[n].op for n in g.order)
    assert ops == Counter(
        {
            "Affine": 6,  # Sub·Div(정규화), Add(MatMul 편향), Mul(×2), Tanh 변환 2(14-1)
            "Sigmoid": 2,  # 14-1: Sigmoid 1 + Tanh 변환 1
            "Conv": 3,
            "ConvTranspose": 1,
            "Add2": 3,
            "Relu": 2,
            "Pad": 1,
            "AveragePool": 1,  # ConvTranspose: 14-2
            "GlobalAveragePool": 1,
            "Flatten": 1,
            "Reshape": 2,
            "MatMul": 1,
            "Gemm": 2,
            # 순서 9-C F1: 선택·모양·구조 op 7종(F1-A 5 + F1-B 2)
            "Transpose": 1,
            "Slice": 1,
            "Squeeze": 1,
            "MatMulLeft": 1,
            "Gather": 1,
            "Unsqueeze": 1,
            "Concat": 1,
        }
    )
    assert not g.is_chain()
    # 합류: 정규화 출력 n은 Conv 두 개가, c2는 GAP·Reshape·Transpose 셋이 소비하고, Add2 세 곳은 입력이 2개(Concat은 같은 텐서 2개)
    assert len(g.consumers["n"]) == 2 and len(g.consumers["c2"]) == 3 and g.consumers["un"] == ["cc", "cc"]
    assert all(len(g.nodes[n].inputs) == 2 for n in g.order if g.nodes[n].op == "Add2")
    xs = np.random.default_rng(1).normal(size=(8, 1, 3, 8, 8)).astype(np.float32)
    for x in xs:
        np.testing.assert_allclose(g.forward(x), ort_run(path, x), rtol=RTOL, atol=1e-5)
    # 배치 순전파 = 한 점씩 — 기준 플랫폼(Windows) 비트 동일, 다른 플랫폼은 rtol 1e-5·atol 1e-6(F6, DECISIONS -92: Colab 상대 4.4e-6)
    assert_platform_close(g.forward(xs), np.concatenate([g.forward(x) for x in xs]), "forward_batch", "batch vs per-point forward")


def test_tinyyolo_load_and_center_logits(tinyyolo, yolo_dir):
    """(b) TinyYOLO prop_000221(2026, 순서 9-A-0; 종전 2024 prop_000034) 상자 중심의 다섯 로짓: 우리 forward = onnxruntime =
    conftest TINYYOLO_CENTER_LOGITS(실측 onnxruntime 1.30.0, 상대오차 1e-4). 폭 0 변수 422개(클리핑)."""
    g, box, load_s = tinyyolo
    assert g.opset == 9
    assert g.input_shape == (1, 3, 52, 52) and g.output_shape == (1, 21125)
    ops = Counter(g.nodes[n].op for n in g.order)
    assert ops == Counter({"Conv": 14, "Relu": 7, "Add2": 5, "Pad": 2, "AveragePool": 2, "Flatten": 1})
    assert not g.is_chain()
    n_params = sum(
        p["W"].size + (p["b"].size if p.get("has_bias", True) else 0) for p in (g.nodes[n].params for n in g.order) if "W" in p
    )  # bias 없는 downsample Conv 3개는 0 bias를 채움
    assert n_params == 92093
    relu_neurons = sum(int(np.prod(g.shapes[n])) for n in g.order if g.nodes[n].op == "Relu")
    assert relu_neurons == 167648
    # 합류 노드: Add2 5개 각각 입력 2개, 각 잔차 블록의 갈래점은 소비자 2개
    assert sum(1 for n in [g.input_name, *g.order] if len(g.consumers[n]) == 2) == 5

    x0 = box.center.astype(np.float32)
    assert np.sum(box.hi - box.lo == 0) > 0  # 폭 0 변수 있음(클리핑)
    t0 = time.perf_counter()
    ours = g.forward(x0).ravel()
    fwd_s = time.perf_counter() - t0
    ref = _ort_gz(yolo_dir / TINYYOLO_ONNX, x0, g.input_shape).ravel()
    print(f"\nTinyYOLO load {load_s:.3f}s, forward {fwd_s * 1e3:.1f}ms")
    print("ours :", np.array2string(ours[TINYYOLO_IDX], precision=7))
    print("ort  :", np.array2string(ref[TINYYOLO_IDX], precision=7))
    print(f"max |ours-ort| over 21125 outputs = {np.max(np.abs(ours - ref)):.3e}; y max {ours.max():.4f}, min {ours.min():.4f}")
    np.testing.assert_allclose(ours[TINYYOLO_IDX], TINYYOLO_CENTER_LOGITS, rtol=RTOL)
    np.testing.assert_allclose(ref[TINYYOLO_IDX], TINYYOLO_CENTER_LOGITS, rtol=RTOL)
    np.testing.assert_allclose(ours, ref, rtol=RTOL, atol=1e-4)


def _ort_gz(path, x0, shape):
    import onnxruntime as ort

    sess = ort.InferenceSession(gzip.open(path, "rb").read(), providers=["CPUExecutionProvider"])
    return sess.run(None, {sess.get_inputs()[0].name: x0.reshape(shape)})[0]


@pytest.mark.parametrize("net", ["1_1", "2_7", "5_9"])
def test_acasxu_forward_vs_ort(net):
    """(부가) ACAS Xu 망 적재·순전파가 onnxruntime과 일치(순서 6 준비)."""
    d = benchmark_dir("acasxu_2023")
    if d is None:
        pytest.skip("acasxu_2023 not downloaded")
    path = d / f"onnx/ACASXU_run2a_{net}_batch_2000.onnx.gz"
    g = load_graph(path)
    xs = np.random.default_rng(2).uniform(-0.5, 0.5, (20, *g.input_shape)).astype(np.float32)
    for x in xs:
        np.testing.assert_allclose(g.forward(x), _ort_gz(path, x, g.input_shape), rtol=RTOL, atol=1e-5)
