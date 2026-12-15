"""toy2x2.onnx + toy2x2_eps025.vnnlib 생성 (HANDOFF-01 §3.1, 05 §5 예 1).

보장하는 것: 입력 2 → Gemm([[1,1],[1,−1]], [0.2,0.2]) → Relu → Gemm([[−1,−1]], [1]) → 출력 1, opset 13, onnx.checker 통과;
  VNN-LIB는 X_0, X_1 ∈ [−0.25, 0.25], 위반 조건 (<= Y_0 0). 생성 직후 onnxruntime으로 x=(0.25,0)에서 m=0.10을 출력한다.
보장하지 않는 것: 참값 min m = 0.10 자체는 격자 계산(테스트)으로 확인한다 — 이 스크립트는 한 점만 본다.

실행:  python benchmarks/toy/make_toy.py [출력 폴더(기본: 이 파일의 폴더)]
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

EPS = 0.25


def build_toy_model() -> onnx.ModelProto:
    W1 = np.array([[1, 1], [1, -1]], np.float32)
    b1 = np.array([0.2, 0.2], np.float32)
    W2 = np.array([[-1, -1]], np.float32)
    b2 = np.array([1.0], np.float32)
    inits = [numpy_helper.from_array(W1, "W1"), numpy_helper.from_array(b1, "b1"),
             numpy_helper.from_array(W2, "W2"), numpy_helper.from_array(b2, "b2")]
    nodes = [helper.make_node("Gemm", ["x", "W1", "b1"], ["z"], name="fc1", transB=1),
             helper.make_node("Relu", ["z"], ["h"], name="relu1"),
             helper.make_node("Gemm", ["h", "W2", "b2"], ["y"], name="fc2", transB=1)]
    g = helper.make_graph(nodes, "toy2x2",
                          [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
                          [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])], inits)
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)], producer_name="nn_verifier-make_toy")
    m.ir_version = 8
    onnx.checker.check_model(m)
    return m


def toy_vnnlib(eps: float = EPS) -> str:
    lines = ["; toy2x2: X in [-eps, eps]^2, property m = Y_0 > 0 ; violation (<= Y_0 0)",
             "(declare-const X_0 Real)", "(declare-const X_1 Real)", "(declare-const Y_0 Real)", ""]
    for i in range(2):
        lines += [f"(assert (<= X_{i} {eps}))", f"(assert (>= X_{i} {-eps}))"]
    lines += ["", "(assert (<= Y_0 0))", ""]
    return "\n".join(lines)


def write_toy(outdir: str | Path) -> tuple[Path, Path]:
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    onnx_path, vnn_path = outdir / "toy2x2.onnx", outdir / "toy2x2_eps025.vnnlib"
    onnx.save(build_toy_model(), onnx_path)
    vnn_path.write_text(toy_vnnlib(), encoding="utf-8")
    return onnx_path, vnn_path


def main(argv: list[str]) -> None:
    import onnxruntime as ort
    onnx_path, vnn_path = write_toy(argv[1] if len(argv) > 1 else Path(__file__).parent)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"x": np.array([[0.25, 0.0]], np.float32)})[0]
    print(f"wrote {onnx_path} and {vnn_path}")
    print(f"onnxruntime {ort.__version__}: m(0.25, 0) = {float(y.ravel()[0]):.6f}  (expected 0.10)")


if __name__ == "__main__":
    main(sys.argv)
