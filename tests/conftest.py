"""공통 fixture: 벤치마크 경로 탐색(Windows에서 링크 없이), toy 생성, TinyYOLO 적재, test 벤치마크."""

from __future__ import annotations

import importlib.util
import os
import platform
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
BENCH = ROOT / "benchmarks"

TINYYOLO_ONNX = "onnx/TinyYOLO.onnx.gz"
TINYYOLO_PROP = "vnnlib/TinyYOLO_prop_000221_eps_1_255.vnnlib.gz"
TINYYOLO_IDX = [84, 253, 422, 591, 760]
# 실측(onnxruntime 1.30.0, 2026-10-01, prop_000221): 상자 중심의 TINYYOLO_IDX 로짓. 우리 Graph.forward와의 최대 상대오차 7.8e-7
# (EXPERIMENTS #9-A-0). 종전 값 [-7.1557846, -6.260808, -3.9030275, -3.717184, 0.42650962]은 2024 prop_000034(HANDOFF-01 §3.2 기대).
TINYYOLO_CENTER_LOGITS = [-8.2707338, -6.2763739, -5.4013586, -2.1130176, 0.30571294]

# 순서 9-C F6(DECISIONS -92 채택, HANDOFF-08 H8-2): "비트 동일" 단언은 기준 플랫폼(Windows, envs/requirements.txt 고정판
# torch 2.14.0+cpu·onnxruntime 1.30.0 — 모든 기준선 수치의 출처)에서만 그대로 두고, 다른 플랫폼(macOS·Linux/Colab)에서는 BLAS 커널·배치 모양에
# 따른 float 합산 순서 차이만큼 허용오차를 둔다(실측: 맥 M2 Max 원뿔 켬/끔 중간 구간 float32 abs 2.4e-7 · float64 1 ulp(4.4e-16),
# Colab 배치 순전파 상대 4.4e-6). 허용오차는 조이기 여유 pad 1e-5·(1+|b|)(-45)보다 작으므로 건전성 주장을 바꾸지 않는다.
# NN_VERIFIER_REFERENCE_PLATFORM=1/0으로 강제할 수 있다(0 = 기준 플랫폼이라도 허용오차 경로를 시험).
REFERENCE_ONNXRUNTIME = "1.30.0"


def is_reference_platform() -> bool:
    v = os.environ.get("NN_VERIFIER_REFERENCE_PLATFORM")
    if v is not None:
        return v.strip().lower() not in ("", "0", "false", "no")
    return platform.system() == "Windows"


REFERENCE_PLATFORM = is_reference_platform()
# kind → (rtol, atol). 기준 플랫폼은 종전 단언 그대로(원뿔 = 비트 동일, 배치 순전파 = 1e-6).
NONREF_TOL = {  # 비기준 플랫폼(macOS·Linux/Colab, 또는 장치가 cuda)
    "forward_batch": (1e-5, 1e-6),
    "cone_float32": (0.0, 1e-6),
    "cone_float64": (0.0, 1e-12),
}
PLATFORM_TOL = {
    "forward_batch": (1e-6, 1e-6)
    if REFERENCE_PLATFORM
    else NONREF_TOL["forward_batch"],  # 배치 순전파 vs 한 점씩(test_coverage_net_vs_ort; 기준 = 종전 1e-6)
    "cone_float32": (0.0, 0.0) if REFERENCE_PLATFORM else NONREF_TOL["cone_float32"],  # 원뿔 켬/끔 중간 구간·L(test_inter_cone)
    "cone_float64": (0.0, 0.0) if REFERENCE_PLATFORM else NONREF_TOL["cone_float64"],
}


def device_is_cuda() -> bool:
    """10-0 (c)(HANDOFF-10, DECISIONS -114 B-결정 3): 모듈 장치(nn_verifier.abstraction.base.get_device())가 cuda인가. GPU 노트북 셀 5는
    테스트 직전에 set_device("cuda")를 강제하므로 호출 시점에 읽는다."""
    try:
        from nn_verifier.abstraction.base import get_device

        return get_device().type == "cuda"
    except Exception:
        return False


def platform_tol(kind: str) -> tuple[float, float]:
    """(rtol, atol). 기준 플랫폼이라도 모듈 장치가 cuda면 비기준 허용오차(CUDA 커널은 Windows CPU 기준선과 비트 동일할 수 없다)."""
    ref = REFERENCE_PLATFORM and not device_is_cuda()
    return PLATFORM_TOL[kind] if ref else NONREF_TOL[kind]


def assert_platform_close(actual, desired, kind: str, what: str = "") -> None:
    """기준 플랫폼(이고 장치가 cpu)이면 np.testing.assert_array_equal(비트 동일), 아니면 허용오차로 assert_allclose."""
    rtol, atol = platform_tol(kind)
    if rtol == 0.0 and atol == 0.0:
        np.testing.assert_array_equal(actual, desired, err_msg=what)
    else:
        np.testing.assert_allclose(actual, desired, rtol=rtol, atol=atol, err_msg=what)


# 순서 9-A-0(H7-1): 테스트도 제품 기본 연도(2026, nn_verifier.io.vnncomp.DEFAULT_BENCHMARK_YEAR)를 쓴다 — 순서 8g의 연도 고정
# (TEST_BENCHMARK_YEAR: yolo_2023·test = 2024)을 지웠다. 2024 재현은 benchmark_dir(name, 2024)로 명시한다.
def benchmark_dir(name: str, year: int | None = None) -> Path | None:
    """테스트용 벤치마크 폴더 = nn_verifier.io.vnncomp.benchmark_dir(year 없음 = 2026, 순서 8g·9-A-0; year 명시는 그대로 통과)."""
    from nn_verifier.io.vnncomp import benchmark_dir as _bd

    return _bd(name, year)


def need_benchmark(name: str) -> Path:
    d = benchmark_dir(name)
    if d is None:
        pytest.skip(f"{name} not downloaded — see benchmarks/README.md")
    return d


def _load_make_toy():
    spec = importlib.util.spec_from_file_location("make_toy", BENCH / "toy" / "make_toy.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="session")
def make_toy():
    return _load_make_toy()


@pytest.fixture(scope="session")
def toy_paths(tmp_path_factory, make_toy):
    return make_toy.write_toy(tmp_path_factory.mktemp("toy"))


@pytest.fixture(scope="session")
def toy_graph(toy_paths):
    from nn_verifier.model.graph import load_graph

    return load_graph(toy_paths[0])


@pytest.fixture(scope="session")
def toy_problem(toy_graph, toy_paths):
    """toy2x2 + toy2x2_eps025.vnnlib (정식 파서) — m = Y_0, 위반 (<= Y_0 0)."""
    from nn_verifier.spec.vnnlib import load

    return load(toy_paths[1], toy_graph)


@pytest.fixture(scope="session")
def yolo_dir():
    return need_benchmark("yolo_2023")


@pytest.fixture(scope="session")
def acas_dir():
    return need_benchmark("acasxu_2023")


@pytest.fixture(scope="session")
def test_dir():
    return need_benchmark("test")


@pytest.fixture(scope="session")
def tinyyolo(yolo_dir):
    """(graph, box, load_seconds)"""
    from nn_verifier.model.graph import load_graph
    from nn_verifier.spec.vnnlib import load_box

    t0 = time.perf_counter()
    g = load_graph(yolo_dir / TINYYOLO_ONNX)
    dt = time.perf_counter() - t0
    box = load_box(yolo_dir / TINYYOLO_PROP, g.input_dim)
    return g, box, dt


def tinyyolo_objective(out_dim: int):
    """HANDOFF-01 §3.2(색인은 2026 prop_000221도 같음, 순서 9-A-0 실측): Objective(C = 5 × out_dim, 행 a가 Y_{84+169a}에 1, d = −1) → m = maxₐ(Y + 1)."""
    from nn_verifier.spec.types import Objective

    C = np.zeros((5, out_dim))
    C[np.arange(5), TINYYOLO_IDX] = 1.0
    return Objective(C, -np.ones(5))


def acas_problem(acas_dir: Path, net: str, prop: int):
    """ACAS Xu 망 net(예: '2_1')과 prop_<prop>의 Problem(상자 1개인 명세만)."""
    from nn_verifier.model.graph import load_graph
    from nn_verifier.spec.vnnlib import load

    g = load_graph(acas_dir / f"onnx/ACASXU_run2a_{net}_batch_2000.onnx.gz")
    return load(acas_dir / f"vnnlib/prop_{prop}.vnnlib.gz", g)


def testbench_file(test_dir: Path, fname: str) -> Path:
    """VNN-COMP test 벤치마크 파일 경로: 2026 배치(`onnx/<name>.onnx.gz`·`vnnlib/<spec>.vnnlib.gz`, 순서 9-A-0)가 있으면 그것,
    없으면 2024 평면 배치(`<name>.onnx`) — `.gz` 유무는 nn_verifier.io.vnncomp.resolve_path가 해석한다."""
    from nn_verifier.io.vnncomp import resolve_path

    sub = test_dir / ("onnx" if fname.endswith(".onnx") else "vnnlib") / fname
    if sub.exists() or sub.with_name(sub.name + ".gz").exists():
        return resolve_path(sub)
    return resolve_path(test_dir / fname)


def testbench_problem(test_dir: Path, name: str):
    """VNN-COMP test 벤치마크: test_sat·test_unsat(test_prop.vnnlib) 또는 test_nano/tiny/small(<name>.vnnlib).
    2026(onnx/·vnnlib/ + .gz)·2024(평면) 배치 둘 다 — testbench_file."""
    from nn_verifier.model.graph import load_graph
    from nn_verifier.spec.vnnlib import load

    g = load_graph(testbench_file(test_dir, f"{name}.onnx"))
    spec = "test_prop.vnnlib" if name in ("test_sat", "test_unsat") else f"{name}.vnnlib"
    return load(testbench_file(test_dir, spec), g)
