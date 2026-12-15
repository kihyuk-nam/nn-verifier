"""HANDOFF-20 20-4 — 엄격 부등식 재검사(a): spec.vnnlib2.StrictEvaluator · Problem.post_check · result.recheck · run_instance(v2_strict_recheck=).

test_vnnlib2_strict_recheck: 등호가 정확히 성립하는 점(`<`·`>`·`!=`, 입력 쪽 `(> X 0.0)`의 x = 0)을 옵션 켬일 때만 기각, 끔이면 종전대로 통과.
나머지: 엄격 부등식이 진짜 성립하는 점은 통과 · 망 2개(원 망 두 개를 실행) · run_instance 끝까지 · 기본값 불변 · 지원 밖 식은 UnsupportedSpec ·
  실제 벤치마크 smoke(adaptive_cruise · monotonic · isomorphic 2.0 첫 인스턴스 — 평가기 True ⇒ recheck True).
"""

from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import load_spec_cases
from nn_verifier.result import Status, recheck
from nn_verifier.spec import vnnlib, vnnlib2


def _net(path: Path, W, opset: int = 13) -> None:
    """Y = X·W(MatMul만, 활성 없음) — W[0,:] = [1, 1]이면 Y[0,0]과 Y[0,1]이 x0으로 정확히 같다."""
    W = np.asarray(W, dtype=np.float32)
    n_in, n_out = W.shape
    g = helper.make_graph(
        [helper.make_node("MatMul", ["X", "W"], ["Y"])],
        "toy",
        [helper.make_tensor_value_info("X", TensorProto.FLOAT, [1, n_in])],
        [helper.make_tensor_value_info("Y", TensorProto.FLOAT, [1, n_out])],
        [helper.make_tensor("W", TensorProto.FLOAT, list(W.shape), W.ravel())],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.save(m, str(path))


DUP = [[1.0, 1.0], [0.0, 0.0]]  # Y = [x0, x0]
SUM = [[1.0, 1.0], [0.0, 1.0]]  # Y = [x0, x0 + x1]

HEAD = """(vnnlib-version <2.0>)
(declare-network N
  (declare-input X float32 [1,2])
  (declare-output Y float32 [1,2]))
"""
BOX = "(assert (and (>= X[0,0] -1.0) (<= X[0,0] 1.0)))\n(assert (and (>= X[0,1] 0.5) (<= X[0,1] 1.0)))\n"


def _setup(tmp_path: Path, text: str, W) -> tuple[Path, Path]:
    (tmp_path / "vnnlib").mkdir(exist_ok=True)
    (tmp_path / "onnx").mkdir(exist_ok=True)
    v = tmp_path / "vnnlib" / "p.vnnlib"
    v.write_text(text, encoding="utf-8")
    _net(tmp_path / "onnx" / "n.onnx", W)
    return tmp_path / "onnx" / "n.onnx", v


def _problems(v: Path, onnx_field: str, cache: Path, base: Path | None = None):
    """run_instance와 같은 순서로 (Lowered, graph, cases, 평가기)."""
    low = vnnlib2.lower(v, onnx_field, cache_dir=cache, base_dir=base)
    graph = load_graph(low.composite_onnx_path)
    cases = load_spec_cases(low.vnnlib1_path, graph)
    direct = bool(low.scope.get("direct"))
    nets = {low.scope["nets"][0]: (graph.onnx_bytes, graph.hash)} if direct else None
    ev = vnnlib2.StrictEvaluator(v, low, nets=nets, reuse_y=direct)
    return low, graph, cases, ev


def _rc(cases, x, ev=None) -> bool:
    """어느 case에서든 recheck 통과(ev가 있으면 post_check를 단 문제로)."""
    return any(recheck(p if ev is None else dataclasses.replace(p, post_check=ev), x)[0] for p in cases)


@pytest.mark.parametrize(
    "atom",
    ["(< Y[0,0] Y[0,1])", "(> Y[0,0] Y[0,1])", "(!= Y[0,0] Y[0,1])"],
)
def test_vnnlib2_strict_recheck(atom, tmp_path):
    """Y[0,0] = Y[0,1]이 정확히 성립하는 망: 환원(<=·>=·(or <= >=))으로는 반례, 원 식(엄격)으로는 반례 아님."""
    _, v = _setup(tmp_path, HEAD + BOX + f"(assert {atom})\n", DUP)
    _, _, cases, ev = _problems(v, "onnx/n.onnx", tmp_path / "cache")
    x = np.array([0.25, 0.75], dtype=np.float32)
    assert _rc(cases, x)  # 옵션 끔(post_check 없음) = 종전: recheck 통과
    assert not _rc(cases, x, ev)  # 옵션 켬: 기각
    assert ev.evals >= 1 and ev.rejected == ev.evals
    assert not ev.holds(x)


def test_vnnlib2_strict_recheck_input_atom(tmp_path):
    """입력 쪽 `(> X[0,0] 0.0)`: 환원 상자 lo = 0이라 x0 = 0은 recheck 통과, 원 식으로는 거짓."""
    text = HEAD + "(assert (and (> X[0,0] 0.0) (<= X[0,0] 1.0)))\n(assert (and (>= X[0,1] 0.5) (<= X[0,1] 1.0)))\n(assert (<= Y[0,0] 100.0))\n"
    _, v = _setup(tmp_path, text, SUM)
    _, _, cases, ev = _problems(v, "onnx/n.onnx", tmp_path / "cache")
    assert cases[0].input_set.lo[0] == 0.0
    x0 = np.array([0.0, 0.75], dtype=np.float32)
    assert _rc(cases, x0) and not _rc(cases, x0, ev)
    x1 = np.array([np.nextafter(np.float32(0), np.float32(1)), 0.75], dtype=np.float32)  # 0보다 큰 가장 작은 float32
    assert _rc(cases, x1) and _rc(cases, x1, ev)


def test_vnnlib2_strict_recheck_true_strict_passes(tmp_path):
    """엄격 부등식이 진짜로 성립하는 점은 옵션을 켜도 통과(`<`, `!=`)."""
    for i, atom in enumerate(("(< Y[0,0] Y[0,1])", "(!= Y[0,0] Y[0,1])")):
        d = tmp_path / f"a{i}"
        d.mkdir()
        _, v = _setup(d, HEAD + BOX + f"(assert {atom})\n", SUM)  # Y1 − Y0 = x1 ≥ 0.5 > 0
        _, _, cases, ev = _problems(v, "onnx/n.onnx", d / "cache")
        x = np.array([0.25, 0.75], dtype=np.float32)
        assert _rc(cases, x) and _rc(cases, x, ev) and ev.rejected == 0


TWO = """(vnnlib-version <2.0>)
(declare-network f
  (declare-input X_f float32 [1,2])
  (declare-output Y_f float32 [1,2]))
(declare-network g
  (isomorphic-to f)
  (declare-input X_g float32 [1,2])
  (declare-output Y_g float32 [1,2]))
(assert (and (>= X_f[0,0] -1.0) (<= X_f[0,0] 1.0) (>= X_f[0,1] 0.5) (<= X_f[0,1] 1.0)))
(assert (== X_f[0,0] X_g[0,0]))
(assert (== X_f[0,1] X_g[0,1]))
(assert (< Y_f[0,0] Y_g[0,0]))
"""


@pytest.mark.parametrize("same", [True, False])
def test_vnnlib2_strict_recheck_two_networks(same, tmp_path):
    """망 2개(합성 경로): 원 망 두 개를 망마다 실행한 값으로 평가. 같은 가중치면 Y_f = Y_g → 기각, g가 x1만큼 크면 통과."""
    (tmp_path / "vnnlib").mkdir()
    (tmp_path / "onnx").mkdir()
    v = tmp_path / "vnnlib" / "p.vnnlib"
    v.write_text(TWO, encoding="utf-8")
    _net(tmp_path / "onnx" / "f.onnx", DUP)
    _net(tmp_path / "onnx" / "g.onnx", DUP if same else [[1.0, 1.0], [1.0, 0.0]])  # g: Y_g[0,0] = x0 + x1
    field = vnnlib2.format_network_field([("f", "onnx/f.onnx"), ("g", "onnx/g.onnx")])
    low, _, cases, ev = _problems(v, field, tmp_path / "cache", base=tmp_path)
    assert "direct" not in low.scope and not ev.reuse_y  # 합성 경로 → 원 망 실행
    assert set(low.net_paths) == {"f", "g"} and Path(low.net_paths["g"]).name == "g.onnx"
    x = np.array([0.25, 0.75], dtype=np.float32)
    env = ev.tensors(x)
    assert env["X_f"].dtype == np.float32 and np.array_equal(env["X_f"], env["X_g"])  # 치환된 입력 등식은 같은 좌표
    assert env["Y_f"].shape == (1, 2) and env["Y_f"].dtype == np.float32
    assert env["Y_g"][0, 0] == (np.float32(0.25) if same else np.float32(0.25) + np.float32(0.75))
    assert _rc(cases, x)  # 환원(<=)으로는 두 경우 모두 반례
    assert _rc(cases, x, ev) is (not same)


def test_run_instance_v2_strict_recheck(tmp_path):
    """등호 점밖에 없는 문제: 옵션 끔 → sat(종전), 켬 → sat이 아님(timeout·unknown) + 기각 횟수 기록."""
    from nn_verifier.run import run_instance

    o, v = _setup(tmp_path, HEAD + BOX + "(assert (< Y[0,0] Y[0,1]))\n", DUP)
    r0, c0, i0 = run_instance(str(o), str(v), attack="pgd", inter="ibp", timeout=6.0, samples=200, vnncomp_out=str(tmp_path / "o0.txt"))
    assert r0.status is Status.FALSIFIED
    assert "v2_strict_recheck" not in r0.scope and "v2_strict_rejected" not in r0.payload and "v2_strict_rejected" not in i0
    r1, c1, i1 = run_instance(
        str(o),
        str(v),
        attack="pgd",
        inter="ibp",
        timeout=6.0,
        samples=200,
        cex_input="strict",
        v2_strict_recheck=True,
        vnncomp_out=str(tmp_path / "o1.txt"),
    )
    assert r1.status in (Status.TIMEOUT, Status.UNKNOWN), (r1.status, r1.reason)
    assert r1.scope["v2_strict_recheck"] is True and all(c.scope["v2_strict_recheck"] is True for c in c1)
    assert r1.payload["v2_strict_rejected"] >= 1 and r1.payload["v2_strict_rejected"] == r1.payload["v2_strict_evals"]
    assert i1["v2_strict_rejected"] == r1.payload["v2_strict_rejected"]
    assert (tmp_path / "o1.txt").read_text(encoding="utf-8").split("\n")[0] in ("timeout", "unknown")


def test_v2_strict_recheck_defaults(toy_paths, tmp_path):
    """기본값 불변: Problem.post_check = None · VerifyOptions·presets CONFIG에 키 없음 · 1.0 명세에서 켜도 무시(scope 키 없음)."""
    from nn_verifier.io.vnncomp import presets_to_opts
    from nn_verifier.options import VerifyOptions
    from nn_verifier.run import build_parser, run_instance

    graph = load_graph(toy_paths[0])
    assert all(p.post_check is None for p in load_spec_cases(toy_paths[1], graph))
    assert VerifyOptions.from_kwargs().v2_strict_recheck is False
    assert "v2_strict_recheck" not in presets_to_opts("default")
    assert build_parser().parse_args([str(toy_paths[0]), str(toy_paths[1])]).v2_strict_recheck is False
    r, _, _ = run_instance(toy_paths[0], toy_paths[1], attack="pgd", inter="ibp", timeout=10, samples=100, v2_strict_recheck=True)
    assert "v2_strict_recheck" not in r.scope and "v2_strict_rejected" not in r.payload  # 1.0 명세 → 무시


@pytest.mark.parametrize("bad", ["(< (/ Y[0,0] 2.0) Y[0,1])", "(< (max Y[0,0] Y[0,1]) 0.0)", "(=> (< Y[0,0] 0.0) (< Y[0,1] 0.0))"])
def test_strict_evaluator_unsupported(bad, tmp_path):
    """평가기가 확신하지 못하는 식은 조용히 참·거짓을 내지 않고 UnsupportedSpec(만들 때)."""
    _, v = _setup(tmp_path, HEAD + BOX + "(assert (< Y[0,0] Y[0,1]))\n", DUP)
    low = vnnlib2.lower(v, "onnx/n.onnx", cache_dir=tmp_path / "cache")
    v.write_text(HEAD + BOX + f"(assert {bad})\n", encoding="utf-8")  # 같은 Lowered에 지원 밖 식만 바꿔 넣는다
    with pytest.raises(vnnlib.UnsupportedSpec):
        vnnlib2.StrictEvaluator(v, low)


# ---------------------------------------------------------------- 실제 벤치마크 smoke

STRICT_BENCHES = ["adaptive_cruise_control_non_linear_2026", "monotonic_acasxu_2026", "isomorphic_acasxu_2026"]


@pytest.mark.parametrize("bench", STRICT_BENCHES)
def test_strict_evaluator_benchmark_smoke(bench, tmp_path):
    """2.0 첫 인스턴스: 상자 중심점 + 상자 안 표본점에서 예외 없이 bool, 그리고 평가기 True ⇒ recheck True(반대는 아님)."""
    from nn_verifier.io.vnncomp import benchmark_dir, read_instances

    d = benchmark_dir(bench, version="2.0")
    if d is None:
        pytest.skip(f"{bench}: 2.0 folder not downloaded")
    onnx_field, v, _ = read_instances(d / "instances.csv")[0]
    _, _, cases, ev = _problems(Path(v), onnx_field, tmp_path / "cache")
    rng = np.random.default_rng(0)
    pts = []
    for p in cases:
        lo, hi = p.input_set.lo, p.input_set.hi
        pts.append(p.input_set.center)
        pts += [lo + (hi - lo) * rng.random(lo.size) for _ in range(32)]
        pts += [np.where(rng.random(lo.size) < 0.5, lo, hi) for _ in range(8)]  # 꼭짓점(엄격 입력 원자가 걸리는 곳)
    n_true = 0
    for x in pts:
        x32 = np.asarray(x, dtype=np.float32)
        h = ev.holds(x32)
        assert isinstance(h, bool)
        if h:
            n_true += 1
            assert _rc(cases, x32), f"{bench}: evaluator True but recheck False at {x32.tolist()}"
    print(f"{bench}: points {len(pts)}, evaluator True {n_true}")
