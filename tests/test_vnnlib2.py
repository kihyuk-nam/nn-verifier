"""HANDOFF-16-ext 16e-1: VNN-LIB 2.0 읽기·환원(spec/vnnlib2.py)·나란히 합성(model/compose.py)·2.0 out.txt 형식.

보장하는 것: 환원한 1.0 텍스트의 box·행이 손으로 쓴 같은 1.0 명세와 같고, 합성 ONNX의 onnxruntime 순전파가 원 망 [f(x); g(x)]와
  같으며(float32 atol 1e-6), 2.0 반례 텍스트가 주최 측 헤더 규칙(counterexamples_v2._ASSIGNMENT_HEADER)·선언 순서를 따른다.
보장하지 않는 것: 주최 측 `vnnlib` 패키지로의 파싱(이 환경에 없음 — 같은 정규식으로 대조), 비선형(Mul) 합성의 완화 지원(16e-3).
"""

from __future__ import annotations

import csv
import re
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
from onnx import TensorProto, helper, numpy_helper

from conftest import need_benchmark
from nn_verifier.spec import vnnlib, vnnlib2


def _row(d: Path, stem: str) -> str:
    for r in csv.reader(open(d / "instances.csv", newline="", encoding="utf-8")):
        if Path(r[1]).name.removesuffix(".gz").removesuffix(".vnnlib") == stem:
            return r[0]
    raise KeyError(stem)


def _lower(bench: str, stem: str, tmp_path: Path):
    d = need_benchmark(bench)
    return d, vnnlib2.lower(d / "vnnlib" / f"{stem}.vnnlib.gz", _row(d, stem), cache_dir=tmp_path / bench)


def _sess(path) -> ort.InferenceSession:
    from nn_verifier.model.graph import _read_model

    m, raw = _read_model(path)
    return ort.InferenceSession(raw, providers=["CPUExecutionProvider"])


def _run(sess, x):
    i = sess.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in i.shape]
    return sess.run(None, {i.name: np.asarray(x, np.float32).reshape(shape)})[0].ravel()


# ---------------------------------------------------------------- 단일 망 · 1.0 등가

TOY_V2 = """(vnnlib-version <2.0>)
(declare-network f
    (declare-input X real [1, 2])
    (declare-output Y real [1, 2])
)
(assert (and (>= X[0,0] -1.0) (<= X[0,0] 1.0)))
(assert (<= X[0,1] 0.5))
(assert (>= X[0,1] (- 0.5)))
(assert (or (> Y[0,0] (+ Y[0,1] 0.25)) (and (<= (* 2.0 Y[0,1]) 3.0) (>= Y[0,0] (/ 1.0 4.0)))))
"""

TOY_V1 = """(declare-const X_0 Real)
(declare-const X_1 Real)
(declare-const Y_0 Real)
(declare-const Y_1 Real)
(assert (>= X_0 -1.0))
(assert (<= X_0 1.0))
(assert (>= X_1 -0.5))
(assert (<= X_1 0.5))
(assert (or (>= Y_0 (+ Y_1 0.25)) (and (<= (* 2.0 Y_1) 3.0) (>= Y_0 0.25))))
"""


def _toy_onnx(path: Path) -> None:
    W = np.array([[1.0, -2.0], [0.5, 3.0]], np.float32)
    b = np.array([0.1, -0.2], np.float32)
    g = helper.make_graph(
        [helper.make_node("Gemm", ["x", "W", "b"], ["y"], transB=1)],
        "toy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 2])],
        initializer=[numpy_helper.from_array(W, "W"), numpy_helper.from_array(b, "b")],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 8
    onnx.save(m, str(path))


def _same_cases(a, b):
    assert len(a) == len(b)
    for (ba, oa), (bb, ob) in zip(a, b):
        np.testing.assert_array_equal(ba.lo, bb.lo)
        np.testing.assert_array_equal(ba.hi, bb.hi)
        assert len(oa) == len(ob)
        for x, y in zip(oa, ob):
            np.testing.assert_array_equal(x.C, y.C)
            np.testing.assert_array_equal(x.d, y.d)


def test_vnnlib2_single_roundtrip(tmp_path):
    (tmp_path / "vnnlib").mkdir()
    (tmp_path / "onnx").mkdir()
    spec = tmp_path / "vnnlib" / "toy.vnnlib"
    spec.write_text(TOY_V2, encoding="utf-8")
    _toy_onnx(tmp_path / "onnx" / "toy.onnx")
    assert vnnlib2.is_v2(TOY_V2) and not vnnlib2.is_v2(TOY_V1)
    L = vnnlib2.lower(spec, "onnx/toy.onnx", cache_dir=tmp_path / "cache")
    assert L.scope["n_in"] == 2 and L.scope["n_out"] == 2 and L.scope["extra_outputs"] == 0
    _same_cases(vnnlib._cases(L.vnnlib1_text, 2, 2), vnnlib._cases(TOY_V1, 2, 2))
    s_c, s_o = _sess(L.composite_onnx_path), _sess(tmp_path / "onnx" / "toy.onnx")
    x = np.array([0.3, -0.2])
    np.testing.assert_allclose(_run(s_c, x), _run(s_o, x), atol=1e-6)
    L2 = vnnlib2.lower(spec, "onnx/toy.onnx", cache_dir=tmp_path / "cache")  # 캐시 재사용
    assert L2.scope["cache_key"] == L.scope["cache_key"] and L2.vnnlib1_text == L.vnnlib1_text


def test_vnnlib1_default_identical(acas_dir):
    """1.0 명세: is_v2·sniff_v2가 False이고, run 경로(prepare.load_spec_cases)가 vnnlib.load_cases와 같은 상자·행을 낸다."""
    from nn_verifier.model.graph import load_graph
    from nn_verifier.prepare import load_spec_cases

    spec = acas_dir / "vnnlib/prop_1.vnnlib.gz"
    text = vnnlib.read_text(spec)
    assert not vnnlib2.is_v2(text) and not vnnlib2.sniff_v2(spec)
    g = load_graph(acas_dir / "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz")
    a, b = load_spec_cases(spec, g), vnnlib.load_cases(spec, g)
    _same_cases([(p.input_set, p.objectives) for p in a], [(p.input_set, p.objectives) for p in b])
    _same_cases([(p.input_set, p.objectives) for p in a], vnnlib._cases(text, g.input_dim, 5))


# ---------------------------------------------------------------- 다중 망 합성


def _nets(d: Path, field: str):
    return {n: _sess(vnnlib2._resolve(p, d)) for n, p in vnnlib2.parse_network_field(field)}


def test_compose_two_nets_forward(tmp_path):
    d, L = _lower("isomorphic_acasxu_2026", "instance_0", tmp_path)
    onnx.checker.check_model(onnx.load(str(L.composite_onnx_path)))
    nets = _nets(d, _row(d, "instance_0"))
    comp = _sess(L.composite_onnx_path)
    (case,) = vnnlib._cases(L.vnnlib1_text, 5, 10)
    lo, hi = case[0].lo, case[0].hi
    rng = np.random.default_rng(0)
    for _ in range(20):
        x = (lo + rng.random(5) * (hi - lo)).astype(np.float32)
        want = np.concatenate([_run(nets["f"], x), _run(nets["g"], x)])
        np.testing.assert_allclose(_run(comp, x), want, atol=1e-6, rtol=0)


def test_compose_spec_mapping(tmp_path):
    from nn_verifier.model.graph import load_graph

    _, L = _lower("isomorphic_acasxu_2026", "instance_0", tmp_path)
    ((box, objs),) = vnnlib._cases(L.vnnlib1_text, 5, 10)
    assert len(objs) == 10 and L.scope["n_in"] == 5 and L.scope["substituted"] == 5
    for k, o in enumerate(objs):  # (or (> Y_g_i Y_f_i + .05) (< Y_g_i Y_f_i − .05)) 순서
        i, s = k // 2, (1.0 if k % 2 == 0 else -1.0)
        want = np.zeros(10)
        want[i], want[5 + i] = s, -s  # >: Y_f − Y_g ≤ −0.05 · <: Y_g − Y_f ≤ −0.05
        np.testing.assert_array_equal(o.C, want[None, :])
        np.testing.assert_array_equal(o.d, [-0.05])

    d, M = _lower("monotonic_acasxu_2026", "instance_0", tmp_path)
    assert M.scope["n_in"] == 6 and M.scope["fixed"] == 2 and M.scope["implied_bounds"] == 1
    ((box, objs),) = vnnlib._cases(M.vnnlib1_text, 6, M.scope["n_out"])
    assert box.lo[3] == box.hi[3] and box.lo[4] == box.hi[4]
    assert box.hi[5] == box.hi[0] and box.lo[5] == -0.16247807  # hi(x_g0) = hi(x_f0) (함의 상계)
    (o,) = objs
    rows = {tuple(r) for r in np.c_[o.C, o.d]}
    e = np.zeros(12)
    e[10] = -1.0  # 식 출력 Y_10 = x_f0 − x_g0 ≥ 0  ⇔  −Y_10 ≤ 0
    y = np.zeros(12)
    y[3], y[8] = 1.0, -1.0  # Y_f[3] − Y_g[3] ≤ 0
    assert rows == {tuple(e), tuple(y)}
    g = load_graph(M.composite_onnx_path)
    assert g.input_dim == 6
    nets = _nets(d, _row(d, "instance_0"))
    comp = _sess(M.composite_onnx_path)
    x = np.array([0.5, -0.1, 0.3, 0.227272727, 0.25, 0.2], np.float32)
    xg = np.r_[x[5], x[1:5]]
    want = np.r_[_run(nets["f"], x[:5]), _run(nets["g"], xg), x[0] - x[5]]
    np.testing.assert_allclose(_run(comp, x), want, atol=1e-6, rtol=0)


def test_vnnlib2_nonlinear_parse(tmp_path):
    """adaptive_cruise instance_1: 비선형 원자 → Mul 식 출력(합성은 되지만 완화는 16e-3 전까지 미지원)."""
    _, L = _lower("adaptive_cruise_control_non_linear_2026", "instance_1", tmp_path)
    m = onnx.load(str(L.composite_onnx_path))
    onnx.checker.check_model(m)
    assert L.scope["has_mul"] is True and "Mul" in {n.op_type for n in m.graph.node}
    assert L.scope["n_in"] == 2 and L.scope["n_out"] == 1 + L.scope["extra_outputs"]
    y = _run(_sess(L.composite_onnx_path), [30.0, -140.0])
    assert y.shape == (L.scope["n_out"],) and np.all(np.isfinite(y))
    assert y[1] == pytest.approx(30.0 * 200.0 - 140.0**2, rel=1e-6)  # 첫 식: 200·x0 − x1² (입력 제약 원자)
    vnnlib._cases(L.vnnlib1_text, 2, L.scope["n_out"])  # 1.0 파서가 받는 형태


# ---------------------------------------------------------------- out.txt 2.0 형식

_HEADER = re.compile(r"^(\S+)\s+(\S+)\s+\[([0-9,\s]*)\]$")  # 주최 측 counterexamples_v2._ASSIGNMENT_HEADER


def test_write_out_v2_format(tmp_path):
    from nn_verifier.io.vnncomp import write_out
    from nn_verifier.result import Counterexample, Result, Status

    _, L = _lower("isomorphic_acasxu_2026", "instance_0", tmp_path)
    x = np.array([0.65, 0.01, -0.48, 0.46, -0.49])
    y = _run(_sess(L.composite_onnx_path), x).astype(np.float64)
    r = Result(Status.FALSIFIED, "attack", {"counterexample": Counterexample(x, y, 0).to_dict()})
    out = tmp_path / "out.txt"
    write_out(r, out, lowered=L)
    lines = out.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "sat"
    vals, pos = {}, 1
    while pos < len(lines):
        m = _HEADER.fullmatch(lines[pos])
        assert m, lines[pos]
        name, typ, dims = m.groups()
        shape = [int(v) for v in dims.split(",")]
        n = int(np.prod(shape))
        assert typ == "real"
        vals[name] = (shape, np.array([float(v) for v in lines[pos + 1 : pos + 1 + n]]))
        pos += 1 + n
    assert list(vals) == ["X_f", "Y_f", "X_g", "Y_g"]
    assert vals["X_f"][0] == [1, 1, 1, 5] and vals["Y_g"][0] == [1, 5]
    np.testing.assert_array_equal(vals["X_f"][1], x)
    np.testing.assert_array_equal(vals["X_g"][1], x)
    np.testing.assert_array_equal(np.r_[vals["Y_f"][1], vals["Y_g"][1]], y)
    r1 = tmp_path / "out1.txt"  # lowered 없음 = 종전 S-식
    write_out(r, r1)
    assert r1.read_text(encoding="utf-8").splitlines()[1].startswith("((X_0 ")


def test_vnnlib2_relative_cli_paths(tmp_path, monkeypatch):
    """16e-2: CLI에 cwd 기준 상대 경로(onnx·vnnlib 둘 다)를 주면 base_dir를 두 번 붙이지 않는다(종전 FileNotFoundError)."""
    d = tmp_path / "bench"
    (d / "vnnlib").mkdir(parents=True)
    (d / "onnx").mkdir()
    (d / "vnnlib" / "toy.vnnlib").write_text(TOY_V2, encoding="utf-8")
    _toy_onnx(d / "onnx" / "toy.onnx")
    monkeypatch.chdir(tmp_path)
    L = vnnlib2.lower("bench/vnnlib/toy.vnnlib", "bench/onnx/toy.onnx", cache_dir=tmp_path / "cache")  # cwd 기준
    L2 = vnnlib2.lower("bench/vnnlib/toy.vnnlib", "onnx/toy.onnx", cache_dir=tmp_path / "cache")  # instances.csv 칸 기준(종전)
    assert L.scope["cache_key"] == L2.scope["cache_key"]
    with pytest.raises(FileNotFoundError):
        vnnlib2.lower("bench/vnnlib/toy.vnnlib", "nope/toy.onnx", cache_dir=tmp_path / "cache")


def test_vnncomp_names_multi_net():
    from nn_verifier.io.vnncomp import instance_csv_names, instance_stem, organizer_ce_name, read_instances

    d = need_benchmark("isomorphic_acasxu_2026")
    onnx_cell, v, _ = read_instances(d / "instances.csv")[14]
    assert isinstance(onnx_cell, str) and onnx_cell.startswith("[('f',")
    assert organizer_ce_name("isomorphic_acasxu_2026", onnx_cell, v) == "f_g_instance_14.counterexample.gz"
    assert instance_stem(onnx_cell, v) == "f_g__instance_14"
    assert instance_csv_names(onnx_cell, v) == (onnx_cell, "instance_14.vnnlib.gz")
