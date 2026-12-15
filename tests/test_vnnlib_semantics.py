"""순서 3 — VNN-LIB 파서 의미론(HANDOFF-02 §3.1 표 7행): case 수·항 수·행·C·d·상자."""

from __future__ import annotations

import numpy as np
import pytest

from conftest import TINYYOLO_IDX, TINYYOLO_ONNX, TINYYOLO_PROP, benchmark_dir, testbench_file as tb_file
from nn_verifier.model.graph import load_graph
from nn_verifier.spec.vnnlib import MultipleInputSets, UnsupportedSpec, _cases, load, load_box, load_cases, parse


def test_toy(toy_problem):
    assert len(toy_problem.objectives) == 1
    o = toy_problem.objectives[0]
    np.testing.assert_array_equal(o.C, [[1.0]])
    np.testing.assert_array_equal(o.d, [0.0])
    np.testing.assert_array_equal(toy_problem.input_set.lo, [-0.25, -0.25])
    np.testing.assert_array_equal(toy_problem.input_set.hi, [0.25, 0.25])


def test_acas_prop_1(acas_dir):
    g = load_graph(acas_dir / "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz")
    cases = load_cases(acas_dir / "vnnlib/prop_1.vnnlib.gz", g)
    assert len(cases) == 1 and len(cases[0].objectives) == 1
    o = cases[0].objectives[0]
    np.testing.assert_array_equal(o.C, [[-1, 0, 0, 0, 0]])
    assert o.d[0] == -3.991125645861615


def test_acas_prop_2_is_one_term_four_rows(acas_dir):
    """05 §5 예 2의 '논리합 4항'은 틀렸다(HANDOFF-02 사실 1) — 항 1 · 행 4, C 행 i = e_i − e_0."""
    g = load_graph(acas_dir / "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz")
    cases = load_cases(acas_dir / "vnnlib/prop_2.vnnlib.gz", g)
    assert len(cases) == 1 and len(cases[0].objectives) == 1
    o = cases[0].objectives[0]
    assert o.rows == 4
    E = np.eye(5)
    np.testing.assert_array_equal(o.C, np.stack([E[i] - E[0] for i in range(1, 5)]))
    np.testing.assert_array_equal(o.d, np.zeros(4))
    with pytest.raises(MultipleInputSets):
        load(acas_dir / "vnnlib/prop_6.vnnlib.gz", g)
    assert load(acas_dir / "vnnlib/prop_2.vnnlib.gz", g).objectives[0].rows == 4


def test_acas_prop_7(acas_dir):
    g = load_graph(acas_dir / "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz")
    cases = load_cases(acas_dir / "vnnlib/prop_7.vnnlib.gz", g)
    assert len(cases) == 1 and [o.rows for o in cases[0].objectives] == [3, 3]


def test_acas_prop_6_two_boxes(acas_dir):
    g = load_graph(acas_dir / "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz")
    cases = load_cases(acas_dir / "vnnlib/prop_6.vnnlib.gz", g)
    assert len(cases) == 2
    assert all([o.rows for o in c.objectives] == [1, 1, 1, 1] for c in cases)
    b0, b1 = cases[0].input_set, cases[1].input_set
    # X_1 범위가 부호만 다르다: [0.111, 0.5] vs [−0.5, −0.111]
    assert b0.lo[1] == -b1.hi[1] and b0.hi[1] == -b1.lo[1] and b0.lo[1] > 0
    for i in (0, 2, 3, 4):
        assert b0.lo[i] == b1.lo[i] and b0.hi[i] == b1.hi[i]


def test_tinyyolo_prop(yolo_dir):
    """conftest TINYYOLO_PROP(순서 9-A-0부터 2026 prop_000221; 종전 2024 prop_000034) — 색인 84 + 169a는 두 인스턴스가 같다(실측)."""
    g = load_graph(yolo_dir / TINYYOLO_ONNX)
    cases = load_cases(yolo_dir / TINYYOLO_PROP, g)
    assert len(cases) == 1 and len(cases[0].objectives) == 1
    o = cases[0].objectives[0]
    assert o.rows == 5
    assert np.flatnonzero(o.C.any(0)).tolist() == TINYYOLO_IDX
    assert o.C.sum() == 5 and o.C.max() == 1.0
    np.testing.assert_array_equal(o.d, -np.ones(5))
    box = load_box(yolo_dir / TINYYOLO_PROP, g.input_dim)
    np.testing.assert_array_equal(cases[0].input_set.lo, box.lo)
    np.testing.assert_array_equal(cases[0].input_set.hi, box.hi)


def test_test_tiny_mixed_term(test_dir):
    """한 항 안에 입력 범위와 출력 조건이 섞인 명세(사실 2): X_0 ∈ [−1, 1], 행 −Y₀ + 100 ≤ 0."""
    g = load_graph(tb_file(test_dir, "test_tiny.onnx"))
    cases = load_cases(tb_file(test_dir, "test_tiny.vnnlib"), g)
    assert len(cases) == 1 and len(cases[0].objectives) == 1
    np.testing.assert_array_equal(cases[0].input_set.lo, [-1.0])
    np.testing.assert_array_equal(cases[0].input_set.hi, [1.0])
    o = cases[0].objectives[0]
    np.testing.assert_array_equal(o.C, [[-1.0]])
    np.testing.assert_array_equal(o.d, [-100.0])


def test_test_prop_line_endings(test_dir, tmp_path):
    """순서 9-A-0: test_prop.vnnlib의 LF·CRLF 두 줄 끝이 같은 Problem(C·d·상자 비트 일치)으로 파싱된다. 실측: 2026 .gz는 LF 952바이트,
    로컬 2024 체크아웃은 CRLF 992바이트(저장소 인덱스는 LF — Git core.autocrlf=true 체크아웃 산물), 줄 끝 외 동일."""
    import gzip

    g = load_graph(tb_file(test_dir, "test_sat.onnx"))
    raw = tb_file(test_dir, "test_prop.vnnlib")
    b = gzip.open(raw, "rb").read() if raw.suffix == ".gz" else raw.read_bytes()
    lf, crlf = tmp_path / "lf.vnnlib", tmp_path / "crlf.vnnlib"
    lf.write_bytes(b.replace(b"\r\n", b"\n"))
    crlf.write_bytes(b.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    assert b"\r" not in lf.read_bytes() and crlf.read_bytes().count(b"\r\n") == lf.read_bytes().count(b"\n") > 0
    variants = [load(lf, g), load(crlf, g)]
    d24 = benchmark_dir("test", 2024)
    if d24 is not None and (d24 / "test_prop.vnnlib").exists():
        variants.append(load(d24 / "test_prop.vnnlib", g))  # 로컬 2024 원본(줄 끝 그대로)
    p0 = variants[0]
    for q in variants[1:]:
        np.testing.assert_array_equal(q.input_set.lo, p0.input_set.lo)
        np.testing.assert_array_equal(q.input_set.hi, p0.input_set.hi)
        assert len(q.objectives) == len(p0.objectives)
        for a, c in zip(p0.objectives, q.objectives):
            np.testing.assert_array_equal(a.C, c.C)
            np.testing.assert_array_equal(a.d, c.d)


def test_parse_and_errors():
    assert parse("(assert (<= X_0 1)) ; comment\n(assert (>= (+ Y_0 (* 2 Y_1)) -1.5))") == [
        ["assert", ["<=", "X_0", "1"]],
        ["assert", [">=", ["+", "Y_0", ["*", "2", "Y_1"]], "-1.5"]],
    ]
    box_ok = "(assert (<= X_0 1)) (assert (>= X_0 -1)) (assert (<= X_1 1)) (assert (>= X_1 -1))"
    # 선형식 정규화: (>= (+ Y_0 (* 2 Y_1)) -1.5) → −Y₀ − 2Y₁ − 1.5 ≤ 0 → C = [−1, −2], d = 1.5
    ((box, objs),) = _cases(box_ok + " (assert (>= (+ Y_0 (* 2 Y_1)) -1.5))", 2, 2)
    np.testing.assert_array_equal(objs[0].C, [[-1.0, -2.0]])
    np.testing.assert_array_equal(objs[0].d, [1.5])
    with pytest.raises(UnsupportedSpec):  # X_1 상한 없음
        _cases("(assert (<= X_0 1)) (assert (>= X_0 -1)) (assert (>= X_1 -1)) (assert (<= Y_0 0))", 2, 1)
    with pytest.raises(UnsupportedSpec):  # X·Y 섞인 원자
        _cases(box_ok + " (assert (<= Y_0 X_0))", 2, 1)
    with pytest.raises(UnsupportedSpec):  # Y 색인 초과
        _cases(box_ok + " (assert (<= Y_3 0))", 2, 1)
    with pytest.raises(UnsupportedSpec):  # 비선형
        _cases(box_ok + " (assert (<= (* Y_0 Y_0) 0))", 2, 1)
    with pytest.raises(UnsupportedSpec):  # 출력 조건 없음
        _cases(box_ok, 2, 1)
    # '<'·'>'는 '<='·'>='와 같게(DECISIONS)
    ((box, objs),) = _cases(box_ok + " (assert (< Y_0 0))", 2, 1)
    np.testing.assert_array_equal(objs[0].C, [[1.0]])


def test_unsupported_spec_becomes_error_result(toy_graph, tmp_path):
    """HANDOFF-02 §3.1-7: 파서 예외는 prepare.load_spec_cases에서 Result(ERROR, 'unsupported_spec')가 된다."""
    from nn_verifier.prepare import load_spec_cases
    from nn_verifier.result import Result, Status

    bad = tmp_path / "bad.vnnlib"
    bad.write_text("(assert (<= X_0 1)) (assert (>= X_0 -1)) (assert (<= Y_0 X_1))", encoding="utf-8")
    r = load_spec_cases(bad, toy_graph)
    assert isinstance(r, Result) and r.status is Status.ERROR and r.reason == "unsupported_spec"
    assert r.to_vnncomp() == "error" and "X and Y" in r.payload["detail"]


def test_vnnlib_many_asserts_linear(tmp_path):
    """순서 9f(DECISIONS -86): 상자 경계 assert가 많아도(여기 60,000개 = X 30,000차원) 파싱이 선형 시간 — 종전 `t + u` 복사는 O(n²)
    (collins_aerospace vnnlib: assert 2,457,601개에서 몇 시간). 결과 상자는 assert 값 그대로."""
    import time

    n = 30_000
    lines = [f"(declare-const X_{i} Real)" for i in range(n)] + ["(declare-const Y_0 Real)"]
    lines += [f"(assert (>= X_{i} {-1.0 - i * 1e-6}))\n(assert (<= X_{i} {1.0 + i * 1e-6}))" for i in range(n)]
    lines.append("(assert (<= Y_0 0.5))")
    f = tmp_path / "big.vnnlib"
    f.write_text("\n".join(lines) + "\n", encoding="utf-8")
    t0 = time.perf_counter()
    cases = _cases(f.read_text(encoding="utf-8"), n, 1)
    dt = time.perf_counter() - t0
    assert len(cases) == 1
    box, objs = cases[0]
    assert box.lo[0] == -1.0 and box.hi[n - 1] == 1.0 + (n - 1) * 1e-6 and len(objs) == 1
    assert dt < 60.0, dt  # 실측(2026-10-01, 2스레드, 9b 측정과 병행): 항 곱 단계 종전 11.4 s → 0.32 s(결과 동일), 전체 0.98 s
