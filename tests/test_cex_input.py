"""반례 입력 규칙(DECISIONS 제안 -212) — result.cex_point · strict_inside · recheck(problem.cex_input) · run_instance(cex_input=).

legacy(기본)는 종전과 같은 float32 점·같은 허용오차, strict는 원 상자 안쪽 float32 격자점(입력 허용오차 0, 실수 비교).
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from nn_verifier.result import cex_point, f32_inner, recheck, strict_inside
from nn_verifier.spec.types import Box


def _with_box(problem, lo, hi, mode="legacy"):
    return dataclasses.replace(problem, input_set=Box(np.array(lo), np.array(hi)), cex_input=mode)


def test_f32_inner_bounds():
    lo = np.array([0.3, 0.7, 0.3, 0.5])
    hi = np.array([0.4, 0.8, 0.3, 0.5])
    a, b = f32_inner(lo, hi)
    assert np.all(a >= lo) and np.all(b <= hi)  # 구간 안의 float32
    assert np.all(a == a.astype(np.float32)) and np.all(b == b.astype(np.float32))
    assert a[2] > b[2]  # lo = hi = 0.3: float32로 표현되지 않아 안에 float32가 없다
    assert a[3] == b[3] == 0.5  # 표현되는 점 하나는 그대로


def test_cex_point_legacy_is_plain_float32_cast(toy_problem):
    x = np.array([0.30000000000000004, -0.1])
    assert np.array_equal(cex_point(toy_problem, x), np.asarray(x, dtype=np.float32).ravel())
    assert toy_problem.cex_input == "legacy"  # 기본값


def test_cex_point_strict_moves_inside(toy_problem):
    # float32(0.4) = 0.4000000059… > 0.4: 가장 가까운 float32가 상자 밖이다(legacy는 1e-6 허용오차로 받는다)
    p = _with_box(toy_problem, [0.0, -0.1], [0.4, 0.1], "strict")
    x = np.array([0.4, 0.0])
    legacy = np.asarray(x, np.float32)
    assert float(legacy[0]) > 0.4 and not strict_inside(p, legacy)
    xs = cex_point(p, x)
    assert xs.dtype == np.float32
    assert float(xs[0]) <= 0.4 and float(np.nextafter(xs[0], np.float32(np.inf))) > 0.4  # 안쪽으로 한 칸
    assert strict_inside(p, xs)
    far = cex_point(p, np.array([5.0, -5.0]))  # 멀리 밖이어도 상자 안 격자점으로(출력은 recheck가 다시 계산)
    assert strict_inside(p, far)


def test_strict_degenerate_coordinate(toy_problem):
    """lo = hi = 0.3: 어떤 float32도 실수로는 같을 수 없다(예외 좌표) → float32 동일 비교만 통과: float32(0.3)(round-to-nearest,
    2026 채점 코드의 비교와 같은 값). 이웃한 다른 float32(⌊0.3⌋₃₂ = 0.29999998)는 거부."""
    from nn_verifier.result import strict_exception_coords

    p = _with_box(toy_problem, [0.3, -0.1], [0.3, 0.1], "strict")
    assert strict_exception_coords(p.input_set) == 1
    xs = cex_point(p, np.array([0.0, 0.0]))
    assert xs[0] == np.float32(0.3) and strict_inside(p, xs)
    below = np.nextafter(np.float32(0.3), np.float32(0.0))
    assert float(below) < 0.3 < float(np.float32(0.3))
    assert not strict_inside(p, np.array([below, 0.0], np.float32))


def test_recheck_strict_vs_legacy(toy_problem):
    """toy: X_0 ∈ [0, 0.4]이면 X_0 ≥ 0.3에서 Y_0 = 0.6 − 2·X_0 ≤ 0(두 ReLU 활성). x = (0.4, 0)은 두 규칙 모두 반례지만
    strict는 float32 점 ⌊0.4⌋₃₂(상자 안)에서 출력을 계산하고, legacy는 float32(0.4)(상자 밖 6e-9)에서 계산한다."""
    x = np.array([0.4, 0.0])
    ok_l, k_l, y_l = recheck(_with_box(toy_problem, [0.0, -0.1], [0.4, 0.1]), x)
    ok_s, k_s, y_s = recheck(_with_box(toy_problem, [0.0, -0.1], [0.4, 0.1], "strict"), x)
    assert ok_l and ok_s and k_l == k_s == 0
    assert float(y_s[0]) > float(y_l[0])  # 안쪽 점이라 출력이 아주 조금 다르다


def test_recheck_strict_rejects_outside_only_violation(toy_problem):
    """위반이 상자 밖 float32 한 점에서만 성립하는 경우: X_0 ∈ [0, 0.4], 위반 Y_0 ≤ −0.2. 실수로는 Y_0 = 0.6 − 2·X_0 ≥ −0.2이고 등호는
    X_0 = 0.4에서만. onnxruntime(실측): float32(0.4) = 0.40000001(상자 밖) → Y_0 = −0.20000005(위반), ⌊0.4⌋₃₂ = 0.39999998 → −0.19999993.
    legacy는 밖의 점을 1e-6 허용오차로 받아 반례로 보고, strict는 안쪽 점에서 위반이 아니라 거부한다."""
    from nn_verifier.spec.types import Objective

    x = np.array([0.4, 0.0])
    objs = [Objective(np.array([[1.0]]), np.array([-0.2]))]
    pl = dataclasses.replace(_with_box(toy_problem, [0.0, -0.1], [0.4, 0.1]), objectives=objs)
    ps = dataclasses.replace(pl, cex_input="strict")
    ok_l, _, y_l = recheck(pl, x)
    ok_s, _, y_s = recheck(ps, x)
    assert ok_l and float(y_l[0]) <= -0.2
    assert not ok_s and float(y_s[0]) > -0.2


def test_recheck_strict_input(toy_problem):
    """HANDOFF-20 20-1의 시험 이름. strict recheck의 세 경우를 한곳에서 본다(toy: X_0 ≥ 0.3이면 Y_0 = 0.6 − 2·X_0 ≤ 0).
    (1) 경계에 붙은 반례: 상한 0.5는 float32로 표현된다 → 그 점이 그대로 통과(옮기지 않음).
    (2) 경계를 넘은 반례: 상한 0.4에서 float32(0.4)는 상자 밖 → 안쪽 float32로 옮긴 뒤 그 점의 출력으로 판정(여기서는 여전히 위반이라 통과).
        옮긴 점이 위반이 아니면 거부하는 쪽은 test_recheck_strict_rejects_outside_only_violation.
    (3) 예외 좌표: lo = hi = 0.3은 float32가 아니다 → float32(0.3)만 통과하고 예외 좌표 수는 1."""
    from nn_verifier.result import strict_exception_coords

    # (1) 경계에 붙음
    p1 = _with_box(toy_problem, [0.0, -0.1], [0.5, 0.1], "strict")
    x1 = np.array([0.5, 0.0])
    assert np.array_equal(cex_point(p1, x1), x1.astype(np.float32))
    ok, k, y = recheck(p1, x1)
    assert ok and k == 0 and float(y[0]) <= 0.0
    # (2) 경계를 넘음 — float32 반올림만으로 넘은 점과 멀리 넘은 점 모두 같은 안쪽 점으로
    p2 = _with_box(toy_problem, [0.0, -0.1], [0.4, 0.1], "strict")
    inner = cex_point(p2, np.array([0.4, 0.0]))
    assert float(inner[0]) <= 0.4 < float(np.float32(0.4))
    for x2 in (np.array([0.4, 0.0]), np.array([0.41, 0.0])):
        assert np.array_equal(cex_point(p2, x2), inner)
        ok, k, y = recheck(p2, x2)
        assert ok and k == 0 and float(y[0]) <= 0.0
    assert not strict_inside(p2, np.array([0.4, 0.0], np.float32))  # 옮기지 않은 float32(0.4)는 허용오차 0에서 상자 밖
    # (3) 예외 좌표
    p3 = _with_box(toy_problem, [0.3, -0.1], [0.3, 0.1], "strict")
    assert strict_exception_coords(p3.input_set) == 1
    ok, k, y = recheck(p3, np.array([0.3, 0.0]))
    assert ok and k == 0
    assert np.array_equal(cex_point(p3, np.array([0.3, 0.0])), np.array([0.3, 0.0], np.float32))
    assert not strict_inside(p3, np.array([np.nextafter(np.float32(0.3), np.float32(0.0)), 0.0], np.float32))


def _toy_vnnlib(path, lo0, hi0):
    path.write_text(
        "\n".join(
            [
                "(declare-const X_0 Real)",
                "(declare-const X_1 Real)",
                "(declare-const Y_0 Real)",
                f"(assert (>= X_0 {lo0}))",
                f"(assert (<= X_0 {hi0}))",
                "(assert (>= X_1 -0.1))",
                "(assert (<= X_1 0.1))",
                "(assert (<= Y_0 0))",
                "",
            ]
        ),
        encoding="utf-8",
    )
    return path


@pytest.mark.parametrize("mode", ["legacy", "strict"])
def test_run_instance_cex_input(toy_paths, tmp_path, mode):
    """run_instance(cex_input=): strict면 out.txt 반례 x가 원 상자 안(실수 비교, 허용오차 0)이고 scope.cex_input = "strict";
    legacy면 scope 키가 없다(종전 scope 그대로)."""
    from nn_verifier.run import run_instance
    from nn_verifier.result import Status

    vnn = _toy_vnnlib(tmp_path / "toy_hi04.vnnlib", "0.0", "0.4")
    out = tmp_path / f"out_{mode}.txt"
    combined, cases, _ = run_instance(toy_paths[0], vnn, attack="pgd", inter="ibp", timeout=30, cex_input=mode, vnncomp_out=out)
    assert combined.status == Status.FALSIFIED
    if mode == "legacy":
        assert "cex_input" not in cases[0].scope
        return
    assert cases[0].scope["cex_input"] == "strict"
    x = np.array([float(v) for v in combined.payload["counterexample"]["x"]])
    assert np.all(x >= np.array([0.0, -0.1])) and np.all(x <= np.array([0.4, 0.1]))
    assert np.all(x == x.astype(np.float32))  # 기록한 점 = onnxruntime에 넣은 float32 점
    text = out.read_text(encoding="utf-8")
    assert text.startswith("sat")
    import re

    xs = [float(v) for v in re.findall(r"\(X_\d+\s+([^\s)]+)\)", text)]
    assert len(xs) == 2 and np.array_equal(np.array(xs), x)


def test_run_instance_strict_records_exception_coords(toy_paths, tmp_path):
    """X_1 = 0.1 고정(float32로 표현 안 됨 → 예외 좌표 1개): strict 반례는 payload.cex_strict_exception_coords = 1을 남기고
    X_1 = float32(0.1)(float32 동일 비교 통과). legacy는 키가 없다."""
    from nn_verifier.result import Status
    from nn_verifier.run import run_instance

    vnn = tmp_path / "toy_x1_fixed.vnnlib"
    vnn.write_text(
        "\n".join(
            [
                "(declare-const X_0 Real)",
                "(declare-const X_1 Real)",
                "(declare-const Y_0 Real)",
                "(assert (>= X_0 0.0))",
                "(assert (<= X_0 0.4))",
                "(assert (>= X_1 0.1))",
                "(assert (<= X_1 0.1))",
                "(assert (<= Y_0 0))",
                "",
            ]
        ),
        encoding="utf-8",
    )
    _, cs, _ = run_instance(toy_paths[0], vnn, attack="pgd", inter="ibp", timeout=30, cex_input="strict")
    _, cl, _ = run_instance(toy_paths[0], vnn, attack="pgd", inter="ibp", timeout=30)
    assert cs[0].status == Status.FALSIFIED and cl[0].status == Status.FALSIFIED
    assert cs[0].payload["cex_strict_exception_coords"] == 1  # case별 Result payload(결합 Result에는 복사하지 않음)
    assert float(cs[0].payload["counterexample"]["x"][1]) == float(np.float32(0.1))
    assert "cex_strict_exception_coords" not in cl[0].payload


def test_verify_rejects_unknown_mode(toy_problem):
    from nn_verifier.bab.loop import verify

    with pytest.raises(ValueError, match="cex_input"):
        verify(toy_problem, cex_input="loose")
