"""순서 19-2a — 입력 분할 축 점수 옵션(InputBisect(score="coefg"), --input-axis; DECISIONS -199 A).

test_input_axis_width_default: 기본·score="width"의 choose_axis = axis_of(무작위 상자 200개).
test_input_axis_coefg_pick: 폭이 넓지만 계수 0인 축 vs 좁지만(가드 안) 계수가 큰 축 → 계수 축; L 결정 행(항별 max의 min 항 안 최대 행)과
  얇은 사본(br.row)도 같은 행을 읽는다.
test_input_axis_guard: 정규화 폭 < 최대/8인 축은 계수가 아무리 커도 고르지 않는다.
test_input_axis_fallbacks: br None·A None·모양 불일치·전부 0·NaN → width 규칙(axis_stats["fallback"]).
test_input_axis_children_cover: 두 점수 모두 두 자식 상자의 합집합 = 부모 상자, 다른 축은 같음(건전성은 축 선택과 무관).
test_input_axis_verify_same_verdict: 소형 망 verified·falsified 문제에서 coefg 판정 = width 판정(K = 1·K = 4), coefg는 scope·stats에 기록.
test_input_axis_run_instance_scope: run_instance 기본 scope에 input_axis 키 없음, coefg면 scope.input_axis; 활성 분할이면 *_ignored.
test_input_axis_option_defaults: VerifyOptions·CLI 기본 width, presets_to_opts는 coefg일 때만 키(CONFIG 열 불변).
순서 19-2d(-204) — 축 점수 "sum"(Σ_r |A_r,i| × 폭, 거르기 없음):
test_input_axis_sum_pick: 결정 행은 축 0·전 행 합은 축 1인 예(coefg 0, sum 1)·coefg 거르기에 걸리는 좁은 축도 sum은 고름·동점 → 작은 색인·axis_stats.
test_input_axis_sum_slim: slim_bound(abs_sum=True) 얇은 사본 = 전체 행 br와 같은 축(무작위 상자 50개); 기본 slim_bound는 A_abs_sum None → width 후퇴,
  A·row는 종전 그대로; coef_abs_sum = np.abs(A).sum(0).
test_input_axis_sum_fallbacks: br None·A None·모양 불일치·전부 0·NaN·inf·합 없는 얇은 사본·뿌리 폭 0 축만 계수 → width 규칙.
test_input_axis_sum_bound_batch: Crown bound_batch(rows="decisive", coef_sum=True)의 A_abs_sum = rows="all"의 coef_abs_sum(A)(비트 동일);
  coef_sum 기본이면 A_abs_sum None, 나머지(L·L_rows·A·row)는 같음.
test_input_axis_sum_verify_same_verdict: 소형 망 verified·falsified에서 sum 판정 = width 판정(K = 1·K = 4), scope·stats(sum·changed·fallback).
test_input_axis_sum_run_instance_scope: CLI --input-axis sum 파싱, run_instance scope.input_axis = sum, 활성 분할이면 *_ignored.
(test_input_axis_children_cover는 sum도 돈다.)
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from _nets import random_chain_net, save
from nn_verifier.abstraction.base import BoundResult, coef_abs_sum, decisive_row, slim_bound, stack_objectives
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import Budget, Domain, InputBisect, resolve_split, verify
from nn_verifier.bab.domain import DomainBatch
from nn_verifier.bab.split import COEFG_RATIO
from nn_verifier.model.graph import load_graph
from nn_verifier.options import VerifyOptions
from nn_verifier.prepare import prepare
from nn_verifier.result import Status
from nn_verifier.spec.types import Box, Objective, Problem

PREP = {"inter": "crown", "cone": True, "batch": 512, "inter_dtype": "float32", "inter_layers": None, "abstraction": "crown"}


def _prob(rows: int = 1, terms: int = 1):
    """stack_objectives만 읽는 가짜 problem(항 terms개, 항마다 rows행)."""
    return SimpleNamespace(objectives=[Objective(np.ones((rows, 1)), np.zeros(rows)) for _ in range(terms)])


def _br(A, L_rows=None, row=None):
    A = np.atleast_2d(np.asarray(A, dtype=np.float64))
    L_rows = np.full(A.shape[0], -1.0) if L_rows is None else np.asarray(L_rows, dtype=np.float64)
    return BoundResult(L=float(L_rows.max()), L_rows=L_rows, A=A, row=row)


def test_input_axis_width_default():
    rng = np.random.default_rng(1902)
    d, w, c = InputBisect(), InputBisect(score="width"), InputBisect(score="coefg")
    assert d.score == "width"
    for _ in range(200):
        n = int(rng.integers(1, 7))
        rlo = rng.uniform(-1, 1, n)
        rw = rng.uniform(0, 2, n) * (rng.random(n) > 0.2)  # 일부 축은 뿌리 폭 0
        root = Box(rlo, rlo + rw)
        lo = rlo + rng.uniform(0, 0.5, n) * rw
        box = Box(lo, lo + rng.uniform(0, 0.5, n) * rw)
        br = _br(rng.normal(size=(1, n)))
        ref = InputBisect.axis_of(box, root)
        assert d.choose_axis(box, root, br, _prob()) == ref and w.choose_axis(box, root, br, _prob()) == ref
        if ref is None:
            assert c.choose_axis(box, root, br, _prob()) is None
    assert d.axis_stats == {"coefg": 0, "changed": 0, "fallback": 0}  # width는 집계를 건드리지 않음
    with pytest.raises(ValueError):
        InputBisect(score="bogus")
    with pytest.raises(ValueError):
        resolve_split("input", 2, input_score="bogus")
    assert resolve_split("input", 2).score == "width" and resolve_split("input", 2, input_score="coefg").score == "coefg"
    assert type(resolve_split("activation", 2, input_score="coefg")).__name__ == "ActivationSplit"


def test_input_axis_coefg_pick():
    root = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    box = Box([0.0, 0.0, 0.0], [1.0, 0.5, 1.0])  # 정규화 폭 (1, 0.5, 1): width → 축 0
    sp = InputBisect(score="coefg")
    assert InputBisect.axis_of(box, root) == 0
    assert sp.choose_axis(box, root, _br([[0.0, 5.0, 0.1]]), _prob()) == 1  # 점수 (0, 2.5, 0.1)
    assert sp.axis_stats == {"coefg": 1, "changed": 1, "fallback": 0}
    assert sp.choose_axis(box, root, _br([[-3.0, 1.0, 3.0]]), _prob()) == 0  # |A| 동점(축 0·2) → 작은 색인
    # L 결정 행: 항 0 = 행 0·1(max −1), 항 1 = 행 2(max 2) → 항 0, 그 안의 최대 행 0
    A = [[0.0, 5.0, 0.0], [9.0, 0.0, 0.0], [0.0, 0.0, 9.0]]
    prob = SimpleNamespace(objectives=[Objective(np.ones((2, 1)), np.zeros(2)), Objective(np.ones((1, 1)), np.zeros(1))])
    assert sp.choose_axis(box, root, _br(A, [-1.0, -3.0, 2.0]), prob) == 1
    assert sp.choose_axis(box, root, _br([A[0]], [-1.0, -3.0, 2.0], row=0), prob) == 1  # 얇은 사본(slim_bound)
    with pytest.raises(RuntimeError):  # 얇은 사본의 행이 결정 행과 다르면 버그(scores와 같은 규약)
        sp.choose_axis(box, root, _br([A[1]], [-1.0, -3.0, 2.0], row=1), prob)


def test_input_axis_guard():
    root = Box([0.0, 0.0], [1.0, 1.0])
    sp = InputBisect(score="coefg")
    narrow = 1.0 / COEFG_RATIO
    box = Box([0.0, 0.0], [1.0, narrow * 0.99])  # 축 1 정규화 폭 < 최대/8 → 후보 아님
    assert sp.choose_axis(box, root, _br([[1e-3, 1e9]]), _prob()) == 0
    assert sp.axis_stats["coefg"] == 1 and sp.axis_stats["fallback"] == 0
    box2 = Box([0.0, 0.0], [1.0, narrow])  # 경계(= 최대/8)는 후보
    assert sp.choose_axis(box2, root, _br([[1e-3, 1e9]]), _prob()) == 1
    assert sp.choose_axis(box, root, _br([[0.0, 1e9]]), _prob()) == 0  # 후보 점수 전부 0 → width 후퇴
    assert sp.axis_stats["fallback"] == 1


def test_input_axis_fallbacks():
    root = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    box = Box([0.0, 0.0, 0.0], [0.5, 1.0, 0.75])  # width → 축 1
    sp = InputBisect(score="coefg")
    cases = [
        None,
        BoundResult(L=-1.0, L_rows=np.array([-1.0]), A=None),
        BoundResult(L=-1.0, L_rows=None, A=np.ones((1, 3))),
        _br([[1.0, 2.0]]),  # 입력 차원 불일치
        _br([[0.0, 0.0, 0.0]]),
        _br([[np.nan, 1.0, 1.0]]),
        _br([[1.0, np.inf, 1.0]]),
        _br([[1.0, 1.0, 1.0], [2.0, 2.0, 2.0]]),  # 행 수 ≠ 목적 행 수
    ]
    for br in cases:
        assert sp.choose_axis(box, root, br, _prob()) == 1
    assert sp.choose_axis(box, root, _br([[1.0, 1.0, 9.0]]), None) == 1  # problem 없음
    assert sp.axis_stats == {"coefg": 0, "changed": 0, "fallback": len(cases) + 1}


def _covers(kids: list[Domain], parent: Box) -> int:
    assert len(kids) == 2
    a, b = kids[0].box, kids[1].box
    diff = np.flatnonzero((a.lo != b.lo) | (a.hi != b.hi))
    assert diff.size == 1
    ax = int(diff[0])
    assert a.lo[ax] == parent.lo[ax] and b.hi[ax] == parent.hi[ax] and a.hi[ax] == b.lo[ax]
    others = [i for i in range(parent.lo.size) if i != ax]
    for k in kids:
        assert np.array_equal(k.box.lo[others], parent.lo[others]) and np.array_equal(k.box.hi[others], parent.hi[others])
        assert k.input_splits[-1][0] == ax
    return ax


def _chain_problem(tmp_path, seed: int, n_in: int, name: str, margin: float):
    """입력 n_in 사슬 망 + 한 행 목적 m = c·y − d. margin > 0: d = 격자 최소 − margin·(격자 범위) → 참 명제(격자 간격보다 큰 여유);
    margin ≤ 0: d = 격자 중앙값 → 위반점 있음."""
    rng = np.random.default_rng(seed)
    while True:
        model, layers, n_out = random_chain_net(rng)
        if layers[0][0].shape[1] == n_in:
            break
    g = load_graph(save(model, tmp_path / f"{name}.onnx"))
    box = Box(np.full(n_in, -0.5), np.full(n_in, 0.5))
    C = rng.normal(size=(1, n_out))
    axes = [np.linspace(box.lo[i], box.hi[i], 31) for i in range(n_in)]  # 꼭짓점 포함 격자(균등 표본은 꼭짓점 최소를 놓친다)
    xs = np.stack(np.meshgrid(*axes), -1).reshape(-1, n_in)
    v = (g.forward(xs) @ C.T).ravel()
    d = float(v.min()) - margin * float(v.max() - v.min()) if margin > 0 else float(np.median(v))
    return Problem(g, box, [Objective(C, [d])], name)


def test_input_axis_children_cover(tmp_path):
    for seed in (3, 4, 5):
        problem, inter = prepare(_chain_problem(tmp_path, seed, 3, f"c{seed}", 0.1), "crown", inter="crown")
        env = CrownAbstraction()
        root = Domain(problem.input_set, [])
        br = env.bound(problem, root, inter)
        for score in ("width", "coefg", "sum"):
            sp = InputBisect(score=score, prepare_kw=PREP)
            kids = sp.children(root, br, problem, inter)
            ax = _covers(kids, problem.input_set)
            assert ax == sp.choose_axis(root.box, problem.input_set, br, problem)
            kb = env.bound(problem, kids[0], inter)
            _covers(sp.children(kids[0], kb, problem, inter), kids[0].box)


def _run(problem, axis, k=1):
    return verify(
        problem,
        split="input",
        abstraction=CrownAbstraction(beta_iters=5),
        attack=None,
        inter="crown",
        budget=Budget(60, 20000),
        batch_k=k,
        input_axis=axis,
    )


def test_input_axis_verify_same_verdict(tmp_path):
    pv = _chain_problem(tmp_path, 11, 3, "v", 0.01)  # 참(격자 범위의 1 % 여유) — 입력 분할로 증명
    pf = _chain_problem(tmp_path, 12, 3, "f", -1.0)  # d = 표본 m 중앙값 → 위반점 있음
    for k in (1, 4):
        rw, rc = _run(pv, "width", k), _run(pv, "coefg", k)
        assert rw.status is Status.VERIFIED and rc.status is Status.VERIFIED, (rw.reason, rc.reason)
        fw, fc = _run(pf, "width", k), _run(pf, "coefg", k)
        assert fw.status is Status.FALSIFIED and fc.status is Status.FALSIFIED, (fw.reason, fc.reason)
        assert "input_axis" not in rw.scope and "input_axis_ignored" not in rw.scope and "axis" not in rw.payload["stats"]["split"]
        assert rc.scope["input_axis"] == "coefg"
        ax = rc.payload["stats"]["split"]["axis"]
        assert 2 * (ax["coefg"] + ax["fallback"]) == rc.payload["stats"]["split"]["input_splits"]  # 부모마다 한 번(큐가 빈 verified)
        assert ax["coefg"] > 0  # crown 경로에서는 A가 있어 계수 규칙이 실제로 쓰인다
        print(
            f"\nK={k} verified domains width {rw.payload['stats']['domains']} coefg {rc.payload['stats']['domains']} axis {ax}; "
            f"falsified reasons {fw.reason}/{fc.reason}"
        )
        rest = {kk: v for kk, v in rc.scope.items() if kk not in ("input_axis", "timeout_s")}
        assert rest == {kk: v for kk, v in rw.scope.items() if kk != "timeout_s"}  # coefg는 scope에 키 하나만 더함


def test_input_axis_run_instance_scope(toy_paths):
    from nn_verifier.run import run_instance

    base = dict(attack="none", timeout=30, split="input")
    r0, _, _ = run_instance(toy_paths[0], toy_paths[1], **base)
    r1, _, _ = run_instance(toy_paths[0], toy_paths[1], input_axis="coefg", **base)
    r2, _, _ = run_instance(toy_paths[0], toy_paths[1], **dict(base, split="activation"), input_axis="coefg")
    assert r0.status is r1.status is r2.status is Status.VERIFIED
    assert "input_axis" not in r0.scope and "input_axis_ignored" not in r0.scope
    assert r1.scope["input_axis"] == "coefg" and "input_axis_ignored" not in r1.scope
    assert r2.scope["input_axis_ignored"] == "coefg" and "input_axis" not in r2.scope


def test_input_axis_option_defaults():
    from nn_verifier.io.vnncomp import presets_to_opts
    from nn_verifier.run import build_parser

    assert VerifyOptions().bab.input_axis == "width" and VerifyOptions.from_kwargs().to_verify_kwargs()["input_axis"] == "width"
    assert build_parser().get_default("input_axis") == "width"
    assert build_parser().parse_args(["a", "b", "--input-axis", "coefg"]).input_axis == "coefg"
    assert "input_axis" not in presets_to_opts("default")  # 기본 프리셋은 키 없음(CONFIG 열 불변)
    assert presets_to_opts("acasxu_2023")["input_axis"] == "coefg"  # DECISIONS -205(#19-G5: coefg arm 잃은 판정 0)
    assert presets_to_opts("acasxu_2023_vnncomp")["input_axis"] == "coefg"  # 쌍둥이도 같게(DECISIONS -208 (1))
    iso, dft = presets_to_opts("isomorphic_acasxu_2026"), presets_to_opts("default")  # -208 (2): default + --input-axis sum(#19-2d)
    assert iso == {**dft, "input_axis": "sum"}
    assert presets_to_opts("acasxu_2023", extra_args=["--input-axis", "coefg"])["input_axis"] == "coefg"


# 19-2d: 결정 행만 보면 축 0, 전 행 합으로는 축 1 — 두 규칙이 갈리는 예; 거르기 없음·동점·집계.
def test_input_axis_sum_pick():
    root = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    box = Box([0.0, 0.0, 0.0], [1.0, 0.5, 1.0])  # 정규화 폭 (1, 0.5, 1): width → 축 0
    # 항 0 = 행 0·1(max −1), 항 1 = 행 2(max 2) → 결정 행 0: |A_0|×폭 = (5, 0, 0) → coefg 축 0
    # 전 행 합 |A| = (5, 18, 0) × 폭 → (5, 9, 0) → sum 축 1
    A = [[5.0, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 9.0, 0.0]]
    prob = SimpleNamespace(objectives=[Objective(np.ones((2, 1)), np.zeros(2)), Objective(np.ones((1, 1)), np.zeros(1))])
    br = _br(A, [-1.0, -3.0, 2.0])
    c, s = InputBisect(score="coefg"), InputBisect(score="sum")
    assert s.axis_stats == {"sum": 0, "changed": 0, "fallback": 0}
    assert c.choose_axis(box, root, br, prob) == 0
    assert s.choose_axis(box, root, br, prob) == 1
    assert s.axis_stats == {"sum": 1, "changed": 1, "fallback": 0}
    # coefg 거르기(정규화 폭 < 최대/8)에 걸리는 좁은 축 — test_input_axis_guard와 같은 상자·계수
    root2 = Box([0.0, 0.0], [1.0, 1.0])
    box2 = Box([0.0, 0.0], [1.0, (1.0 / COEFG_RATIO) * 0.99])
    assert InputBisect(score="coefg").choose_axis(box2, root2, _br([[1e-3, 1e9]]), _prob()) == 0
    assert s.choose_axis(box2, root2, _br([[1e-3, 1e9]]), _prob()) == 1  # sum은 거르지 않음
    assert s.axis_stats == {"sum": 2, "changed": 2, "fallback": 0}
    # 동점: 폭 (0.5, 1, 0.5)(width → 축 1), 합 (2, 0.5, 2) → 점수 (1, 0.5, 1) → 작은 색인 0
    box3 = Box([0.0, 0.0, 0.0], [0.5, 1.0, 0.5])
    assert InputBisect.axis_of(box3, root) == 1
    assert s.choose_axis(box3, root, _br([[1.0, 0.5, -1.0], [-1.0, 0.0, 1.0]]), _prob(rows=2)) == 0
    assert s.axis_stats == {"sum": 3, "changed": 3, "fallback": 0}
    # width 규칙과 같은 축이면 changed는 그대로
    assert s.choose_axis(box3, root, _br([[0.0, 1.0, 0.0]]), _prob()) == 1
    assert s.axis_stats == {"sum": 4, "changed": 3, "fallback": 0}
    assert InputBisect(score="width").axis_stats == InputBisect(score="coefg").axis_stats == {"coefg": 0, "changed": 0, "fallback": 0}


# 19-2d: 얇은 사본(slim_bound abs_sum=True)도 전체 행 br와 같은 축; 기본 slim_bound는 종전 그대로(합 없음 → width 후퇴).
def test_input_axis_sum_slim():
    rng = np.random.default_rng(19204)
    n, R = 4, 3
    prob = _prob(rows=R)
    term = stack_objectives(prob)[2]
    full_sp, slim_sp = InputBisect(score="sum"), InputBisect(score="sum")
    root = Box(np.full(n, -1.0), np.full(n, 1.0))
    for _ in range(50):
        A = rng.normal(size=(R, n))
        br = _br(A, rng.normal(size=R))
        row = decisive_row(br.L_rows, term)
        sl = slim_bound(br, row, abs_sum=True)
        assert sl.row == row and sl.A.shape == (1, n) and np.array_equal(sl.A, br.A[row : row + 1])
        assert np.array_equal(sl.A_abs_sum, coef_abs_sum(br.A)) and br.A_abs_sum is None  # 원본은 그대로
        assert np.array_equal(coef_abs_sum(A), np.abs(A).sum(0))
        lo = rng.uniform(-1, 0.5, n)
        box = Box(lo, np.minimum(lo + rng.uniform(0.01, 1.0, n), 1.0))
        assert full_sp.choose_axis(box, root, br, prob) == slim_sp.choose_axis(box, root, sl, prob)
    assert full_sp.axis_stats == slim_sp.axis_stats and full_sp.axis_stats["fallback"] == 0 and full_sp.axis_stats["sum"] == 50
    # slim_bound 기본(abs_sum=False): 종전과 같은 A (1, n)·row 정수, 합 없음 → sum은 width로 후퇴
    br = _br([[1.0, 0.0, 0.0, 9.0], [0.0, 2.0, 0.0, 0.0], [0.0, 0.0, 3.0, 0.0]], [-1.0, -2.0, -3.0])
    row = decisive_row(br.L_rows, term)
    sl0 = slim_bound(br, row)
    assert sl0.A_abs_sum is None and isinstance(sl0.row, int) and sl0.row == 0
    assert sl0.A.shape == (1, n) and np.array_equal(sl0.A, br.A[0:1])
    box = Box(np.full(n, -1.0), np.array([1.0, 1.0, 1.0, 0.0]))  # width → 축 0, 합 → 축 3(점수 9)
    sp = InputBisect(score="sum")
    assert sp.choose_axis(box, root, sl0, prob) == InputBisect.axis_of(box, root) == 0
    assert sp.axis_stats == {"sum": 0, "changed": 0, "fallback": 1}
    assert sp.choose_axis(box, root, slim_bound(br, row, abs_sum=True), prob) == 3
    assert sp.axis_stats == {"sum": 1, "changed": 1, "fallback": 1}
    assert slim_bound(br, row, keep_full=True, abs_sum=True) is br  # keep_full이면 객체 그대로


# 19-2d: 합을 못 구하거나 점수가 모두 0·비유한이면 width 규칙(axis_stats["fallback"]).
def test_input_axis_sum_fallbacks():
    root = Box([0.0, 0.0, 0.0], [1.0, 1.0, 1.0])
    box = Box([0.0, 0.0, 0.0], [0.5, 1.0, 0.75])  # width → 축 1
    sp = InputBisect(score="sum")
    cases = [
        None,
        BoundResult(L=-1.0, L_rows=np.array([-1.0]), A=None),
        _br([[1.0, 2.0]]),  # 입력 차원 불일치
        _br([[0.0, 0.0, 0.0]]),
        _br([[np.nan, 1.0, 1.0]]),
        _br([[1.0, np.inf, 1.0]]),
        _br([[9.0, 0.0, 9.0]], row=0),  # 얇은 사본인데 합 없음 — 결정 행 하나로 대신하지 않음
        BoundResult(L=-1.0, L_rows=np.array([-1.0]), A=None, A_abs_sum=np.array([1.0, 9.0])),  # 합 모양 불일치
        BoundResult(L=-1.0, L_rows=np.array([-1.0]), A=None, A_abs_sum=np.array([np.nan, 1.0, 1.0])),
    ]
    for br in cases:
        assert sp.choose_axis(box, root, br, _prob()) == 1
    assert sp.axis_stats == {"sum": 0, "changed": 0, "fallback": len(cases)}
    # 뿌리 폭 0 축(축 2)만 계수가 크면 점수 전부 0 → width
    root0 = Box([0.0, 0.0, 0.0], [1.0, 1.0, 0.0])
    box0 = Box([0.0, 0.0, 0.0], [0.5, 1.0, 0.0])
    assert sp.choose_axis(box0, root0, _br([[0.0, 0.0, 9.0]]), _prob()) == 1
    assert sp.axis_stats["fallback"] == len(cases) + 1
    # 대비: 합만 있으면(얇은 사본·A 없음·problem 없음) 계수 규칙
    br_sum = BoundResult(L=-1.0, L_rows=None, A=None, A_abs_sum=np.array([9.0, 0.0, 0.0]), row=0)
    assert sp.choose_axis(box, root, br_sum, None) == 0
    assert sp.axis_stats == {"sum": 1, "changed": 1, "fallback": len(cases) + 1}


# 19-2d: Crown bound_batch(rows="decisive", coef_sum=True)의 합 = rows="all" A의 합(비트), coef_sum 끄면 종전 그대로.
def test_input_axis_sum_bound_batch(tmp_path):
    from test_batch_equivalence import _domains, _problem

    rng = np.random.default_rng(192040)
    n_multi = 0
    for i in range(4):
        problem, inter = _problem(rng, tmp_path, i)
        n_multi += stack_objectives(problem)[0].shape[0] > 1
        env = CrownAbstraction(alpha_iters=3, beta_iters=3)
        root = env.bound(problem, None, inter)
        doms = [None] + _domains(rng, problem, inter, root, n=3)
        full = env.bound_batch(problem, DomainBatch(doms), inter, rows="all")
        dec_s = env.bound_batch(problem, DomainBatch(doms), inter, rows="decisive", coef_sum=True)
        dec_0 = env.bound_batch(problem, DomainBatch(doms), inter, rows="decisive")
        assert len(full) == len(dec_s) == len(dec_0) == 4
        for f, a, b in zip(full, dec_s, dec_0):
            assert f.A_abs_sum is None and b.A_abs_sum is None
            assert a.A_abs_sum.shape == (f.A.shape[1],) and a.A_abs_sum.dtype == np.float64
            assert np.array_equal(a.A_abs_sum, coef_abs_sum(f.A))
            assert a.L == b.L and np.array_equal(a.L_rows, b.L_rows) and np.array_equal(a.A, b.A) and a.row == b.row
    assert n_multi > 0  # 목적 행이 여러 개인 경우가 실제로 있었음(합 ≠ 한 행)
    assert CrownAbstraction.supports_coef_sum is True


# 19-2d: 소형 망 verified·falsified에서 sum 판정 = width 판정(K = 1·K = 4), scope·stats 기록.
def test_input_axis_sum_verify_same_verdict(tmp_path):
    pv = _chain_problem(tmp_path, 11, 3, "v", 0.01)
    pf = _chain_problem(tmp_path, 12, 3, "f", -1.0)
    for k in (1, 4):
        rw, rs = _run(pv, "width", k), _run(pv, "sum", k)
        assert rw.status is Status.VERIFIED and rs.status is Status.VERIFIED, (rw.reason, rs.reason)
        fw, fs = _run(pf, "width", k), _run(pf, "sum", k)
        assert fw.status is Status.FALSIFIED and fs.status is Status.FALSIFIED, (fw.reason, fs.reason)
        assert rs.scope["input_axis"] == "sum" and "input_axis_ignored" not in rs.scope
        ax = rs.payload["stats"]["split"]["axis"]
        assert set(ax) == {"sum", "changed", "fallback"}
        assert ax["sum"] + ax["fallback"] > 0
        assert 2 * (ax["sum"] + ax["fallback"]) == rs.payload["stats"]["split"]["input_splits"]  # 부모마다 한 번(큐가 빈 verified)
        assert ax["sum"] > 0  # crown 경로에서는 합이 있어 계수 규칙이 실제로 쓰인다
        assert set(fs.payload["stats"]["split"]["axis"]) == {"sum", "changed", "fallback"}
        print(f"\nK={k} verified domains width {rw.payload['stats']['domains']} sum {rs.payload['stats']['domains']} axis {ax}")
        rest = {kk: v for kk, v in rs.scope.items() if kk not in ("input_axis", "timeout_s")}
        assert rest == {kk: v for kk, v in rw.scope.items() if kk != "timeout_s"}


# 19-2d: CLI --input-axis sum 파싱, run_instance scope(입력 분할 = input_axis, 활성 분할 = input_axis_ignored).
def test_input_axis_sum_run_instance_scope(toy_paths):
    from nn_verifier.io.vnncomp import presets_to_opts
    from nn_verifier.run import build_parser, run_instance

    assert build_parser().parse_args(["a", "b", "--input-axis", "sum"]).input_axis == "sum"
    assert presets_to_opts("acasxu_2023", extra_args=["--input-axis", "sum"])["input_axis"] == "sum"
    assert resolve_split("input", 2, input_score="sum").score == "sum"
    base = dict(attack="none", timeout=30, split="input")
    r1, _, _ = run_instance(toy_paths[0], toy_paths[1], input_axis="sum", **base)
    r2, _, _ = run_instance(toy_paths[0], toy_paths[1], **dict(base, split="activation"), input_axis="sum")
    assert r1.status is r2.status is Status.VERIFIED
    assert r1.scope["input_axis"] == "sum" and "input_axis_ignored" not in r1.scope
    assert r2.scope["input_axis_ignored"] == "sum" and "input_axis" not in r2.scope
