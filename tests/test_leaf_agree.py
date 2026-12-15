"""순서 9d(HANDOFF-07 §6.2, 리포트 B.5) — test_leaf_agree: 무작위 소형 ReLU 사슬 망(은닉 2~3층 × 4~8 뉴런) × 상자 24개에서
Z3 판정 = MILP(HiGHS) 판정 = BaB 완전 실행(잎 없음, 공격 없음, 입력 분할, 큰 예산) 판정, 그리고 정확 L 대조
(뿌리 조각 구간의 불안정 ReLU 2~10개인 경우만 — Z3 호출 시간이 불안정 수에 따라 급증해서; 13~20개는 실측 수~수십 초):
L_crown ≤ L_z3opt(정확 min m) ≈ t*_milp(최적값) ≤ 격자 최소 m, dual bound ≤ t*. 목적 행 d는 반은 표본점 하나가 위반하도록(sat 쪽),
반은 표본 최소보다 아래(unsat 쪽)로 잡는다. |min m| ≤ 1e-4인 경우는 판정 비교에서 빼고 수만 센다(경계 — 허용오차 영역).
test_leaf_toy_root: toy(사양 예 1)에서 leaf=Z3Leaf()이면 뿌리에서 잎 한 번으로 VERIFIED(root_leaf), 정확 L = 0.10(float32 b = 0.2f라
실측 0.0999999940…), MILP도 같은 L."""

from __future__ import annotations

import time

import numpy as np
import pytest

from _nets import random_chain_net, save
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import Budget, Domain, verify
from nn_verifier.leaf import MilpLeaf, Z3Leaf
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.result import Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem

N_CASES = 24
MAX_UNSTABLE = 10  # 뿌리 불안정 수 상한(Z3 시간: 실측 13~20개에서 호출당 수~수십 초, 2~10개는 1 s 안팎)
GRID = {2: 201, 3: 41, 4: 17}  # 입력 차원별 격자 점 수/축(꼭짓점 포함)
EDGE = 1e-4  # |min m| ≤ EDGE면 판정 비교 제외(경계)


def _grid(box: Box) -> np.ndarray:
    k = GRID[box.lo.size]
    axes = [np.linspace(box.lo[i], box.hi[i], k) for i in range(box.lo.size)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, box.lo.size)


def _cases(tmp_path):
    rng = np.random.default_rng(202610019)
    out = []
    while len(out) < N_CASES:
        model, layers, n_out = random_chain_net(rng)
        if min(W.shape[0] for W, _ in layers[:-1]) < 4:  # 은닉 4~8 뉴런
            continue
        i = len(out)
        g = load_graph(save(model, tmp_path / f"a{i}.onnx"))
        n_in = layers[0][0].shape[1]
        c, eps = rng.uniform(-1, 1, n_in), float(rng.choice([0.3, 0.8]))
        box = Box(c - eps, c + eps)
        rows = int(rng.integers(1, 3))
        C = rng.normal(size=(rows, n_out))
        xs = _grid(box)
        v = g.forward(xs).astype(np.float64) @ C.T  # (N, rows) — Cᵢ·y
        span = v.max(0) - v.min(0) + 1e-9
        if i % 2 == 0:  # sat 쪽: 표본점 하나에서 모든 행 < 0
            d = v[int(rng.integers(len(xs)))] + 0.02 * span
        else:  # unsat 쪽: 표본 최소보다 아래
            d = v.min(0) - 0.05 * span
        problem = Problem(g, box, [Objective(C, d)], f"a{i}")
        pp, inter = prepare(problem, CrownAbstraction(), None)
        probe = Z3Leaf(max_unstable=MAX_UNSTABLE)
        probe.bind(pp, inter)
        if not probe.applicable(Domain(pp.input_set, [], depth=0, id=0), None) or probe.last_unstable < 2:
            continue  # Z3 시간 때문에 뿌리 불안정 2~10개만(모듈 설명)
        out.append((problem, xs, pp, inter))
    return out


def test_leaf_agree(tmp_path):
    n_cmp, n_edge, n_sat, n_unsat, z3_x_ok, z3_x_all = 0, 0, 0, 0, 0, 0
    t_z3, t_milp, t_bab, worst_unst = [], [], [], 0
    for problem, xs, pp, inter in _cases(tmp_path):
        root = Domain(pp.input_set, [], depth=0, id=0)
        L_crown = CrownAbstraction().bound(pp, root, inter).L
        z, zo, mi = Z3Leaf(max_unstable=1000), Z3Leaf(max_unstable=1000, optimize=True), MilpLeaf("highs", max_unstable=1000)
        for lf in (z, zo, mi):
            lf.bind(pp, inter)
            assert lf.applicable(root, None)
        worst_unst = max(worst_unst, z.last_unstable)
        t = time.perf_counter()
        rz = z.bound(pp, root, inter)
        t_z3.append(time.perf_counter() - t)
        ro = zo.bound(pp, root, inter)
        t = time.perf_counter()
        rm = mi.bound(pp, root, inter)
        t_milp.append(time.perf_counter() - t)
        assert rz is not None and ro is not None and rm is not None, problem.id  # 시간 상한 없음 → 늘 판정
        assert rz.exact and ro.exact and rm.exact
        dec_z = "sat" if rz.x_star is not None else "unsat"
        assert (rz.L == np.inf) == (dec_z == "unsat")
        L_opt = ro.L  # 정확 min m(아래로 반올림)
        assert dec_z == ("sat" if L_opt <= 0 else "unsat"), (problem.id, dec_z, L_opt)
        if rz.x_star is not None:
            z3_x_all += 1
            assert problem.input_set.contains(rz.x_star)
            z3_x_ok += bool(recheck(problem, rz.x_star)[0])
        # MILP 최적값·dual bound vs 정확 L·격자·CROWN
        t_star, dual = mi.last["t_star"], mi.last["dual"]
        grid_min = float(problem.objectives[0].value(problem.graph.forward(xs)).min())
        tol = 1e-5 * (1 + abs(L_opt))
        assert abs(t_star - L_opt) <= tol, (problem.id, t_star, L_opt)
        assert dual <= t_star + 1e-9 and dual >= L_opt - 1e-4 * (1 + abs(L_opt)), (problem.id, dual, t_star, L_opt)
        assert L_crown <= L_opt + 1e-6 * (1 + abs(L_opt)), (problem.id, L_crown, L_opt)
        assert L_opt <= grid_min + 1e-5 * (1 + abs(grid_min)), (problem.id, L_opt, grid_min)
        dec_m = "sat" if rm.x_star is not None else ("unsat" if rm.L > mi.leaf_eps else None)
        # BaB 완전 실행(잎 없음): 입력 분할(입력 2~4차원), 공격 없음
        t = time.perf_counter()
        rb = verify(problem, split="input", abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=Budget(30, 50000))
        t_bab.append(time.perf_counter() - t)
        dec_b = {Status.VERIFIED: "unsat", Status.FALSIFIED: "sat"}.get(rb.status)
        assert not (dec_b == "unsat" and L_opt <= 0), (problem.id, "wrong certificate", L_opt)  # 잘못된 인증 0(절대)
        if abs(L_opt) <= EDGE:
            n_edge += 1
            continue
        assert dec_m == dec_z, (problem.id, dec_m, dec_z, t_star, dual)
        assert dec_b == dec_z, (problem.id, rb.status, rb.reason, dec_z, L_opt)
        n_cmp += 1
        n_sat += dec_z == "sat"
        n_unsat += dec_z == "unsat"
    print(
        f"\ncompared {n_cmp} (sat {n_sat}, unsat {n_unsat}), edge {n_edge}; z3 x_star recheck pass {z3_x_ok}/{z3_x_all}; "
        f"max unstable {worst_unst}; z3 check median {np.median(t_z3) * 1e3:.1f} ms max {max(t_z3) * 1e3:.1f} ms; "
        f"milp median {np.median(t_milp) * 1e3:.1f} ms max {max(t_milp) * 1e3:.1f} ms; bab median {np.median(t_bab):.2f} s "
        f"max {max(t_bab):.2f} s"
    )
    assert n_cmp >= 20 and n_sat >= 5 and n_unsat >= 5


def test_leaf_toy_root(toy_problem):
    """사양 예 1: 같은 뿌리에서 leaf=Z3Leaf()이면 잎 한 번으로 끝난다 — 뿌리 CROWN L = −0.05 ≤ 0이라 훅이 뿌리에서 불린다(9d 뿌리 훅).
    정확 L(기대 0.10): 실측은 float32 가중치(b = 0.2f) 위의 정확값 1 − 2·0.25 − 2·0.2f = 0.09999999403953552."""
    r0 = verify(toy_problem, abstraction=CrownAbstraction(beta_iters=20), attack=None, budget=Budget(30, 1000))
    assert r0.status is Status.VERIFIED and r0.reason == "bab_exhausted" and len(r0.payload["tree"]) == 5  # 잎 없음: 조각 5(예 1)
    assert "leaf" not in r0.payload["stats"] and "leaf" not in r0.scope
    assert r0.payload["bound"]["L_root"] == pytest.approx(-0.05, abs=1e-6)
    for lf in (Z3Leaf(), MilpLeaf()):
        r = verify(toy_problem, abstraction=CrownAbstraction(beta_iters=20), leaf=lf, attack=None, budget=Budget(30, 1000))
        st = r.payload["stats"]["leaf"]
        assert r.status is Status.VERIFIED and r.reason == "root_leaf", (lf.name, r.status, r.reason)
        assert (st["calls"], st["applicable"], st["proved"], st["unstable_hist"]) == (1, 1, 1, {"1-5": 1})
        assert st["unstable_hist_proved"] == {"1-5": 1}  # F13(-89 (b)): 증명 조각 기준 분포 — 뿌리 1개(불안정 2)
        assert [n["status"] for n in r.payload["tree"]] == ["leaf_proved"]
        assert r.payload["tree"][0]["leaf_L"] == (np.inf if lf.name == "z3" else pytest.approx(0.10, abs=1e-6))  # 증명 표시값
        assert r.scope["leaf"]["name"] == lf.name and f"leaf {lf.name}" in r.scope["arithmetic"]
    pp, inter = prepare(toy_problem, CrownAbstraction(), None)
    root = Domain(pp.input_set, [], depth=0, id=0)
    for lf in (Z3Leaf(optimize=True), MilpLeaf()):
        lf.bind(pp, inter)
        assert lf.applicable(root, None) and lf.last_unstable == 2
        br = lf.bound(pp, root, inter)
        print(f"\n{lf.name}: L = {br.L!r} exact={br.exact}")
        assert br.exact and br.x_star is None and br.L == pytest.approx(0.10, abs=1e-6)
    br = Z3Leaf().bound(pp, root, inter)  # 기본(위반 가능성만): unsat → L = +inf
    assert br.exact and br.L == np.inf
