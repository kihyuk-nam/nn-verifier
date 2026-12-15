"""순서 10-1 — 자료 배치(DomainBatch · bound_batch) 등가성(HANDOFF-10 §2.2, 사양 docs/spec/batching-10-1-spec.md §5).

test_batch_equivalence: 무작위 소형 ReLU 망 20개(입력 2~6, 은닉층 2~3, 폭 4~8) × 조각 8개(활성 분할 1~3개 · 입력 분할 1~2개 섞음;
  입력 분할 조각은 prepare를 다시 돌린 자기 Inter — InputBisect.children 꼴)에서 K = 8 bound_batch vs 조각별 bound의 L_rows·L 상대차.
  (a) α/β 끔, (b) α 20·β 20, (c) α 20·β 20·alpha_child_iters 3(조각별 반복 수가 달라 고정·복원 경로를 지남 — 사양 §4.3).
test_batch_k1_identical_bound: bound(= K = 1 포장)와 bound_batch(DomainBatch([d]))[0]가 비트 동일.
test_batch_beta_offsets: 분할이 서로 다른 층·뉴런에 있는 조각 3개 배치에서 β 주입 색인이 조각별로 분리되는지.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import torch
from onnx import helper

from _nets import make_model, save
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab.domain import Domain, DomainBatch, Split
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem

torch.set_num_threads(2)

TOL = 1e-12  # 사양 §5·H10-2: float64 L_rows 상대차


def _chain(rng: np.random.Generator):
    """입력 2~6, 은닉층 2~3, 폭 4~8의 Gemm-Relu 사슬. 반환 (모델, 출력 차원)."""
    n_in, n_layers, n_out = int(rng.integers(2, 7)), int(rng.integers(2, 4)), int(rng.integers(1, 4))
    dims = [n_in] + [int(rng.integers(4, 9)) for _ in range(n_layers)] + [n_out]
    nodes, inits, prev = [], {}, "x"
    for i in range(len(dims) - 1):
        inits[f"W{i}"] = rng.normal(0, 1, (dims[i + 1], dims[i])).astype(np.float32)
        inits[f"b{i}"] = rng.normal(0, 0.5, dims[i + 1]).astype(np.float32)
        last = i == len(dims) - 2
        z = "y" if last else f"z{i}"
        nodes.append(helper.make_node("Gemm", [prev, f"W{i}", f"b{i}"], [z], transB=1))
        if not last:
            nodes.append(helper.make_node("Relu", [z], [f"h{i}"]))
            prev = f"h{i}"
    return make_model(nodes, inits, [1, n_in]), n_out


def _unstable(inter, g) -> list[tuple[int, int]]:
    out = []
    for k, t in enumerate(relu_inputs(g)):
        l, u = (a.reshape(-1) for a in inter.bounds[t])
        out += [(k, int(j)) for j in np.flatnonzero((l < 0) & (u > 0))]
    return out


def _problem(rng, tmp_path, i):
    model, n_out = _chain(rng)
    g = load_graph(save(model, tmp_path / f"b{i}.onnx"))
    c = rng.uniform(-1, 1, g.input_dim)
    eps = float(rng.choice([0.25, 0.5, 1.0]))
    rows = int(rng.integers(1, 4))
    obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
    return prepare(Problem(g, Box(c - eps, c + eps), [obj], f"b{i}"), "crown", inter="crown")


def _domains(rng, problem, inter, root_br, n: int = 8) -> list[Domain]:
    """조각 n개: 짝수 번째는 활성 분할 1~3개, 홀수 번째는 입력 분할 1~2회(자기 Inter = prepare 재실행) + 활성 분할 0~2개.
    α는 절반이 뿌리 α를 물려받고, β는 물려받은 분할에 무작위 양수(절반)."""
    g = problem.graph
    doms = []
    for k in range(n):
        box, d_inter, n_bis = problem.input_set, None, 0
        if k % 2 == 1:
            n_bis = int(rng.integers(1, 3))
            for _ in range(n_bis):
                ax = int(np.argmax(box.hi - box.lo))
                mid = (box.lo[ax] + box.hi[ax]) / 2
                lo, hi = box.lo.copy(), box.hi.copy()
                if rng.random() < 0.5:
                    hi[ax] = mid
                else:
                    lo[ax] = mid
                box = Box(lo, hi)
            _, d_inter = prepare(dataclasses.replace(problem, input_set=box), "crown", inter="crown")
        cand = _unstable(d_inter if d_inter is not None else inter, g)
        n_sp = int(rng.integers(1, 4)) if k % 2 == 0 else int(rng.integers(0, 3))
        pick = rng.permutation(len(cand))[:n_sp]
        splits = [Split(cand[j][0], cand[j][1], int(rng.choice([-1, 1]))) for j in pick]
        alpha = root_br.alpha if rng.random() < 0.5 else None
        beta = {s: float(rng.uniform(0, 1)) for s in splits} if (splits and rng.random() < 0.5) else None
        doms.append(Domain(box, splits, alpha=alpha, beta=beta, depth=len(splits) + n_bis, inter=d_inter, input_splits=[(0, 0.0, 0.0)] * n_bis))
    return doms


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    """상대차 max |a − b| / max(|b|, 1e-300) — 분모가 0이면(둘 다 0) 0."""
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    diff = np.abs(a - b)
    den = np.abs(b)
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.where(diff == 0, 0.0, diff / np.where(den > 0, den, 1e-300))
    return float(r.max()) if r.size else 0.0


CONFIGS = {
    "a_off": dict(alpha_iters=0, beta_iters=0),
    "b_a20_b20": dict(alpha_iters=20, beta_iters=20),
    "c_a20_b20_child3": dict(alpha_iters=20, beta_iters=20, alpha_child_iters=3),
}


def test_batch_equivalence(tmp_path):
    rng = np.random.default_rng(20261012)
    cases = []
    for i in range(20):
        problem, inter = _problem(rng, tmp_path, i)
        root_br = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        cases.append((problem, inter, _domains(rng, problem, inter, root_br)))
    worst = {}
    for tag, kw in CONFIGS.items():
        env = CrownAbstraction(**kw)
        r_rows, r_L, a_rows = 0.0, 0.0, 0.0
        for problem, inter, doms in cases:
            batched = env.bound_batch(problem, DomainBatch(doms), inter)
            assert len(batched) == len(doms)
            for d, bb in zip(doms, batched):
                one = env.bound(problem, d, inter)
                r_rows = max(r_rows, _rel(bb.L_rows, one.L_rows))
                r_L = max(r_L, _rel(np.array([bb.L]), np.array([one.L])))
                a_rows = max(a_rows, float(np.abs(bb.L_rows - one.L_rows).max()))
                assert set(bb.beta) == set(one.beta) == set(d.splits)
        worst[tag] = (r_rows, r_L, a_rows)
        print(f"\n[{tag}] 20 nets x 8 domains: max rel L_rows {r_rows:.3e}, max rel L {r_L:.3e}, max abs L_rows {a_rows:.3e}")
    for tag in ("a_off", "b_a20_b20", "c_a20_b20_child3"):
        assert worst[tag][0] <= TOL and worst[tag][1] <= TOL, f"{tag}: {worst[tag]}"


def test_batch_k1_identical_bound(tmp_path):
    rng = np.random.default_rng(20261013)
    for i in range(5):
        problem, inter = _problem(rng, tmp_path, i)
        root_br = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        doms = [None] + _domains(rng, problem, inter, root_br, n=4)
        for kw in CONFIGS.values():
            env = CrownAbstraction(**kw)
            for d in doms:
                a = env.bound(problem, d, inter)
                h_a = list(env.last_history)
                b = env.bound_batch(problem, DomainBatch([d]), inter)[0]
                assert a.L == b.L and h_a == env.last_history
                for x, y in ((a.L_rows, b.L_rows), (a.A, b.A)):
                    assert np.array_equal(x, y)
                assert a.alpha.keys() == b.alpha.keys() and all(np.array_equal(a.alpha[t], b.alpha[t]) for t in a.alpha)
                assert a.beta == b.beta
                assert a.lam_relu.keys() == b.lam_relu.keys()
                assert all(np.array_equal(a.lam_relu[t], b.lam_relu[t]) for t in a.lam_relu)


def test_batch_beta_offsets(tmp_path):
    """조각 0(층 0 뉴런 하나)·1(층 1)·2(층 0의 다른 뉴런 + 층 1) — 고정 β 대입(β 반복 0). 조각 0의 β만 크게(5.0) 둔 배치에서
    조각 1·2의 L_rows가 β 0으로 따로 구한 값과 같고, 조각 0은 자기 β로 따로 구한 값과 같다(오프셋이 틀리면 β가 다른 조각 행에 샌다)."""
    rng = np.random.default_rng(20261014)
    env = CrownAbstraction(alpha_iters=0, beta_iters=0)
    checked = 0
    for i in range(40):
        problem, inter = _problem(rng, tmp_path, i)
        g = problem.graph
        un = _unstable(inter, g)
        l0 = [j for k, j in un if k == 0]
        l1 = [j for k, j in un if k == 1]
        if len(l0) < 2 or len(l1) < 1:
            continue
        s0 = [Split(0, l0[0], -1)]
        s1 = [Split(1, l1[0], +1)]
        s2 = [Split(0, l0[1], +1), Split(1, l1[-1], -1)]
        big = Domain(problem.input_set, s0, beta={s: 5.0 for s in s0}, depth=1)
        d1 = Domain(problem.input_set, s1, beta={s: 0.0 for s in s1}, depth=1)
        d2 = Domain(problem.input_set, s2, beta={s: 0.0 for s in s2}, depth=2)
        out = env.bound_batch(problem, DomainBatch([big, d1, d2]), inter)
        ref = [env.bound(problem, d, inter) for d in (big, d1, d2)]
        zero0 = env.bound(problem, Domain(problem.input_set, s0, beta={s: 0.0 for s in s0}, depth=1), inter)
        for k in range(3):
            assert _rel(out[k].L_rows, ref[k].L_rows) <= TOL, (i, k)
        assert out[0].beta == {s0[0]: 5.0} and out[1].beta == {s1[0]: 0.0}
        assert not np.allclose(ref[0].L_rows, zero0.L_rows)  # β 5.0이 조각 0에 실제로 영향(검사가 공허하지 않음)
        # 같은 배치에서 조각 1·2에도 β를 주면 그 조각 것만 바뀐다(조각 0 행은 그대로)
        d1b = Domain(problem.input_set, s1, beta={s: 3.0 for s in s1}, depth=1)
        out2 = env.bound_batch(problem, DomainBatch([big, d1b, d2]), inter)
        assert _rel(out2[0].L_rows, ref[0].L_rows) <= TOL and _rel(out2[2].L_rows, ref[2].L_rows) <= TOL
        assert _rel(out2[1].L_rows, env.bound(problem, d1b, inter).L_rows) <= TOL
        checked += 1
        if checked >= 5:
            break
    assert checked >= 3
