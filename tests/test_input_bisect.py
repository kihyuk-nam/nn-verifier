"""순서 8b — 입력 분할 InputBisect(HANDOFF-05 §2.3): 자식 상자 합집합 = 부모 상자(교집합은 경계면뿐), 무작위 소형 망 30개 × 깊이 3 입력 분할
트리에서 조각 L ≤ 조각 안 격자 최소 m(위반 0), toy를 split=input으로 verified, split=auto의 차원 규칙(≤ 16 → input)."""

from __future__ import annotations


import numpy as np
import pytest
import torch

from _nets import random_chain_net, save
from nn_verifier.attack import Pgd
from nn_verifier.bab import Budget, Domain, InputBisect, ActivationSplit, resolve_split, verify
from nn_verifier.bab.split import AUTO_INPUT_DIM
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.result import Status
from nn_verifier.spec.types import Box, Objective, Problem

PREP = {"inter": "crown", "cone": True, "batch": 512, "inter_dtype": "float32", "inter_layers": None, "abstraction": "crown"}


def _union_is_parent(kids: list[Domain], parent: Box) -> int:
    """두 자식 상자의 합집합이 부모 상자이고 교집합이 경계면(한 축의 폭 0)뿐이면 나눈 축을 돌려준다."""
    assert len(kids) == 2
    a, b = kids[0].box, kids[1].box
    diff = np.flatnonzero((a.lo != b.lo) | (a.hi != b.hi))
    assert diff.size == 1, "정확히 한 축만 달라야 한다"
    ax = int(diff[0])
    assert a.lo[ax] == parent.lo[ax] and b.hi[ax] == parent.hi[ax] and a.hi[ax] == b.lo[ax]  # 합집합 = 부모, 교집합 = 경계면
    assert a.hi[ax] == pytest.approx((parent.lo[ax] + parent.hi[ax]) / 2)  # 중점 반분
    others = [i for i in range(parent.lo.size) if i != ax]
    for i, k in enumerate(kids):
        assert np.array_equal(k.box.lo[others], parent.lo[others]) and np.array_equal(k.box.hi[others], parent.hi[others])
        assert k.input_splits[-1][0] == ax and k.inter is not None and k.inter is not kids[1 - i].inter
    return ax


def test_input_bisect_union(toy_problem):
    problem, inter = prepare(toy_problem, "crown", inter="crown")
    env = CrownAbstraction()
    root = Domain(problem.input_set, [])
    br = env.bound(problem, root, inter)
    sp = InputBisect(prepare_kw=PREP)
    kids = sp.children(root, br, problem, inter)
    ax0 = _union_is_parent(kids, problem.input_set)
    # 손자: 자식 0을 다시 나누면 정규화 폭이 큰 다른 축(toy는 정사각 상자 → 남은 축)이 선택되고 합집합 = 자식 0
    b0 = env.bound(problem, kids[0], inter)
    grand = sp.children(kids[0], b0, problem, inter)
    ax1 = _union_is_parent(grand, kids[0].box)
    assert ax1 != ax0 and grand[0].input_splits == [kids[0].input_splits[0], grand[0].input_splits[1]]
    # 자식 Inter는 자식 상자에서 새로 계산한 것 — 뿌리 구간 안에 들어야 한다(모든 텐서)
    for k in kids:
        for t, (l, u) in k.inter.bounds.items():
            assert np.all(l >= inter.bounds[t][0] - 1e-12) and np.all(u <= inter.bounds[t][1] + 1e-12), t
    # 폭 0 축은 나누지 않고, 정규화 폭(현재/뿌리)이 큰 축을 고른다: 뿌리 폭 (1, 0.1, 0) → 첫 분할 축 0, 그다음 축 1
    root_box = Box([0.0, 0.0, 0.5], [1.0, 0.1, 0.5])
    assert InputBisect.axis_of(root_box, root_box) == 0
    assert InputBisect.axis_of(Box([0.0, 0.0, 0.5], [0.5, 0.1, 0.5]), root_box) == 1
    assert InputBisect.axis_of(Box([0.0, 0.0, 0.5], [0.5, 0.05, 0.5]), root_box) == 0  # 동점(0.5·0.5) → 작은 색인
    assert InputBisect.axis_of(Box([0.5, 0.5], [0.5, 0.5]), Box([0.5, 0.5], [0.5, 0.5])) is None


def _members(g, xs: np.ndarray, splits) -> np.ndarray:
    """활성 분할 조건을 만족하는 표본 마스크(z_j ≥ 0 / ≤ 0)."""
    if not splits:
        return np.ones(len(xs), dtype=bool)
    with torch.no_grad():
        vals = g.run(torch.as_tensor(xs.astype(np.float32)), keep_all=True)
    names = relu_inputs(g)
    m = np.ones(len(xs), dtype=bool)
    for s in splits:
        z = vals[names[s.layer]].reshape(len(xs), -1)[:, s.neuron].numpy()
        m &= (z >= 0) if s.sign > 0 else (z <= 0)
    return m


def _grid(box: Box) -> np.ndarray:
    g0, g1 = (np.linspace(box.lo[i], box.hi[i], 101) for i in range(2))
    return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)


def test_input_bisect_sound(tmp_path):
    """무작위 소형 사슬 망 30개(입력 2) × 깊이 3 입력 분할 트리(8 잎): 잎마다 L ≤ 잎 상자 안 격자 최소 m. 절반의 망에서는 깊이 2에 활성 분할을
    한 단계 끼워(splits 상속 + 자식 Inter 교집합) 두 이력의 공존도 검사한다. 위반 0이 절대 조건."""
    rng = np.random.default_rng(20260930)
    env = CrownAbstraction(beta_iters=5)
    ib, act = InputBisect(prepare_kw=PREP), ActivationSplit()
    n_nets, fails, n_leaves, gains = 0, [], 0, []
    while n_nets < 30:
        model, layers, n_out = random_chain_net(rng)
        if layers[0][0].shape[1] != 2:
            continue
        n_nets += 1
        g = load_graph(save(model, tmp_path / f"n{n_nets}.onnx"))
        c = rng.uniform(-1, 1, 2)
        eps = float(rng.choice([0.25, 1.0]))
        rows = int(rng.integers(1, 3))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        problem, inter = prepare(Problem(g, Box(c - eps, c + eps), [obj], f"n{n_nets}"), "crown", inter="crown")
        root = Domain(problem.input_set, [])
        br = env.bound(problem, root, inter)
        frontier = [(root, br)]
        for depth in range(3):
            nxt = []
            for d, b in frontier:
                rule = act if (depth == 1 and n_nets % 2 == 0) else ib
                kids = rule.children(d, b, problem, inter)
                if not kids:  # 활성 분할 후보가 없으면 입력 분할로
                    kids = ib.children(d, b, problem, inter)
                for k in kids:
                    kb = env.bound(problem, k, inter)
                    k.L = float(kb.L)
                    nxt.append((k, kb))
                    if depth == 2:
                        gains.append(k.L - float(br.L))
            frontier = nxt
        for d, b in frontier:
            n_leaves += 1
            xs = _grid(d.box)
            m = _members(g, xs, d.splits)
            if not m.any():
                continue
            m_min = float(np.min([obj.value(g.forward(xs[m]))]))
            if m_min < d.L - 1e-5 * (1 + abs(m_min)):
                fails.append(f"net {n_nets} leaf box {d.box.lo}..{d.box.hi} splits {d.splits}: grid min {m_min:.6g} < L {d.L:.6g}")
    print(f"\n{n_nets} nets, {n_leaves} leaves checked; median leaf L − L_root = {np.median(gains):.3g}")
    assert n_leaves >= 30 * 8 * 0.9
    assert not fails, "\n".join(fails)


def test_input_bisect_toy(toy_problem):
    """toy(입력 2, ε = 0.25)를 split=input으로: 큐가 비어(bab_exhausted) verified. 조각 수는 활성 분할(5개)과 다를 수 있으므로 기록만."""
    r = verify(toy_problem, split="input", abstraction=CrownAbstraction(beta_iters=20), attack=None, inter="ibp", budget=Budget(60, 5000))
    st = r.payload["stats"]
    print(
        f"\ntoy split=input: {r.status.value} {r.reason} domains {st['domains']} depth {st['max_depth']} "
        f"input_splits {st['split']['input_splits']} max_input_depth {st['split']['max_input_depth']}"
    )
    assert r.status is Status.VERIFIED and r.reason == "bab_exhausted"
    assert r.scope["split"] == "input_bisect" and r.scope["split_rule"] == "input"
    assert st["split"]["activation_splits"] == 0 and st["split"]["input_splits"] == st["domains"] - 1
    boxes = [n for n in r.payload["tree"] if n.get("box")]
    assert len(boxes) == st["domains"] - 1 and all(len(n["input_splits"]) >= 1 for n in boxes)
    ra = verify(toy_problem, split="activation", abstraction=CrownAbstraction(beta_iters=20), attack=None, inter="ibp", budget=Budget(60, 5000))
    assert ra.status is Status.VERIFIED and ra.payload["stats"]["domains"] == 5  # 현행(활성 분할) 값 불변


def test_split_auto(toy_problem):
    assert isinstance(resolve_split("auto", 5), InputBisect)
    assert isinstance(resolve_split("auto", AUTO_INPUT_DIM), InputBisect)
    assert isinstance(resolve_split("auto", AUTO_INPUT_DIM + 1), ActivationSplit)
    assert isinstance(resolve_split("auto", 8112), ActivationSplit)
    assert isinstance(resolve_split(None, 5), ActivationSplit) and isinstance(resolve_split("activation", 2), ActivationSplit)
    with pytest.raises(ValueError):
        resolve_split("bogus", 5)
    r = verify(toy_problem, split="auto", attack=Pgd(steps=20, restarts=1, samples=0), inter="ibp", budget=Budget(30, 2000))
    assert r.scope["split"] == "input_bisect" and r.scope["split_rule"] == "auto"
    assert r.status is Status.VERIFIED
