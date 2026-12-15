"""순서 14-1 G1 — ReLU 망에서 일반화된 _back_act(relax = _relu_relax)가 종전 _back_relu(main ce4977a까지의 코드, 아래에 그대로 복사)와
비트 동일한 Λ·상수항·L을 낸다(HANDOFF-14 §2.1). toy·ACAS 1건, sense lower/upper, α 스칼라·텐서(행 공통·행별), K = 1·K = 3(InterStack)."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from conftest import acas_problem
from nn_verifier.abstraction import base
from nn_verifier.abstraction.base import BACKWARD, Inter, InterStack, backward, relu_inputs, relu_relaxation, stack_objectives, tt
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.prepare import prepare


def _back_relu_old(node, lam, inter, graph, opts):
    """종전 _back_relu(ce4977a) 원문 — 비교 기준."""
    stack = isinstance(inter, InterStack)
    K = inter.K if stack else 1
    l, u = inter.bounds[node.inputs[0]]
    alpha = opts.get("alpha", 0.0)
    if isinstance(alpha, dict):
        alpha = alpha.get(node.inputs[0], 0.0)
    upper = opts.get("sense", "lower") == "upper"
    if K == 1:
        if stack:
            l, u = l[0], u[0]
            if isinstance(alpha, torch.Tensor):
                alpha = alpha.reshape(alpha.shape[1:])
        l, u = (tt(a, lam.dtype, lam.device) for a in (l, u))
        lam_lo, lam_up, icpt = relu_relaxation(l, u, alpha)
        pos, neg = lam.clamp(min=0), lam.clamp(max=0)
        if upper:
            new = pos * lam_up + neg * lam_lo
            const = (pos * icpt).reshape(lam.shape[0], -1).sum(1)
            return [new], const
        new = pos * lam_lo + neg * lam_up
        const = (neg * icpt).reshape(lam.shape[0], -1).sum(1)
        return [new], const
    KR, s = lam.shape[0], tuple(lam.shape[1:])
    R = KR // K
    l, u = (tt(a, lam.dtype, lam.device).reshape(K, 1, *s) for a in (l, u))
    if isinstance(alpha, torch.Tensor):
        per = int(np.prod(s))
        if alpha.numel() == K * per:
            alpha = alpha.reshape(K, 1, *s)
        elif alpha.numel() == K * R * per:
            alpha = alpha.reshape(K, R, *s)
        else:
            raise ValueError("bad alpha shape")
    lam_lo, lam_up, icpt = relu_relaxation(l, u, alpha)
    lam3 = lam.reshape(K, R, *s)
    pos, neg = lam3.clamp(min=0), lam3.clamp(max=0)
    if upper:
        new = pos * lam_up + neg * lam_lo
        const = (pos * icpt).reshape(KR, -1).sum(1)
    else:
        new = pos * lam_lo + neg * lam_up
        const = (neg * icpt).reshape(KR, -1).sum(1)
    return [new.reshape(KR, *s)], const


def _problems(acas_dir, toy_problem):
    yield "toy", toy_problem
    yield "acas_2_1_prop_3", acas_problem(acas_dir, "2_1", 3)


def _alphas(g, names, R, K, rng, stacked):
    """(이름, α) 경우: 스칼라 0 · 0.3, 층 공통 텐서, 행별 텐서; InterStack이면 선두 축 K(K = 1 포함)."""
    yield "scalar0", 0.0
    yield "scalar0.3", 0.3
    shp = lambda t: tuple(g.shapes[t][1:])
    lead = (K,) if stacked else ()
    yield "shared", {t: torch.as_tensor(rng.uniform(0, 1, lead + shp(t)), dtype=torch.float64) for t in names}
    yield "target", {t: torch.as_tensor(rng.uniform(0, 1, lead + (R,) + shp(t)), dtype=torch.float64) for t in names}


@pytest.mark.parametrize("sense", ["lower", "upper"])
def test_act_relu_identical(acas_dir, toy_problem, sense):
    rng = np.random.default_rng(14)
    for pname, problem in _problems(acas_dir, toy_problem):
        g = problem.graph
        problem, inter = prepare(problem, "crown")
        names = relu_inputs(g)
        C, d, _ = stack_objectives(problem)
        R = C.shape[0]
        for K in (1, 3):
            if K == 1:
                inters = [inter, InterStack.of([inter], names)]
            else:  # 조각 3개: 같은 구간을 조금씩 좁힌 사본
                pieces = []
                for k in range(K):
                    b = {t: (l * (1 - 0.1 * k), u * (1 - 0.1 * k)) for t, (l, u) in inter.bounds.items()}
                    pieces.append(Inter(b))
                inters = [InterStack.of(pieces, names)]
            for it in inters:
                for aname, alpha in _alphas(g, names, R, K, rng, isinstance(it, InterStack)):
                    outs = []
                    for fn in (BACKWARD["Relu"], _back_relu_old):
                        BACKWARD["Relu"] = fn
                        try:
                            lam, const = backward(g, C, d, it, alpha=alpha, sense=sense)
                        finally:
                            BACKWARD["Relu"] = base._back_relu
                        outs.append((lam.clone(), const.clone()))
                    (l1, c1), (l2, c2) = outs
                    assert torch.equal(l1, l2) and torch.equal(c1, c2), (pname, K, aname, sense)
    assert BACKWARD["Relu"] is base._back_relu


def test_act_relu_identical_bound(acas_dir, toy_problem):
    """bound()의 L(float64 보고값)도 같다 — α 반복 0·5."""
    for pname, problem in _problems(acas_dir, toy_problem):
        problem, inter = prepare(problem, "crown")
        for iters in (0, 5):
            Ls = []
            for fn in (base._back_relu, _back_relu_old):
                BACKWARD["Relu"] = fn
                try:
                    Ls.append(CrownAbstraction(alpha_iters=iters).bound(problem, None, inter).L)
                finally:
                    BACKWARD["Relu"] = base._back_relu
            assert Ls[0] == Ls[1], (pname, iters, Ls)
