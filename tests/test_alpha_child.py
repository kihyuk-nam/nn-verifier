"""순서 8h — 뿌리 전용 α(alpha_child_iters=0): 뿌리 하한은 종전과 같고, 하위 조각은 부모 α를 물려받아 고정(평가 1회), 하한은 건전
(분할 조건을 만족하는 표본 최소 m ≥ L) — 무작위 사슬 망 20개. alpha_child_iters=None은 종전 동작(자식도 21회 평가)."""

from __future__ import annotations

import numpy as np
import torch

from _nets import random_chain_net, save
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab.domain import Domain, Split
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem


def test_alpha_child_iters(tmp_path):
    torch.set_num_threads(2)
    rng = np.random.default_rng(23)
    checked = 0
    for net_id in range(20):
        model, layers, n_out = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"c{net_id}.onnx"))
        c, eps = rng.uniform(-1, 1, g.input_dim), 0.25
        obj = Objective(rng.normal(size=(1, n_out)), rng.normal(size=1))
        problem, inter = prepare(Problem(g, Box(c - eps, c + eps), [obj], f"c{net_id}"), "crown", inter="ibp")
        root = Domain(box=problem.input_set, splits=[], depth=0, id=0)
        a_all = CrownAbstraction(alpha_iters=20, beta_iters=0)  # 종전: 자식도 α 반복
        a_root = CrownAbstraction(alpha_iters=20, beta_iters=0, alpha_child_iters=0)  # 8h: 뿌리에서만
        a_c3 = CrownAbstraction(alpha_iters=20, beta_iters=20, alpha_child_iters=3)  # 자식 α 3회: 분할 조건 없으면 β 20을 따라가지 않음
        br = a_root.bound(problem, root, inter)
        assert len(a_root.last_history) == 21
        assert abs(br.L - a_all.bound(problem, root, inter).L) < 1e-9, "뿌리에서는 두 설정이 같아야 한다"
        names = relu_inputs(g)
        li, ui = inter.bounds[names[0]]
        unstable = np.flatnonzero((li.ravel() < 0) & (ui.ravel() > 0))
        if len(unstable) == 0:
            continue
        j = int(unstable[0])
        child = Domain(box=problem.input_set, splits=[Split(0, j, +1)], depth=1, id=1, alpha=br.alpha, beta={})
        cb = a_root.bound(problem, child, inter)
        assert len(a_root.last_history) == 1, "자식은 α 반복 없이 한 번만 평가"
        for t in names:
            assert np.array_equal(cb.alpha[t], br.alpha[t]), "자식 α = 부모 α(고정)"
        nosplit_child = Domain(box=problem.input_set, splits=[], depth=1, id=2, alpha=br.alpha, beta={})
        a_c3.bound(problem, nosplit_child, inter)
        assert len(a_c3.last_history) == 4, "분할 조건 없는 자식: α 3회 = 평가 4회(β 반복 수를 따라가지 않음)"
        a_c3.bound(problem, child, inter)
        assert len(a_c3.last_history) == 21, "분할 조건 있는 자식: max(α 3, β 20) = 20회"
        cb_all = a_all.bound(problem, child, inter)
        assert len(a_all.last_history) == 21
        assert cb_all.L >= cb.L - 1e-9, "종전 설정(자식 α 반복)의 하한은 같거나 더 높다"
        # 건전성: 분할 조건(z_j ≥ 0)을 만족하는 표본에서 m ≥ L(자식)
        xs = rng.uniform(problem.input_set.lo, problem.input_set.hi, size=(4000, g.input_dim))
        acts = g.run(torch.as_tensor(xs, dtype=torch.float64), keep_all=True)
        pre = acts[names[0]].detach().numpy().reshape(len(xs), -1)[:, j]
        keep = pre >= 0
        if keep.sum() == 0:
            continue
        ys = acts[g.output_name].detach().numpy().reshape(len(xs), -1)[keep]
        m = (ys @ obj.C.T - obj.d).max(1)
        assert m.min() >= cb.L - 1e-6, f"net {net_id}: 표본 최소 {m.min()} < L_child {cb.L}"
        assert m.min() >= cb_all.L - 1e-6
        checked += 1
    assert checked >= 5
