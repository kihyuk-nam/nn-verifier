"""순서 5 — 덤프한 spec_tree의 잎 splits 논리합이 원 성질(뿌리 조각)을 덮는다: 무작위 점마다 z 부호로 잎을 찾으면 정확히 하나 이상.
certificate.dump의 잎 수·proved 수가 트리와 일치."""

from __future__ import annotations

import numpy as np
import torch

from nn_verifier.attack import Pgd
from nn_verifier.bab import Budget, verify
from nn_verifier.certificate import dump
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.reuse import spec_tree


def _holds(z_layers, splits) -> bool:
    return all((z_layers[s.layer][s.neuron] >= 0) if s.sign > 0 else (z_layers[s.layer][s.neuron] <= 0) for s in splits)


def test_spec_tree_cover(toy_problem):
    r = verify(toy_problem, abstraction=CrownAbstraction(beta_iters=20), attack=Pgd(), budget=Budget(30), inter="ibp")
    assert r.status.value == "verified"
    t = spec_tree(r.payload["tree"], toy_problem.id, toy_problem.graph.hash)
    leaves = t.leaves()
    assert len(leaves) == 3 and all(lf.status == "proved" for lf in leaves)
    g = toy_problem.graph
    rng = np.random.default_rng(0)
    xs = rng.uniform(toy_problem.input_set.lo, toy_problem.input_set.hi, (3000, 2)).astype(np.float32)
    with torch.no_grad():
        vals = g.run(torch.as_tensor(xs), keep_all=True)
    zs = [vals[t_].numpy() for t_ in relu_inputs(g)]
    for i in range(len(xs)):
        assert any(_holds([z[i] for z in zs], lf.splits) for lf in leaves)
    c = dump(r.payload["tree"])
    assert c["format"] == "nn_verifier-cert-0" and len(c["leaves"]) == 3 and c["proved"] == 3 and c["nodes"] == 5
    d = t.to_dict()
    assert d["root"] == 0 and len(d["nodes"]) == 5 and d["model_hash"] == g.hash
