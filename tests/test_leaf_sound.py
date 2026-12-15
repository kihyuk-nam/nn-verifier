"""순서 9d(HANDOFF-07 §6.2) — test_leaf_sound: 무작위 소형 ReLU 사슬 망에서 활성 분할 BaB + 잎(Z3, MILP 각각)을 돌려
(a) 잎이 증명한 조각(status "leaf_proved")마다 조각 상자 안 격자 표본 중 분할 조건을 만족하는 점의 m > 0(위반 0),
(b) VERIFIED면 상자 전체 격자 최소 m > 0, FALSIFIED면 반례가 recheck 통과(잎 반례 "leaf" 포함),
(c) 잎을 끄면(leaf=None) stats·scope에 "leaf" 키가 없고, 적용되지 않는 잎(max_unstable=−1)과 판정·트리·하한이 비트 동일
    (잎 훅의 "적용 안 됨" 경로가 아무것도 바꾸지 않음; 현행 코드와의 비트 동일은 보고에 별도 대조).
잎 설정 둘: max_unstable = 뿌리 불안정 수 − 1(뿌리는 건너뛰고 첫 자식부터 잎이 적용) · max_unstable = 10(뿌리에서 적용 — 공격이
없으므로 뿌리 잎이 반례를 내는 경로(recheck 포함)가 실제로 돈다). 문제는 뿌리 CROWN L ≤ 0이고 뿌리 불안정 3~10개인 것만."""

from __future__ import annotations

import numpy as np

from _nets import random_chain_net, save
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import Budget, Domain, verify
from nn_verifier.leaf import MilpLeaf, Z3Leaf
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.result import Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem

import torch


def _problems(tmp_path, n: int = 10) -> list[Problem]:
    rng = np.random.default_rng(20261009)
    out = []
    while len(out) < n:
        model, layers, n_out = random_chain_net(rng)
        if layers[0][0].shape[1] > 3:
            continue
        g = load_graph(save(model, tmp_path / f"s{len(out)}.onnx"))
        n_in = layers[0][0].shape[1]
        c = rng.uniform(-1, 1, n_in)
        rows = int(rng.integers(1, 3))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows) - 0.5)
        p = Problem(g, Box(c - 0.8, c + 0.8), [obj], f"s{len(out)}")
        n_unst, L_root = _root_info(p)
        if 3 <= n_unst <= 10 and L_root <= 0:  # Z3 시간 때문에(test_leaf_agree 설명) 불안정 3~10개, 뿌리 미증명만
            out.append(p)
    return out


def _samples(box: Box) -> np.ndarray:
    k = {1: 2001, 2: 201, 3: 41}[box.lo.size]
    axes = [np.linspace(box.lo[i], box.hi[i], k) for i in range(box.lo.size)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, box.lo.size)


def _forward_all(problem: Problem, xs: np.ndarray):
    g = problem.graph
    with torch.no_grad():
        vals = g.run(torch.as_tensor(xs.reshape(len(xs), *g.input_shape[1:]), dtype=torch.float32), keep_all=True)
    m = np.min([o.value(vals[g.output_name].numpy().astype(np.float64)) for o in problem.objectives], axis=0)
    zs = [vals[t].reshape(len(xs), -1).numpy() for t in relu_inputs(g)]
    return m, zs


def _root_info(problem: Problem) -> tuple[int, float]:
    """(뿌리 조각 구간의 불안정 수, 뿌리 CROWN L) — verify와 같은 prepare(inter crown)."""
    pp, inter = prepare(problem, CrownAbstraction(), None)
    root = Domain(pp.input_set, [], depth=0, id=0)
    lf = Z3Leaf()
    lf.bind(pp, inter)
    lf.applicable(root, None)
    return int(lf.last_unstable), float(CrownAbstraction(beta_iters=5).bound(pp, root, inter).L)


def _run(problem: Problem, leaf):
    return verify(problem, split="activation", abstraction=CrownAbstraction(beta_iters=5), leaf=leaf, attack=None, budget=Budget(120, 300))


def _no_time(o):
    if isinstance(o, dict):
        return {k: _no_time(v) for k, v in o.items() if k != "time_s"}
    return o


def _strip(r):
    """측정 시간(time_s·root_bound_s)·뿌리 Inter 통계·stats.leaf를 뺀 판정·원인·트리·하한·통계(나머지는 비트 비교)."""
    st = _no_time({k: v for k, v in r.payload["stats"].items() if k not in ("inter", "leaf")})
    b = {k: v for k, v in r.payload["bound"].items() if k != "root_bound_s"}
    return r.status, r.reason, r.payload["tree"], b, st


def test_leaf_sound(tmp_path):
    n_leaf_proved, n_checked_pts, n_leaf_cex, n_rejected, n_verified, verdicts = 0, 0, 0, 0, 0, []
    for p in _problems(tmp_path):
        xs = _samples(p.input_set)
        m, zs = _forward_all(p, xs)
        k = max(0, _root_info(p)[0] - 1)
        off = _run(p, None)
        assert "leaf" not in off.payload["stats"] and "leaf" not in off.scope
        assert all(n["status"] not in ("leaf_proved", "leaf_falsified") and "leaf" not in n for n in off.payload["tree"])
        never = _run(p, Z3Leaf(max_unstable=-1))
        assert _strip(never) == _strip(off), p.id  # 적용 안 됨 경로 = 잎 없음
        assert never.payload["stats"]["leaf"]["applicable"] == 0
        for leaf in (Z3Leaf(max_unstable=k), MilpLeaf(max_unstable=k), Z3Leaf(max_unstable=10), MilpLeaf(max_unstable=10)):
            r = _run(p, leaf)
            st = r.payload["stats"]["leaf"]
            verdicts.append((p.id, leaf.name, leaf.max_unstable, r.status.value, r.reason, st["proved"], st["applicable"]))
            n_rejected += st["rejected"]
            for node in r.payload["tree"]:
                if node["status"] != "leaf_proved":
                    continue
                n_leaf_proved += 1
                inside = np.ones(len(xs), dtype=bool)
                for layer, neuron, sign in node["splits"]:
                    z = zs[layer][:, neuron]
                    inside &= (z >= 0) if sign > 0 else (z <= 0)
                n_checked_pts += int(inside.sum())
                assert not np.any(m[inside] <= 0), (p.id, leaf.name, node["splits"], float(m[inside].min()))
            if r.status is Status.VERIFIED:
                n_verified += 1
                assert m.min() > 0, (p.id, leaf.name, "wrong certificate", float(m.min()))
            if r.status is Status.FALSIFIED:
                x = np.array([float(v) for v in r.payload["counterexample"]["x"]])
                assert recheck(p, x)[0], (p.id, leaf.name, r.reason)
                n_leaf_cex += r.reason == "leaf"
            # 잎이 낸 판정과 잎 없는 판정이 서로 모순되지 않음(둘 다 결정했으면 같음)
            if r.status in (Status.VERIFIED, Status.FALSIFIED) and off.status in (Status.VERIFIED, Status.FALSIFIED):
                assert r.status is off.status, (p.id, leaf.name, r.status, off.status)
    print(
        f"\nleaf_proved pieces {n_leaf_proved} (grid points inside {n_checked_pts}), leaf cex {n_leaf_cex}, "
        f"rejected {n_rejected}, verified runs {n_verified}\n" + "\n".join(map(str, verdicts))
    )
    assert n_leaf_proved >= 5 and n_checked_pts > 0 and n_leaf_cex >= 2
