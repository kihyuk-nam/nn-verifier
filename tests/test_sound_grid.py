"""순서 2 — 건전성: 무작위 소형 망 100개(사슬 80 + 잔차 Add·AvgPool DAG 20) × ε ∈ {0.05, 0.25, 1.0}에서
격자(입력 2: 201²) 또는 무작위 20,000점(+꼭짓점) 최소값 ≥ L(ibp), L(crown), L(zono).
순서 6a 확장: 중간 구간 inter="ibp"(900회)에 inter="crown"(float32 + 여유, 원뿔) 변형(900회)을 더해 위반 0.
순서 7b 확장: inter="crown" 부분 조이기 inter_layers={1}(층 1만 조이고 나머지는 IBP, HANDOFF-04 §3.2) 변형(900회) 위반 0.
순서 8c 확장: inter="zono"(조노토프 순전파 fold, float32 + 여유, IBP와 교집합; HANDOFF-05 §3.4) 변형(900회) 위반 0."""

from __future__ import annotations

import itertools

import numpy as np

from _nets import random_chain_net, random_dag_net, save
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem

EPS = (0.05, 0.25, 1.0)
ENVS = (IbpAbstraction(), CrownAbstraction(), ZonoAbstraction())
INTERS = (("ibp", None), ("crown", None), ("crown", {1}), ("zono", None))  # (inter, inter_layers); zono = fold·float32+여유(8c)


def _samples(box: Box, rng) -> np.ndarray:
    n = box.lo.size
    if n == 2:
        g0, g1 = (np.linspace(box.lo[i], box.hi[i], 201) for i in range(2))
        return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)
    corners = np.array(list(itertools.product(*zip(box.lo, box.hi))))
    return np.concatenate([rng.uniform(box.lo, box.hi, (20000, n)), corners])


def _tol(v: float) -> float:
    # 격자는 float32 순전파, L은 float64 계산 — float32 반올림 여유(Result.scope.arithmetic)
    return 1e-5 * (1 + abs(v))


def _tag(i) -> str:
    return i[0] if i[1] is None else f"{i[0]}[{','.join(map(str, sorted(i[1])))}]"


def test_sound_grid(tmp_path):
    rng = np.random.default_rng(20260928)
    failures, gaps, n_checks = [], {f"{_tag(i)}/{e.name}": [] for i in INTERS for e in ENVS}, 0
    for net_id in range(100):
        kind = "chain" if net_id < 80 else "dag"
        model, n_out = random_chain_net(rng)[::2] if kind == "chain" else random_dag_net(rng)
        g = load_graph(save(model, tmp_path / f"net{net_id}.onnx"))
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        for eps in EPS:
            c = rng.uniform(-1, 1, g.input_dim)
            box = Box(c - eps, c + eps)
            m_min = float(obj.value(g.forward(_samples(box, rng))).min())
            for inter_kind, layers in INTERS:
                problem, inter = prepare(Problem(g, box, [obj], f"{kind}{net_id}"), "crown", inter=inter_kind, inter_layers=layers)
                for env in ENVS:
                    L = env.bound(problem, None, inter).L
                    n_checks += 1
                    gaps[f"{_tag((inter_kind, layers))}/{env.name}"].append(m_min - L)
                    if m_min < L - _tol(m_min):
                        failures.append(
                            f"{kind} net {net_id} eps={eps} inter={_tag((inter_kind, layers))} {env.name}: sampled min {m_min:.6g} < L {L:.6g}"
                        )
    print(f"\n{n_checks} checks; median gap (min − L): " + ", ".join(f"{k} {np.median(v):.3g}" for k, v in gaps.items()))
    assert not failures, "\n".join(failures)
