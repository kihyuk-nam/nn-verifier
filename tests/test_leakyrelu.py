"""HANDOFF-18 18-1 — LeakyRelu 재작성(a·z + (1 − a)·ReLU(z))의 건전성(개발 규칙 §2-3)·BaB·지원 표.

test_leakyrelu_sound_grid: leakyrelu_net(Gemm → LeakyRelu → Gemm → LeakyRelu → Gemm, 입력 2, 출력 2) alpha ∈ {0.1, 0.01, 1.5} × seed 0~3 ×
  eps ∈ {0.25, 1.0} × 목적 2행 × 중간 구간 inter ∈ {ibp, crown}: 원 그래프(forward_graph — F.leaky_relu) 격자 201² 최소 ≥ L(ibp),
  L(crown α 0), L(crown α 5), L(zono) (허용 1e-5·(1 + |min|), test_sound_grid와 같음). 그리고 L(ibp) ≤ L(crown α 0) + 허용(이 seed들에서
  위반 0 — 건전성이 아닌 조임 검사). 돌연변이 확인(2026-11-09): 재작성을 ReLU로 바꾸면(a·z 항 제거) 이 테스트가 실패함.
test_leakyrelu_bab_split: 같은 꼴 망 여러 개 × verify(split="activation", CROWN β 10) 10 s — VERIFIED면 격자 최소 > 0, FALSIFIED면 반례가
  recheck(onnxruntime) 통과. 펼친 Relu가 relu_inputs에 들어간다(층 2개). 잘못된 인증 0이 절대 조건.
test_leakyrelu_support_rows: SUPPORT (ibp·crown·zono, LeakyRelu) True · LEAF_OPS 포함 · FORWARD_ONLY_OPS 밖 · 재작성 그래프 check_support
  통과(ibp·crown·zono, 잎 z3·milp) · 펼치지 않은 원 그래프는 Unsupported.
"""

from __future__ import annotations

from collections import Counter

import numpy as np
import pytest

from _nets import leakyrelu_net, save
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.attack import Pgd
from nn_verifier.bab import Budget, verify
from nn_verifier.model.graph import forward_graph, load_graph
from nn_verifier.model.support import ABSTRACTIONS, FORWARD_ONLY_OPS, LEAF_OPS, LEAVES, SUPPORT, SUPPORTED_OPS, Unsupported, check_support
from nn_verifier.prepare import prepare
from nn_verifier.result import Counterexample, Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem


def _grid(box: Box) -> np.ndarray:
    g0, g1 = (np.linspace(box.lo[i], box.hi[i], 201) for i in range(2))
    return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)


def _tol(v: float) -> float:
    # 격자는 float32 순전파, L은 float64 계산 — float32 반올림 여유(test_sound_grid._tol과 같음)
    return 1e-5 * (1 + abs(v))


def _grid_min(problem: Problem) -> float:
    """원 op(forward_graph = F.leaky_relu) 격자 201² 최소 m."""
    y = forward_graph(problem.graph).forward(_grid(problem.input_set))
    return float(np.min([o.value(y) for o in problem.objectives], axis=0).min())


def test_leakyrelu_sound_grid(tmp_path):
    rng = np.random.default_rng(20261109)
    envs = (IbpAbstraction(), CrownAbstraction(alpha_iters=0), CrownAbstraction(alpha_iters=5), ZonoAbstraction())
    failures, gaps, n_checks, ibp_tighter = [], {}, 0, 0
    for alpha in (0.1, 0.01, 1.5):
        for seed in range(4):
            g = load_graph(save(leakyrelu_net(seed, alpha=alpha)[0], tmp_path / f"lr{alpha}_{seed}.onnx"))
            assert g.source is not None and len(relu_inputs(g)) == 2
            for eps in (0.25, 1.0):
                c = rng.uniform(-1, 1, 2)
                box = Box(c - eps, c + eps)
                obj = Objective(rng.normal(size=(2, 2)), rng.normal(size=2))
                p = Problem(g, box, [obj], f"lr{alpha}_{seed}_{eps}")
                m_min = _grid_min(p)
                for inter_kind in ("ibp", "crown"):
                    problem, inter = prepare(p, "crown", inter=inter_kind)
                    Ls = {}
                    for env in envs:
                        L = env.bound(problem, None, inter).L
                        tag = f"{inter_kind}/{env.name}{getattr(env, 'alpha_iters', '')}"
                        Ls[tag] = L
                        n_checks += 1
                        gaps.setdefault(tag, []).append(m_min - L)
                        assert np.isfinite(L), (p.id, tag)
                        if m_min < L - _tol(m_min):
                            failures.append(f"{p.id} {tag}: grid min {m_min:.6g} < L {L:.6g}")
                    ibp_tighter += Ls[f"{inter_kind}/ibp"] > Ls[f"{inter_kind}/crown0"] + _tol(m_min)
    print(
        f"\n{n_checks} checks; IBP tighter than CROWN a0 in {ibp_tighter} cases; median gap (min - L): "
        + ", ".join(f"{k} {np.median(v):.3g}" for k, v in gaps.items())
    )
    assert not failures, "\n".join(failures)
    # ibp_tighter는 기록만(test_sound_grid와 같음): L(ibp) ≤ L(crown)은 일반 성질이 아니다(2026-11-09 실측 0, 단언 아님)


def test_leakyrelu_bab_split(tmp_path):
    rng = np.random.default_rng(18001)
    counts, wrong, split_seen = Counter(), [], 0
    for seed in range(6):
        alpha = (0.1, 0.01)[seed % 2]
        g = load_graph(save(leakyrelu_net(10 + seed, alpha=alpha)[0], tmp_path / f"b{seed}.onnx"))
        assert len(relu_inputs(g)) == 2
        for eps in (0.25, 1.0):
            c = rng.uniform(-1, 1, 2)
            obj = Objective(rng.normal(size=(1, 2)), rng.normal(size=1))
            p = Problem(g, Box(c - eps, c + eps), [obj], f"b{seed}_eps{eps}")
            r = verify(p, split="activation", abstraction=CrownAbstraction(beta_iters=10), attack=Pgd(steps=50, restarts=3), budget=Budget(10, 2000))
            counts[r.status.value] += 1
            split_seen += int(r.payload.get("stats", {}).get("domains", 0) > 1)
            gm = _grid_min(p)
            if r.status is Status.VERIFIED and gm <= 0:
                wrong.append((p.id, r.reason, gm))
            if r.status is Status.FALSIFIED:
                cx = Counterexample.from_dict(r.payload["counterexample"])
                ok, _, _ = recheck(p, cx.x)
                assert ok, p.id
    print(f"\n12 problems: {dict(counts)}; activation split used in {split_seen}")
    assert not wrong, f"WRONG CERTIFICATION: {wrong}"
    assert split_seen > 0, "no problem needed an activation split — test does not exercise BaB on the rewritten ReLU"


def test_leakyrelu_support_rows(tmp_path):
    assert all(SUPPORT.get((e, "LeakyRelu"), False) for e in ABSTRACTIONS)
    assert all(SUPPORT.get((e, "LeakyRelu"), False) for e in LEAVES)
    assert "LeakyRelu" in SUPPORTED_OPS and "LeakyRelu" in LEAF_OPS and "LeakyRelu" not in FORWARD_ONLY_OPS
    path = save(leakyrelu_net(0)[0], tmp_path / "lr.onnx")
    g = load_graph(path)
    for e in ABSTRACTIONS:
        check_support(g, e)
        for leaf in LEAVES:
            check_support(g, e, leaf)
    with pytest.raises(Unsupported) as ei:  # 펼치지 않은 원 그래프를 추상화에 넘기면 거부
        check_support(load_graph(path, lower=False), "crown")
    assert ei.value.op == "LeakyRelu"
