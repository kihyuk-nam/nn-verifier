"""순서 10-2·10-3 — BaB 루프 배치(batch_k) 등가성·건전성(HANDOFF-10 §0 10-2·10-3, §2.2·§2.3).

보장하는 것: (1) test_batch_k1_identical — batch_k=1과 기본(None → cpu 1)의 verify 결과가 판정·reason·bound·tree·stats(시간 키 외)까지
  같다(toy, VNN-COMP test 벤치마크의 test_unsat(입력 분할·활성 분할)·test_sat). (2) test_batch_sound — K = 8 CPU에서 무작위 소형 망
  (입력 2, 경계 근처 명세로 BaB를 강제)의 VERIFIED가 격자 201² 최소 m > 0과 모순되지 않고(잘못된 인증 0), K = 1이 VERIFIED·FALSIFIED면
  K = 8도 같은 판정·같은 L_root(verify 수준 등가성; 트리·조각 수는 비교하지 않음 — §2.3 설계상 차이). (3) --batch-k CLI 파싱.
보장하지 않는 것: K > 1의 트리·조각 수·시간 동일성, TIMEOUT·UNKNOWN 판정의 K 간 일치(예산 소진 시점이 다르다), CUDA(OOM 반감) 경로.
"""

from __future__ import annotations

import json
from collections import Counter

import numpy as np
import torch
from onnx import helper

from _nets import make_model, save
from conftest import benchmark_dir
from conftest import testbench_problem as tb_problem
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.attack import Pgd
from nn_verifier.bab import Budget, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Counterexample, Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem

torch.set_num_threads(2)


def _strip(o):
    """시간·메모리 키(…_s — stats.batch.overshoot_s 포함, …bytes…)를 재귀적으로 뺀 사본."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (isinstance(k, str) and (k.endswith("_s") or "bytes" in k))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _rt(o):
    """JSON 왕복(result.json과 같은 직렬화 — 튜플·numpy 스칼라를 같은 꼴로)."""
    return json.loads(json.dumps(o, default=lambda v: v.tolist() if hasattr(v, "tolist") else str(v)))


def _view(r) -> dict:
    pl = r.payload
    return _rt(
        {
            "status": r.status.value,
            "reason": r.reason,
            "bound": _strip(pl.get("bound", {})),
            "tree": pl.get("tree"),
            "stats": _strip(pl.get("stats", {})),
        }
    )


def _k1_cases(toy_problem):
    """(이름, Problem, verify 키워드) — 매 실행마다 새 추상화·공격 객체(상태 공유 없음)."""
    cases = [("toy", toy_problem, dict(inter="ibp", split="activation", budget=(30, 5000), attack="pgd"))]
    d = benchmark_dir("test")
    if d is not None:
        pu, ps = tb_problem(d, "test_unsat"), tb_problem(d, "test_sat")
        # test_unsat은 뿌리 공격이 시간 상한(timeout × 0.1)으로 끝나 재시작 수가 실행마다 다르다(K와 무관한 비결정성) → 공격 없이 비교
        cases += [
            ("test_unsat/input", pu, dict(split="auto", budget=(60, 5000), attack=None)),
            ("test_unsat/activation", pu, dict(split="activation", budget=(60, 120), attack=None)),  # max_domains로 끊음(시간 무관)
            ("test_sat", ps, dict(split="auto", budget=(30, 5000), attack="pgd")),
        ]
    return cases


def _run(problem, kw, batch_k):
    to, md = kw["budget"]
    attack = Pgd(step_frac=0.01) if kw["attack"] == "pgd" else None
    return verify(
        problem,
        abstraction=CrownAbstraction(beta_iters=20),
        attack=attack,
        budget=Budget(to, md),
        split=kw["split"],
        inter=kw.get("inter", "crown"),
        batch_k=batch_k,
    )


def test_batch_k1_identical(toy_problem):
    """K = 1 명시 vs 기본(None → cpu 1): 판정·reason·bound·tree·stats(시간 키 외) 비트 동일(HANDOFF-10 §2.2 첫 줄)."""
    seen = []
    for name, p, kw in _k1_cases(toy_problem):
        a, b = _run(p, kw, 1), _run(p, kw, None)
        assert a.scope["batch_k"] == 1 and b.scope["batch_k"] == 1, name
        va, vb = _view(a), _view(b)
        if "batch" in a.payload.get("stats", {}):  # 뿌리에서 끝나면(root_bound·attack) stats.batch 없음
            assert a.payload["stats"]["batch"]["k"] == 1 and b.payload["stats"]["batch"]["k"] == 1, name
        assert va == vb, name
        seen.append((name, a.status.value, a.reason, a.payload.get("stats", {}).get("domains")))
    print("\n" + "\n".join(map(str, seen)))
    assert seen[0][1] == "verified"  # toy: BaB로 증명(공허하지 않은 비교)


# ---------------------------------------------------------------- K = 8 건전성·verify 수준 등가성


def _net(rng):
    """입력 2, 은닉층 2~3, 폭 6~12의 Gemm-Relu 사슬(BaB가 수십~수백 조각 돌 만한 크기)."""
    n_layers, n_out = int(rng.integers(2, 4)), int(rng.integers(1, 4))
    dims = [2] + [int(rng.integers(6, 13)) for _ in range(n_layers)] + [n_out]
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
    return make_model(nodes, inits, [1, 2]), n_out


def _grid(box: Box) -> np.ndarray:
    g0, g1 = (np.linspace(box.lo[i], box.hi[i], 201) for i in range(2))
    return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)


def _problems(rng, tmp_path, n: int):
    """경계 근처 명세: 행 i의 d_i = 격자 최소(C_i·y) − δ_i. δ > 0(폭의 1~5%)이면 격자에서 참(BaB가 필요할 만큼 빠듯), δ < 0이면 거짓."""
    out = []
    for i in range(n):
        model, n_out = _net(rng)
        g = load_graph(save(model, tmp_path / f"k{i}.onnx"))
        c = rng.uniform(-1, 1, 2)
        eps = float(rng.choice([0.25, 0.5, 1.0]))
        box = Box(c - eps, c + eps)
        rows = int(rng.integers(1, 3))
        C = rng.normal(size=(rows, n_out))
        v = g.forward(_grid(box)) @ C.T  # (격자, rows)
        width = v.max(0) - v.min(0) + 1e-9
        sign = 1.0 if i % 4 != 3 else -1.0  # 4개 중 1개는 거짓 명세(FALSIFIED 경로)
        d = v.min(0) - sign * rng.uniform(0.01, 0.05, rows) * width
        out.append(Problem(g, box, [Objective(C, d)], f"k{i}"))
    return out


def _grid_min(problem: Problem) -> float:
    y = problem.graph.forward(_grid(problem.input_set))
    return float(np.min([o.value(y) for o in problem.objectives], axis=0).min())


def _verify_k(p, k, split):
    return verify(p, abstraction=CrownAbstraction(beta_iters=10), attack=Pgd(steps=50, restarts=3), budget=Budget(60, 200), split=split, batch_k=k)


def test_batch_sound(tmp_path):
    rng = np.random.default_rng(20261012)
    wrong, mism, branched, counts, rows = [], [], 0, Counter(), []
    for i, p in enumerate(_problems(rng, tmp_path, 16)):
        split = "activation" if i % 2 == 0 else "input"
        gm = _grid_min(p)
        r1, r8 = _verify_k(p, 1, split), _verify_k(p, 8, split)
        for k, r in ((1, r1), (8, r8)):
            if r.status is Status.VERIFIED and gm <= 0:
                wrong.append((p.id, split, k, r.reason, gm))
            if r.status is Status.FALSIFIED:
                assert recheck(p, Counterexample.from_dict(r.payload["counterexample"]).x)[0], (p.id, k)
        assert r8.scope["batch_k"] == 8
        st8 = r8.payload.get("stats", {})
        if "batch" in st8:
            assert st8["batch"]["k"] == 8
            if st8["batch"]["batches"] >= 1:
                branched += 1
        if r1.status in (Status.VERIFIED, Status.FALSIFIED):
            L1, L8 = r1.payload.get("bound", {}).get("L_root"), r8.payload.get("bound", {}).get("L_root")
            if r8.status is not r1.status or L1 != L8:
                mism.append((p.id, split, r1.status.value, r8.status.value, L1, L8))
        counts[(r1.status.value, r8.status.value)] += 1
        rows.append(
            f"{p.id:4s} {split:10s} gm={gm:+.4f} K1 {r1.status.value}/{r1.reason}/{r1.payload.get('stats', {}).get('domains')} "
            f"K8 {r8.status.value}/{r8.reason}/{st8.get('domains')} batches={st8.get('batch', {}).get('batches')}"
        )
    print("\n" + "\n".join(rows) + f"\n(K1, K8) status pairs: {dict(counts)}; branched with K=8: {branched}")
    assert not wrong, f"WRONG CERTIFICATION: {wrong}"
    assert not mism, f"K=1 vs K=8 verify-level mismatch: {mism}"
    assert branched >= 1


def test_batch_k_cli():
    from nn_verifier.run import build_parser

    assert build_parser().parse_args(["x.onnx", "y.vnnlib", "--batch-k", "8"]).batch_k == 8
    assert build_parser().parse_args(["x.onnx", "y.vnnlib"]).batch_k is None
