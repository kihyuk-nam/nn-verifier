"""순서 14-3 G3 — attack-only 모드(HANDOFF-14 §2.3, DECISIONS -151): forward 전용 op(Sign 등)가 든 망은 (1) 절대 VERIFIED가 아니다 —
위반 불가능한 명세(toy unsat)에서도 결과 ∈ {unknown(no_abstraction), falsified}, scope.mode = "attack_only", payload.forward_only_ops
(test_forward_only_never_verified) (2) 공격이 찾은 점은 recheck(onnxruntime) 통과 뒤에만 falsified이고 out.txt는 sat + 반례
(test_forward_only_recheck) (3) prepare()는 Result(UNKNOWN, no_abstraction) (4) run_instance CLI 경로(--attack none 포함)도 같다."""

from __future__ import annotations

import numpy as np
import pytest
from onnx import helper

from _nets import make_model, save
from nn_verifier.attack.apgd import Apgd
from nn_verifier.bab.loop import Budget, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.model.support import FORWARD_ONLY_OPS, ForwardOnly, check_support
from nn_verifier.prepare import prepare
from nn_verifier.result import Status, recheck
from nn_verifier.run import run_instance
from nn_verifier.spec.types import Box, Objective, Problem


def _sign_net(seed: int = 0, n_in: int = 3, hidden: int = 6, n_out: int = 2):
    """Gemm → Sign → Add(상수) → Sign → Gemm (traffic_signs의 BNN 꼴, opset 15)."""
    rng = np.random.default_rng(seed)
    W0 = rng.normal(size=(hidden, n_in)).astype(np.float32)
    b0 = rng.normal(size=hidden).astype(np.float32)
    W1 = rng.normal(size=(n_out, hidden)).astype(np.float32)
    b1 = rng.normal(size=n_out).astype(np.float32)
    c = rng.normal(size=hidden).astype(np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z0"], transB=1),
        helper.make_node("Sign", ["z0"], ["s0"]),
        helper.make_node("Add", ["s0", "c"], ["a0"]),
        helper.make_node("Sign", ["a0"], ["s1"]),
        helper.make_node("Gemm", ["s1", "W1", "b1"], ["y"], transB=1),
    ]
    return make_model(nodes, {"W0": W0, "b0": b0, "W1": W1, "b1": b1, "c": c}, [1, n_in], opset=15)


def _problem(g, lo, hi, C, d):
    return Problem(
        g, Box(np.full(g.input_dim, lo, float), np.full(g.input_dim, hi, float)), [Objective(np.asarray(C, float), np.asarray(d, float))], "fo"
    )


def test_forward_only_never_verified(tmp_path):
    g = load_graph(save(_sign_net(), tmp_path / "sign.onnx"))
    assert "Sign" in FORWARD_ONLY_OPS
    with pytest.raises(ForwardOnly) as ei:
        check_support(g, "crown", None)
    assert ei.value.ops == ["Sign"]
    # 위반 불가능한 명세: 출력 y0 ≤ −1e6 (toy unsat) — 증명할 수 없으므로 unknown이어야 하고 verified는 절대 아님
    p = _problem(g, -1.0, 1.0, [[1.0, 0.0]], [-1e6])
    for attack in (Apgd(seed=0, samples=200), None):
        r = verify(p, None, "auto", "crown", None, attack, Budget(2.0), inter="crown")
        assert r.status in (Status.UNKNOWN, Status.FALSIFIED) and r.status is not Status.VERIFIED
        assert r.status is Status.UNKNOWN and r.reason == "no_abstraction", (r.status, r.reason)
        assert r.scope["mode"] == "attack_only" and r.scope["forward_only_ops"] == ["Sign"]
        assert r.payload["forward_only_ops"] == ["Sign"] and r.payload["stats"]["inter"]["skipped"] == "attack_only"
        assert r.payload["stats"]["domains"] == 0 and "counterexample" not in r.payload
        assert r.to_vnncomp() == "unknown"
    # 위반 항이 없는 명세도 verified를 주장하지 않는다(모드의 규약)
    p0 = Problem(g, Box(-np.ones(g.input_dim), np.ones(g.input_dim)), [], "fo0")
    r = verify(p0, None, "auto", "crown", None, Apgd(seed=0, samples=50), Budget(1.0), inter="crown")
    assert r.status is Status.UNKNOWN and r.reason == "no_abstraction"
    # prepare()도 abstraction을 만들지 않는다
    out = prepare(p, "crown")
    assert out.status is Status.UNKNOWN and out.reason == "no_abstraction" and out.payload["forward_only_ops"] == ["Sign"]


def test_forward_only_recheck(tmp_path):
    g = load_graph(save(_sign_net(), tmp_path / "sign.onnx"))
    # 위반 가능한 명세: y0 − y1 ≤ 0 이 성립하는 점이 상자 안에 있도록 상자를 넓게
    xs = np.random.default_rng(1).uniform(-3, 3, (2000, g.input_dim))
    ys = g.forward(xs)
    assert (ys[:, 0] - ys[:, 1] <= 0).any(), "toy에 위반점이 있어야 한다"
    p = _problem(g, -3.0, 3.0, [[1.0, -1.0]], [0.0])
    r = verify(p, None, "auto", "crown", None, Apgd(seed=0, samples=2000), Budget(10.0), inter="crown")
    assert r.status is Status.FALSIFIED and r.reason == "attack" and r.scope["mode"] == "attack_only"
    cex = r.payload["counterexample"]
    x = np.asarray([float(v) for v in cex["x"]])
    ok, k, y = recheck(p, x)
    assert ok and k == 0 and float(y[0] - y[1]) <= 1e-4
    assert r.to_vnncomp().startswith("sat")
    assert r.payload["attack"]["runs"] == 1 and r.payload["stats"]["domains"] == 0


def test_forward_only_run_instance(tmp_path):
    """CLI/일괄 실행 경로(run_instance): 지원 검사가 ForwardOnly를 통과시키고 verify가 attack-only로 판정한다; --attack none이면 unknown."""
    onnx_p = save(_sign_net(), tmp_path / "sign.onnx")
    g = load_graph(onnx_p)
    n = g.input_dim
    spec = "\n".join(
        [f"(declare-const X_{i} Real)" for i in range(n)]
        + [f"(declare-const Y_{j} Real)" for j in range(2)]
        + [f"(assert (>= X_{i} -3.0))\n(assert (<= X_{i} 3.0))" for i in range(n)]
        + ["(assert (<= (- Y_0 Y_1) 0.0))"]
    )
    vp = tmp_path / "p.vnnlib"
    vp.write_text(spec, encoding="utf-8")
    res, cases, info = run_instance(
        onnx_p, vp, abstraction="crown", attack="apgd", samples=2000, timeout=10.0, vnncomp_out=tmp_path / "out.txt", json_path=tmp_path / "out.json"
    )
    assert res.status is Status.FALSIFIED and (tmp_path / "out.txt").read_text(encoding="utf-8").startswith("sat")
    res2, _, _ = run_instance(onnx_p, vp, abstraction="crown", attack="none", timeout=2.0)
    assert res2.status is Status.UNKNOWN and res2.reason == "no_abstraction" and res2.scope["mode"] == "attack_only"


def test_attack_only_scope_cleanup(tmp_path):
    """15-5(DECISIONS -158 (3)): attack-only scope에는 bound·BaB 키(ATTACK_ONLY_SCOPE_DROP)가 없고 arithmetic은 attack-only 문구다.
    남는 키 = arithmetic·attack·samples·timeout_s·mode·forward_only_ops·attack_surrogate(+ run_instance는 attack_cfg). 공격 기록
    payload.attack.history도 남는다(시간 예산 뿌리 공격). ReLU 경로 scope는 그대로(abstraction·inter 등 유지)."""
    from nn_verifier.bab.loop import ATTACK_ONLY_ARITHMETIC, ATTACK_ONLY_SCOPE_DROP

    g = load_graph(save(_sign_net(), tmp_path / "sign.onnx"))
    p = _problem(g, -1.0, 1.0, [[1.0, 0.0]], [-1e6])
    r = verify(
        p,
        None,
        "auto",
        "crown",
        None,
        Apgd(seed=0, samples=200),
        Budget(1.0),
        inter="crown",
        local_search=True,
        cand_extra="rows",
        dump_open=3,
        sat_margin=0.0,
    )
    assert r.status is Status.UNKNOWN and r.reason == "no_abstraction"
    assert not set(ATTACK_ONLY_SCOPE_DROP) & set(r.scope), sorted(r.scope)
    assert r.scope["arithmetic"] == ATTACK_ONLY_ARITHMETIC
    assert ATTACK_ONLY_ARITHMETIC == (
        "model float32; attack-only (no bound propagation); counterexample recheck onnxruntime float32; no directed rounding"
    )
    assert sorted(r.scope) == sorted(["arithmetic", "attack", "samples", "timeout_s", "mode", "forward_only_ops", "attack_surrogate"]), sorted(
        r.scope
    )
    assert r.scope["mode"] == "attack_only" and r.scope["attack"] == "apgd" and r.scope["samples"] == 200
    assert r.scope["timeout_s"] == 1.0
    att = r.payload["attack"]
    assert att["history"] and att["last_improve_r"] == att["history"][-1]["r"]
    # run_instance 경로: attack_cfg는 남고 bound·BaB 키는 없다
    onnx_p = save(_sign_net(), tmp_path / "sign2.onnx")
    n = g.input_dim
    spec = "\n".join(
        [f"(declare-const X_{i} Real)" for i in range(n)]
        + [f"(declare-const Y_{j} Real)" for j in range(2)]
        + [f"(assert (>= X_{i} -1.0))\n(assert (<= X_{i} 1.0))" for i in range(n)]
        + ["(assert (<= Y_0 -1000000.0))"]
    )
    vp = tmp_path / "p.vnnlib"
    vp.write_text(spec, encoding="utf-8")
    res, _, _ = run_instance(onnx_p, vp, abstraction="crown", attack="apgd", samples=200, timeout=1.0)
    assert res.scope["mode"] == "attack_only" and "attack_cfg" in res.scope and res.scope["arithmetic"] == ATTACK_ONLY_ARITHMETIC
    assert not set(ATTACK_ONLY_SCOPE_DROP) & set(res.scope), sorted(res.scope)
    print(f"\nattack-only scope keys (run_instance): {sorted(res.scope)}")
    # ReLU 경로: scope 불변(키가 남아 있음)
    from conftest import _load_make_toy

    paths = _load_make_toy().write_toy(tmp_path / "toy")
    rr, _, _ = run_instance(paths[0], paths[1], attack="apgd", inter="ibp", timeout=5.0)
    assert "mode" not in rr.scope and {"abstraction", "inter", "beta_iters", "split", "engine", "batch_k"} <= set(rr.scope)


def _softmax_net(seed: int = 3, n_in: int = 3, hidden: int = 8, n_out: int = 4, scale: float = 60.0):
    """Gemm → Relu → Gemm(큰 가중치 → 포화) → Softmax(axis −1), opset 13. 확률 여유가 1.0으로 포화되는 꼴(traffic_signs 교훈)."""
    rng = np.random.default_rng(seed)
    W0 = rng.normal(size=(hidden, n_in)).astype(np.float32)
    b0 = rng.normal(size=hidden).astype(np.float32)
    W1 = (scale * rng.normal(size=(n_out, hidden))).astype(np.float32)
    b1 = np.zeros(n_out, np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z0"], transB=1),
        helper.make_node("Relu", ["z0"], ["h0"]),
        helper.make_node("Gemm", ["h0", "W1", "b1"], ["z"], transB=1),
        helper.make_node("Softmax", ["z"], ["y"], axis=-1),
    ]
    return make_model(nodes, {"W0": W0, "b0": b0, "W1": W1, "b1": b1}, [1, n_in], opset=13)


def test_softmax_logit_surrogate(tmp_path):
    """출력 Softmax + argmax 명세: 공격은 logit 여유를 쓰고(scope.attack_surrogate), 반례는 원 모델 recheck를 통과하며, 조건이 어긋나면
    (d ≠ 0 또는 세 성분 행) 대체하지 않는다."""
    from nn_verifier.bab.loop import softmax_logit_surrogate

    g = load_graph(save(_softmax_net(), tmp_path / "sm.onnx"))
    xs = np.random.default_rng(5).uniform(-2, 2, (4000, g.input_dim))
    ys = g.forward(xs)
    c = int(np.bincount(np.argmax(ys, 1)).argmax())  # 가장 흔한 top class c; 명세 = "c가 최대"(위반 = 어떤 j: y_j ≥ y_c)
    assert (np.argmax(ys, 1) != c).any(), "toy에 위반점이 있어야 한다"
    objs = []
    for j in range(ys.shape[1]):
        if j != c:
            C = np.zeros((1, ys.shape[1]))
            C[0, j], C[0, c] = -1.0, 1.0  # m = y_c − y_j ≤ 0 ⇔ y_j ≥ y_c
            objs.append(Objective(C, [0.0]))
    p = Problem(g, Box(np.full(g.input_dim, -2.0), np.full(g.input_dim, 2.0)), objs, "sm")
    sur = softmax_logit_surrogate(p)
    assert sur is not None and sur.graph.output_name == "z" and sur.graph.onnx_bytes is p.graph.onnx_bytes
    r = verify(p, None, "auto", "crown", None, Apgd(seed=0, samples=500), Budget(10.0), inter="crown")
    assert r.scope["mode"] == "attack_only" and r.scope["attack_surrogate"] == "softmax_logits"
    assert r.status is Status.FALSIFIED, (r.status, r.reason)
    x = np.asarray([float(v) for v in r.payload["counterexample"]["x"]])
    ok, k, y = recheck(p, x)
    assert ok  # recheck는 원 ONNX(확률 출력)로 검사
    assert np.argmax(y) != c
    # 조건 위반 → 대체 없음
    C3 = np.zeros((1, ys.shape[1]))
    C3[0, 0], C3[0, 1], C3[0, 2] = 1.0, -0.5, -0.5
    assert softmax_logit_surrogate(Problem(g, p.input_set, [Objective(C3, [0.0])], "a")) is None
    assert softmax_logit_surrogate(Problem(g, p.input_set, [Objective(objs[0].C, [0.1])], "b")) is None
