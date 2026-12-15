"""HANDOFF-21 21-2 (DECISIONS -242 · -243) — verified 직전 onnxruntime float32 후보 탐색(--ort-search, attack.ort_search).

장난감 망(상쇄 오차가 나는 normalizer 꼴): 입력 x ∈ [1, 2](1-D), h = ReLU([x, x − 1]), y = c·h₀ − c·h₁, c = float32(100.001)
  = 100.0009994506836. 실수로는 y = c(상수)이고 반례 조건 y ≥ T = 100.001의 실수 margin m = T − c = +5.493e-07 > 0(CROWN 뿌리 하한도
  같은 값 → verified "root_bound"). onnxruntime float32에서는 c·x − c·(x − 1)의 반올림이 남아 상자 안 일부 점이 m ≤ 0.
  실측(2026-12-04, Windows 11 · Python 3.12.10 · onnxruntime 1.30.0 · numpy 2.5.3, 이 환경): 상자 균등 난수 200,000점 중 반례 비율
  **18.08 %**, 최소 m = −7.08e-06(묶음 평가 = 단건 평가 2,000점 일치). T = 100.00101(실수 margin +1.05e-05)이면 반례 0 %(최소 m +2.92e-06).
  다른 플랫폼에서 onnxruntime이 상쇄 오차를 내지 않으면(반례 비율 0) 그 단언 시험은 skip한다.

test_ort_search_off_identical: 옵션 없음 = mode "off" = run_instance(ort_search="off") — payload·stats·scope 같음(시간 키 제외), ort_search 키 없음.
test_ort_search_toy_finds: 장난감 망 — off verified, always falsified("ort_search", 반례 recheck 통과), rejected는 신호 A(재검사에서 떨어진
  후보를 내는 고정 공격 stub)가 있을 때 falsified, 신호 A가 없으면 발동하지 않고 verified.
test_ort_search_no_new_verified: off에서 verified가 아닌 결과(falsified · unknown)는 켜도 같은 판정이고 ort_search 키가 없음.
test_ort_search_deadline: 반례 없는 망(T = 100.00101)에서 n 큼 · frac 1 → 시간 몫까지 돌고 전체 시간이 timeout + 여유 안; 남은 시간 0이면 평가 0회.
test_ort_search_repro: 같은 seed → 같은 후보(gen_box · gen_neighbors · search가 내는 점), 다른 seed → 다른 후보.
test_ort_search_options: VerifyOptions flat ↔ 구조 왕복에 ort_search 세 키, to_verify_kwargs(off = None), CLI 파싱 · presets_to_opts(켰을 때만 키).
"""

from __future__ import annotations

import time

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.attack import Candidate, Pgd
from nn_verifier.attack import ort_search as osm
from nn_verifier.bab import Budget, verify
from nn_verifier.bab.loop import BabResult, _ort_search_result
from nn_verifier.model.graph import load_graph
from nn_verifier.options import OrtSearchOptions, VerifyOptions
from nn_verifier.result import Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem

C = 100.001
T_SAT = 100.001  # float32 실행에서 반례가 있는 문턱
T_UNSAT = 100.00101  # 반례가 없는 문턱
TIME_KEYS = {"time_s", "budget_s", "sample_time_s", "stage1_s", "t_s", "last_improve_s", "timeout_s", "root_bound_s", "prepare_s", "overshoot_s"}


def _normalizer_onnx(c: float = C) -> onnx.ModelProto:
    W1 = np.array([[1.0], [1.0]], np.float32)
    b1 = np.array([0.0, -1.0], np.float32)
    W2 = np.array([[c, -c]], np.float32)
    b2 = np.zeros(1, np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["h"], transB=1),
        helper.make_node("Relu", ["h"], ["r"]),
        helper.make_node("Gemm", ["r", "W2", "b2"], ["y"], transB=1),
    ]
    g = helper.make_graph(
        nodes,
        "normalizer",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["N", 1])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, None)],
        [numpy_helper.from_array(a, n) for n, a in (("W1", W1), ("b1", b1), ("W2", W2), ("b2", b2))],
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", 13)])
    m.ir_version = 7
    return m


@pytest.fixture(scope="module")
def norm_graph(tmp_path_factory):
    p = tmp_path_factory.mktemp("ort_search") / "normalizer.onnx"
    onnx.save(_normalizer_onnx(), p)
    return load_graph(p)


def _problem(graph, T: float, lo: float = 1.0, hi: float = 2.0) -> Problem:
    return Problem(graph, Box([lo], [hi]), [Objective([[-1.0]], [-T])], "norm")  # 위반 ⇔ −y + T ≤ 0 ⇔ y ≥ T


def _sat_rate(problem, k: int = 4096) -> float:
    X = osm.gen_box(osm.make_rng(123), k, *osm.f32_box(problem))
    return float(np.mean(osm.margins(problem, osm.OrtEval(problem.graph)(X)) <= 0.0))


class _RejectStub:
    """재검사에서 떨어지는 후보를 하나 내는 고정 공격(신호 A 시험용): x = 1.0에서 onnxruntime y = c < T라 위반이 아니지만 U = −1로 낸다."""

    name, seed, samples, restarts = "stub", 0, 0, 1

    def __init__(self, x):
        self.x, self.best, self.last_stats = x, None, {}

    def run(self, problem, domain, time_s=None, patience=20, state=None, **kw):
        self.best = Candidate(np.array(self.x, np.float64), -1.0, 0)
        self.last_stats = {"name": "stub", "steps": 0, "restarts": 1, "samples": 0, "time_s": 0.0, "stop": "found"}
        return self.best, None


def _run(problem, attack=None, mode=None, timeout=10.0, max_domains=1000, **kw):
    o = None if mode is None else {"mode": mode, "n": kw.pop("n", 1000), "frac": kw.pop("frac", 0.05)}
    return verify(problem, abstraction=CrownAbstraction(beta_iters=20), attack=attack, budget=Budget(timeout, max_domains), ort_search=o, **kw)


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in TIME_KEYS}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def test_ort_search_off_identical(toy_problem, toy_paths):
    def run(**kw):
        return verify(
            toy_problem,
            abstraction=CrownAbstraction(beta_iters=20),
            attack=Pgd(step_frac=0.01, steps=20, restarts=2),
            budget=Budget(60, 5000),
            split="auto",
            **kw,
        )

    a, b = run(), run(ort_search={"mode": "off", "n": 5, "frac": 0.5})
    assert a.status is b.status is Status.VERIFIED and a.reason == b.reason
    assert _strip(a.payload) == _strip(b.payload) and _strip(a.scope) == _strip(b.scope)
    assert "ort_search" not in a.payload["stats"] and "ort_search" not in b.payload["stats"] and "ort_search" not in b.scope
    from nn_verifier.run import run_instance

    r1, c1, _ = run_instance(toy_paths[0], toy_paths[1], attack="pgd", timeout=20, inter="ibp", samples=100)
    r2, c2, _ = run_instance(toy_paths[0], toy_paths[1], attack="pgd", timeout=20, inter="ibp", samples=100, ort_search="off", ort_search_n=7)
    assert r1.status is r2.status and _strip(r1.scope) == _strip(r2.scope)
    assert [_strip(c.payload) for c in c1] == [_strip(c.payload) for c in c2]
    assert all("ort_search" not in c.payload.get("stats", {}) for c in c2)


def test_ort_search_toy_finds(norm_graph):
    p = _problem(norm_graph, T_SAT)
    if _sat_rate(p) == 0.0:
        pytest.skip("onnxruntime on this platform shows no cancellation error on the toy normalizer")
    off = _run(p)
    assert off.status is Status.VERIFIED and off.reason == "root_bound" and off.payload["bound"]["L_root"] > 0
    on = _run(p, mode="always")
    assert on.status is Status.FALSIFIED and on.reason == "ort_search"
    st = on.payload["stats"]["ort_search"]
    assert st["triggered"] and st["trigger_reason"] == "always" and st["hit"] and st["m"] <= 0 and st["evals"] >= 1
    assert st["replaced"] == {"status": "verified", "reason": "root_bound"} and on.payload["tree"][0]["status"] == "ort_search_falsified"
    x = np.array([float(v) for v in on.payload["counterexample"]["x"]])
    ok, k, y = recheck(p, x)
    assert ok and k == 0 and float(y[0]) >= T_SAT and 1.0 <= x[0] <= 2.0
    # rejected: 신호 A 없음(공격 없음) → 발동 안 함, verified 그대로
    no = _run(p, mode="rejected")
    assert no.status is Status.VERIFIED and no.payload["stats"]["ort_search"]["triggered"] is False
    assert "evals" not in no.payload["stats"]["ort_search"]
    # rejected: 공격 후보가 재검사에서 떨어짐(신호 A) → 발동, falsified; off면 같은 공격으로도 verified
    stub_off = _run(p, attack=_RejectStub([1.0]))
    assert stub_off.status is Status.VERIFIED and stub_off.payload["attack"]["rejected"] == 1
    rej = _run(p, attack=_RejectStub([1.0]), mode="rejected")
    assert rej.status is Status.FALSIFIED and rej.reason == "ort_search"
    sr = rej.payload["stats"]["ort_search"]
    assert sr["trigger_reason"] == "signal_a" and sr["signal"]["attack"] == 1 and sr["seeds"] >= 1
    assert recheck(p, np.array([float(v) for v in rej.payload["counterexample"]["x"]]))[0]


def test_ort_search_no_new_verified(norm_graph):
    # falsified(공격이 찾음)는 켜도 falsified, ort_search 키 없음
    p = _problem(norm_graph, T_SAT)
    att = lambda: Pgd(step_frac=0.01, steps=20, restarts=2)  # noqa: E731
    f_off, f_on = _run(p, attack=att()), _run(p, attack=att(), mode="always")
    assert f_off.status is f_on.status and f_on.status is not Status.VERIFIED and f_off.reason == f_on.reason
    assert "ort_search" not in f_on.payload["stats"]
    # unknown(max_domains): 상자 [0, 2]는 ReLU(x − 1)이 불안정해 뿌리 하한 ≤ 0 — 조각 1개 상한이면 verified 아님(반례가 있어도 건드리지 않음)
    q = _problem(norm_graph, T_SAT, lo=0.0, hi=2.0)
    u_off, u_on = _run(q, max_domains=1), _run(q, max_domains=1, mode="always")
    assert u_off.status is not Status.VERIFIED and u_on.status is u_off.status and u_on.reason == u_off.reason
    assert "ort_search" not in u_on.payload["stats"]
    # timeout: 예산 0에 가까움 → verified 아님
    t_off, t_on = _run(q, timeout=1e-4), _run(q, timeout=1e-4, mode="always")
    assert t_on.status is t_off.status and t_on.status is not Status.VERIFIED


def test_ort_search_deadline(norm_graph):
    p = _problem(norm_graph, T_UNSAT)
    timeout = 1.0
    t0 = time.perf_counter()
    r = _run(p, mode="always", timeout=timeout, n=10**9, frac=1.0)
    wall = time.perf_counter() - t0
    st = r.payload["stats"]["ort_search"]
    assert r.status is Status.VERIFIED and st["triggered"] and not st["hit"] and st["stop"] == "deadline" and st["evals"] > 0
    assert st["budget_s"] <= timeout and r.time_s <= timeout + 0.25 and wall <= timeout + 0.5
    # 남은 시간 0 → 평가 0회(판정 그대로)
    b = Budget(1e-3, 10)
    time.sleep(0.01)
    br = BabResult(Status.VERIFIED, "root_bound", stats={})
    out = _ort_search_result(p, br, None, None, None, {"mode": "always", "n": 1000, "frac": 1.0, "seed": 0}, b)
    st0 = out.stats["ort_search"]
    assert out.status is Status.VERIFIED and st0["evals"] == 0 and st0["stop"] == "deadline" and st0["budget_s"] == 0.0
    # 모듈 수준: deadline이 지났으면 아무것도 yield하지 않고 평가 0회
    s: dict = {}
    assert list(osm.search(p, [], 100, time.perf_counter() - 1.0, osm.make_rng(0), s)) == [] and s["evals"] == 0


def test_ort_search_repro(norm_graph):
    p = _problem(norm_graph, T_SAT)
    a, b = osm.f32_box(p)
    assert np.array_equal(osm.gen_box(osm.make_rng(5), 64, a, b), osm.gen_box(osm.make_rng(5), 64, a, b))
    seeds = np.array([[1.5]], np.float32)
    n1, n2 = osm.gen_neighbors(osm.make_rng(5), seeds, 64, a, b), osm.gen_neighbors(osm.make_rng(5), seeds, 64, a, b)
    assert np.array_equal(n1, n2) and n1.dtype == np.float32 and np.all((n1 >= 1.0) & (n1 <= 2.0))
    assert not np.array_equal(osm.gen_box(osm.make_rng(5), 64, a, b), osm.gen_box(osm.make_rng(6), 64, a, b))

    def pts(seed):
        s: dict = {}
        out = [h["x"].tolist() for hs in osm.search(p, [np.array([1.5])], 600, time.perf_counter() + 60, osm.make_rng(seed), s) for h in hs]
        return out, s["evals"]

    (x1, e1), (x2, e2) = pts(9), pts(9)
    assert x1 == x2 and e1 == e2 == 600


def test_ort_search_options():
    o = VerifyOptions.from_kwargs(ort_search="rejected", ort_search_n=50, ort_search_frac=0.2, seed=3)
    f = o.flat()
    assert f["ort_search"] == "rejected" and f["ort_search_n"] == 50 and f["ort_search_frac"] == 0.2
    assert o.ort_search == OrtSearchOptions("rejected", 50, 0.2) and VerifyOptions.from_kwargs(**f) == o
    assert o.to_verify_kwargs()["ort_search"] == {"mode": "rejected", "n": 50, "frac": 0.2, "seed": 3}
    d = VerifyOptions.from_kwargs()
    assert d.flat()["ort_search"] == "off" and d.to_verify_kwargs()["ort_search"] is None
    with pytest.raises(ValueError):
        osm.ort_search_config({"mode": "sometimes"})
    with pytest.raises(ValueError):
        osm.ort_search_config({"mode": "always", "frac": 1.5})
    assert osm.ort_search_config({"mode": "off"}) is None and osm.ort_search_config(None) is None
    from nn_verifier.io.vnncomp import presets_to_opts
    from nn_verifier.run import build_parser

    ns = build_parser().parse_args(["a", "b", "--ort-search", "always", "--ort-search-n", "20", "--ort-search-frac", "0.1"])
    assert (ns.ort_search, ns.ort_search_n, ns.ort_search_frac) == ("always", 20, 0.1)
    base = presets_to_opts("default", extra_args=["--ort-search", "off"])  # off = no keys (CONFIG column as before 21-2)
    assert "ort_search" not in base and "ort_search_n" not in base and "ort_search_frac" not in base
    on = presets_to_opts("default")  # DECISIONS -244: the default preset itself carries --ort-search rejected
    assert on == {**base, "ort_search": "rejected", "ort_search_n": 1000, "ort_search_frac": 0.05}
    assert presets_to_opts("default", extra_args=["--ort-search", "rejected"]) == on
