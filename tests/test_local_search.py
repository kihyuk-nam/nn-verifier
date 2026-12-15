"""순서 9e(HANDOFF-07 §7.2) — 뿌리 국소 세밀 탐색 `local_search`.

얕은 위반 영역을 심은 소형 망(입력 8, 상자 [−1, 1]⁸, 폭 w = 2): y = a + ε·Σᵢ(xᵢ − loᵢ) − b·ReLU(r − ‖x − x*‖₁),
x* = lo + 2e-3·w·e₀, r = 1.5e-3·w. 상자 위에서 깔때기(ε 항)의 최소점은 꼭짓점 lo(y = a > 0)이고 위반 영역(y ≤ 0)은 lo에서 e₀ 방향으로
1e-3·w~3.5e-3·w 떨어진 작은 L1 구 안뿐이다. 표본 최선점에서 APGD는 깔때기를 따라 lo로 내려가 멈추고(구 밖에서 구 항의 경사 0), lo는
구 중심에서 2e-3·w(구 가장자리에서 0.5e-3·w) 떨어진 점이다. 좌표 하강은 첫 반복에서 lo + 1e-3·w·e₀(구 안)을 시험해 찾는다.
- 켜면: FALSIFIED(reason local_search), recheck 통과, stats.local_search{hit True, U_start > 0, U_best ≤ 0}.
- 끄면: 같은 시드의 뿌리 공격은 못 찾는다(max_domains 1로 BaB를 막아 UNKNOWN) — 이 망이 "공격이 놓치는" 경우임을 확인.
- 끄면 비트 동일: toy·무작위 망 3개에서 local_search=False와 인자 생략의 결과(트리·L·판정·stats, 시간 키 제외)가 같고 키가 없다.
- attack=None이면 상자 중심에서 시작(start "center")하고 판정은 건전(VERIFIED 아님).
"""

from __future__ import annotations

import numpy as np
from onnx import helper

from _nets import make_model, random_chain_net, save
from test_cand_extra import _strip_times
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.attack import Apgd, Pgd
from nn_verifier.bab import Budget, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Counterexample, Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem

N, W = 8, 2.0
A_, EPS_, B_ = 0.01, 1.0, 100.0


def _planted(tmp_path) -> Problem:
    lo = -np.ones(N)
    xs = lo.copy()
    xs[0] += 2e-3 * W  # 위반 구 중심 x*
    r = 1.5e-3 * W
    I = np.eye(N)
    W1 = np.concatenate([I, -I, I]).astype(np.float32)  # u⁺ = ReLU(x − x*), u⁻ = ReLU(x* − x), v = ReLU(x − lo)
    b1 = np.concatenate([-xs, xs, -lo]).astype(np.float32)
    W2 = np.zeros((2, 3 * N), np.float32)
    W2[0, : 2 * N] = -1.0  # t = ReLU(r − ‖x − x*‖₁)
    W2[1, 2 * N :] = 1.0  # F = ReLU(Σ (x − lo))
    b2 = np.array([r, 0.0], np.float32)
    W3 = np.array([[-B_, EPS_]], np.float32)
    b3 = np.array([A_], np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["z1"], transB=1),
        helper.make_node("Relu", ["z1"], ["h1"]),
        helper.make_node("Gemm", ["h1", "W2", "b2"], ["z2"], transB=1),
        helper.make_node("Relu", ["z2"], ["h2"]),
        helper.make_node("Gemm", ["h2", "W3", "b3"], ["y"], transB=1),
    ]
    model = make_model(nodes, {"W1": W1, "b1": b1, "W2": W2, "b2": b2, "W3": W3, "b3": b3}, [1, N])
    g = load_graph(save(model, tmp_path / "planted.onnx"))
    return Problem(g, Box(lo, lo + W), [Objective(np.array([[1.0]]), np.array([0.0]))], "planted")


def _kw():
    return dict(split="input", abstraction=CrownAbstraction(beta_iters=0), attack=Apgd(seed=0, samples=20000), inter="crown")


def test_local_search(tmp_path, toy_problem):
    p = _planted(tmp_path)
    # 망 자체 확인: lo에서 y = a > 0, lo + 1e-3·w·e₀에서 y < 0 (float32 순전파)
    lo = p.input_set.lo
    probe = lo.copy()
    probe[0] += 1e-3 * W
    y = p.graph.forward(np.stack([lo, probe])).ravel()
    assert y[0] > 0 and y[1] < 0, y

    # 끄면: 뿌리 공격(표본 2만 + APGD)이 놓친다 — BaB는 max_domains 1로 막는다
    r_off = verify(p, budget=Budget(60, 1), **_kw())
    assert r_off.status is Status.UNKNOWN and r_off.reason == "max_domains", (r_off.status, r_off.reason)
    assert "local_search" not in r_off.payload["stats"] and r_off.scope["local_search"] is None
    U_attack = r_off.payload["attack"]["U_best"]
    assert U_attack > 0

    # 켜면: 공격 최선점 주변 좌표 하강이 찾는다 → recheck 통과한 반례, 사유 local_search
    r_on = verify(p, budget=Budget(60, 1), local_search=True, **_kw())
    assert r_on.status is Status.FALSIFIED and r_on.reason == "local_search", (r_on.status, r_on.reason)
    cx = Counterexample.from_dict(r_on.payload["counterexample"])
    assert recheck(p, cx.x)[0] and p.input_set.contains(cx.x)
    ls = r_on.payload["stats"]["local_search"]
    print(f"\nplanted: attack U_best {U_attack:.4g}; local_search {ls}")
    assert ls["hit"] is True and ls["start"] == "x_best" and ls["stop"] == "found"
    assert ls["U_start"] > 0 and ls["U_best"] <= 0 and ls["iters"] >= 1 and ls["evals"] >= 2
    assert abs(ls["U_start"] - U_attack) < 1e-6
    assert ls["budget_s"] == 60 * 0.1 * 0.05 and r_on.scope["local_search"] == {"frac": 0.05, "h0": 1e-3}

    # attack=None: 상자 중심에서 시작, 판정은 건전(위반이 있는 문제 → VERIFIED 아님)
    r_c = verify(p, split="input", abstraction=CrownAbstraction(beta_iters=0), attack=None, inter="crown", budget=Budget(60, 1), local_search=True)
    assert r_c.payload["stats"]["local_search"]["start"] == "center" and r_c.status is not Status.VERIFIED

    # 끄면 비트 동일: toy + 무작위 망 3개
    rng = np.random.default_rng(31)
    cases = [
        (
            toy_problem,
            dict(abstraction=CrownAbstraction(beta_iters=20), attack=Pgd(steps=20, restarts=1, samples=0), inter="ibp", budget_args=(60, 5000)),
        )
    ]
    for i in range(3):
        model, _, n_out = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"ls{i}.onnx"))
        c = rng.uniform(-1, 1, g.input_dim)
        obj = Objective(rng.normal(size=(2, n_out)), rng.normal(size=2))
        cases.append(
            (
                Problem(g, Box(c - 0.3, c + 0.3), [obj], f"ls{i}"),
                dict(
                    split="input",
                    abstraction=CrownAbstraction(beta_iters=5),
                    attack=Apgd(seed=0, samples=64, steps=10),
                    inter="crown",
                    budget_args=(60, 40),
                ),
            )
        )
    for prob, kw in cases:
        kw = dict(kw)
        b = kw.pop("budget_args")
        r0 = verify(prob, budget=Budget(*b), **kw)
        r1 = verify(prob, budget=Budget(*b), local_search=False, **kw)
        assert r0.status is r1.status and r0.reason == r1.reason
        assert _strip_times(r0.payload) == _strip_times(r1.payload)
        assert "local_search" not in r1.payload["stats"]


def test_local_search_preset(tmp_path, toy_paths):
    """순서 9e 채택(HANDOFF-07 §7.4): 프리셋 default·acasxu_2023·test는 local_search=True(+frac 0.05), yolo_2023·toy는 키 없음;
    run_benchmark → run_instance 경로로 그대로 전달돼 result.json scope.local_search = {frac, h0}, CSV CONFIG에 남는다(toy onnx를
    test 프리셋 = 켬, toy 프리셋 = 끔으로)."""
    import csv
    import json
    import shutil
    from nn_verifier.io.vnncomp import presets_to_opts, run_benchmark

    # -182 (1)(2026-11-05): default(+ 없는 이름)는 cand2 → frac 0.5·dtype hybrid·stop stall:8; acasxu_2023·test는 종전 0.05 그대로
    for cat, frac in (("acasxu_2023", 0.05), ("default", 0.5), ("test", 0.05), ("no_such_benchmark", 0.5)):  # 없는 이름 = default
        o = presets_to_opts(cat)
        assert o["local_search"] is True and o["local_search_frac"] == frac, cat
        assert "cand_extra" not in o, cat
    assert presets_to_opts("default")["local_search_dtype"] == "hybrid" and presets_to_opts("default")["local_search_stop"] == "stall:8"
    for cat in ("yolo_2023", "toy"):
        assert not {"local_search", "local_search_frac", "cand_extra"} & set(presets_to_opts(cat)), cat
    onnx, vnnlib = toy_paths
    bench = tmp_path / "toybench"
    bench.mkdir()
    shutil.copy(onnx, bench / onnx.name)
    shutil.copy(vnnlib, bench / vnnlib.name)
    (bench / "instances.csv").write_text(f"{onnx.name},{vnnlib.name},20\n", encoding="utf-8")
    for cat, on in (("test", True), ("toy", False)):
        out_csv, res = tmp_path / f"{cat}.csv", tmp_path / cat
        run_benchmark(bench, presets_to_opts(cat), out_csv, results_dir=res, workers=1)
        row = list(csv.DictReader(out_csv.open(encoding="utf-8")))[0]
        cfg = dict(kv.split("=", 1) for kv in row["CONFIG"].split(";"))
        js = json.loads(next(res.glob("*.json")).read_text(encoding="utf-8"))
        ls = js["cases"][0]["payload"]["stats"].get("local_search")
        print(f"\n{cat}: {row['RESULT_STR']} ({row['STATUS_REASON']}), scope.local_search {js['scope']['local_search']}, stats {ls}")
        assert row["RESULT_STR"] == "unsat"  # toy는 두 프리셋 모두 증명
        if on:
            assert js["scope"]["local_search"] == {"frac": 0.05, "h0": 1e-3}
            assert (cfg["local_search"], cfg["local_search_frac"]) == ("True", "0.05")
            assert ls is not None and 0 < ls["budget_s"] <= 20 * 0.1 * 0.05 and ls["hit"] is False
        else:
            assert js["scope"]["local_search"] is None and ls is None and "local_search" not in cfg


def test_local_search_budget(tmp_path):
    """배치 사이 시간 검사(순서 9e 채택 안전장치): 입력 2,000차원 선형+ReLU 망(출력 ≈ 100 > 0 — 반례 없음)에서 한 반복 = 4,000점 =
    512점 배치 8개. 시간 상한을 배치 약 3개분으로 주면 첫 반복 도중 멈추고(stop "time", iters 1, evals < 1 + 2·d) time_s ≤ 상한 +
    배치 1회분(측정 배치 시간의 2배 + 10 ms 여유 — 병렬 부하 대비)."""
    import time
    import torch
    from nn_verifier.attack.base import objective

    D, H = 2000, 1000
    rng = np.random.default_rng(7)
    W1 = (rng.normal(size=(H, D)) * 0.01).astype(np.float32)
    W2 = (rng.normal(size=(1, H)) * 0.01).astype(np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W1", "b1"], ["z"], transB=1),
        helper.make_node("Relu", ["z"], ["h"]),
        helper.make_node("Gemm", ["h", "W2", "b2"], ["y"], transB=1),
    ]
    model = make_model(nodes, {"W1": W1, "b1": np.zeros(H, np.float32), "W2": W2, "b2": np.array([100.0], np.float32)}, [1, D])
    g = load_graph(save(model, tmp_path / "wide.onnx"))
    p = Problem(g, Box(-np.ones(D), np.ones(D)), [Objective(np.array([[1.0]]), np.array([0.0]))], "wide")
    xb = torch.rand(512, D, generator=torch.Generator().manual_seed(0)) * 2 - 1
    with torch.no_grad():
        objective(p, xb)
        t_batch = 0.0
        for _ in range(3):
            t = time.perf_counter()
            objective(p, xb)
            t_batch = max(t_batch, time.perf_counter() - t)
    frac = 3 * t_batch / (60 * 0.1)  # 상한 = timeout × attack_frac(0.1) × frac ≈ 배치 3개분
    r = verify(
        p,
        split="activation",
        abstraction=CrownAbstraction(beta_iters=0),
        attack=None,
        inter="ibp",
        budget=Budget(60, 1),
        local_search=True,
        local_search_frac=frac,
    )
    ls = r.payload["stats"]["local_search"]
    print(f"\nwide d={D}: batch {t_batch * 1e3:.1f} ms, budget {ls['budget_s'] * 1e3:.1f} ms, local_search {ls}")
    assert r.status is not Status.FALSIFIED and ls["hit"] is False
    assert ls["stop"] == "time" and ls["iters"] == 1 and ls["start"] == "center"
    assert 1 + 512 <= ls["evals"] < 1 + 2 * D and (ls["evals"] - 1) % 512 == 0  # 배치 단위로, 첫 반복 도중 멈춤
    assert ls["U_best"] <= ls["U_start"]
    assert ls["time_s"] <= ls["budget_s"] + 2 * t_batch + 0.01, (ls["time_s"], ls["budget_s"], t_batch)
