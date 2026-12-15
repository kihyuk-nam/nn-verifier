"""HANDOFF-15 15-3 T2 — 정수 격자 flip 탐색(`--attack-lattice`, attack.lattice)의 파싱·조건·기본값 불변·발견·마감.

보장하는 것: (1) parse_lattice·lattice_spec·run.py 인자 검사(정규 문자열·오류) (2) lattice_ok = 정수 lo·hi 그리고 폭 ≥ 2
  (3) lattice=None(기본)이면 시간 예산 run이 격자 상태를 건드리지 않음(topk 빈 목록, last_stats·astats에 "lattice" 키 없음, scope 키 없음),
  그리고 격자 조건이 안 맞는 상자(실수 상자)·patience로 끝난 실행은 lattice를 켜도 결과(best.x·U·재시작 수·stop)가 None과 같음
  (4) 기울기 0(clip STE 폭 1e-6)인 계단형 Sign 토이(정수 상자 [0, 4]^12)에서 격자가 U ≤ 0 점을 찾고, 그 점은 정수·상자 안이며
  objective_np로 다시 평가해도 U ≤ 0 (5) 짧은 예산에서 run이 예산 + 작은 여유 안에 끝남.
보장하지 않는 것: 실제 traffic_signs 인스턴스에서의 성능(측정은 15-3 체인).
"""

from __future__ import annotations

import argparse
import time

import numpy as np
import pytest
from onnx import helper

from _nets import make_model, save
from nn_verifier.attack import AdamStep, Apgd, LatticeConfig, lattice_ok, lattice_search, lattice_spec, make_attack, parse_lattice
from nn_verifier.attack.base import _box_t, objective_np
from nn_verifier.model.graph import load_graph
from nn_verifier.model.ste import set_ste
from nn_verifier.spec.types import Box, Objective, Problem


def _step_net(D: int):
    """y = Σᵢ Sign(xᵢ − 2.5) (Gemm 단위 → Sign → Gemm 합). 정수 xᵢ ∈ {0..4}에서 xᵢ ≥ 3이면 +1."""
    W0 = np.eye(D, dtype=np.float32)
    b0 = np.full(D, -2.5, np.float32)
    W1 = np.ones((1, D), np.float32)
    b1 = np.zeros(1, np.float32)
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z0"], transB=1),
        helper.make_node("Sign", ["z0"], ["s0"]),
        helper.make_node("Gemm", ["s0", "W1", "b1"], ["y"], transB=1),
    ]
    return make_model(nodes, {"W0": W0, "b0": b0, "W1": W1, "b1": b1}, [1, D], opset=15)


def _masked_net(D: int, live: list[int]):
    """y = Σ_{i ∈ live} Sign(xᵢ − 2.5) — live 밖 화소는 출력에 영향 없음(둘째 Gemm 가중치 0)."""
    W1 = np.zeros((1, D), np.float32)
    W1[0, live] = 1.0
    nodes = [
        helper.make_node("Gemm", ["x", "W0", "b0"], ["z0"], transB=1),
        helper.make_node("Sign", ["z0"], ["s0"]),
        helper.make_node("Gemm", ["s0", "W1", "b1"], ["y"], transB=1),
    ]
    return make_model(
        nodes, {"W0": np.eye(D, dtype=np.float32), "b0": np.full(D, -2.5, np.float32), "W1": W1, "b1": np.zeros(1, np.float32)}, [1, D], opset=15
    )


def _step_problem(tmp_path, D: int, d: float, lo: float = 0.0, hi: float = 4.0, ste: str | None = "clip:1e-6"):
    """m = −y − d. d = −(D − 1)이면 U ≤ 0 ⇔ y = D ⇔ 모든 xᵢ ≥ 3(균등 표본 확률 0.375^D)."""
    g = load_graph(save(_step_net(D), tmp_path / f"step{D}.onnx"))
    if ste is not None:
        set_ste(g, ste)  # 폭 1e-6 clip STE: z = x − 2.5가 0 근처가 아니면 기울기 0
    box = Box(np.full(D, lo, float), np.full(D, hi, float))
    return Problem(g, box, [Objective(np.array([[-1.0]]), np.array([d]))], "lat")


def test_lattice_parse():
    assert parse_lattice(None) is None and parse_lattice("off") is None and parse_lattice("none") is None
    assert parse_lattice("0.5") == LatticeConfig(0.5, 4, 192)
    assert parse_lattice("0.3,2") == LatticeConfig(0.3, 2, 192)
    assert parse_lattice(" 0.25 , 8 , 64 ") == LatticeConfig(0.25, 8, 64)
    assert lattice_spec(parse_lattice("0.5")) == "0.5,4,192"
    assert lattice_spec(LatticeConfig()) == "0.5,4,192"
    for bad in ("0", "1", "1.5", "-0.1", "0.5,0", "0.5,4,0", "0.5,4,192,1", "abc", "0.5,x"):
        with pytest.raises(ValueError):
            parse_lattice(bad)
    from nn_verifier.run import _attack_lattice_arg, build_parser

    assert _attack_lattice_arg("0.50,4") == "0.5,4,192"
    assert _attack_lattice_arg("off") is None
    with pytest.raises(argparse.ArgumentTypeError):
        _attack_lattice_arg("2")
    assert build_parser().parse_args(["a", "b"]).attack_lattice is None
    assert build_parser().parse_args(["a", "b", "--attack-lattice", "0.5"]).attack_lattice == "0.5,4,192"


def test_lattice_ok():
    import torch

    t = lambda v: torch.tensor(v, dtype=torch.float32)
    assert lattice_ok(t([0.0, 10.0]), t([2.0, 12.0]))
    assert lattice_ok(t([0.0, 5.0]), t([1.0, 7.0]))  # 최대 폭 ≥ 2면 됨(폭 1 성분이 섞여도)
    assert not lattice_ok(t([0.0, 5.0]), t([1.0, 6.0]))  # 폭 1
    assert not lattice_ok(t([0.0, 0.5]), t([2.0, 2.5]))  # 실수 lo·hi
    assert not lattice_ok(t([0.1]), t([0.9]))
    assert not lattice_ok(t([]), t([]))


def _run(attack, p, time_s, patience):
    cand, st = attack.run(p, time_s=time_s, patience=patience)
    return cand, st, dict(attack.last_stats)


@pytest.mark.parametrize("cls", [Apgd, AdamStep])
def test_lattice_default_identical(tmp_path, cls):
    """lattice=None: 격자 상태·키 없음. 격자 조건 밖(실수 상자)·patience 종료면 lattice를 켜도 None과 같은 결과."""
    D = 6
    # (a) 기본: 정수 상자여도 lattice None이면 topk·"lattice" 키 없음
    p = _step_problem(tmp_path, D, -(D - 1), ste=None)
    a = cls(seed=3, samples=50)
    assert a.lattice is None
    _, st, ls = _run(a, p, 0.3, 10**9)
    assert st.topk == [] and "lattice" not in ls
    # (b) 실수 상자: 격자를 켜도 조건 밖 → 같은 결과(patience로 끝나게 해 벽시계 영향 제거)
    pr = _step_problem(tmp_path, D, -(D + 5), lo=0.25, hi=3.75, ste=None)  # 도달 불가 목표
    a0, a1 = cls(seed=5, samples=50), cls(seed=5, samples=50, lattice=LatticeConfig())
    c0, s0, l0 = _run(a0, pr, 30.0, 3)
    c1, s1, l1 = _run(a1, pr, 30.0, 3)
    assert l0["stop"] == l1["stop"] == "patience"
    assert np.array_equal(a0.best.x, a1.best.x) and a0.best.U == a1.best.U and s0.n_restarts == s1.n_restarts
    assert s1.topk == [] and "lattice" not in l1
    assert {k: v for k, v in l0.items() if k not in ("time_s", "sample_time_s", "last_improve_s", "history")} == {
        k: v for k, v in l1.items() if k not in ("time_s", "sample_time_s", "last_improve_s", "history")
    }
    assert [(h["r"], h["U"]) for h in l0["history"]] == [(h["r"], h["U"]) for h in l1["history"]]  # 15-5: 시간(t_s) 외 같음
    # (c) 정수 상자 + patience 종료: topk는 채우지만 격자는 안 돌고(stop patience) 결과는 None과 같음
    pi = _step_problem(tmp_path, D, -(D + 5), ste=None)
    a0, a1 = cls(seed=7, samples=50), cls(seed=7, samples=50, lattice=LatticeConfig())
    _, s0, l0 = _run(a0, pi, 30.0, 3)
    _, s1, l1 = _run(a1, pi, 30.0, 3)
    assert l0["stop"] == l1["stop"] == "patience" and "lattice" not in l1
    assert np.array_equal(a0.best.x, a1.best.x) and a0.best.U == a1.best.U and s0.n_restarts == s1.n_restarts
    assert 1 <= len(s1.topk) <= 4 and s0.topk == []


def test_lattice_scope_and_opts(tmp_path):
    """scope.attack_lattice·presets_to_opts attack_lattice는 켰을 때만."""
    from nn_verifier.bab.loop import attack_cfg_scope

    p = _step_problem(tmp_path, 4, -3)
    assert "attack_lattice" not in attack_cfg_scope(p, make_attack("apgd"))
    assert attack_cfg_scope(p, make_attack("apgd", lattice=parse_lattice("0.5")))["attack_lattice"] == "0.5,4,192"
    a = make_attack("apgd", step="adam:0.25,0.99", lattice=parse_lattice("0.3,2,64"))
    assert isinstance(a, AdamStep) and a.lattice == LatticeConfig(0.3, 2, 64)
    from nn_verifier.io.vnncomp import presets_to_opts

    assert "attack_lattice" not in presets_to_opts("default")
    assert presets_to_opts("default", extra_args=["--attack-lattice", "0.5"])["attack_lattice"] == "0.5,4,192"


@pytest.mark.parametrize("cls", [Apgd, AdamStep])
def test_lattice_finds_integer_flip(tmp_path, cls):
    D = 12
    p = _step_problem(tmp_path, D, -(D - 1))
    lo, hi = _box_t(p.input_set)
    assert lattice_ok(lo, hi)
    a = cls(seed=0, samples=0, lattice=LatticeConfig(frac=0.5))
    cand, st, ls = _run(a, p, 1.0, 10**9)
    assert ls["stop"] == "found_lattice", ls
    lat = ls["lattice"]
    assert lat["stop"] == "found" and lat["improved"] and lat["U_best"] <= 0 and lat["accepted"] >= 1
    assert cand is not None and cand.U <= 0 and st.terminal
    x = cand.x
    assert np.array_equal(x, np.round(x)) and np.all(x >= p.input_set.lo) and np.all(x <= p.input_set.hi)
    assert objective_np(p, x)[0] <= 0
    assert ls["U_best"] == cand.U


def _on_lattice(x, p):
    return np.array_equal(x, np.round(x)) and np.all(x >= p.input_set.lo) and np.all(x <= p.input_set.hi)


def test_lattice_search_direct(tmp_path):
    """lattice_search 단독: multi=1이면 1화소씩 D번 채택해 found, 기본(multi 8)이면 다화소 한 번에 found, 마감이 지난 뒤면 평가 없이 None."""
    import torch

    D = 8
    p = _step_problem(tmp_path, D, -(D - 1))
    lo, hi = _box_t(p.input_set)
    gen = torch.Generator().manual_seed(0)
    x0 = np.full(D, 2.0)
    xb, Ub, tb, s = lattice_search(p, [(x0, 9.0)], lo, hi, gen, time.perf_counter() + 30, LatticeConfig(multi=1))
    assert s["stop"] == "found" and Ub <= 0 and s["accepted"] == D and s["multi_accepted"] == 0 and s["starts"] == 1
    assert np.all(xb >= 3) and _on_lattice(xb, p)
    xb, Ub, tb, s = lattice_search(p, [(x0, 9.0)], lo, hi, gen, time.perf_counter() + 30, LatticeConfig())
    assert s["stop"] == "found" and Ub <= 0 and s["accepted"] == 1 and s["multi_accepted"] == 1 and _on_lattice(xb, p)
    assert objective_np(p, xb)[0] <= 0
    xb, Ub, tb, s = lattice_search(p, [(x0, 9.0)], lo, hi, gen, time.perf_counter() - 1, LatticeConfig())
    assert xb is None and s["stop"] == "time" and s["evals"] == 0


def test_lattice_sweep_finds_outside_first_chunk(tmp_path):
    """n = 24 > pix = 8, 개선 가능한 화소는 16..23(셋째 묶음)뿐. stall 1이면 첫 묶음 무개선 직후 전체 sweep이 셋째 묶음에서 개선을 찾는다."""
    import torch

    D, live = 24, list(range(16, 24))
    g = load_graph(save(_masked_net(D, live), tmp_path / "masked.onnx"))
    set_ste(g, "clip:1e-6")
    p = Problem(g, Box(np.zeros(D), np.full(D, 4.0)), [Objective(np.array([[-1.0]]), np.array([-(len(live) - 1.0)]))], "sw")
    lo, hi = _box_t(p.input_set)
    cfg = LatticeConfig(pix=8, stall=1, rand_after=10)
    xb, Ub, tb, s = lattice_search(p, [(np.full(D, 2.0), 99.0)], lo, hi, torch.Generator().manual_seed(0), time.perf_counter() + 30, cfg)
    assert s["stop"] == "found" and s["sweeps"] >= 1 and s["ils_rounds"] == 0 and Ub <= 0
    assert _on_lattice(xb, p) and np.all(xb[live] >= 3) and objective_np(p, xb)[0] <= 0


def test_lattice_multi_worse_keeps_single(monkeypatch):
    """다화소 점이 단일 최선보다 나쁘면 단일을 택한다(가짜 objective: 화소 1개만 ≥ 1이면 U = 9, 2개 이상이면 20, 0개면 10)."""
    import torch
    import nn_verifier.attack.base as base_mod

    def fake(problem, X):
        c = (X >= 1).sum(dim=1)
        U = torch.where(c <= 1, 10.0 - c.to(torch.float32), torch.full_like(c, 20, dtype=torch.float32))
        return U, torch.zeros_like(c)

    monkeypatch.setattr(base_mod, "objective", fake)
    n = 4
    lo, hi = torch.zeros(n), torch.full((n,), 4.0)
    t = time.perf_counter()
    xb, Ub, tb, s = lattice_search(None, [(np.zeros(n), 10.0)], lo, hi, torch.Generator().manual_seed(0), t + 0.3, LatticeConfig())
    assert Ub == 9.0 and s["accepted"] >= 1 and s["multi_accepted"] == 0
    assert int((xb >= 1).sum()) == 1 and np.array_equal(xb, np.round(xb)) and np.all((xb >= 0) & (xb <= 4))
    assert s["ils_rounds"] >= 1 and s["stop"] == "time"


@pytest.mark.parametrize("D,pix", [(8, 192), (40, 8)])
def test_lattice_ils_until_deadline(tmp_path, D, pix):
    """도달 불가 목표: 시작점을 다 쓴 뒤 ILS가 마감까지 돌고(stop time) 마감 + 배치 하나 안에 끝난다. 반환 x는 정수·상자 안."""
    import torch

    p = _step_problem(tmp_path, D, -(D + 5))
    lo, hi = _box_t(p.input_set)
    budget = 0.4
    t = time.perf_counter()
    xb, Ub, tb, s = lattice_search(
        p, [(np.full(D, 2.0), 99.0), (np.full(D, 1.0), 99.0)], lo, hi, torch.Generator().manual_seed(0), t + budget, LatticeConfig(pix=pix)
    )
    el = time.perf_counter() - t
    assert s["stop"] == "time" and s["ils_rounds"] >= 1 and s["starts"] == 2
    assert budget <= el < budget + 0.2, el
    assert Ub == pytest.approx(5.0) and _on_lattice(xb, p)
    if D > pix:
        assert s["sweeps"] >= 1


def test_lattice_deadline(tmp_path):
    """큰 D(격자가 끝까지 못 감) + 짧은 예산: run이 예산 + 작은 여유 안에 끝나고 stop은 time 또는 found*."""
    D = 3000
    p = _step_problem(tmp_path, D, -(D - 1))
    a = Apgd(seed=0, samples=0, lattice=LatticeConfig(frac=0.5, pix=64))
    t = time.perf_counter()
    _, st, ls = _run(a, p, 0.4, 10**9)
    el = time.perf_counter() - t
    assert el < 0.4 + 0.5, el
    assert ls["stop"] == "time" or ls["stop"].startswith("found"), ls["stop"]
    assert "lattice" in ls and ls["lattice"]["stop"] in ("time", "found") and ls["lattice"]["steps"] >= 1


def test_lattice_skipped_non_integer_box(tmp_path):
    """실수 상자: 격자 통계 없음, 경사 phase가 예산 전부를 씀(마감이 당겨지지 않음)."""
    D = 6
    p = _step_problem(tmp_path, D, -(D + 5), lo=0.25, hi=3.75)
    a = Apgd(seed=0, samples=0, lattice=LatticeConfig(frac=0.5))
    _, st, ls = _run(a, p, 0.6, 10**9)
    assert "lattice" not in ls and st.topk == [] and ls["stop"] == "time"
    assert ls["time_s"] >= 0.6
