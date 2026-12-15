"""HANDOFF-16 16-6(DECISIONS -177·-178) — 뿌리 국소 탐색 옵션 3개: float64 마무리(`dtype`), 정체 종료(`stop stall:k`), 상위 k 시작점(`starts`).

보장하는 것: (1) test_ls_opts_default_identical — local_search_opts를 기본값 dict로 명시한 verify와 생략한 verify의 결과(판정·payload·scope, 시간 키 제외)가
  같고 scope["local_search"]에 새 키가 없다(심은 망 + 무작위 망 2개); presets_to_opts(default)에 새 키가 없다. (2) test_ls_float64_finds —
  심은 얕은 위반 망에서 dtype float64가 반례를 찾고(recheck 통과, stats.local_search.dtype == "float64", stop found), float32 목적 함수 값과
  float64 값이 같은 점에서 1e-4 안; recheck를 항상 실패로 바꾸면 found로 치지 않고 계속 내려가며(recheck_fail ≥ 1) FALSIFIED가 아니다.
  (3) test_ls_stall_stop — 위반이 없는 무작위 망에서 stop "stall:3"은 연속 3회 무개선에 "stall"로 끝나고(iters ≥ 3) 예산보다 일찍 끝난다.
  (4) test_ls_starts — starts 3이면 공격의 상위 점(attack.topk_k)으로 시작점이 2개 이상 되고 lstats["starts"]가 그만큼 기록되며 각 시작점의
  U_start가 다르다; 격자(lattice)가 없어도 AttackState.topk가 채워진다. (5) test_ls_opts_cli — run.py 인자 3개가 파싱되고 잘못된 값은 거부된다. (6) test_ls_hybrid — dtype hybrid: float32 1단계가 찾으면 phase2 없음,
  위반 없는 망에서는 stall 뒤 float64 2단계가 기록되고 판정은 건전.
보장하지 않는 것: float64가 float32보다 항상 더 깊이 내려간다는 것(망·시작점에 따라 다름 — 실측은 EXPERIMENTS #16-6), CUDA 경로.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

import nn_verifier.bab.loop as loop_mod
from _nets import random_chain_net, save
from test_cand_extra import _strip_times
from test_local_search import _kw, _planted
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.attack import Apgd
from nn_verifier.attack.base import objective
from nn_verifier.bab import Budget, verify
from nn_verifier.bab.loop import LOCAL_SEARCH_OPTS, local_search_config
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Counterexample, Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem

torch.set_num_threads(2)


def _rand_problem(rng, tmp_path, i, safe: bool = False):
    """무작위 사슬 망 + 상자. safe=True면 d를 표본 최소 − 1로 두어 상자 안에 위반이 없게(공격이 못 찾아 국소 탐색이 끝까지 돈다)."""
    model, _, n_out = random_chain_net(rng)
    g = load_graph(save(model, tmp_path / f"lso{i}.onnx"))
    c = rng.uniform(-1, 1, g.input_dim)
    C = rng.normal(size=(2, n_out))
    box = Box(c - 0.3, c + 0.3)
    if safe:
        xs = rng.uniform(box.lo, box.hi, (4000, g.input_dim))
        v = g.forward(xs) @ C.T
        d = v.min(0) - 1.0
    else:
        d = rng.normal(size=2)
    return Problem(g, box, [Objective(C, d)], f"lso{i}")


def test_ls_config():
    assert local_search_config(None) == LOCAL_SEARCH_OPTS == {"dtype": "float32", "stop": "time", "starts": 1}
    assert local_search_config({"dtype": "float64", "stop": "stall:4", "starts": 3}) == {"dtype": "float64", "stop": "stall:4", "starts": 3}
    assert local_search_config({"dtype": "hybrid"})["dtype"] == "hybrid"
    for bad in ({"dtype": "float16"}, {"stop": "stall:0"}, {"stop": "never"}, {"starts": 0}, {"foo": 1}):
        with pytest.raises(ValueError):
            local_search_config(bad)


def test_ls_opts_default_identical(tmp_path):
    from nn_verifier.io.vnncomp import presets_to_opts

    # 프리셋: -182 (1)(2026-11-05) 뒤 default = cand2(dtype hybrid·stop stall:8, starts 없음); 아래 verify 비교는 프리셋과 무관한 코드 기본값(LOCAL_SEARCH_OPTS) 비트 동일 검사
    d = presets_to_opts("default")
    assert d["local_search_dtype"] == "hybrid" and d["local_search_stop"] == "stall:8" and "local_search_starts" not in d
    assert not any(k in presets_to_opts("acasxu_2023") for k in ("local_search_dtype", "local_search_stop", "local_search_starts"))
    rng = np.random.default_rng(1104)
    cases = [(_planted(tmp_path), dict(budget_args=(60, 1), **_kw()))]
    for i in range(2):
        cases.append(
            (
                _rand_problem(rng, tmp_path, i),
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
        r0 = verify(prob, budget=Budget(*b), local_search=True, **kw)
        r1 = verify(prob, budget=Budget(*b), local_search=True, local_search_opts=dict(LOCAL_SEARCH_OPTS), **kw)
        assert r0.status is r1.status and r0.reason == r1.reason
        assert _strip_times(r0.payload) == _strip_times(r1.payload)
        assert r0.scope["local_search"] == r1.scope["local_search"] == {"frac": 0.05, "h0": loop_mod.LOCAL_SEARCH_H0}
        assert "dtype" not in r0.payload["stats"].get("local_search", {})


def test_ls_float64_finds(tmp_path, monkeypatch):
    p = _planted(tmp_path)
    r = verify(p, budget=Budget(60, 1), local_search=True, local_search_opts={"dtype": "float64"}, **_kw())
    assert r.status is Status.FALSIFIED and r.reason == "local_search", (r.status, r.reason)
    ls = r.payload["stats"]["local_search"]
    assert ls["dtype"] == "float64" and ls["stop_rule"] == "time" and ls["stop"] == "found" and ls["hit"] is True
    assert ls["U_best"] <= 0 and "starts" not in ls
    assert r.scope["local_search"] == {"frac": 0.05, "h0": loop_mod.LOCAL_SEARCH_H0, "dtype": "float64"}
    cx = Counterexample.from_dict(r.payload["counterexample"])
    assert recheck(p, cx.x)[0] and p.input_set.contains(cx.x)
    # float64 목적 함수 = 같은 점의 float32 값과 1e-4 안(가중치·C·d를 x.dtype으로 올린 계산)
    x32 = torch.as_tensor(cx.x, dtype=torch.float32).reshape(1, -1)
    x64 = torch.as_tensor(cx.x, dtype=torch.float64).reshape(1, -1)
    with torch.no_grad():
        u32, _ = objective(p, x32)
        u64, _ = objective(p, x64)
    assert abs(float(u32[0]) - float(u64[0])) < 1e-4
    # recheck가 늘 실패하면: found로 치지 않고 계속(recheck_fail ≥ 1), FALSIFIED가 아니다
    real = loop_mod.recheck
    monkeypatch.setattr(loop_mod, "recheck", lambda problem, x, *a, **k: (False, None, real(problem, x, *a, **k)[2]))
    r2 = verify(p, budget=Budget(60, 1), local_search=True, local_search_opts={"dtype": "float64"}, **_kw())
    assert r2.status is not Status.FALSIFIED
    ls2 = r2.payload["stats"]["local_search"]
    assert ls2.get("recheck_fail", 0) >= 1 and ls2["stop"] != "found"


def test_ls_hybrid(tmp_path):
    """hybrid: 심은 망에서는 float32 1단계가 바로 찾음(phase2 없음); 위반 없는 망에서는 float32가 stall로 멈춘 뒤 float64 2단계가 돌고
    (phase2 기록, phase1_stop == "stall") 판정은 건전(VERIFIED 아님·FALSIFIED 아님)."""
    p = _planted(tmp_path)
    r = verify(p, budget=Budget(60, 1), local_search=True, local_search_opts={"dtype": "hybrid"}, **_kw())
    assert r.status is Status.FALSIFIED and r.reason == "local_search"
    ls = r.payload["stats"]["local_search"]
    assert ls["dtype"] == "hybrid" and ls["stop"] == "found" and "phase2" not in ls
    rng = np.random.default_rng(1107)
    seen = 0
    for i in range(4):
        q = _rand_problem(rng, tmp_path, 30 + i, safe=True)
        r2 = verify(
            q,
            budget=Budget(600, 1),
            local_search=True,
            local_search_frac=1.0,
            local_search_opts={"dtype": "hybrid", "stop": "stall:3"},
            split="input",
            abstraction=CrownAbstraction(beta_iters=0),
            attack=Apgd(seed=0, samples=64, steps=10),
            inter="crown",
        )
        ls2 = r2.payload["stats"]["local_search"]
        assert r2.status is not Status.FALSIFIED
        if "phase2" in ls2:
            seen += 1
            assert ls2["phase1_stop"] in ("stall", "h_underflow") and ls2["phase2"]["stop"] in ("stall", "h_underflow", "time")
            assert ls2["phase2"]["U_best"] <= ls2["phase2"]["U_start"] + 1e-12
    assert seen >= 1


def test_ls_stall_stop(tmp_path):
    rng = np.random.default_rng(1105)
    seen_stall = 0
    for i in range(4):
        p = _rand_problem(rng, tmp_path, 10 + i, safe=True)
        r = verify(
            p,
            budget=Budget(600, 1),
            local_search=True,
            local_search_frac=1.0,
            local_search_opts={"stop": "stall:3"},
            split="input",
            abstraction=CrownAbstraction(beta_iters=0),
            attack=Apgd(seed=0, samples=64, steps=10),
            inter="crown",
        )
        ls = r.payload["stats"]["local_search"]
        assert ls["stop_rule"] == "stall:3"
        if ls["stop"] == "stall":
            seen_stall += 1
            assert ls["iters"] >= 3 and ls["time_s"] < ls["budget_s"]
        else:
            assert ls["stop"] in ("found", "h_underflow", "time")
    assert seen_stall >= 1


def test_ls_starts(tmp_path):
    rng = np.random.default_rng(1106)
    p = _rand_problem(rng, tmp_path, 20, safe=True)
    att = Apgd(seed=0, samples=64, steps=10)
    att.topk_k = 3  # run_instance가 --local-search-starts 3일 때 두는 값
    r = verify(
        p,
        budget=Budget(60, 1),
        local_search=True,
        local_search_frac=1.0,
        local_search_opts={"starts": 3},
        split="input",
        abstraction=CrownAbstraction(beta_iters=0),
        attack=att,
        inter="crown",
    )
    st = att.last_state
    assert st is not None and len(st.topk) >= 2  # 격자 없이도 상위 점 수집
    ls = r.payload["stats"]["local_search"]
    assert "starts" in ls and 2 <= len(ls["starts"]) <= 3
    assert all(run["start"] in ("x_best", "center") for run in ls["starts"])
    u0 = [run["U_start"] for run in ls["starts"]]
    assert len(set(round(u, 6) for u in u0)) >= 2  # 서로 다른 시작점
    assert ls["U_best"] == min(run["U_best"] for run in ls["starts"])
    assert r.scope["local_search"]["starts"] == 3
    # topk_k = 0(기본)이면 격자 없이는 topk가 비어 있다(종전)
    att0 = Apgd(seed=0, samples=64, steps=10)
    verify(p, budget=Budget(60, 1), local_search=True, split="input", abstraction=CrownAbstraction(beta_iters=0), attack=att0, inter="crown")
    assert att0.last_state is not None and att0.last_state.topk == []


def test_ls_opts_cli():
    from nn_verifier.run import build_parser

    ns = build_parser().parse_args(
        ["a.onnx", "b.vnnlib", "--local-search", "--local-search-dtype", "float64", "--local-search-stop", "stall:5", "--local-search-starts", "3"]
    )
    assert (ns.local_search_dtype, ns.local_search_stop, ns.local_search_starts) == ("float64", "stall:5", 3)
    ns0 = build_parser().parse_args(["a.onnx", "b.vnnlib"])
    assert (ns0.local_search_dtype, ns0.local_search_stop, ns0.local_search_starts) == ("float32", "time", 1)
    with pytest.raises(SystemExit):
        build_parser().parse_args(["a.onnx", "b.vnnlib", "--local-search-dtype", "float16"])
