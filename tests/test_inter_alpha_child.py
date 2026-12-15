"""순서 9-α-2b(HANDOFF-09 §2.4, F11) — 입력 분할 자식의 조건부 중간 α(InputBisect.child_alpha).
(1) test_child_alpha_off_identical: inter_alpha_child_iters=0 = 인자 없는 호출과 digest 동일(무작위 소형망 + toy, split=input),
    scope.inter_alpha_child = None, stats.inter에 alpha_child 키 없음.
(2) test_child_alpha_conditions: min_L=+1e9 · max_depth=0이면 α 자식 0개(skipped = 입력 분할 자식 수, 결과는 끈 것과 같음),
    min_L=-1e9 · max_depth=50이면 모든 자식 α(calls = 입력 분할 자식 수, time_s > 0), scope 기록.
(3) test_child_alpha_sound: 무작위 10망(입력 ≤ 3, ε 0.5)에서 자식 α를 늘 켠 verify가 잘못된 verified·잘못된 반례를 내지 않고,
    α를 켠 자식 prepare의 중간 구간이 그 자식 상자의 float64 ReLU 입력값(무작위 점 + 꼭짓점)을 모두 포함.
(4) test_child_alpha_cli_and_probe: run.py CLI 인자·probe_opts 규칙(하위 인자만 주면 오류)·활성 분할이면 무시 기록·체인 설정 문법.
torch 스레드 2(측정 체인 병행 — HANDOFF-09 세션 지시), 전체 수십 초 이내."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from _nets import random_chain_net, save
from test_inter_alpha import _points, _preacts, _violations
from nn_verifier.bab import Budget, InputBisect, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Status
from nn_verifier.spec.types import Box, Objective, Problem

ROOT = Path(__file__).resolve().parents[1]
ON = {"inter_alpha_child_iters": 2, "inter_alpha_child_min_L": -1e9, "inter_alpha_child_max_depth": 50}


@pytest.fixture(autouse=True)
def _two_threads():
    n = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(n)


def _digest(r) -> dict:
    """test_device._digest와 같은 꼴(시간 키 제외) + stats.inter의 alpha_child 유무."""
    p = r.payload
    tree = [(n["id"], n["parent"], tuple(map(tuple, n["splits"])), n["L"], n["status"], tuple(n["children"])) for n in p.get("tree", [])]
    st = p.get("stats", {})
    bound = {k: v for k, v in (p.get("bound") or {}).items() if k != "root_bound_s"}
    att = p.get("attack") or {}
    return {
        "status": r.status,
        "reason": r.reason,
        "bound": bound,
        "tree": tree,
        "stats": {k: st.get(k) for k in ("domains", "max_depth", "queue", "split")},
        "cex": p.get("counterexample"),
        "U_best": att.get("U_best"),
        "inter_unstable": (st.get("inter") or {}).get("unstable_after"),
    }


def _nets(tmp_path, n, seed, max_in=4, eps=0.5, margin=None):
    """무작위 사슬망 문제 n개. margin = (lo, hi)이면 d를 중심점 출력에서 m(c) ∈ [lo, hi]·(1 + |C·y(c)|)가 되게 잡는다
    (중심에서 성질이 성립 → 분할이 필요한 verified·unknown이 늘어남)."""
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        model, layers, n_out = random_chain_net(rng)
        n_in = layers[0][0].shape[1]
        if n_in > max_in:
            continue
        g = load_graph(save(model, tmp_path / f"n{seed}_{len(out)}.onnx"))
        c = rng.uniform(-1, 1, n_in)
        rows = int(rng.integers(1, 3))
        C, d = rng.normal(size=(rows, n_out)), rng.normal(size=rows)
        if margin is not None:
            cy = C @ g.forward(c).reshape(-1).astype(np.float64)
            d = cy - rng.uniform(*margin) * (1.0 + np.abs(cy).max())
        obj = Objective(C, d)
        out.append(Problem(g, Box(c - eps, c + eps), [obj], f"n{len(out)}"))
    return out


def _alpha_child(r):
    return ((r.payload.get("stats") or {}).get("inter") or {}).get("alpha_child")


def test_child_alpha_off_identical(tmp_path, toy_problem):
    probs = [toy_problem] + _nets(tmp_path, 3, 20261007)
    n_split = 0
    for p in probs:
        a = verify(p, split="input", budget=Budget(30, 40))
        b = verify(p, split="input", budget=Budget(30, 40), inter_alpha_child_iters=0)
        c = verify(p, split=InputBisect(), budget=Budget(30, 40))  # 객체로 준 InputBisect(꺼짐)도 같음
        assert _digest(a) == _digest(b) == _digest(c), p.id
        for r in (a, b, c):
            assert r.scope["inter_alpha_child"] is None and "inter_alpha_child_ignored" not in r.scope
            assert "alpha_child" not in ((r.payload.get("stats") or {}).get("inter") or {})
        n_split += (a.payload.get("stats") or {}).get("split", {}).get("input_splits", 0) > 0
    assert n_split >= 1  # 입력 분할이 실제로 일어난 경우도 대조했다


def _find_verified_with_splits(tmp_path):
    """자식 α를 켜도 끄도 VERIFIED이고 입력 분할이 4개 이상인 망(조기 반환이 없어야 calls + skipped = 입력 분할 자식 수)."""
    for seed in range(20261007, 20261027):
        for p in _nets(tmp_path, 6, seed):
            off = verify(p, split="input", budget=Budget(30, 200))
            if off.status is not Status.VERIFIED or off.payload["stats"]["split"]["input_splits"] < 4:
                continue
            on = verify(p, split="input", budget=Budget(30, 200), **ON)
            if on.status is Status.VERIFIED:
                return p, off, on
    pytest.fail("no suitable random net found")


def test_child_alpha_conditions(tmp_path):
    p, off, on = _find_verified_with_splits(tmp_path)
    n_off = off.payload["stats"]["split"]["input_splits"]
    for kw in (
        {"inter_alpha_child_min_L": 1e9, "inter_alpha_child_max_depth": 50},  # (a) 부모 L 문턱을 아무도 못 넘음
        {"inter_alpha_child_min_L": -1e9, "inter_alpha_child_max_depth": 0},
    ):  # (b) 자식 깊이 ≥ 1 > 0
        r = verify(p, split="input", budget=Budget(30, 200), inter_alpha_child_iters=2, **kw)
        ac = _alpha_child(r)
        assert ac is not None and ac["calls"] == 0 and ac["time_s"] == 0.0
        assert ac["skipped"] == r.payload["stats"]["split"]["input_splits"] == n_off
        assert _digest(r) == _digest(off)  # α를 켠 자식이 없으면 계산은 끈 것과 같다
        assert r.scope["inter_alpha_child"] == {"iters": 2, "min_L": kw["inter_alpha_child_min_L"], "max_depth": kw["inter_alpha_child_max_depth"]}
    # (c) 모든 자식에 α
    ac = _alpha_child(on)
    assert on.status is not Status.ERROR
    assert ac["calls"] == on.payload["stats"]["split"]["input_splits"] and ac["skipped"] == 0 and ac["time_s"] > 0
    assert on.scope["inter_alpha_child"] == {"iters": 2, "min_L": -1e9, "max_depth": 50}
    assert on.scope["inter_alpha"] is None  # 뿌리 α는 꺼진 채(자식만)
    assert "alpha" not in {k for k in on.payload["stats"]["inter"] if k != "alpha_child"}  # 뿌리 Inter.stats는 그대로


def test_child_alpha_sound(tmp_path, monkeypatch):
    import nn_verifier.prepare as vp

    real = vp.prepare
    seen = []

    def spy(problem, *a, **kw):
        out = real(problem, *a, **kw)
        if kw.get("inter_alpha_iters", 0) > 0 and not hasattr(out, "status"):
            seen.append((problem.graph, problem.input_set, out[1]))
        return out

    monkeypatch.setattr(vp, "prepare", spy)
    rng = np.random.default_rng(7)
    probs = _nets(tmp_path, 10, 20261008, max_in=3, margin=(0.2, 1.0))
    counts = {}
    for p in probs:
        n0 = len(seen)
        r = verify(p, split="input", budget=Budget(30, 60), inter_alpha_child_iters=3, inter_alpha_child_min_L=-1e9, inter_alpha_child_max_depth=50)
        counts[r.status] = counts.get(r.status, 0) + 1
        assert r.status is not Status.ERROR, (p.id, r.reason)
        obj = p.objectives[0]
        if r.status is Status.VERIFIED:  # 잘못된 인증이 없는가: 표본 m의 최소 > 0
            X = _points(p.input_set, rng)
            X = np.concatenate([X, rng.uniform(p.input_set.lo, p.input_set.hi, (1500, p.input_set.lo.size))])
            m = obj.value(p.graph.forward(X))
            assert float(np.min(m)) > 0, (p.id, float(np.min(m)))
        if r.status is Status.FALSIFIED:  # 반례는 recheck를 거친 실제 점
            x = np.asarray(r.payload["counterexample"]["x"], dtype=np.float64)
            assert np.all(x >= p.input_set.lo - 1e-6) and np.all(x <= p.input_set.hi + 1e-6)
            assert float(obj.value(p.graph.forward(x))) <= 1e-5
        assert len(seen) - n0 == (_alpha_child(r) or {}).get("calls", 0)
    bad = []
    for g, box, inter in seen:  # α를 켠 자식 Inter ⊇ 자식 상자의 ReLU 입력값
        Z = _preacts(g, _points(box, rng))
        bad += _violations(g, inter, Z)
    print(f"\nstatus {dict((k.value, v) for k, v in counts.items())}, α child prepares {len(seen)}")
    assert len(seen) >= 10
    assert not bad, "\n".join(bad)


def test_child_alpha_cli_and_probe(tmp_path, toy_problem):
    from nn_verifier.run import build_parser

    a = build_parser().parse_args(["m.onnx", "s.vnnlib", "--inter-alpha-child-iters", "3"])
    assert (a.inter_alpha_child_iters, a.inter_alpha_child_min_L, a.inter_alpha_child_max_depth) == (3, -1.0, 8)
    a = build_parser().parse_args(["m.onnx", "s.vnnlib", "--inter-alpha-child-min-L", "-0.3", "--inter-alpha-child-max-depth", "10"])
    assert (a.inter_alpha_child_iters, a.inter_alpha_child_min_L, a.inter_alpha_child_max_depth) == (0, -0.3, 10)

    sys.path.insert(0, str(ROOT / "scripts" / "tools"))
    import acas_run

    ap = acas_run.build_parser()
    o = acas_run.make_opts(ap.parse_args(["--inter-alpha-child-iters", "3"]), ap)  # 뿌리 α 없이 자식만
    assert (o["inter_alpha_child_iters"], o["inter_alpha_child_min_L"], o["inter_alpha_child_max_depth"]) == (3, -1.0, 8)
    assert "inter_alpha_iters" not in o
    o = acas_run.make_opts(
        ap.parse_args(
            [
                "--inter-alpha-iters",
                "20",
                "--inter-alpha-child-iters",
                "3",
                "--inter-alpha-child-min-L",
                "-0.3",
                "--inter-alpha-child-max-depth",
                "10",
            ]
        ),
        ap,
    )
    assert (o["inter_alpha_iters"], o["inter_alpha_child_iters"], o["inter_alpha_child_min_L"], o["inter_alpha_child_max_depth"]) == (20, 3, -0.3, 10)
    assert "inter_alpha_child_iters" not in acas_run.make_opts(ap.parse_args([]), ap)
    for bad in (["--inter-alpha-child-min-L", "-0.3"], ["--inter-alpha-child-max-depth", "10"]):
        with pytest.raises(SystemExit):
            acas_run.make_opts(ap.parse_args(bad), ap)

    r = verify(toy_problem, split="activation", budget=Budget(30, 40), inter_alpha_child_iters=3)
    assert r.scope["inter_alpha_child_ignored"] is True
    assert r.scope["inter_alpha_child"] == {"iters": 3, "min_L": -1.0, "max_depth": 8}
    assert "alpha_child" not in ((r.payload.get("stats") or {}).get("inter") or {})

    pytest.importorskip("psutil")
    sys.path.insert(0, str(ROOT / "scripts" / "tools"))
    import chain_9alpha as ch

    s = ch.parse_setting("ia20c3m-1d8", [])
    assert (
        s.args
        == ["--inter-alpha-iters", "20", "--inter-alpha-child-iters", "3", "--inter-alpha-child-min-L", "-1", "--inter-alpha-child-max-depth", "8"]
        and s.inter_alpha_iters == 20
    )
    s = ch.parse_setting("c3m-0.3d10", [])
    assert (
        s.args == ["--inter-alpha-child-iters", "3", "--inter-alpha-child-min-L", "-0.3", "--inter-alpha-child-max-depth", "10"]
        and s.inter_alpha_iters == 0
    )
    assert ch.parse_setting("ia5s", []).args == ["--inter-alpha-iters", "5", "--inter-alpha-granularity", "shared"]
    for bad in ("c3", "ia", "c3m-d8", "x5", ""):
        with pytest.raises(SystemExit):
            ch.parse_setting(bad, [])
