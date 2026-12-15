"""순서 9-α-1(HANDOFF-09 §0·§2, F10-α) — 층별 CROWN 중간 구간 안 α 최적화.
(1) test_inter_alpha_sound: 무작위 소형 30망(사슬 20 + DAG 10) × ε ∈ {0.1, 0.5, 1.0}에서 α 5회 뒤 중간 구간이 float64 순전파의
    ReLU 입력값(무작위 2,000점 + 상자 꼭짓점)을 모두 포함(위반 0) — α 0도 같은 점에서 확인.
(2) test_inter_alpha_tighter: ε 0.5에서 층마다 Σ(u−l)(α 5) ≤ Σ(u−l)(α 0), stats.alpha 기록; 반복 0(α = 0 텐서)이 종전
    스칼라 α = 0 경로와 비트 동일하고 행별 최선 ≥ 그 값; shared 입도도 건전; alpha_layers={1}이면 층 1 밖에는 층별 alpha 키가 없음.
(3) test_inter_alpha_off_identical: inter_alpha_iters=0 = 인자 없는 호출과 비트 동일(prepare 구간·stats, verify digest,
    CLI result.json — 시간 키 제외), scope.inter_alpha = None; CLI --inter-alpha-iters 3이면 scope·stats에 iters 3, toy verified."""

from __future__ import annotations

import dataclasses
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

from _nets import random_chain_net, random_dag_net, save
from nn_verifier.abstraction.base import Inter, backward, linear_lower, relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction, _alpha_rows, _alpha_tensors
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.bab import Budget, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Objective, Problem

ROOT = Path(__file__).resolve().parents[1]
EPS = (0.1, 0.5, 1.0)
TIME_KEYS = {
    "time_s",
    "prepare_s",
    "root_bound_s",
    "sample_time_s",
    "zono_time_s",
    "crown_time_s",
    "tail_time_s",
    "timeout_s",  # timeout_s: CLI 예산 = timeout − 적재 시간(실행마다 다름)
    "t_s",
    "last_improve_s",
}  # 15-5: payload.attack.history[*].t_s·last_improve_s(벽시계)
TOL = 1e-9


def _nets(tmp_path, n_chain=20, n_dag=10, seed=20261007):
    """(이름, Graph, Objective) 목록 — 사슬 n_chain + DAG n_dag(test_inter_f32_pad와 같은 생성기)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_chain + n_dag):
        kind = "chain" if i < n_chain else "dag"
        model, n_out = random_chain_net(rng)[::2] if kind == "chain" else random_dag_net(rng)
        g = load_graph(save(model, tmp_path / f"a{i}.onnx"))
        rows = int(rng.integers(1, 4))
        out.append((f"{kind}{i}", g, Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows)), rng))
    return out


def _points(box: Box, rng) -> np.ndarray:
    pts = [rng.uniform(box.lo, box.hi, (2000, box.lo.size))]
    if box.lo.size <= 4:
        pts.append(np.array(list(itertools.product(*zip(box.lo, box.hi)))))
    return np.concatenate(pts)


def _preacts(g, X: np.ndarray) -> dict[str, np.ndarray]:
    """float64 순전파의 ReLU 입력 텐서 값 (N, numel)."""
    xt = torch.as_tensor(X.reshape(X.shape[0], *g.input_shape[1:]), dtype=torch.float64)
    with torch.no_grad():
        vals = g.run(xt, keep_all=True)
    return {t: vals[t].reshape(X.shape[0], -1).numpy() for t in relu_inputs(g)}


def _violations(g, inter, Z: dict) -> list[str]:
    bad = []
    for k, t in enumerate(relu_inputs(g)):
        l, u = (b.reshape(1, -1) for b in inter.bounds[t])
        n = int(((Z[t] < l - TOL) | (Z[t] > u + TOL)).sum())
        if n:
            gap = float(np.max(np.maximum(l - Z[t], Z[t] - u)))
            bad.append(f"layer {k}: {n} points outside (max {gap:.3e})")
    return bad


def _widths(g, inter) -> list[float]:
    return [float(np.sum(inter.bounds[t][1] - inter.bounds[t][0])) for t in relu_inputs(g)]


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in TIME_KEYS and k != "env"}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def test_inter_alpha_sound(tmp_path):
    failures, n_checks, n_alpha = [], 0, 0
    for name, g, obj, rng in _nets(tmp_path):
        for eps in EPS:
            c = rng.uniform(-1, 1, g.input_dim)
            box = Box(c - eps, c + eps)
            Z = _preacts(g, _points(box, rng))
            p = Problem(g, box, [obj], name)
            for iters in (5, 0):
                _, inter = prepare(p, "crown", inter="crown", inter_alpha_iters=iters)
                n_checks += 1
                if iters:
                    assert inter.stats["alpha"]["iters"] == 5
                    n_alpha += any("alpha" in x for x in inter.stats["layers"])
                failures += [f"{name} eps={eps} iters={iters} {v}" for v in _violations(g, inter, Z)]
    print(f"\n{n_checks} checks, α loop ran in {n_alpha} of {n_checks // 2} α runs")
    assert n_alpha >= 30  # α 루프가 실제로 돈 경우가 충분히 있다
    assert not failures, "\n".join(failures)


def test_inter_alpha_tighter(tmp_path):
    worse, improved, gains = [], 0, []
    nets = _nets(tmp_path)
    for name, g, obj, rng in nets:
        c = rng.uniform(-1, 1, g.input_dim)
        p = Problem(g, Box(c - 0.5, c + 0.5), [obj], name)
        _, i0 = prepare(p, "crown", inter="crown")
        _, i5 = prepare(p, "crown", inter="crown", inter_alpha_iters=5)
        st = i5.stats["alpha"]
        assert st["iters"] == 5 and st["granularity"] == "target" and st["layers"] is None and st["lr"] == 0.1
        assert st["improved_rows"] >= 0 and st["time_s"] >= 0.0
        improved += st["improved_rows"]
        gains.append(st["mean_gain"])
        for k, (w0, w5) in enumerate(zip(_widths(g, i0), _widths(g, i5))):
            if w5 > w0 + TOL:
                worse.append(f"{name} layer {k}: Σ(u−l) α5 {w5:.6g} > α0 {w0:.6g}")
        for x in i5.stats["layers"]:
            if "alpha" in x:
                a = x["alpha"]
                assert a["rows"] == x["rows"] and 0 <= a["improved_rows"] <= a["rows"] and a["mean_gain"] >= -TOL
    print(f"\nimproved rows {improved}, mean_gain median {np.median(gains):.3g} max {np.max(gains):.3g}")
    assert not worse, "\n".join(worse)
    assert improved > 0  # 적어도 몇 행은 실제로 좁아진다

    # 반복 0(α = 0 텐서)은 종전 스칼라 α = 0 경로와 비트 동일 → 행별 최선 ≥ 종전 값(H9-3)
    n_cmp = 0
    for name, g, obj, rng in nets[:10] + nets[20:25]:
        c = rng.uniform(-1, 1, g.input_dim)
        box = Box(c - 0.5, c + 0.5)
        ibp = IbpAbstraction().intermediate(Problem(g, box, [obj], name))
        for k, t in enumerate(relu_inputs(g)):
            a_names = _alpha_tensors(g, t, ibp.bounds)
            if k == 0 or not a_names:
                continue
            sub, numel = dataclasses.replace(g, output_name=t), int(np.prod(g.shapes[t]))
            j = np.arange(numel)
            Cm = np.zeros((2 * numel, numel))
            Cm[j, j], Cm[numel + j, j] = 1.0, -1.0
            with torch.no_grad():
                lam, const = backward(sub, Cm, np.zeros(2 * numel), Inter(ibp.bounds), alpha=0.0, dtype=torch.float32)
            ref = linear_lower(lam, const, box).astype(np.float64)
            best, L0, _ = _alpha_rows(sub, Cm, ibp.bounds, box, a_names, g.shapes, 5, 0.1, "target", torch.float32)
            np.testing.assert_array_equal(L0, ref, err_msg=f"{name} layer {k}")
            assert (best >= ref).all(), (name, k)
            n_cmp += 1
    assert n_cmp >= 5

    # shared 입도: 건전(같은 점 검사) — 5망
    fails = []
    for name, g, obj, rng in nets[:3] + nets[20:22]:
        c = rng.uniform(-1, 1, g.input_dim)
        box = Box(c - 0.5, c + 0.5)
        _, ish = prepare(Problem(g, box, [obj], name), "crown", inter="crown", inter_alpha_iters=5, inter_alpha_granularity="shared")
        assert ish.stats["alpha"]["granularity"] == "shared"
        fails += [f"{name} shared {v}" for v in _violations(g, ish, _preacts(g, _points(box, rng)))]
    assert not fails, "\n".join(fails)

    # alpha_layers={1}: 층 1 밖에는 층별 alpha 키 없음
    n_l1 = 0
    for name, g, obj, rng in nets:
        c = rng.uniform(-1, 1, g.input_dim)
        _, i1 = prepare(Problem(g, Box(c - 0.5, c + 0.5), [obj], name), "crown", inter="crown", inter_alpha_iters=5, inter_alpha_layers={1})
        assert i1.stats["alpha"]["layers"] == [1]
        for x in i1.stats["layers"]:
            if x["layer"] != 1:
                assert "alpha" not in x, (name, x)
            n_l1 += "alpha" in x
    assert n_l1 > 0


def test_inter_alpha_off_identical(tmp_path, toy_problem, toy_paths):
    probs = [toy_problem]
    for name, g, obj, rng in _nets(tmp_path, n_chain=3, n_dag=2, seed=20261008):
        c = rng.uniform(-1, 1, g.input_dim)
        probs.append(Problem(g, Box(c - 0.5, c + 0.5), [obj], name))
    for p in probs:
        _, a = prepare(p, "crown", inter="crown")
        _, b = prepare(p, "crown", inter="crown", inter_alpha_iters=0, inter_alpha_lr=0.3, inter_alpha_granularity="shared", inter_alpha_layers={1})
        for t in a.bounds:
            np.testing.assert_array_equal(a.bounds[t][0], b.bounds[t][0], err_msg=f"{p.id} {t} l")
            np.testing.assert_array_equal(a.bounds[t][1], b.bounds[t][1], err_msg=f"{p.id} {t} u")
        assert _strip(a.stats) == _strip(b.stats) and "alpha" not in b.stats
        # verify: 같은 판정·bound·트리·stats(시간 제외)
        ra = verify(p, None, None, CrownAbstraction(alpha_iters=3, beta_iters=5), None, None, Budget(1000.0, 30))
        rb = verify(p, None, None, CrownAbstraction(alpha_iters=3, beta_iters=5), None, None, Budget(1000.0, 30), inter_alpha_iters=0)
        assert ra.scope["inter_alpha"] is None and rb.scope["inter_alpha"] is None
        assert (ra.status, ra.reason) == (rb.status, rb.reason)
        assert _strip(ra.scope) == _strip(rb.scope)
        assert _strip(ra.payload["bound"]) == _strip(rb.payload["bound"])
        assert _strip(ra.payload["stats"]) == _strip(rb.payload["stats"])
        assert [(n["id"], n["L"], n["status"]) for n in ra.payload["tree"]] == [(n["id"], n["L"], n["status"]) for n in rb.payload["tree"]]

    # CLI: --inter-alpha-iters 0 = 생략(시간 키 제외), 3이면 scope·stats에 기록되고 toy verified
    from nn_verifier.run import main

    out = {}
    for tag, extra in (("none", []), ("zero", ["--inter-alpha-iters", "0"])):
        js = tmp_path / f"{tag}.json"
        assert main([str(toy_paths[0]), str(toy_paths[1]), "--samples", "200", "--timeout", "1000", "--json", str(js), *extra]) == 0
        out[tag] = json.loads(js.read_text(encoding="utf-8"))
    assert out["none"]["scope"]["inter_alpha"] is None
    assert _strip(out["none"]) == _strip(out["zero"])
    js = tmp_path / "three.json"
    env = {**os.environ, "PYTHONPATH": str(ROOT / "src")}
    subprocess.run(
        [
            sys.executable,
            "-m",
            "nn_verifier.run",
            str(toy_paths[0]),
            str(toy_paths[1]),
            "--samples",
            "200",
            "--timeout",
            "1000",
            "--inter-alpha-iters",
            "3",
            "--json",
            str(js),
        ],
        check=True,
        capture_output=True,
        text=True,
        cwd=ROOT,
        env=env,
    )
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["status"] == "verified"
    assert d["scope"]["inter_alpha"] == {"iters": 3, "lr": 0.1, "granularity": "target", "layers": None}
    st = d["cases"][0]["payload"]["stats"]["inter"]
    assert st["alpha"]["iters"] == 3
