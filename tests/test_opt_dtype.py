"""순서 13-1 F9b — 혼합 정밀도 α·β 탐색(CrownAbstraction(opt_dtype=…), HANDOFF-13 §2.1·H13-2).

보장하는 것: (1) test_opt_dtype_off_identical — 기본(opt_dtype 생략)과 opt_dtype=float64 명시가 bound·bound_batch(toy·무작위 망·조각)와
  run_instance(toy·ACAS 1건) JSON(시간 키 제외)에서 비트 동일하고, 기본 payload["bound"]에 opt_dtype 키가 없으며 scope["opt_dtype"] = "float64",
  실제 프리셋에서 presets_to_opts가 CPU 항목에는 opt_dtype 키를 넣지 않고(CONFIG 열 불변) `@cuda` 4항목만 float32(-146). (2) test_opt_dtype_sound — float32 탐색(α 20·β 20)의 보고
  L_rows·L이 toy·무작위 망 30개 × ε 3개의 뿌리·활성 분할 조각에서 격자(조각 조건을 만족하는 점) 최소값 이하(test_sound_grid와 같은 여유).
  (3) test_opt_dtype_final_f64 — 보고 L_rows = 같은 α·β로 float64 backward를 다시 한 값(상대차 ≤ 1e-12), run_instance(opt_dtype="float32")의
  scope.arithmetic·payload["bound"]에 기록, CLI·presets_to_opts 연결.
보장하지 않는 것: float32 탐색이 float64 탐색과 같은 L을 낸다는 것(±ε — 표는 scripts/tools/opt_dtype_toy.py·EXPERIMENTS #13-1),
  GPU float32 반올림(13-4 Colab)."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest
import torch

from _nets import random_chain_net, save
from test_batch_equivalence import _domains, _problem, _rel, _unstable
from test_beta_toy import TABLE
from test_sound_grid import _samples, _tol
from nn_verifier.abstraction.base import InterStack, backward, combine_rows, get_device, linear_lower_t, relu_inputs, stack_objectives, tt
from nn_verifier.abstraction.crown import CrownAbstraction, _beta_arg, _piece
from nn_verifier.bab.domain import Domain, DomainBatch, Split
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.run import build_parser, result_json, run_instance
from nn_verifier.spec.types import Box, Objective, Problem

torch.set_num_threads(2)

CONFIGS = (
    dict(alpha_iters=0, beta_iters=0),
    dict(alpha_iters=20, beta_iters=20),
    dict(alpha_iters=0, beta_iters=20),
    dict(alpha_iters=20, beta_iters=20, alpha_child_iters=3),
)
ACAS_ONNX, ACAS_PROP = "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz", "vnnlib/prop_3.vnnlib.gz"


def _strip(o):
    """시간·메모리 키(…_s, …bytes…)를 재귀적으로 뺀 사본(test_attack_first와 같은 규칙)."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (isinstance(k, str) and (k.endswith("_s") or "bytes" in k))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _same(a, b) -> None:
    """BoundResult 두 개가 비트 동일(L·L_rows·A·α·β·lam_relu)."""
    assert a.L == b.L
    assert np.array_equal(a.L_rows, b.L_rows) and np.array_equal(a.A, b.A)
    assert a.alpha.keys() == b.alpha.keys() and all(np.array_equal(a.alpha[t], b.alpha[t]) for t in a.alpha)
    assert a.beta == b.beta
    assert a.lam_relu.keys() == b.lam_relu.keys() and all(np.array_equal(a.lam_relu[t], b.lam_relu[t]) for t in a.lam_relu)


def _toy_domains():
    return [None] + [Domain(None, sp, beta=dict(b)) for sp, b, _, _ in TABLE[1:]]


def test_opt_dtype_off_identical(tmp_path, toy_problem, acas_dir):
    # (a) toy(IBP 중간 구간, 안내서 3.4 표의 분할) — bound
    problem, inter = prepare(toy_problem, "crown", inter="ibp")
    doms = [None if d is None else dataclasses.replace(d, box=problem.input_set) for d in _toy_domains()]
    for kw in CONFIGS:
        e0, e1 = CrownAbstraction(**kw), CrownAbstraction(**kw, opt_dtype=torch.float64)
        assert e0.opt_dtype is torch.float64
        for d in doms:
            a = e0.bound(problem, d, inter)
            b = e1.bound(problem, d, inter)
            _same(a, b)
            assert e0.last_history == e1.last_history
    # (b) 무작위 망 4개 × 조각 5개(활성·입력 분할, α·β 상속) — bound와 K = 4 bound_batch
    rng = np.random.default_rng(20261020)
    for i in range(4):
        problem, inter = _problem(rng, tmp_path, i)
        root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        doms = [None] + _domains(rng, problem, inter, root, n=4)
        for kw in CONFIGS:
            e0, e1 = CrownAbstraction(**kw), CrownAbstraction(**kw, opt_dtype=torch.float64)
            for d in doms:
                _same(e0.bound(problem, d, inter), e1.bound(problem, d, inter))
                assert e0.last_history == e1.last_history
            for a, b in zip(e0.bound_batch(problem, DomainBatch(doms[1:]), inter), e1.bound_batch(problem, DomainBatch(doms[1:]), inter)):
                _same(a, b)
    # (c) ACAS 1_1 prop_3 run_instance(공격 끔·조각 상한 — 시간에 무관한 종료): 기본 vs "float64" 명시 JSON(시간 키 제외)
    outs = []
    for kw in ({}, {"opt_dtype": "float64"}):
        combined, cases, info = run_instance(
            acas_dir / ACAS_ONNX, acas_dir / ACAS_PROP, attack="none", timeout=600, max_domains=300, split="activation", **kw
        )
        d = json.loads(json.dumps(result_json(combined, cases, info)))
        assert d["scope"]["opt_dtype"] == "float64" and "opt=" not in d["scope"]["arithmetic"]
        for c in d["cases"]:
            assert "opt_dtype" not in c["payload"]["bound"] and "opt_final_s" not in c["payload"]["bound"]
        outs.append(_strip(d))
    assert outs[0] == outs[1]
    # (d) 실제 프리셋 — opt_dtype 키 없음(CONFIG 열 불변, H13-4: 프리셋 파일에는 넣지 않음)
    from nn_verifier.io.vnncomp import PRESETS, presets_to_opts

    names = [k for k in json.loads(PRESETS.read_text(encoding="utf-8")) if not k.startswith("_")]
    # -146(13-6): CPU 항목은 키 없음(CONFIG 열 불변), `@cuda` 4항목만 opt_dtype float32
    assert names and all("opt_dtype" not in presets_to_opts(n) for n in names if not n.endswith("@cuda"))
    assert all(presets_to_opts(n.split("@")[0], device="cuda")["opt_dtype"] == "float32" for n in names if n.endswith("@cuda"))


def _forward_all(g, X: np.ndarray) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """float32 순전파 — (출력 (N, out), ReLU 입력 텐서 이름 → (N, numel))."""
    xt = torch.as_tensor(np.asarray(X, np.float32).reshape(len(X), *g.input_shape[1:]))
    with torch.no_grad():
        vals = g.run(xt, keep_all=True)
    return (
        vals[g.output_name].reshape(len(X), -1).numpy().astype(np.float64),
        {t: vals[t].reshape(len(X), -1).numpy().astype(np.float64) for t in relu_inputs(g)},
    )


def _check_sound(problem, inter, env, d, X, Y, Z, tag, fails) -> int:
    """조각 d(활성 분할만, 상자 = 뿌리)의 보고 L_rows·L ≤ 조각 조건을 만족하는 격자점의 최소값(+ 여유). 반환 검사 수(점이 없으면 0)."""
    names = relu_inputs(problem.graph)
    keep = np.ones(len(X), bool)
    for s in d.splits if d is not None else []:
        keep &= s.sign * Z[names[s.layer]][:, s.neuron] >= 0
    if not keep.any():
        return 0
    C, dd, term = stack_objectives(problem)
    rows = Y[keep] @ C.T - dd  # (N, R): Cᵢ·y − dᵢ
    br = env.bound(problem, d, inter)
    rmin = rows.min(0)
    for i, (Li, mi) in enumerate(zip(br.L_rows, rmin)):
        if mi < Li - _tol(mi):
            fails.append(f"{tag} row {i}: grid min {mi:.6g} < L_row {Li:.6g}")
    m = np.min([np.max(rows[:, term == k], 1) for k in np.unique(term)], 0)  # m = min_항 max_행 (combine_rows와 같은 꼴)
    if m.min() < br.L - _tol(m.min()):
        fails.append(f"{tag}: grid min m {m.min():.6g} < L {br.L:.6g}")
    return 1


def test_opt_dtype_sound(tmp_path, toy_problem):
    fails, n = [], 0
    env = CrownAbstraction(alpha_iters=20, beta_iters=20, opt_dtype=torch.float32)
    # toy(안내서 3.4) — 뿌리 + 표의 분할 조각 4개
    problem, inter = prepare(toy_problem, "crown", inter="ibp")
    rng = np.random.default_rng(0)
    X = _samples(problem.input_set, rng)
    Y, Z = _forward_all(problem.graph, X)
    for d in _toy_domains():
        d = None if d is None else dataclasses.replace(d, box=problem.input_set, beta=None)
        n += _check_sound(problem, inter, env, d, X, Y, Z, f"toy {None if d is None else d.splits}", fails)
    # 무작위 사슬 망 30개 × ε 3개: 뿌리 + 활성 분할 조각 3개(1~2개 분할, 부호 무작위, 뿌리 α 상속 절반)
    rng = np.random.default_rng(20261021)
    for net_id in range(30):
        model, n_out = random_chain_net(rng)[::2]
        g = load_graph(save(model, tmp_path / f"s{net_id}.onnx"))
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        for eps in (0.05, 0.25, 1.0):
            c = rng.uniform(-1, 1, g.input_dim)
            box = Box(c - eps, c + eps)
            problem, inter = prepare(Problem(g, box, [obj], f"s{net_id}"), "crown", inter="crown")
            X = _samples(box, rng)
            Y, Z = _forward_all(g, X)
            root = env.bound(problem, None, inter)
            n += _check_sound(problem, inter, env, None, X, Y, Z, f"net {net_id} eps {eps} root", fails)
            un = _unstable(inter, g)
            for k in range(3 if un else 0):
                pick = rng.permutation(len(un))[: int(rng.integers(1, 3))]
                sp = [Split(un[j][0], un[j][1], int(rng.choice([-1, 1]))) for j in pick]
                d = Domain(box, sp, alpha=root.alpha if rng.random() < 0.5 else None, depth=len(sp))
                n += _check_sound(problem, inter, env, d, X, Y, Z, f"net {net_id} eps {eps} dom {k} {sp}", fails)
    print(f"\nopt float32 soundness: {n} domains checked against grid, {len(fails)} violations")
    assert n >= 200
    assert not fails, "\n".join(fails[:20])


def _replay_f64(problem, inter, d, br) -> np.ndarray:
    """보고된 α·β로 bound_batch와 같은 꼴(K = 1 InterStack·평탄 β 색인)의 float64 backward를 다시 해 행별 하한을 얻는다."""
    g = problem.graph
    names = relu_inputs(g)
    box, inter_d, splits = _piece(problem, d, inter)
    C, dd, _ = stack_objectives(problem)
    stack = InterStack.of([inter_d], names)
    alpha = {t: tt(br.alpha[t], torch.float64)[None] for t in names}
    beta_vals = torch.tensor([float(br.beta.get(s, 0.0)) for s in splits], dtype=torch.float64, device=get_device())
    numel = {t: int(np.prod(g.shapes[t])) for t in names}
    with torch.no_grad():
        lam, const = backward(
            g, C, dd, stack, alpha=alpha, beta=_beta_arg(splits, names, beta_vals, get_device(), [0] * len(splits), numel), dtype=torch.float64
        )
        return linear_lower_t(lam, const, [box]).cpu().numpy()


def test_opt_dtype_final_f64(tmp_path, toy_problem, toy_paths):
    env = CrownAbstraction(alpha_iters=20, beta_iters=20, opt_dtype=torch.float32)
    worst, n = 0.0, 0
    problem, inter = prepare(toy_problem, "crown", inter="ibp")
    cases = [(problem, inter, [None if d is None else dataclasses.replace(d, box=problem.input_set) for d in _toy_domains()])]
    rng = np.random.default_rng(20261022)
    for i in range(6):
        problem, inter = _problem(rng, tmp_path, i)
        root = CrownAbstraction(alpha_iters=5).bound(problem, None, inter)
        cases.append((problem, inter, [None] + _domains(rng, problem, inter, root, n=4)))
    for problem, inter, doms in cases:
        _, _, term = stack_objectives(problem)
        for d in doms:
            br = env.bound(problem, d, inter)
            assert br.L_rows.dtype == np.float64 and br.A.dtype == np.float64
            assert all(a.dtype == np.float64 for a in br.alpha.values())
            assert all(np.all((a >= 0) & (a <= 1)) for a in br.alpha.values()) and all(v >= 0 for v in br.beta.values())
            rows = _replay_f64(problem, inter, d, br)
            worst = max(worst, _rel(br.L_rows, rows))
            assert br.L == combine_rows(br.L_rows, term)
            assert env.last_opt_final_s > 0
            n += 1
    print(f"\nopt float32 → final float64: {n} bounds, max rel(L_rows, float64 replay) {worst:.3e}")
    assert worst <= 1e-12
    # run_instance(toy, opt_dtype="float32"): scope·payload 기록
    combined, cases_r, info = run_instance(toy_paths[0], toy_paths[1], attack="pgd", inter="ibp", timeout=30, opt_dtype="float32")
    d = json.loads(json.dumps(result_json(combined, cases_r, info)))
    assert d["status"] == "verified"
    assert d["scope"]["opt_dtype"] == "float32" and "opt=float32, final=float64" in d["scope"]["arithmetic"]
    b = d["cases"][0]["payload"]["bound"]
    assert b["opt_dtype"] == "float32" and b["opt_final_s"] > 0
    with pytest.raises(ValueError):
        run_instance(toy_paths[0], toy_paths[1], opt_dtype="float16")
    # CLI·presets_to_opts 연결(프리셋 파일은 건드리지 않고 임시 파일로)
    assert build_parser().parse_args(["a", "b"]).opt_dtype == "float64"
    assert build_parser().parse_args(["a", "b", "--opt-dtype", "float32"]).opt_dtype == "float32"
    from nn_verifier.io.vnncomp import presets_to_opts

    pf = tmp_path / "presets.json"
    pf.write_text(json.dumps({"default": ["--beta-iters", "20"], "x": ["--beta-iters", "20", "--opt-dtype", "float32"]}), encoding="utf-8")
    assert presets_to_opts("x", pf)["opt_dtype"] == "float32" and "opt_dtype" not in presets_to_opts("default", pf)
