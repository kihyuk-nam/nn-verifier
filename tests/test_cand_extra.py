"""순서 9e(HANDOFF-07 §7.1) — 후보 확장 `cand_extra`.

test_cand_extra_box: 무작위 소형 망(행 2~4)의 입력 분할형 조각(뿌리 상자의 부분 상자)에서 _candidates가 순전파하는 모든 점이 조각 상자 안이고,
  점 수가 none = 기존(꼭짓점·중심·부모 최선점), rows = + (행 수 − 1), upper = + 행 수, rows,upper = + (2·행 수 − 1)이며 extra 통계의
  evals가 그 수와 같다; cand_extra None·"none"·빈 집합은 같은 점을 같은 순서로 평가하고 verify 결과(트리·L·판정·stats)가 시간 키를 빼면
  같다(비트 동일). 켠 verify도 falsified면 recheck 통과.
test_cand_extra_upper: 상한 되밀기(base.backward sense="upper", CrownAbstraction.upper)의 건전성 — 무작위 사슬 망·DAG 망에서 격자/무작위
  표본 x마다 행별 Cᵢ·y(x) − dᵢ ≤ ūᵢ(x)(활성 분할 조각은 분할 조건을 만족하는 표본만, α·β는 최적화한 값), 최소 꼭짓점 x̄ᵢ에서
  m(x̄ᵢ) ≤ maxⱼ ūⱼ(x̄ᵢ), 위반 0. sense="upper"는 −backward(−C, −d)와 같은 값. 하한 L이 리팩터링 전후 같다는 근거는 test_toy_numbers
  (toy 기대값)·test_sound_grid·test_lp_dominates_crown 통과로 갈음한다(이 파일은 sense 기본값 = "lower" 경로가 명시 "lower"와 같음만 본다).
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest
import torch

import nn_verifier.attack.base as attack_base
from _nets import random_chain_net, random_dag_net, save
from nn_verifier.abstraction.base import backward, linear_upper_argmin, relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction, _piece
from nn_verifier.attack import Apgd
from nn_verifier.bab import Budget, Domain, Split, verify
from nn_verifier.bab.loop import _candidates, _new_extra_stats, cand_extra_config
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.result import Counterexample, Status, recheck
from nn_verifier.spec.types import Box, Objective, Problem


def _cstats():
    return {"checked": 0, "hits": 0, "rejected": 0, "steps": 0, "U_best": float("inf"), "time_s": 0.0}


def _strip_times(o):
    """시간 키(이름이 _s로 끝남)를 뺀 사본(비트 동일 비교용)."""
    if isinstance(o, dict):
        return {k: _strip_times(v) for k, v in o.items() if not (str(k).endswith("_s") or k in ("time_s", "time_budget_s"))}
    if isinstance(o, (list, tuple)):
        return [_strip_times(v) for v in o]
    return o


def _rand_problem(tmp_path, rng, i: int, rows: int, eps: float = 0.5) -> Problem:
    model, _, n_out = random_chain_net(rng)
    g = load_graph(save(model, tmp_path / f"ce{i}.onnx"))
    c = rng.uniform(-1, 1, g.input_dim)
    obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
    return Problem(g, Box(c - eps, c + eps), [obj], f"ce{i}")


def test_cand_extra_box(tmp_path, monkeypatch):
    rng = np.random.default_rng(20261001)
    seen: list[np.ndarray] = []
    orig = attack_base.objective

    def rec(problem, x):
        seen.append(x.detach().cpu().numpy().astype(np.float64).copy())
        return orig(problem, x)

    env = CrownAbstraction(beta_iters=0)
    n_cases = 0
    for i in range(6):
        R = int(rng.integers(2, 5))
        p = _rand_problem(tmp_path, rng, i, R)
        problem, inter = prepare(p, "crown", inter="crown")
        # 입력 분할형 조각: 뿌리 상자의 무작위 부분 상자(자기 상자, 뿌리 Inter는 상위 집합이라 건전)
        lo, hi = problem.input_set.lo, problem.input_set.hi
        a, b = rng.uniform(lo, hi), rng.uniform(lo, hi)
        sub = Box(np.minimum(a, b), np.maximum(a, b))
        parent_x = rng.uniform(lo - 0.3, hi + 0.3)  # 상자 밖일 수 있는 부모 최선점 → 투영
        base_pts = None  # 첫 case(extra_spec None)가 채움
        base_pts = None  # 첫 case(extra_spec None)가 채움
        for extra_spec, add in ((None, 0), ("none", 0), (set(), 0), ("rows", R - 1), ("upper", R), ("rows,upper", 2 * R - 1)):
            extra = cand_extra_config(extra_spec)
            child = Domain(sub, [], depth=1)
            child.x_best = parent_x.copy()
            cb = env.bound(problem, child, inter)
            st = _cstats()
            if extra:
                st["extra"] = _new_extra_stats(extra)
            monkeypatch.setattr(attack_base, "objective", rec)
            seen.clear()
            _candidates(problem, child, cb, None, 0, st, torch.Generator().manual_seed(0), extra, env, inter)
            monkeypatch.setattr(attack_base, "objective", orig)
            assert len(seen) == 1
            pts = seen[0]
            assert pts.shape == (3 + add, problem.input_set.lo.size), (extra_spec, pts.shape)
            assert st["checked"] == 3 + add
            tol = 2 * np.finfo(np.float32).eps * (1 + np.abs(sub.lo))
            assert np.all(pts >= sub.lo - tol) and np.all(pts <= sub.hi + 2 * np.finfo(np.float32).eps * (1 + np.abs(sub.hi)))
            if not extra:
                base_pts = pts if extra_spec is None else base_pts
                np.testing.assert_array_equal(pts, base_pts)  # None·"none"·빈 집합: 같은 점·같은 순서
                assert "extra" not in st
            else:
                np.testing.assert_array_equal(pts[:3], base_pts)  # 기존 점이 앞, 확장 점은 뒤
                if "rows" in extra:
                    assert st["extra"]["rows"]["evals"] == R - 1
                if "upper" in extra:
                    assert st["extra"]["upper"]["evals"] == R and st["extra"]["upper"]["calls"] == 1
            n_cases += 1
    assert n_cases == 36

    # verify: None·"none"·빈 집합은 같은 결과(시간 키 제외), 켠 실행은 건전(falsified면 recheck 통과)
    for i in range(3):
        p = _rand_problem(tmp_path, rng, 100 + i, int(rng.integers(2, 4)), eps=0.3)
        for split in ("input", "activation"):
            kw = dict(
                split=split,
                abstraction=CrownAbstraction(beta_iters=5),
                attack=Apgd(seed=0, samples=64, steps=10),
                inter="crown",
                budget=Budget(60, 40),
            )
            r0 = verify(p, **kw)
            outs = [verify(p, cand_extra=c, **kw) for c in (None, "none", set())]
            for r in outs:
                assert r.status is r0.status and r.reason == r0.reason
                assert _strip_times(r.payload) == _strip_times(r0.payload)
                assert r.scope["cand_extra"] == []
                assert "extra" not in r.payload["attack"].get("candidates", {})
            rx = verify(p, cand_extra="rows,upper", **kw)
            assert rx.scope["cand_extra"] == ["rows", "upper"]
            if rx.status is Status.FALSIFIED:
                assert recheck(p, Counterexample.from_dict(rx.payload["counterexample"]).x)[0]
            if r0.status is Status.VERIFIED:  # 후보 확장은 하한·분할을 바꾸지 않는다
                assert rx.status is Status.VERIFIED
            ext = rx.payload["attack"]["candidates"]["extra"]
            assert set(ext) == {"rows", "upper"} and ext["upper"]["calls"] == ext["rows"]["evals"] // max(1, len(p.objectives[0].d) - 1)


def _forward64(g, xs: np.ndarray) -> dict[str, np.ndarray]:
    with torch.no_grad():
        vals = g.run(torch.as_tensor(xs, dtype=torch.float64).reshape(len(xs), *g.input_shape[1:]), keep_all=True)
    return {k: v.reshape(len(xs), -1).numpy() for k, v in vals.items()}


def _samples(box: Box, rng, n: int = 4000) -> np.ndarray:
    d = box.lo.size
    if d == 2:
        g0, g1 = (np.linspace(box.lo[i], box.hi[i], 61) for i in range(2))
        return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)
    corners = np.array(list(itertools.product(*zip(box.lo, box.hi))))
    return np.concatenate([rng.uniform(box.lo, box.hi, (n, d)), corners])


def test_cand_extra_upper(tmp_path):
    rng = np.random.default_rng(9)
    violations, n_pts, n_bar, n_dom, n_beta = [], 0, 0, 0, 0
    for net_id in range(16):
        kind = "chain" if net_id < 12 else "dag"
        model, n_out = random_chain_net(rng)[::2] if kind == "chain" else random_dag_net(rng)
        g = load_graph(save(model, tmp_path / f"up{net_id}.onnx"))
        rows = int(rng.integers(1, 4))
        objs = [Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))]
        if net_id % 4 == 3:  # 항 2개(논리합) — m = min_k max_i
            objs.append(Objective(rng.normal(size=(2, n_out)), rng.normal(size=2)))
        c = rng.uniform(-1, 1, g.input_dim)
        eps = float(rng.choice([0.1, 0.5, 1.0]))
        box = Box(c - eps, c + eps)
        problem, inter = prepare(Problem(g, box, objs, f"{kind}{net_id}"), "crown", inter="crown")
        C = np.concatenate([o.C for o in objs])
        d = np.concatenate([o.d for o in objs])
        term = np.concatenate([np.full(o.rows, k) for k, o in enumerate(objs)])
        xs = _samples(box, rng)
        vals = _forward64(g, xs)
        rowv = vals[g.output_name] @ C.T - d  # (N, R) 실수(float64) 행 값

        # 조각들: 뿌리(α 최적화), 부분 상자(입력 분할형), 활성 분할 조각(분할 1~2개 + β 최적화)
        doms = [(None, None), (Domain(Box(c - eps / 2, c + eps / 3), [], depth=1), None)]
        names = relu_inputs(g)
        unst = [(k, j) for k, t in enumerate(names) for j in np.flatnonzero(((inter.bounds[t][0] < 0) & (inter.bounds[t][1] > 0)).ravel())]
        if unst:
            pick = [unst[int(q)] for q in rng.choice(len(unst), size=min(2, len(unst)), replace=False)]
            splits = [Split(int(k), int(j), int(rng.choice([-1, 1]))) for k, j in pick]
            doms.append((Domain(box, splits, depth=len(splits)), splits))
        for dom, splits in doms:
            env = CrownAbstraction(alpha_iters=5, beta_iters=5)
            br = env.bound(problem, dom, inter)
            Au, cu = env.upper(problem, dom, inter, br)
            n_beta += int(bool(br.beta) and max(br.beta.values()) > 0)
            dbox = dom.box if dom is not None else box
            inside = np.all((xs >= dbox.lo) & (xs <= dbox.hi), axis=1)
            if splits:
                for s in splits:
                    z = vals[names[s.layer]][:, s.neuron]
                    inside &= s.sign * z >= 0
            ub = xs @ Au.T + cu[None, :]
            bad = rowv[inside] > ub[inside] + 1e-9 * (1 + np.abs(ub[inside]))
            if bad.any():
                violations.append(
                    f"{kind}{net_id} dom {None if dom is None else dom.splits}: {int(bad.sum())} row violations, "
                    f"max excess {float((rowv[inside] - ub[inside]).max()):.3g}"
                )
            n_pts += int(inside.sum())
            # 하한 쪽도 같은 표본에서 성립(같은 경로의 다른 sense)
            Lb = (rowv[inside] >= (br.L_rows[None, :] - 1e-9 * (1 + np.abs(br.L_rows[None, :])))).all()
            assert Lb, f"{kind}{net_id}: lower row bound violated"
            # 최소 꼭짓점 x̄ᵢ: m(x̄ᵢ) ≤ min_k max_{j∈k} ūⱼ(x̄ᵢ) (분할 조건을 만족하는 x̄만 — 활성 분할 조각의 상한은 조각 안에서만 성립)
            xb = linear_upper_argmin(Au, dbox)
            assert np.all(xb >= dbox.lo) and np.all(xb <= dbox.hi)
            vb = _forward64(g, xb)
            ok = np.ones(len(xb), dtype=bool)
            if splits:
                for s in splits:
                    ok &= s.sign * vb[names[s.layer]][:, s.neuron] >= 0
            rb = vb[g.output_name] @ C.T - d
            m_true = np.min([rb[:, term == k].max(1) for k in np.unique(term)], axis=0)
            ubb = xb @ Au.T + cu[None, :]
            m_up = np.min([ubb[:, term == k].max(1) for k in np.unique(term)], axis=0)
            badb = ok & (m_true > m_up + 1e-9 * (1 + np.abs(m_up)))
            if badb.any():
                violations.append(f"{kind}{net_id}: m(x̄) > max ū(x̄) at {int(badb.sum())} vertices")
            n_bar += int(ok.sum())
            # x̄ᵢ는 ūᵢ의 상자 위 최소점
            inbox = np.all((xs >= dbox.lo) & (xs <= dbox.hi), axis=1)
            umin = ub[inbox].min(0)
            assert np.all(np.diag(ubb) <= umin + 1e-9 * (1 + np.abs(umin)))
            # sense="upper" = −backward(−C, −d) (같은 α·β)
            g_, inter_d, spl = _piece(problem, dom, inter)
            alpha = {t: torch.as_tensor(br.alpha[t], dtype=torch.float64) for t in names}
            from nn_verifier.abstraction.crown import _beta_arg

            bv = torch.tensor([float(br.beta.get(s, 0.0)) for s in spl], dtype=torch.float64)
            barg = _beta_arg(spl, names, bv, torch.device("cpu"))
            with torch.no_grad():
                lu, cu2 = backward(g, C, d, inter_d, alpha=alpha, beta=barg, sense="upper")
                ln, cn = backward(g, -C, -d, inter_d, alpha=alpha, beta=barg)
                l0, c0 = backward(g, C, d, inter_d, alpha=alpha, beta=barg)
                l1, c1 = backward(g, C, d, inter_d, alpha=alpha, beta=barg, sense="lower")
            np.testing.assert_allclose(lu.numpy(), -ln.numpy(), rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(cu2.numpy(), -cn.numpy(), rtol=1e-12, atol=1e-12)
            assert torch.equal(l0, l1) and torch.equal(c0, c1)  # 기본 sense = "lower" 경로 그대로
            n_dom += 1
    with pytest.raises(ValueError):
        backward(g, C, d, inter, sense="sideways")
    print(
        f"\nupper soundness: {n_dom} domains ({n_beta} with β > 0), {n_pts} sample points, {n_bar} vertices x̄ checked, violations {len(violations)}"
    )
    assert n_beta >= 1  # +β·sign 주입 경로가 실제로 쓰였다
    assert not violations, "\n".join(violations)
