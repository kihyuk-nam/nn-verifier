"""순서 8d — 조각별 부분 재조이기 C(HANDOFF-05 §4.4): (1) test_retighten_subset: 재조인 구간 ⊆ 부모 구간(모든 원소), override가 없으면
inter_for는 기준 객체를 그대로 돌려주고, retighten=None·발동하지 않는 설정은 현행 verify와 결과(판정·L_root·조각별 L·트리)가 같다;
(2) test_retighten_sound: 무작위 소형 망 30개 × 활성 분할 트리 깊이 3(재조이기 켬: next_layer_cone·매 조각·연쇄 1)에서 조각마다
L ≤ 조각 안 격자 최소 m, 재조인 구간(과 조각 구간 전체)이 조각 안 표본의 실제 값을 담는다(위반 0); (3) test_receptive_next: 영향권
계산 = 다른 ReLU를 상수로 둔 선형 경로의 야코비안 비영 패턴(Gemm·Conv·Pad·AvgPool·GAP·Reshape·MatMul·Add2 지름길)."""

from __future__ import annotations

import numpy as np
import torch

from _nets import coverage_net, random_chain_net, random_dag_net, save
from nn_verifier.abstraction.base import inter_for, relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction, apply_splits
from nn_verifier.bab import Budget, Domain, ActivationSplit, verify
from nn_verifier.bab.loop import retighten_config, retighten_domain
from nn_verifier.abstraction.base import cone_mask, stack_objectives
from nn_verifier.model.graph import apply_node, load_graph, receptive_next
from nn_verifier.prepare import prepare
from nn_verifier.result import Status
from nn_verifier.spec.types import Box, Objective, Problem

CFG = {"scope": "next_layer_cone", "every_depth": 1, "chain": 1}


# ---------------------------------------------------------------- 도우미


def _values(g, xs: np.ndarray) -> dict[str, np.ndarray]:
    """표본들의 모든 ReLU 입력 값(float32 순전파) → {텐서: (N, numel)}."""
    with torch.no_grad():
        vals = g.run(torch.as_tensor(xs.astype(np.float32)).reshape(len(xs), *g.input_shape[1:]), keep_all=True)
    return {t: vals[t].reshape(len(xs), -1).numpy().astype(np.float64) for t in relu_inputs(g)}


def _members(g, vals: dict[str, np.ndarray], splits) -> np.ndarray:
    names = relu_inputs(g)
    m = np.ones(len(next(iter(vals.values()))), dtype=bool)
    for s in splits:
        z = vals[names[s.layer]][:, s.neuron]
        m &= (z >= 0) if s.sign > 0 else (z <= 0)
    return m


def _grid(box: Box, n: int = 101) -> np.ndarray:
    g0, g1 = (np.linspace(box.lo[i], box.hi[i], n) for i in range(2))
    return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)


def _tree(problem, inter, env, cfg, stats, state, depth: int = 3):
    """활성 분할 트리(깊이 depth): 자식마다 재조이기(cfg가 None이면 생략) → bound. 반환 [(조각, 부모 조각)] (뿌리 제외)."""
    root = Domain(problem.input_set, [])
    br = env.bound(problem, root, inter)
    root.L = float(br.L)
    act, out, frontier = ActivationSplit(), [], [(root, br)]
    for _ in range(depth):
        nxt = []
        for d, b in frontier:
            for k in act.children(d, b, problem, inter):
                if cfg is not None:
                    retighten_domain(problem, k, inter, cfg, stats, state)
                kb = env.bound(problem, k, inter)
                k.L = float(kb.L)
                out.append((k, d))
                nxt.append((k, kb))
        frontier = nxt
    return out


def _new_stats():
    return {"calls": 0, "rows": 0, "time_s": 0.0, "stabilized": 0, "skipped_cap": 0, "improved": 0, "crossed": 0}


def _chain_problem(rng, tmp_path, i):
    while True:
        model, layers, n_out = random_chain_net(rng)
        if layers[0][0].shape[1] == 2 and len(layers) >= 3:  # 입력 2, 은닉층 ≥ 2(위 층이 있어야 재조이기 대상이 생김)
            break
    g = load_graph(save(model, tmp_path / f"c{i}.onnx"))
    c, eps = rng.uniform(-1, 1, 2), float(rng.choice([0.25, 0.5, 1.0]))
    rows = int(rng.integers(1, 3))
    obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
    return Problem(g, Box(c - eps, c + eps), [obj], f"c{i}")


def _dag_problem(rng, tmp_path, i):
    model, n_out = random_dag_net(rng)
    g = load_graph(save(model, tmp_path / f"d{i}.onnx"))
    c, eps = rng.uniform(-1, 1, 4), float(rng.choice([0.25, 0.5]))
    obj = Objective(rng.normal(size=(1, n_out)), rng.normal(size=1))
    return Problem(g, Box(c - eps, c + eps), [obj], f"d{i}")


# ---------------------------------------------------------------- (1) 부분 집합 · 끄면 현행과 동일


def _digest(r) -> dict:
    p = r.payload
    tree = [(n["id"], n["parent"], tuple(map(tuple, n["splits"])), n["L"], n["status"], tuple(n["children"])) for n in p.get("tree", [])]
    st = p.get("stats", {})
    bound = {k: v for k, v in (p.get("bound") or {}).items() if k != "root_bound_s"}  # 시간 필드(8h)는 실행마다 다름
    return {
        "status": r.status,
        "reason": r.reason,
        "bound": bound,
        "tree": tree,
        "stats": {k: st.get(k) for k in ("domains", "max_depth", "queue", "split")},
    }


def test_retighten_subset(tmp_path):
    rng = np.random.default_rng(20261001)
    env = CrownAbstraction(beta_iters=5)
    n_checked = n_improved = 0
    for i in range(12):
        problem, inter = prepare(_chain_problem(rng, tmp_path, i) if i % 3 else _dag_problem(rng, tmp_path, i), "crown", inter="crown")
        # override가 없으면 inter_for는 기준 객체 그대로(현행)
        dom = Domain(problem.input_set, [])
        assert inter_for(dom, inter) is inter
        dom.inter_override = {}
        assert inter_for(dom, inter) is inter
        state = {"cone": cone_mask(problem.graph, stack_objectives(problem)[0])}
        for scope in ("next_layer_cone", "next_layer", "all_above"):
            stats = _new_stats()
            cfg = retighten_config({"scope": scope, "chain": 1, "max_rows": 40 if scope == "next_layer" else None})
            for k, parent in _tree(problem, inter, env, cfg, stats, state):
                mine, par = inter_for(k, inter), inter_for(parent, inter)
                if k.inter_override:
                    assert inter_for(k, inter) is mine  # 캐시: 반복 조회는 같은 객체
                for t, (idx, lo, hi) in (k.inter_override or {}).items():
                    assert np.all(lo <= hi), (problem.id, t)
                    pl, pu = (a.reshape(-1)[idx] for a in par.bounds[t])
                    assert np.all(lo >= pl) and np.all(hi <= pu), (problem.id, scope, t)  # override ⊆ 부모 구간(원소별)
                for t, (l, u) in mine.bounds.items():  # 덧씌운 Inter 전체 ⊆ 부모 것
                    assert np.all(l >= par.bounds[t][0]) and np.all(u <= par.bounds[t][1]), (problem.id, scope, t)
                n_checked += 1
            n_improved += stats["improved"]
            if scope == "next_layer":
                assert stats["rows"] <= 40 * stats["calls"]  # 조각당 행 수 상한(max_rows)
    print(f"\nsubset: {n_checked} pieces checked, {n_improved} entries tightened")
    assert n_checked > 100 and n_improved > 0

    # retighten=None·발동하지 않는 설정(min_L 문턱 ∞) = 옵션 없는 현행 호출(결정적 조건: 공격 없음·조각 수 상한으로 끝남)
    for i in range(6):
        p = _chain_problem(rng, tmp_path, 100 + i) if i % 2 else _dag_problem(rng, tmp_path, 100 + i)
        kw = dict(abstraction=CrownAbstraction(beta_iters=5), attack=None)
        r0 = verify(p, budget=Budget(600, 40), **kw)
        r1 = verify(p, budget=Budget(600, 40), retighten=None, **kw)
        r2 = verify(p, budget=Budget(600, 40), retighten={"min_L": 1e18}, **kw)
        assert _digest(r0) == _digest(r1) == _digest(r2), p.id
        assert r0.scope["retighten"] is None and "retighten" not in r0.payload["stats"]
        if "retighten" in r2.payload["stats"]:
            assert r2.payload["stats"]["retighten"]["calls"] == 0


# ---------------------------------------------------------------- (2) 건전성 — 격자·표본 대조


def test_retighten_sound(tmp_path):
    rng = np.random.default_rng(20261002)
    env = CrownAbstraction(beta_iters=5)
    cfg = retighten_config(CFG)
    fails, n_pieces, total = [], 0, _new_stats()
    for i in range(30):
        problem, inter = prepare(_chain_problem(rng, tmp_path, i), "crown", inter="crown")
        g = problem.graph
        xs = _grid(problem.input_set)
        vals = _values(g, xs)
        mv = np.min([o.value(g.forward(xs)) for o in problem.objectives], axis=0).reshape(-1)
        state = {"cone": cone_mask(g, stack_objectives(problem)[0])}
        for d, _ in _tree(problem, inter, env, cfg, total, state):
            m = _members(g, vals, d.splits)
            if not m.any():
                continue
            n_pieces += 1
            m_min = float(mv[m].min())
            if m_min < d.L - 1e-5 * (1 + abs(m_min)):
                fails.append(f"{problem.id} splits {d.splits}: grid min {m_min:.6g} < L {d.L:.6g}")
            piece = apply_splits(inter_for(d, inter), g, d.splits)
            for t, (l, u) in piece.bounds.items():  # 조각 구간 전체가 조각 안 표본 값을 담는다
                if t not in vals:
                    continue
                z = vals[t][m]
                tol = 1e-5 * (1 + np.abs(z))
                bad = (z < l.reshape(-1) - tol) | (z > u.reshape(-1) + tol)
                if bad.any():
                    j = np.argwhere(bad)[0]
                    fails.append(
                        f"{problem.id} splits {d.splits} {t}[{j[1]}]: value {z[j[0], j[1]]:.6g} outside "
                        f"[{l.reshape(-1)[j[1]]:.6g}, {u.reshape(-1)[j[1]]:.6g}] (override {t in (d.inter_override or {})})"
                    )
        # 끝에서 끝까지: 재조이기를 켠 verify가 verified면 격자 최소 m > 0
        r = verify(problem, abstraction=CrownAbstraction(beta_iters=5), attack=None, budget=Budget(20, 300), retighten=CFG)
        if r.status is Status.VERIFIED and mv.min() <= 0:
            fails.append(f"{problem.id}: WRONG CERTIFICATION grid min {mv.min():.6g}")
    print(
        f"\nsound: {n_pieces} pieces; retighten calls {total['calls']} rows {total['rows']} improved {total['improved']} "
        f"stabilized {total['stabilized']} crossed {total['crossed']} time {total['time_s']:.2f}s"
    )
    assert n_pieces >= 30 * 4 and total["improved"] > 0
    assert not fails, "\n".join(fails[:20])


# ---------------------------------------------------------------- (3) 영향권 = 선형 경로 야코비안 비영 패턴


def _direct_jacobian(g, x0: np.ndarray, start: str) -> dict[str, np.ndarray]:
    """start(ReLU 출력 또는 입력) 텐서 → 다음 ReLU 입력들의 야코비안(다른 ReLU 출력은 상수로 고정, float64). {텐서: (numel_t, numel_start)}."""
    relu_in = {g.nodes[n].inputs[0] for n in g.order if g.nodes[n].op == "Relu"}
    with torch.no_grad():
        base = g.run(torch.as_tensor(x0, dtype=torch.float64).reshape(1, *g.input_shape[1:]), keep_all=True)
    h0 = base[start].detach().clone()
    reach: list[str] = []

    def f(h):
        vals = {g.input_name: base[g.input_name]}
        if start in vals:
            vals[start] = h
        for n in g.order:
            node = g.nodes[n]
            if n == start:
                vals[n] = h
                continue
            v = apply_node(node, [vals[i] for i in node.inputs])
            vals[n] = v.detach() if node.op == "Relu" else v  # 다른 ReLU를 지나는 경로는 끊는다
        reach[:] = [t for t in sorted(relu_in)]
        return tuple(vals[t] for t in sorted(relu_in))

    J = torch.autograd.functional.jacobian(f, h0)
    return {t: Jt.reshape(int(np.prod(g.shapes[t])), -1).numpy() for t, Jt in zip(reach, J)}


def test_receptive_next(tmp_path):
    rng = np.random.default_rng(20261003)
    graphs = [load_graph(save(coverage_net(13, seed=s), tmp_path / f"cov{s}.onnx")) for s in range(2)]
    for i in range(6):
        graphs.append(load_graph(save(random_dag_net(rng)[0], tmp_path / f"dag{i}.onnx")))
    for i in range(4):
        model, layers, _ = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"ch{i}.onnx"))
        for n in g.order:  # 가중치 일부를 0으로: 비영 패턴만 따라가는지
            if g.nodes[n].op == "Gemm":
                W = g.nodes[n].params["W"]
                W[rng.random(W.shape) < 0.3] = 0.0
        graphs.append(g)
    n_cases = n_skip = 0
    for g in graphs:
        relu_nodes = [n for n in g.order if g.nodes[n].op == "Relu"]
        x0 = rng.normal(size=g.input_dim)
        starts = [(g.input_name, g.input_name)] + [(g.nodes[n].inputs[0], n) for n in relu_nodes]  # (부르는 이름, 야코비안 기준)
        for name, start in starts:
            J = _direct_jacobian(g, x0, start)
            numel = int(np.prod(g.shapes[name]))
            for j in sorted(set(rng.integers(0, numel, size=min(numel, 6)).tolist()) | {0, numel - 1}):
                got = receptive_next(g, name, j)
                for t, Jt in J.items():
                    want = np.flatnonzero(Jt[:, j] != 0)
                    have = got.get(t, np.array([], dtype=np.int64))
                    assert np.array_equal(np.sort(have), want), (g.path, name, j, t, have.tolist(), want.tolist())
                    n_skip += int(len(want) == 0)
                    n_cases += 1
                assert set(got) <= set(J)
            # 여러 색인 = 각 색인 결과의 합집합
            js = np.arange(0, numel, 2)
            many = receptive_next(g, name, js)
            for t in J:
                union = np.unique(np.concatenate([receptive_next(g, name, int(j)).get(t, np.array([], np.int64)) for j in js]))
                assert np.array_equal(many.get(t, np.array([], np.int64)), union)
    print(f"\nreceptive_next: {len(graphs)} graphs, {n_cases} (start, index, target) cases, {n_skip} empty")
    assert n_cases > 200
