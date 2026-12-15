"""순서 9b(HANDOFF-07 §4) — 열린 조각 기록(dump_open)은 기록 전용: (a) 무작위 소형 ReLU 사슬 망에서 활성 분할·입력 분할 둘 다
dump_open 0 vs N의 판정·원인·트리(L 포함)·bound·stats가 비트 동일(open_domains·open_summary 키 외); (b) N > 0이면 항목 수 =
min(N, 큐 크기), L 내림차순, width_norm ∈ [0, 1], 층별 불안정 수 합 = unstable_total, 입력 분할 조각은 Π width_norm = 2^−(입력 분할 수)
·분할된 축의 폭 < 1(모든 축이 한 번 이상 나뉘면 width_norm_max < 1), 활성 분할 조각은 width_norm 전부 1; 기록된 조각은 트리의 열린 잎
(status "split", 자식 없음)이고 L이 같다; (c) 뿌리에서 증명되면 키 없음. toy(IBP)로도 한 번. result.json 직렬화(run.result_json)에
두 키가 그대로 들어간다."""

from __future__ import annotations

import json

import numpy as np
import pytest

from _nets import random_chain_net, save
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import Budget, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Status
from nn_verifier.run import result_json
from nn_verifier.spec.types import Box, Objective, Problem

NEW_KEYS = ("open_domains", "open_summary")
N = 7


def _problems(tmp_path, n: int = 10, seed: int = 20261009) -> list[Problem]:
    rng = np.random.default_rng(seed)
    out = []
    while len(out) < n:
        model, layers, n_out = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"o{seed}_{len(out)}.onnx"))
        n_in = layers[0][0].shape[1]
        c = rng.uniform(-1, 1, n_in)
        box = Box(c - 0.8, c + 0.8)
        C = rng.normal(size=(1, n_out))
        if len(out) % 2:  # 홀수: 무작위 d(반례·뿌리 증명도 섞임)
            d = rng.normal(size=1) - 1.0
        else:  # 짝수: 표본 최소보다 조금 아래 → 성립하지만 빠듯(분할이 많이 필요)
            xs = rng.uniform(box.lo, box.hi, size=(4000, n_in))
            v = (g.forward(xs) @ C.T).ravel()
            d = np.array([v.min() - 0.02 * (v.max() - v.min())])
        out.append(Problem(g, box, [Objective(C, d)], f"o{len(out)}"))
    return out


def _run(p: Problem, n: int, split: str, max_domains: int = 40):
    # attack=None: 결정적. max_domains로 끝나게(시간 예산은 넉넉히)
    return verify(p, split=split, abstraction=CrownAbstraction(beta_iters=5), attack=None, budget=Budget(120, max_domains), dump_open=n)


def _strip_stats(o, top: bool = True):
    """시간(time_s, 어느 깊이든)·뿌리 Inter 통계를 뺀 사본(나머지는 비트 비교)."""
    if isinstance(o, dict):
        drop = {"time_s", "inter"} if top else {"time_s"}
        return {k: _strip_stats(v, False) for k, v in o.items() if k not in drop}
    return o


def _check_entries(r, p: Problem, n: int, split: str) -> int:
    """(b) 항목 검사. 반환 = 기록 항목 수."""
    pl = r.payload
    od, osm = pl["open_domains"], pl["open_summary"]
    assert "record_error" not in osm, osm
    if "queue" in pl["stats"]:  # 예산 종료(timeout·max_domains): stats.queue = 큐 크기
        q = pl["stats"]["queue"] + (1 if r.reason == "no_split_candidates" else 0)
        assert osm["count"] == q, (p.id, osm, q)
    q = osm["count"]  # 하위 조각 falsified·no_split_candidates는 stats.queue 없음
    assert len(od) == min(n, q) == osm["recorded"], (p.id, osm, q)
    Ls = [x["L"] for x in od]
    assert Ls == sorted(Ls, reverse=True), (p.id, Ls)
    assert osm["L_max"] == Ls[0] and osm["L_min"] <= Ls[-1] and osm["L_min"] <= osm["L_median"] <= osm["L_max"]
    n_layers, n_in = len(relu_inputs(p.graph)), p.input_set.lo.size
    tree = {nd["id"]: nd for nd in pl["tree"]}
    open_leaf_L = sorted((nd["L"] for nd in pl["tree"] if nd["status"] == "split" and not nd["children"] and nd["id"] != 0), reverse=True)
    for x in od:
        wn = np.asarray(x["width_norm"])
        assert wn.shape == (n_in,) and np.all(wn >= 0) and np.all(wn <= 1), (p.id, wn)
        assert x["width_norm_max"] == wn.max() and x["width_norm_min"] == wn.min()
        assert x["width_norm_mean"] == pytest.approx(wn.mean(), rel=1e-12)
        ubl = x["unstable_by_layer"]
        assert set(ubl) == set(range(n_layers)) and sum(ubl.values()) == x["unstable_total"] >= 0, (p.id, ubl)
        if x["id"] is not None:  # 하한을 계산한 조각 = 트리의 열린 잎(같은 L)
            nd = tree[x["id"]]
            ok_status = ("split", "stuck") if r.reason == "no_split_candidates" else ("split",)  # 멈춘 조각도 열린 조각으로 기록
            assert nd["status"] in ok_status and not nd["children"] and nd["L"] == x["L"], (p.id, x["id"], nd)
            assert x["depth"] == len(nd["splits"]) + len(nd.get("input_splits", [])), (p.id, x)
        if split == "input":
            assert x["n_act_splits"] == 0 and x["n_input_splits"] == x["depth"]
            assert np.prod(wn) == pytest.approx(2.0 ** -x["n_input_splits"], rel=1e-9), (p.id, wn, x["n_input_splits"])
            if x["n_input_splits"] >= 1:
                assert wn.min() < 1
            assert (wn.max() < 1) == (x["n_input_splits"] >= n_in), (p.id, wn, x["n_input_splits"])
        else:
            assert x["n_input_splits"] == 0 and np.all(wn == 1.0), (p.id, wn)
    if all(x["id"] is not None for x in od) and r.reason != "no_split_candidates":
        assert Ls == open_leaf_L[: len(Ls)], (p.id, Ls, open_leaf_L[: len(Ls)])  # 큐 = 트리의 열린 잎 → L 상위 N개
    return len(od)


@pytest.mark.parametrize("split", ["activation", "input"])
def test_dump_open(tmp_path, split):
    n_rec, n_open, n_trunc = 0, 0, 0
    for p in _problems(tmp_path, 16):
        off, on = _run(p, 0, split), _run(p, N, split)
        # (a) 비트 동일
        assert (on.status, on.reason) == (off.status, off.reason), p.id
        assert on.payload["tree"] == off.payload["tree"], p.id
        b_on = {k: v for k, v in on.payload["bound"].items() if k != "root_bound_s"}
        b_off = {k: v for k, v in off.payload["bound"].items() if k != "root_bound_s"}
        assert b_on == b_off, p.id
        assert _strip_stats(on.payload["stats"]) == _strip_stats(off.payload["stats"]), p.id
        assert not any(k in off.payload for k in NEW_KEYS) and "dump_open" not in off.scope
        if on.status is Status.VERIFIED:  # (c) 뿌리 증명·큐 소진 → 열린 조각 없음 → 키 없음
            assert not any(k in on.payload for k in NEW_KEYS), p.id
            continue
        assert on.scope["dump_open"] == N
        if on.status is Status.FALSIFIED and "open_summary" not in on.payload:  # 뿌리 공격 반례·큐가 빈 채 반례 → 키 없음
            assert on.reason in ("attack", "candidate", "leaf"), p.id
            continue
        n_open += 1
        k = _check_entries(on, p, N, split)
        n_rec += k
        n_trunc += on.payload["open_summary"]["count"] > N
        # result.json에 그대로 들어간다(tree만 빠짐)
        js = json.loads(json.dumps(result_json(on, [on], {"onnx": None})))
        pl = js["cases"][0]["payload"]
        assert "tree" not in pl and len(pl["open_domains"]) == k and pl["open_summary"]["count"] == on.payload["open_summary"]["count"]
        assert {int(a): b for a, b in pl["open_domains"][0]["unstable_by_layer"].items()} == on.payload["open_domains"][0]["unstable_by_layer"]
    print(f"\n{split}: open cases {n_open}, recorded {n_rec}, truncated (queue > N) {n_trunc}")
    assert n_open >= 3 and n_trunc >= 1


def test_dump_open_root_proved_and_toy(tmp_path, toy_problem):
    # (c) 뿌리에서 증명: m = C·y − d, d = −1e4 → 뿌리 L > 0
    p = _problems(tmp_path, 1, seed=7)[0]
    obj = p.objectives[0]
    pr = Problem(p.graph, p.input_set, [Objective(obj.C, np.full(obj.rows, -1e4))], "proved")
    r = _run(pr, N, "activation")
    assert r.status is Status.VERIFIED and r.reason == "root_bound" and not any(k in r.payload for k in NEW_KEYS)
    # toy(IBP 중간 구간): 조각 수 상한으로 끝나면 열린 조각 기록
    rt = verify(toy_problem, inter="ibp", attack=None, budget=Budget(60, 3), dump_open=N)
    r0 = verify(toy_problem, inter="ibp", attack=None, budget=Budget(60, 3))
    assert (rt.status, rt.reason, rt.payload["tree"]) == (r0.status, r0.reason, r0.payload["tree"])
    assert rt.status is not Status.VERIFIED, rt.reason
    k = _check_entries(rt, toy_problem, N, "activation")
    print(
        f"\ntoy: {rt.status.value} {rt.reason}, open {rt.payload['open_summary']['count']}, recorded {k}, "
        f"unstable {[x['unstable_by_layer'] for x in rt.payload['open_domains']]}"
    )
    assert k >= 1
