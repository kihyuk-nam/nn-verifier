"""순서 9a(HANDOFF-07 §3) — 분할 통계 기록(split_stats)은 기록 전용: (a) 무작위 소형 ReLU 사슬 망 + 활성 분할 BaB에서 켬/끔의
트리·L·판정·조각 수가 비트 동일, (b) layer_hist 합 = activation_splits이고 키는 relu_inputs 범위 안, (c) root_scores의 unstable 합 =
뿌리 조각에서 ActivationSplit.scores가 내는 후보 수(따로 계산해 대조), max도 같음. toy(IBP 중간 구간)는 층 0에 후보 2개·최대 0.21
(test_split_union과 같은 수). 입력 분할이면 layer_hist {}·root_scores None. result.json 직렬화(_to_jsonable)에서 층 키는 문자열이 된다."""

from __future__ import annotations

import json

import numpy as np
import pytest

from _nets import random_chain_net, save
from nn_verifier.abstraction.base import relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.bab import ActivationSplit, Budget, Domain, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import prepare
from nn_verifier.run import _to_jsonable
from nn_verifier.spec.types import Box, Objective, Problem

NEW_KEYS = ("layer_hist", "root_scores")


def _problems(tmp_path, n: int = 12) -> list[Problem]:
    rng = np.random.default_rng(20261001)
    out = []
    while len(out) < n:
        model, layers, n_out = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"s{len(out)}.onnx"))
        n_in = layers[0][0].shape[1]
        c = rng.uniform(-1, 1, n_in)
        rows = int(rng.integers(1, 3))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows) - 1.0)
        out.append(Problem(g, Box(c - 0.8, c + 0.8), [obj], f"s{len(out)}"))
    return out


def _run(p: Problem, on: bool, split="activation"):
    # attack=None: 뿌리 공격의 시간 예산 재시작이 없어 결정적. max_domains로 끝나게(시간 예산은 넉넉히)
    return verify(p, split=split, abstraction=CrownAbstraction(beta_iters=5), attack=None, budget=Budget(120, 40), split_stats=on)


def _strip(o, top: bool = True):
    """시간(time_s·*_s 측정값)·뿌리 Inter 통계·새 기록 키를 뺀 사본(나머지는 비트 비교)."""
    if isinstance(o, dict):
        drop = {"time_s", "inter"} if top else {"time_s"}
        s = {k: _strip(v, False) for k, v in o.items() if k not in drop}
        if top and "split" in s:
            s["split"] = {k: v for k, v in s["split"].items() if k not in NEW_KEYS}
        return s
    return o


def _root_cands(p: Problem):
    """verify와 같은 prepare·뿌리 하한으로 ActivationSplit.scores를 따로 계산(기록과 독립)."""
    pp, inter = prepare(p, CrownAbstraction(beta_iters=5), None, inter="crown")
    br = CrownAbstraction(beta_iters=5).bound(pp, Domain(pp.input_set, [], depth=0, id=0), inter)
    return ActivationSplit().scores(pp, Domain(pp.input_set, [], depth=0, id=0), br, inter), float(br.L)


def test_split_stats_record(tmp_path):
    n_split, multi_layer = 0, 0
    for p in _problems(tmp_path):
        on, off = _run(p, True), _run(p, False)
        # (a) 비트 동일: 판정·원인·트리(L 포함)·하한 기록·조각 수
        assert (on.status, on.reason) == (off.status, off.reason), p.id
        assert on.payload["tree"] == off.payload["tree"], p.id
        b_on = {k: v for k, v in on.payload["bound"].items() if k != "root_bound_s"}
        b_off = {k: v for k, v in off.payload["bound"].items() if k != "root_bound_s"}
        assert b_on == b_off, p.id
        assert _strip(on.payload["stats"]) == _strip(off.payload["stats"]), p.id
        sp_on, sp_off = on.payload["stats"].get("split"), off.payload["stats"].get("split")
        if sp_on is None:  # 뿌리에서 증명 → 분할 없음(두 쪽 다 키 없음)
            assert sp_off is None and on.reason == "root_bound"
            continue
        assert not any(k in sp_off for k in NEW_KEYS) and "record_error" not in sp_on
        # (b) 층별 히스토그램
        n_layers = len(relu_inputs(p.graph))
        hist = sp_on["layer_hist"]
        assert sum(hist.values()) == sp_on["activation_splits"], (p.id, hist, sp_on)
        assert all(isinstance(k, int) and 0 <= k < n_layers for k in hist), (p.id, hist)
        tree_layers = [node["splits"][-1][0] for node in on.payload["tree"][1:]]
        assert sorted(tree_layers) == sorted(k for k, c in hist.items() for _ in range(c)), p.id
        # (c) 뿌리 점수 분포 = 따로 계산한 뿌리 후보
        cands, L_root = _root_cands(p)
        assert L_root == on.payload["bound"]["L_root"], p.id
        rs = sp_on["root_scores"]
        assert sum(v["unstable"] for v in rs.values()) == len(cands), (p.id, rs)
        for k, v in rs.items():
            sk = [s for s, layer, _ in cands if layer == k]
            assert v["unstable"] == len(sk) and v["max"] == max(sk) and v["zeros"] == sum(s == 0.0 for s in sk)
            assert v["median"] == pytest.approx(float(np.median(sk)), rel=1e-12, abs=0.0)
        n_split += sp_on["activation_splits"] > 0
        multi_layer += len(hist) >= 2
        # result.json 직렬화: 층 키는 문자열, 값은 그대로
        js = json.loads(json.dumps(_to_jsonable(on.payload["stats"]["split"])))
        assert {int(k): v for k, v in js["layer_hist"].items()} == hist
    print(f"\nsplit cases {n_split}, multi-layer hist {multi_layer}")
    assert n_split >= 3 and multi_layer >= 1  # 시험이 실제로 분할을 거쳤는지


def test_split_stats_toy_and_input(toy_problem):
    r = verify(toy_problem, inter="ibp", attack=None, budget=Budget(60, 50))
    sp = r.payload["stats"]["split"]
    assert set(sp["root_scores"]) == {0} and sp["root_scores"][0]["unstable"] == 2  # toy: 층 0 후보 z₁·z₂
    assert sp["root_scores"][0]["max"] == pytest.approx(0.21, abs=1e-6) and sp["root_scores"][0]["zeros"] == 0
    assert sum(sp["layer_hist"].values()) == sp["activation_splits"] > 0
    ri = verify(toy_problem, split="input", inter="ibp", attack=None, budget=Budget(60, 20))
    spi = ri.payload["stats"]["split"]
    assert spi["layer_hist"] == {} and spi["root_scores"] is None and spi["input_splits"] > 0
