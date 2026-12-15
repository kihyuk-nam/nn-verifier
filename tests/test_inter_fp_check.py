"""순서 10-0 (b)′(DECISIONS -117): intermediate(fp_check) — 같은 장치·같은 α로 float32 vs float64 부족분/pad 기록.

보장하는 것: fp_check=0이면 구간·stats 종전과 비트 동일; fp_check>0이면 구간은 그대로이고 stats["fp_check"]만 추가되며,
  CPU float32에서 부족분/pad(1e-5)는 0.5 아래(소형 망·중간 α 끔·켬 모두).
보장하지 않는 것: CUDA에서의 비율(Colab 셀 8c가 잰다).
"""

from __future__ import annotations

import numpy as np
import torch

from _nets import random_chain_net, random_dag_net
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Box, Problem


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (isinstance(k, str) and k.endswith("_s"))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _probs(tmp_path, seed=20261013):
    from _nets import save
    from nn_verifier.model.graph import load_graph
    from nn_verifier.spec.types import Objective

    rng = np.random.default_rng(seed)
    out = []
    for i in range(5):
        model, n_out = random_chain_net(rng)[::2] if i < 3 else random_dag_net(rng)
        g = load_graph(save(model, tmp_path / f"fp{i}.onnx"))
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        c = rng.uniform(-1, 1, g.input_dim)
        out.append(Problem(g, Box(c - 0.5, c + 0.5), [obj], f"fp{i}"))
    return out


def test_inter_fp_check(tmp_path):
    torch.set_num_threads(1)
    for p in _probs(tmp_path):
        for akw in ({}, {"inter_alpha_iters": 3, "inter_alpha_layers": None}):
            _, a = prepare(p, "crown", inter="crown", **akw)
            _, b = prepare(p, "crown", inter="crown", inter_fp_check=-1, **akw)
            for t in a.bounds:  # 구간은 그대로(기록 전용)
                np.testing.assert_array_equal(a.bounds[t][0], b.bounds[t][0], err_msg=f"{p.id} {t} l")
                np.testing.assert_array_equal(a.bounds[t][1], b.bounds[t][1], err_msg=f"{p.id} {t} u")
            assert "fp_check" not in a.stats
            sa = _strip(a.stats)
            sb = _strip(b.stats)
            sb.pop("fp_check")
            for x in sb["layers"]:
                x.pop("fp_check", None)
            assert sa == sb  # fp_check 외 stats 동일
            fc = b.stats["fp_check"]
            tightened = [x for x in b.stats["layers"] if x.get("tightened") and x["rows"] > 0]
            assert fc["rows"] == sum(x["rows"] for x in tightened) and fc["rows"] > 0
            assert 0.0 <= fc["max_ratio"] < 0.5, (p.id, akw, fc)  # CPU float32 반올림은 pad의 절반 아래
            assert fc["n_over_half"] == 0
            assert set(fc["layers"]) == {x["layer"] for x in tightened}
