"""순서 6a — float32 층별 조이기 + 여유(H3-1): 무작위 소형 망 30개(사슬 20 + DAG 10)에서 float32+여유 중간 구간이 float64 구간을
포함한다(l₃₂′ ≤ l₆₄, u₃₂′ ≥ u₆₄, 모든 ReLU 입력 원소). 여유 없이(pad=0) 비교한 최대 부족분과 그것을 pad·(1+|b|)로 나눈 비율도 출력하며,
비율이 0.1을 넘는 망이 있으면 실패한다(HANDOFF-03 §1 — 여유 1e-5는 #2b 실측 기반 경험값이지 반올림 상계 증명이 아니다)."""

from __future__ import annotations

import numpy as np
import torch

from _nets import random_chain_net, random_dag_net, save
from nn_verifier.abstraction.base import cone_mask, relu_inputs
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import inter_pad, prepare
from nn_verifier.spec.types import Box, Objective, Problem

RATIO_LIMIT = 0.1


def test_inter_f32_pad(tmp_path):
    rng = np.random.default_rng(20260929)
    failures, worst = [], []  # worst: (ratio, shortfall, net, layer)
    n_elems, n_tight = 0, 0
    for net_id in range(30):
        kind = "chain" if net_id < 20 else "dag"
        model, n_out = random_chain_net(rng)[::2] if kind == "chain" else random_dag_net(rng)
        g = load_graph(save(model, tmp_path / f"net{net_id}.onnx"))
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        c = rng.uniform(-1, 1, g.input_dim)
        eps = float(rng.choice([0.05, 0.25, 1.0]))
        p = Problem(g, Box(c - eps, c + eps), [obj], f"{kind}{net_id}")
        # 제품 경로: float32 + 여유(prepare 기본) vs float64(여유 0)
        _, i32 = prepare(p, "crown", inter="crown", cone=True, inter_dtype="float32")
        _, i64 = prepare(p, "crown", inter="crown", cone=True, inter_dtype="float64")
        pad = inter_pad()  # 장치별 여유(-102: cpu 1e-5, cuda 2e-5) — Colab CUDA 1 failed(2026-10-08) 수정: 종전 INTER_PAD 고정
        assert i32.stats["dtype"] == "float32" and i32.stats["pad"] == pad
        assert i64.stats["dtype"] == "float64" and i64.stats["pad"] == 0.0
        # 여유 없는 float32(진단용): 부족분 측정
        ibp = IbpAbstraction().intermediate(p)
        masks = cone_mask(g, obj.C)
        i32raw = CrownAbstraction().intermediate(p, ibp, masks, dtype=torch.float32, pad=0.0)
        for k, t in enumerate(relu_inputs(g)):
            l32, u32 = i32.bounds[t]
            l64, u64 = i64.bounds[t]
            lr, ur = i32raw.bounds[t]
            n_elems += l64.size
            n_tight += int(i64.stats["layers"][k]["rows"]) // 2
            bad = (l32 > l64) | (u32 < u64)
            if bad.any():
                j = int(np.argmax(bad.ravel()))
                failures.append(
                    f"{kind} net {net_id} layer {k}: l32' {l32.ravel()[j]!r} > l64 {l64.ravel()[j]!r} or "
                    f"u32' {u32.ravel()[j]!r} < u64 {u64.ravel()[j]!r}"
                )
            short = np.maximum(np.maximum(lr - l64, 0.0), np.maximum(u64 - ur, 0.0))  # 여유 없이 본 부족분
            ref = np.where(lr - l64 >= u64 - ur, np.abs(l64), np.abs(u64))
            ratio = short / (pad * (1 + ref))
            j = int(np.argmax(ratio.ravel()))
            worst.append((float(ratio.ravel()[j]), float(short.ravel()[j]), f"{kind}{net_id}", k))
    worst.sort(reverse=True)
    print(
        f"\n30 nets, {n_elems} ReLU-input elements ({n_tight} tightened); pad {pad:g}·(1+|b|); "
        f"max shortfall without pad {worst[0][1]:.3e} (ratio to pad {worst[0][0]:.4f}) at {worst[0][2]} layer {worst[0][3]}; "
        f"top-5 ratios {[round(w[0], 4) for w in worst[:5]]}"
    )
    assert not failures, "float32+pad does not contain float64:\n" + "\n".join(failures)
    over = [w for w in worst if w[0] > RATIO_LIMIT]
    assert not over, f"shortfall/pad ratio > {RATIO_LIMIT}: {over[:5]} — stop and report (HANDOFF-03 §1)"
