"""HANDOFF-16 16-6 보정(DECISIONS -179) — `--attack-step mix[:<lr_frac>,<decay>]`: 시간 예산 재시작마다 APGD → Adam 교대(MixStep).

보장하는 것: (1) test_mix_parse — parse_attack_step/norm_step/make_attack이 'mix'·'mix:0.3,0.98'을 받고 틀린 값은 거부; 기본 'apgd'는 종전 Apgd.
  (2) test_mix_alternates — 시간 예산 모드에서 재시작 규칙이 APGD, Adam, APGD, …(last_stats["rules"] 둘 다 ≥ 1; 첫 재시작 = APGD)이고 모든 후보점이
  상자 안; 끊긴 재시작 state에 "rule"이 들어가 resume이 같은 규칙으로 잇는다. (3) test_mix_first_restart_identical — 첫 재시작(표본 최선점에서
  APGD)의 결과는 Apgd 단독의 첫 재시작과 비트 동일(같은 seed·samples; max_steps로 한 재시작만) — 종전 sat(첫 재시작에서 찾는 것)을 그대로 유지.
  (4) test_mix_candidates_copy — _candidates의 copy.copy(attack) + la.steps = k가 원본의 steps를 바꾸지 않는다(__copy__·steps setter).
보장하지 않는 것: mix가 APGD·Adam 단독보다 늘 좋다는 것(실측 #16-6), 고정 재시작 모드(한 배치 = APGD 규칙만).
"""

from __future__ import annotations

import copy

import numpy as np
import pytest
import torch

from _nets import random_chain_net, save
from nn_verifier.attack import Apgd, AdamStep, MixStep, make_attack, parse_attack_step
from nn_verifier.attack.config import norm_step
from nn_verifier.model.graph import load_graph
from nn_verifier.spec.types import Box, Objective, Problem

torch.set_num_threads(2)


def _safe_problem(rng, tmp_path, i):
    """위반이 없는 무작위 사슬 망(공격이 끝까지 돌아 재시작이 여러 번 일어난다)."""
    model, _, n_out = random_chain_net(rng)
    g = load_graph(save(model, tmp_path / f"mix{i}.onnx"))
    c = rng.uniform(-1, 1, g.input_dim)
    C = rng.normal(size=(2, n_out))
    box = Box(c - 0.3, c + 0.3)
    xs = rng.uniform(box.lo, box.hi, (3000, g.input_dim))
    d = (g.forward(xs) @ C.T).min(0) - 1.0
    return Problem(g, box, [Objective(C, d)], f"mix{i}")


def test_mix_parse():
    assert parse_attack_step("mix") == ("mix", (0.25, 0.99)) and parse_attack_step("mix:0.3,0.98") == ("mix", (0.3, 0.98))
    assert norm_step("mix") == "mix:0.25,0.99" and norm_step("apgd") == "apgd" and norm_step("adam") == "adam:0.25,0.99"
    for bad in ("mix:0,0.5", "mix:0.3", "mixx", "adam:0.3,1.5"):
        with pytest.raises(ValueError):
            parse_attack_step(bad)
    a = make_attack("apgd", step="mix:0.3,0.98", seed=3, samples=50)
    assert isinstance(a, MixStep) and a.step_spec == "mix:0.3,0.98" and a.seed == 3 and a.samples == 50 and a.steps == 100
    assert isinstance(make_attack("apgd", seed=0, samples=10), Apgd) and isinstance(make_attack("apgd", step="adam"), AdamStep)
    with pytest.raises(ValueError):
        make_attack("pgd", step="mix")


def test_mix_alternates(tmp_path):
    rng = np.random.default_rng(1108)
    p = _safe_problem(rng, tmp_path, 0)
    a = MixStep(steps=10, seed=0, samples=32)
    cand, st = a.run(p, time_s=3.0, patience=1000)
    assert cand is None and a.last_stats["restarts"] >= 4
    rules = a.last_stats["rules"]
    assert rules.get("apgd", 0) >= 2 and rules.get("adam", 0) >= 2 and abs(rules["apgd"] - rules["adam"]) <= 1
    assert a.best is not None and p.input_set.contains(a.best.x)
    # 끊긴 재시작(max_steps)의 state에 rule이 남고 resume이 그 규칙으로 잇는다
    b = MixStep(steps=10, seed=0, samples=32)
    cand2, st2 = b.run(p, time_s=3.0, patience=1000, max_steps=3)
    assert st2.batch is not None and st2.batch.get("rule") == "apgd"
    cand3, st3 = b.run(p, time_s=0.5, patience=1000, state=st2)
    assert st3 is st2 and b.last_stats["restarts"] >= 1


def test_mix_first_restart_identical(tmp_path):
    rng = np.random.default_rng(1109)
    p = _safe_problem(rng, tmp_path, 1)
    outs = []
    for cls in (Apgd, MixStep):
        a = cls(steps=10, seed=0, samples=32)
        _, st = a.run(p, time_s=10.0, patience=1000, max_steps=10)  # 첫 재시작(표본 최선점 → 10스텝)만
        outs.append((np.asarray(a.best.x), float(a.best.U), a.last_stats.get("steps")))
    assert np.array_equal(outs[0][0], outs[1][0]) and outs[0][1] == outs[1][1] and outs[0][2] == outs[1][2]


def test_mix_candidates_copy():
    a = MixStep(steps=100, seed=0, samples=16)
    la = copy.copy(a)
    la.steps = 7
    assert la.steps == 7 and la._apgd.steps == 7 and la._adam.steps == 7
    assert a.steps == 100 and a._apgd.steps == 100 and a._adam.steps == 100
