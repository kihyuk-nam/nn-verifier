"""DECISIONS -102(채택 2026-10-03, F8 #F8): float32 조이기 여유 pad는 장치별 — cpu 1e-5(종전, 비트 동일), cuda 2e-5.

보장하는 것: cpu(기준 플랫폼 경로)에서 prepare의 stats.pad·scope.arithmetic이 종전 값 그대로; 모듈 장치가 cuda일 때 inter_pad()가 2e-5를 돌려주고
  arithmetic 문구에 "(cuda)"가 붙는다(장치 선택 로직만 — CUDA 실행은 Colab GPU 노트북에서 검증, HANDOFF-09).
보장하지 않는 것: CUDA에서 2e-5가 충분하다는 것(F8 실측 비율 0.198 기준의 여유 ≈ 10배 — 추가 측정은 HANDOFF-09)."""

from __future__ import annotations

import torch

from nn_verifier.abstraction import base
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.prepare import INTER_PAD, INTER_PAD_CUDA, arithmetic_note, inter_pad, prepare


def test_inter_pad_cpu_identical(toy_problem):
    assert base.get_device().type == "cpu"
    assert inter_pad() == INTER_PAD == 1e-5 and inter_pad("cpu") == 1e-5
    _, inter = prepare(toy_problem, CrownAbstraction(), None, inter="crown")
    assert inter.stats["pad"] == 1e-5
    note = arithmetic_note("crown")
    assert "pad 1e-05·(1+|b|)" in note and "cuda" not in note


def test_inter_pad_cuda_selection(monkeypatch):
    """CUDA 없이 선택 로직만: 모듈 장치를 cuda로 가장(set_device는 CUDA 유무를 검사하므로 DEVICE를 직접 바꾼다)."""
    assert INTER_PAD_CUDA == 2e-5
    assert inter_pad(torch.device("cuda")) == 2e-5 and inter_pad("cuda:0") == 2e-5
    monkeypatch.setattr(base, "DEVICE", torch.device("cuda"))
    assert inter_pad() == 2e-5
    note = arithmetic_note("crown")
    assert "pad 2e-05 (cuda)·(1+|b|)" in note
    assert "pad 2e-05 (cuda)" in arithmetic_note("zono")
    assert arithmetic_note("ibp") == "float32, no directed rounding"
