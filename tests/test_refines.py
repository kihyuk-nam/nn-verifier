"""순서 5 — Problem.refines: 해시 동일·box ⊆·목적 동일일 때만 True."""

from __future__ import annotations

import dataclasses

from nn_verifier.spec.types import Box, Objective, Problem


def test_refines(toy_graph, toy_problem):
    base = toy_problem
    inner = Problem(toy_graph, Box([-0.1, -0.2], [0.1, 0.25]), [Objective([[1.0]], [0.0])], "inner")
    assert inner.refines(base) and base.refines(base)
    assert not base.refines(inner)  # 상자가 더 크다
    other_obj = Problem(toy_graph, inner.input_set, [Objective([[1.0]], [0.5])], "obj")
    assert not other_obj.refines(base)  # 목적 다름
    more_obj = Problem(toy_graph, inner.input_set, [Objective([[1.0]], [0.0]), Objective([[1.0]], [0.0])], "n")
    assert not more_obj.refines(base)  # 항 수 다름
    other_model = Problem(dataclasses.replace(toy_graph, hash="deadbeef"), inner.input_set, base.objectives, "h")
    assert not other_model.refines(base)  # 모델 해시 다름
