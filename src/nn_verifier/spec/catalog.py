"""명세 카탈로그: 속성 이름 → Problem 생성기 (robustness · linear_output · detection_confidence; brightness는 예약).

보장하는 것: 각 생성기는 05 §2.1의 max 의미대로 위반 항을 Objective로 만든다 — verified ⇔ ∀x maxᵢ(Cᵢy − dᵢ) > 0.
보장하지 않는 것: `brightness`(spec/perturb.py, 순서 9)는 이름만 있고 NotImplementedError를 낸다; TinyYOLO 출력 채널 배치의 해석
  (앵커 우선/속성 우선)은 색인 규칙 cell + a·grid[0]·grid[1]에 가려 있으며 여기서 확인하지 않는다(05 §8).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from nn_verifier.spec.types import Box, Objective, Problem

if TYPE_CHECKING:
    from nn_verifier.model.graph import Graph


def _box(x0, eps, clip) -> Box:
    x0 = np.asarray(x0, dtype=np.float64).ravel()
    lo, hi = x0 - eps, x0 + eps
    if clip is not None:
        clo, chi = clip
        lo, hi = np.maximum(lo, clo), np.minimum(hi, chi)
    return Box(lo, hi)


def robustness(graph: "Graph", x0, eps: float, label: int, clip=None) -> Problem:
    """분류 강건성: 항 = 클래스 수 − 1, 항 j의 행 1개 y_label − y_j ≤ 0 (j가 label을 이김)."""
    n_out = int(np.prod(graph.output_shape))
    objs = []
    for j in range(n_out):
        if j == label:
            continue
        row = np.zeros(n_out)
        row[label], row[j] = 1.0, -1.0
        objs.append(Objective(row[None], [0.0]))
    return Problem(graph, _box(x0, eps, clip), objs, id=f"robustness(label={label},eps={eps})")


def linear_output(graph: "Graph", box: Box, C, d) -> Problem:
    """항 1: 위반 조건 C·y − d ≤ 0 (모든 행)."""
    return Problem(graph, box, [Objective(C, d)], id="linear_output")


def detection_confidence(graph: "Graph", x0, eps: float, cell: int, anchors: int = 5, grid=(13, 13), thr: float = -1.0, clip=None) -> Problem:
    """격자 칸 cell의 앵커 a = 0..anchors−1 신뢰도 로짓 Y_{cell + a·grid[0]·grid[1]} 중 하나 이상 > thr.
    위반 항 1개 · 행 anchors개: Y_idx − thr ≤ 0."""
    n_out = int(np.prod(graph.output_shape))
    stride = grid[0] * grid[1]
    idx = [cell + a * stride for a in range(anchors)]
    if max(idx) >= n_out:
        raise ValueError(f"index {max(idx)} out of output range {n_out}")
    C = np.zeros((anchors, n_out))
    C[np.arange(anchors), idx] = 1.0
    return Problem(graph, _box(x0, eps, clip), [Objective(C, np.full(anchors, thr))], id=f"detection_confidence(cell={cell},eps={eps},thr={thr})")


def brightness(*args, **kwargs):
    raise NotImplementedError("brightness needs spec/perturb.py (순서 9)")


KINDS = {"robustness": robustness, "linear_output": linear_output, "detection_confidence": detection_confidence, "brightness": brightness}
RESERVED = ("equivalence", "monotonicity", "fairness_pair", "invariance", "explanation")  # 05 §1: 시그니처만 예약


def build(kind: str, **kw) -> Problem:
    if kind in RESERVED:
        raise NotImplementedError(f"{kind}: reserved (05 §1)")
    if kind not in KINDS:
        raise KeyError(f"unknown spec kind {kind!r}; known: {sorted(KINDS)}")
    return KINDS[kind](**kw)
