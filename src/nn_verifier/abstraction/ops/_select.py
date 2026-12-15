"""Shared rules of the select ops Slice, Gather (constant index) and Transpose: y.flat[j] = x.flat[idx[j]]. Not registered.

Guarantees: selection_index gets idx by running arange(numel) through the forward rule (apply_node), so the backward and cone
  rules cannot disagree with the forward. _back_select is the exact adjoint (index_add sums repeated Gather indices).
Does not guarantee: anything for ops whose output is not a pure index map of one input.

Basis
  Literature: Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation;
    a selection is a 0/1 linear map, its adjoint scatters coefficients back).
  Our variant: pure index map, no relaxation. idx is cached in node.params["_sel_idx"] with the input shape.
  Reference code: auto_LiRPA (BoundSlice / BoundGather / BoundTranspose) — idea only, no code copied.
  History: F1-A (DECISIONS -98 (1): one helper for the select-op adjoint, the cone uses the same idx).
    Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import numpy as np
import torch

from nn_verifier.model.graph import Graph, Node, apply_node


def selection_index(node: Node, graph: Graph) -> torch.Tensor:
    """선택 op의 평탄 색인 idx (LongTensor, 길이 = numel(out), cpu): y.flat[j] = x.flat[idx[j]] (배치 1 모양 기준, 배치 축 제외 원소).
    arange(numel(in))(float64, 2⁵³ 미만이라 정확)를 apply_node로 통과시켜 얻는다 — 순전파와 같은 코드라 규칙이 어긋날 수 없다.
    node.params["_sel_idx"]에 (입력 모양, idx)로 캐시."""
    in_shape = tuple(graph.shapes[node.inputs[0]])
    c = node.params.get("_sel_idx")
    if c is None or c[0] != in_shape:
        n = int(np.prod(in_shape))
        with torch.no_grad():
            src = torch.arange(n, dtype=torch.float64).reshape(1, *in_shape[1:])
            idx = apply_node(node, [src]).reshape(-1).round().to(torch.long)
        c = (in_shape, idx)
        node.params["_sel_idx"] = c
    return c[1]


def _back_select(node, lam, inter, graph, opts):
    """선택 op의 전치: Λ_in.flat[:, i] = Σ_{j: idx[j] = i} Λ_out.flat[:, j] (index_add — Gather의 중복 색인은 합산), 상수항 0."""
    in_shape = graph.shapes[node.inputs[0]]
    R = lam.shape[0]
    idx = selection_index(node, graph).to(lam.device)
    lam_in = torch.zeros(R, int(np.prod(in_shape)), dtype=lam.dtype, device=lam.device).index_add(1, idx, lam.reshape(R, -1))
    return [lam_in.reshape(R, *in_shape[1:])], torch.zeros(R, dtype=lam.dtype, device=lam.device)


def cone_select(node, m, graph):
    """F1-A: m_in.flat[idx] |= m_out.flat (index_add of the mask, then > 0)."""
    in_shape = graph.shapes[node.inputs[0]]
    acc = torch.zeros(int(np.prod(in_shape)), dtype=torch.float64)
    acc.index_add_(0, selection_index(node, graph), m.reshape(-1).to(torch.float64))
    return [(node.inputs[0], (acc > 0).reshape(in_shape))]
