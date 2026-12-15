"""Concat — joins variable tensors along one axis ≥ 1, y = cat(x_1, …, x_n, axis).

Guarantees: all three rules are exact. IBP joins the intervals. CROWN splits Λ along the axis (constant 0).
  Zonotope joins centres, generators (shorter G padded with zero rows) and remainders. The cone rule splits the mask.
Does not guarantee: anything for constant inputs or for axis 0 (graph.py rejects them). No leaf rule.

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3); Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866
    (§3 and Appendix: coefficients of a multi-input node); Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms).
  Our variant: exact, no relaxation. The zonotope rule shares generator rows by index; a tensor with fewer rows is padded
    with zero rows (base._pad_rows). apply_abs rejects Concat, so every engine has its own Concat rule here.
  Reference code: auto_LiRPA (BoundConcat) — idea only, no code copied.
  History: F1-B (DECISIONS -98 (3)). Moved here unchanged in HANDOFF-17 17-1 (from base.py and zono.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.base import _pad_rows
from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def ibp_concat(node, b, graph):
    """F1-B: 구간을 그대로 이어 붙임(정확)."""
    ax = node.params["axis"]
    return (torch.cat([b[i][0] for i in node.inputs], dim=ax), torch.cat([b[i][1] for i in node.inputs], dim=ax))


def _back_concat(node, lam, inter, graph, opts):
    ax = node.params["axis"]  # Λ의 0번 축(행 R)이 배치 축 자리 — 텐서 축 ax는 그대로 ax
    sizes = [graph.shapes[i][ax] for i in node.inputs]
    return list(torch.split(lam, sizes, dim=ax)), torch.zeros(lam.shape[0], dtype=lam.dtype, device=lam.device)


def zono_concat(ctx, node, name, numel):
    """F1-B: c·G·r를 텐서 축 ax로 이어 붙임(생성자 축 0은 유지, 짧은 G는 0행 채움)."""
    ax = node.params["axis"]
    parts = [ctx.Z[i] for i in node.inputs]
    k = max(Gi.shape[0] for _, Gi, _ in parts)
    ctx.check(k, numel, name, ctx.isz)
    rs = [ri for _, _, ri in parts]
    r = None if all(ri is None for ri in rs) else torch.cat([ri if ri is not None else torch.zeros_like(ci) for ci, _, ri in parts], dim=ax)
    return (torch.cat([ci for ci, _, _ in parts], dim=ax), torch.cat([_pad_rows(Gi, k) for _, Gi, _ in parts], dim=ax), r)


def cone_concat(node, m, graph):
    """F1-B: split the mask along the axis, one part per input."""
    ax = node.params["axis"]
    return [(i, mi.clone()) for i, mi in zip(node.inputs, torch.split(m, [graph.shapes[i][ax] for i in node.inputs], dim=ax))]


SPEC = register_op(
    OpSpec("Concat", engines=("ibp", "crown", "zono"), kind="structure", ibp=ibp_concat, crown=_back_concat, zono=zono_concat, cone=cone_concat)
)
