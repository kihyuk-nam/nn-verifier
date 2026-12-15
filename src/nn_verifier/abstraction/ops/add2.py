"""Add2 — sum of two variable tensors of the same shape (residual add), z = x + y.

Guarantees: all three rules are exact. IBP adds the intervals. CROWN copies Λ to both inputs (constant 0).
  Zonotope adds centres, generators (shorter G padded with zero rows) and remainders. The leaf rule lives in
  leaf/common.encode (leaf=True; only when both input shapes equal the output shape).
Does not guarantee: anything about float rounding. With fold=True the generator update may be in place
  (only when ctx.can_inplace says no other consumer reads that tensor).

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: interval sum).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: coefficients of a sum node).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (sum of affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact, no relaxation. The zonotope rule shares generator rows by index (both inputs come from the same
    input noise symbols); a tensor with fewer rows is padded with zero rows (base._pad_rows).
  Reference code: auto_LiRPA (BoundAdd) — idea only, no code copied.
  History: 순서 2 (IBP / CROWN), 순서 2b (cone_mask), 순서 8c (zonotope fold, in-place add).
    Moved here unchanged in HANDOFF-17 17-1 (from base.py and zono.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.base import _pad_rows
from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def ibp_add2(node, b, graph):
    """Interval sum (exact)."""
    (l1, u1), (l2, u2) = b[node.inputs[0]], b[node.inputs[1]]
    return (l1 + l2, u1 + u2)


def _back_add2(node, lam, inter, graph, opts):
    return [lam, lam], torch.zeros(lam.shape[0], dtype=lam.dtype, device=lam.device)


def zono_add2(ctx, node, name, numel):
    """Sum of two zonotopes. fold=True: add in place into a tensor that no other consumer reads (memory saving)."""
    a, b = node.inputs
    (c1, G1, r1), (c2, G2, r2) = ctx.Z[a], ctx.Z[b]
    if ctx.fold and ctx.can_inplace(a):
        G = G1.add_(G2)
    elif ctx.fold and ctx.can_inplace(b):
        G = G2.add_(G1)
    else:
        k = max(G1.shape[0], G2.shape[0])
        G = _pad_rows(G1, k) + _pad_rows(G2, k)
    return (c1 + c2, G, None if r1 is None else r1 + r2)


def cone_add2(node, m, graph):
    """The output depends on both inputs element-wise: pass the mask to both."""
    return [(node.inputs[0], m), (node.inputs[1], m)]


SPEC = register_op(
    OpSpec("Add2", engines=("ibp", "crown", "zono"), kind="structure", leaf=True, ibp=ibp_add2, crown=_back_add2, zono=zono_add2, cone=cone_add2)
)
