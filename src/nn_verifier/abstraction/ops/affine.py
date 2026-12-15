"""Affine — element-wise affine map y = scale · x + shift (scale, shift constant, broadcast to x).

Guarantees: all three rules are exact for a linear map, so no relaxation is involved. The backward rule multiplies Λ by scale,
  sums broadcast axes back to the input shape, and adds Λ·shift to the constant. The leaf rule lives in leaf/common.encode (leaf=True).
Does not guarantee: anything about float rounding. The loader makes Affine from constant Sub / Div / Mul / Add and from BN.

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: centre / half-width rule, |scale| for the half-width).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact affine map, no relaxation. IBP and zonotope use the generic linear rules (apply_node / apply_abs).
    The cone rule passes the mask through (element-wise op).
  Reference code: auto_LiRPA (BoundMul / BoundAdd with a constant) — idea only, no code copied.
  History: 순서 2 (IBP / CROWN), 순서 2b (cone_mask). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

from nn_verifier.abstraction.base import _bias_term, _sum_to
from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.model.graph import weight_tensor


def _back_affine(node, lam, inter, graph, opts):
    p = node.params
    in_shape = graph.shapes[node.inputs[0]][1:]
    return [_sum_to(lam * weight_tensor(p["scale"], lam.dtype, lam.device), in_shape)], _bias_term(lam, p["shift"])


def cone_affine(node, m, graph):
    """Element-wise op: the mask passes through unchanged."""
    return [(node.inputs[0], m)]


SPEC = register_op(OpSpec("Affine", engines=("ibp", "crown", "zono"), kind="linear", leaf=True, crown=_back_affine, cone=cone_affine))
