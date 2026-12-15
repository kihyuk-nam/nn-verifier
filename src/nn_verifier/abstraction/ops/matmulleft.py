"""MatMulLeft — constant times variable, y = W @ x (W constant 2-D, x rank ≥ 3).

Guarantees: all three rules are exact for a linear map. The backward rule is Λ_in = Wᵀ @ Λ_out (constant 0).
  IBP and zonotope use |W| @ r for the half-width (base.apply_abs).
Does not guarantee: anything about float rounding. There is no leaf (z3 / milp) rule (leaf=False).

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: centre / half-width rule).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact linear map, no relaxation. The cone rule is ((W ≠ 0)ᵀ @ m) > 0.
  Reference code: auto_LiRPA (BoundMatMul) — idea only, no code copied.
  History: F1-B (DECISIONS -98 (4): MatMul(const × var) general form). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.model.graph import weight_tensor


def _back_matmul_left(node, lam, inter, graph, opts):
    W = weight_tensor(node.params["W"], lam.dtype, lam.device)
    return [torch.matmul(W.T, lam)], torch.zeros(lam.shape[0], dtype=lam.dtype, device=lam.device)


def cone_matmulleft(node, m, graph):
    """F1-B: (|W|ᵀ > 0) @ m."""
    p = node.params
    in_shape = graph.shapes[node.inputs[0]]
    Wnz = torch.as_tensor(p["W"] != 0, dtype=torch.float64)
    return [(node.inputs[0], (torch.matmul(Wnz.T, m.to(torch.float64)) > 0).reshape(in_shape))]


SPEC = register_op(OpSpec("MatMulLeft", engines=("ibp", "crown", "zono"), kind="linear", crown=_back_matmul_left, cone=cone_matmulleft))
