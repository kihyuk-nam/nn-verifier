"""MatMul — variable times constant, y = x @ W (W constant; x rank 2, or rank ≥ 3 with W on the last axis).

Guarantees: all three rules are exact for a linear map, so no relaxation is involved. The backward rule is the Gemm rule
  (the loader stores bias 0 in params). The leaf (z3 / milp) rule lives in leaf/common.encode (leaf=True).
Does not guarantee: anything about float rounding. The arithmetic is float64, or float32 with the caller's pad.

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: centre / half-width rule).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact affine map, no relaxation. IBP and zonotope use the generic linear rules (apply_node / apply_abs).
    The cone rule has two forms. For a rank ≥ 3 input (ml4acopf shape), W acts on the last axis only.
  Reference code: auto_LiRPA (BoundMatMul) — idea only, no code copied.
  History: 순서 2 (shares _back_gemm), F1-B (rank ≥ 3 cone rule; DECISIONS -98 (4)).
    Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.ops.gemm import _back_gemm, cone_gemm
from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def cone_matmul(node, m, graph):
    """x @ W. Rank ≥ 3 (F1-B): W acts on the last axis, so m @ (W ≠ 0) keeps the leading axes. Rank 2: the Gemm rule."""
    if m.dim() > 2:  # F1-B: x @ W, x rank ≥ 3(ml4acopf 형태) — W는 마지막 축에만
        p = node.params
        in_shape = graph.shapes[node.inputs[0]]
        Wnz = torch.as_tensor(p["W"] != 0, dtype=torch.float64)
        return [(node.inputs[0], (m.to(torch.float64) @ Wnz > 0).reshape(in_shape))]
    return cone_gemm(node, m, graph)


SPEC = register_op(OpSpec("MatMul", engines=("ibp", "crown", "zono"), kind="linear", leaf=True, crown=_back_gemm, cone=cone_matmul))
