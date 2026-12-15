"""Gemm — dense affine map y = x·Wᵀ + b (W, b constant).

Guarantees: all three rules are exact for a linear map, so no relaxation is involved. IBP propagates centre and half-width
  (c' = f(c), r' = |W|·r). CROWN multiplies the coefficients by W and adds Λ·b to the constant. Zonotope maps the centre
  and every generator. The leaf (z3 / milp) rule lives in leaf/common.encode (leaf=True).
Does not guarantee: anything about float rounding. The arithmetic is float64, or float32 with the caller's pad.

Basis
  Literature: Gowal, S. et al. (2018). On the Effectiveness of Interval Bound Propagation for Training Verifiably Robust Models
    (IBP). arXiv:1810.12715 (§3: centre / half-width rule for an affine layer).
    Zhang, H., Weng, T.-W., Chen, P.-Y., Hsieh, C.-J., Daniel, L. (2018). Efficient Neural Network Robustness Certification with
    General Activation Functions (CROWN). NeurIPS 2018. arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, K., Goubault, E., Putot, S. (2009). The Zonotope Abstract Domain Taylor1+. CAV 2009 (affine forms under an affine map).
    Singh, G., Gehr, T., Mirman, M., Püschel, M., Vechev, M. (2018). Fast and Effective Robustness Certification (DeepZ). NeurIPS 2018.
  Our variant: exact affine map, no relaxation. IBP and zonotope use the generic linear rules in base.interval_forward and
    zono._forward (apply_node / apply_abs). The cone rule uses only the zero pattern of W.
  Reference code: auto_LiRPA (BoundLinear) — idea only, no code copied.
  History: 순서 2 (IBP / CROWN), 순서 2b (cone_mask). MatMul shares _back_gemm and cone_gemm.
    Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.model.graph import weight_tensor


def _back_gemm(node, lam, inter, graph, opts):
    p = node.params
    return [lam @ weight_tensor(p["W"], lam.dtype, lam.device)], _bias_term(lam, p["b"])


def cone_gemm(node, m, graph):
    """A non-zero entry of W carries the mask to the input: (m @ (W ≠ 0)) > 0."""
    p = node.params
    in_shape = graph.shapes[node.inputs[0]]
    Wnz = torch.as_tensor(p["W"] != 0, dtype=torch.float64)
    return [(node.inputs[0], (m.reshape(1, -1).to(torch.float64) @ Wnz > 0).reshape(in_shape))]


SPEC = register_op(OpSpec("Gemm", engines=("ibp", "crown", "zono"), kind="linear", leaf=True, crown=_back_gemm, cone=cone_gemm))

# Import order: matmul.py imports _back_gemm and cone_gemm from this module. When this module is the first one imported, the base
# import below loads ops/catalog, which imports matmul. So the names above must exist before base is imported (no import cycle error).
from nn_verifier.abstraction.base import _bias_term  # noqa: E402
