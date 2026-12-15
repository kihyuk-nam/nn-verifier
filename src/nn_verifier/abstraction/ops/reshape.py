"""Reshape — shape change only. The element order stays the same (row-major).

Guarantees: all three rules are exact. The backward rule reshapes Λ to the input shape; the constant is 0.
  The leaf (z3 / milp) rule lives in leaf/common.encode (leaf=True).
  Flatten, Squeeze and Unsqueeze reuse _back_reshape and cone_reshape from this module.
Does not guarantee: anything beyond the shape map. graph.py checks that the batch axis stays first.

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3). Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866
    (§3 and Appendix: backward coefficient propagation through a linear map).
  Our variant: exact linear map, no relaxation. IBP and zonotope use the generic linear rules (apply_node / apply_abs).
  Reference code: auto_LiRPA (BoundReshape) — idea only, no code copied.
  History: 순서 2 (IBP / CROWN), 순서 2b (cone_mask). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def _back_reshape(node, lam, inter, graph, opts):
    return [lam.reshape(lam.shape[0], *graph.shapes[node.inputs[0]][1:])], torch.zeros(lam.shape[0], dtype=lam.dtype, device=lam.device)


def cone_reshape(node, m, graph):
    """Shape change only: reshape the mask to the input shape."""
    in_shape = graph.shapes[node.inputs[0]]
    return [(node.inputs[0], m.reshape(in_shape))]


SPEC = register_op(OpSpec("Reshape", engines=("ibp", "crown", "zono"), kind="linear", leaf=True, crown=_back_reshape, cone=cone_reshape))
