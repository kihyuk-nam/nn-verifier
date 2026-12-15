"""GlobalAveragePool — mean over all spatial positions per channel, y[:, c] = mean_{h,w} x[:, c, h, w].

Guarantees: all three rules are exact for a linear map with non-negative weights. The backward rule spreads Λ / (H·W)
  over every spatial position. The constant is 0.
Does not guarantee: anything about float rounding. There is no leaf (z3 / milp) rule (leaf=False).

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: centre / half-width rule).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact linear map, no relaxation. The cone rule expands the channel mask over the spatial axes.
  Reference code: auto_LiRPA (BoundGlobalAveragePool) — idea only, no code copied.
  History: 순서 2 (IBP / CROWN), 순서 2b (cone_mask). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import numpy as np
import torch

from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def _back_gap(node, lam, inter, graph, opts):
    in_shape = graph.shapes[node.inputs[0]]
    hw = float(np.prod(in_shape[2:]))
    return [lam.expand(lam.shape[0], *in_shape[1:]) / hw], torch.zeros(lam.shape[0], dtype=lam.dtype, device=lam.device)


def cone_globalaveragepool(node, m, graph):
    """Every spatial position of a masked channel can carry a coefficient."""
    in_shape = graph.shapes[node.inputs[0]]
    return [(node.inputs[0], m.expand(in_shape).clone())]


SPEC = register_op(OpSpec("GlobalAveragePool", engines=("ibp", "crown", "zono"), kind="linear", crown=_back_gap, cone=cone_globalaveragepool))
