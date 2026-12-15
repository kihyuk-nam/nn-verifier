"""Conv — 2-D convolution y = conv2d(x, W, stride s, pads (t, l, b, r)) + b (group 1, dilation 1).

Guarantees: all three rules are exact for a linear map, so no relaxation is involved. The backward rule is the adjoint
  conv_transpose2d, then a crop of the pads. The constant is Σ_{h,w} Λ · b per channel.
Does not guarantee: anything about float rounding. There is no leaf (z3 / milp) rule (leaf=False).

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: centre / half-width rule, |W| for the half-width).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact affine map, no relaxation. Backward = conv_transpose2d adjoint with output_padding, then crop.
    It uses no Toeplitz matrix (project spec 05 §8). The cone rule applies the same adjoint to the pattern W ≠ 0.
  Reference code: auto_LiRPA (BoundConv) — idea only, no code copied.
  History: 순서 2 (05 §8), 순서 2b (cone_mask). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nn_verifier.abstraction.base import _crop
from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.model.graph import weight_tensor


def _back_conv(node, lam, inter, graph, opts):
    """Λ_in = crop(conv_transpose2d(Λ_out, W)) — Toeplitz 행렬 없이(05 §8)."""
    p = node.params
    t, l, b_, r = p["pads"]
    in_shape = graph.shapes[node.inputs[0]]
    Hp, Wp = in_shape[2] + t + b_, in_shape[3] + l + r
    W = weight_tensor(p["W"], lam.dtype, lam.device)
    s = p["strides"]
    kh, kw = W.shape[2], W.shape[3]
    op_h = Hp - ((lam.shape[2] - 1) * s[0] + kh)
    op_w = Wp - ((lam.shape[3] - 1) * s[1] + kw)
    g = F.conv_transpose2d(lam, W, stride=s, output_padding=(op_h, op_w))
    const = (lam.sum(dim=(2, 3)) * weight_tensor(p["b"], lam.dtype, lam.device)).sum(1)
    return [_crop(g, (t, l), in_shape[2:])], const


def cone_conv(node, m, graph):
    """The backward adjoint applied to the pattern W ≠ 0, then the pad crop."""
    p = node.params
    in_shape = graph.shapes[node.inputs[0]]
    t, l, b_, r = p["pads"]
    Wnz = torch.as_tensor(p["W"] != 0, dtype=torch.float64)
    s = p["strides"]
    Hp, Wp = in_shape[2] + t + b_, in_shape[3] + l + r
    op = (Hp - ((m.shape[2] - 1) * s[0] + Wnz.shape[2]), Wp - ((m.shape[3] - 1) * s[1] + Wnz.shape[3]))
    g = F.conv_transpose2d(m.to(torch.float64), Wnz, stride=s, output_padding=op)
    return [(node.inputs[0], g[..., t : t + in_shape[2], l : l + in_shape[3]] > 0)]


SPEC = register_op(OpSpec("Conv", engines=("ibp", "crown", "zono"), kind="linear", crown=_back_conv, cone=cone_conv))
