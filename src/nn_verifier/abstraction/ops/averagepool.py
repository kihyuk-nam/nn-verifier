"""AveragePool — 2-D average pooling (kernel k, stride s, pads (t, l, b, r); divisor per position when pads are present).

Guarantees: all three rules are exact for a linear map with non-negative weights. The backward rule divides Λ by the divisor,
  runs conv_transpose2d with a ones kernel per channel (groups = C) and crops the pads. The constant is 0.
Does not guarantee: anything about float rounding. There is no leaf (z3 / milp) rule (leaf=False).

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: centre / half-width rule).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact linear map, no relaxation. Backward = transposed pooling (conv_transpose2d adjoint, then crop).
    It uses no Toeplitz matrix (project spec 05 §8). The cone rule applies the same adjoint to the mask.
  Reference code: auto_LiRPA (BoundAveragePool) — idea only, no code copied.
  History: 순서 2 (05 §8), 순서 2b (cone_mask). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nn_verifier.abstraction.base import _crop
from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.model.graph import weight_tensor


def _back_avgpool(node, lam, inter, graph, opts):
    """전치 풀링: Λ/D를 채널별 1 커널로 conv_transpose2d(groups=C) 후 pad 자르기."""
    p = node.params
    in_shape = graph.shapes[node.inputs[0]]
    t, l, b_, r = p["pads"]
    k, s = p["kernel"], p["strides"]
    Cc = in_shape[1]
    lam = lam / (weight_tensor(p["divisor"], lam.dtype, lam.device) if any(p["pads"]) else float(k[0] * k[1]))
    Hp, Wp = in_shape[2] + t + b_, in_shape[3] + l + r
    op_h = Hp - ((lam.shape[2] - 1) * s[0] + k[0])
    op_w = Wp - ((lam.shape[3] - 1) * s[1] + k[1])
    ones = torch.ones(Cc, 1, k[0], k[1], dtype=lam.dtype, device=lam.device)
    g = F.conv_transpose2d(lam, ones, stride=s, output_padding=(op_h, op_w), groups=Cc)
    return [_crop(g, (t, l), in_shape[2:])], torch.zeros(lam.shape[0], dtype=lam.dtype, device=lam.device)


def cone_averagepool(node, m, graph):
    """Transposed pooling of the mask (ones kernel per channel), then the pad crop."""
    p = node.params
    in_shape = graph.shapes[node.inputs[0]]
    t, l, b_, r = p["pads"]
    k, s = p["kernel"], p["strides"]
    Cc = in_shape[1]
    Hp, Wp = in_shape[2] + t + b_, in_shape[3] + l + r
    op = (Hp - ((m.shape[2] - 1) * s[0] + k[0]), Wp - ((m.shape[3] - 1) * s[1] + k[1]))
    ones = torch.ones(Cc, 1, k[0], k[1], dtype=torch.float64)
    g = F.conv_transpose2d(m.to(torch.float64), ones, stride=s, output_padding=op, groups=Cc)
    return [(node.inputs[0], g[..., t : t + in_shape[2], l : l + in_shape[3]] > 0)]


SPEC = register_op(OpSpec("AveragePool", engines=("ibp", "crown", "zono"), kind="linear", crown=_back_avgpool, cone=cone_averagepool))
