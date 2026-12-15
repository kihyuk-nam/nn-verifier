"""ConvTranspose — 2-D transposed convolution (group 1, dilation 1, pads (t, l, b, r), output_padding op).

Guarantees: all three rules are exact for a linear map. The backward rule is the dual of the Conv rule: zero-pad Λ, then
  conv2d with the same W and stride. The constant is Σ_{h,w} Λ · b per channel. It holds for every input shape,
  symmetric or asymmetric pads and output_padding < stride.
Does not guarantee: anything about float rounding. There is no leaf (z3 / milp) rule (leaf=False, like Conv).

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: centre / half-width rule, |W| for the half-width).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact linear map, no relaxation. Backward = conv2d adjoint of conv_transpose2d. It uses no Toeplitz matrix
    (project spec 05 §8). The cone rule applies the same adjoint to the pattern W ≠ 0.
  Reference code: auto_LiRPA (BoundConvTranspose) — idea only, no code copied.
  History: HANDOFF-14 14-2 (DECISIONS -152; BN after it is folded into W[:, c] by the loader).
    Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.model.graph import weight_tensor


def _back_convT(node, lam, inter, graph, opts):
    """ConvTranspose 되밀기(H-14 14-2) = _back_conv의 쌍대(dual). 순전파 y = crop_{t,l,b,r}(conv_transpose2d(x, W, stride s, output_padding op))
    (full 크기 (H_in − 1)s + k + op; ONNX pads는 full의 가장자리를 잘라낸다). 따라서 ⟨Λ_out, y⟩ = ⟨pad_{t,l,b,r}(Λ_out), full⟩이고
    full = conv_transpose2d(x, W, s, op)의 x에 대한 전치가 conv2d(·, W, stride s)(padding 0)이므로
      Λ_in = conv2d(zero_pad(Λ_out, (l, r, t, b)), W, stride=s)   — W (C_in, C_out, k, k)를 conv2d 가중치(out = C_in, in = C_out)로 그대로.
    출력 길이 검산: full 길이 (H_in − 1)s + op + k에서 conv2d(stride s) 출력 = ⌊((H_in − 1)s + op)/s⌋ + 1 = H_in (op < s). 상수항 = Σ_{h,w} Λ_out · b(채널별).
    Toeplitz 행렬 없이(05 §8), 모든 입력 모양·대칭/비대칭 pads·output_padding에 정확(순전파 규칙과 같은 식의 전치)."""
    p = node.params
    t, l, b_, r = p["pads"]
    W = weight_tensor(p["W"], lam.dtype, lam.device)
    s = p["strides"]
    lam_full = F.pad(lam, (l, r, t, b_)) if (t or l or b_ or r) else lam
    g = F.conv2d(lam_full, W, stride=s)
    in_shape = graph.shapes[node.inputs[0]]
    if tuple(g.shape[2:]) != tuple(in_shape[2:]):  # output_padding ≥ stride 같은 비정상은 적재에서 거부되므로 여기는 검산만
        raise ValueError(f"_back_convT: Λ_in spatial {tuple(g.shape[2:])} != input {tuple(in_shape[2:])} at node {node.name!r}")
    const = (lam.sum(dim=(2, 3)) * weight_tensor(p["b"], lam.dtype, lam.device)).sum(1)
    return [g], const


def cone_convtranspose(node, m, graph):
    """14-2: the _back_convT adjoint on the pattern W ≠ 0 (zero-pad, then conv2d)."""
    p = node.params
    t, l, b_, r = p["pads"]
    Wnz = torch.as_tensor(p["W"] != 0, dtype=torch.float64)
    mf = F.pad(m.to(torch.float64), (l, r, t, b_)) if (t or l or b_ or r) else m.to(torch.float64)
    return [(node.inputs[0], F.conv2d(mf, Wnz, stride=p["strides"]) > 0)]


SPEC = register_op(OpSpec("ConvTranspose", engines=("ibp", "crown", "zono"), kind="linear", crown=_back_convT, cone=cone_convtranspose))
