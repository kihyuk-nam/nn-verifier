"""Pad — constant zero padding on axes ≥ 1 (pads = (begin…, end…) in ONNX order).

Guarantees: all three rules are exact for a linear map. The backward rule crops Λ (the adjoint of padding). The constant is 0.
Does not guarantee: anything about float rounding. There is no leaf (z3 / milp) rule (leaf=False).

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3: centre / half-width rule).
    Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix: backward coefficient propagation).
    Ghorbal, Goubault, Putot (2009), CAV 2009 (affine forms); Singh et al. (2018), DeepZ, NeurIPS 2018.
  Our variant: exact linear map, no relaxation. Backward and cone both crop the padded border.
  Reference code: auto_LiRPA (BoundPad) — idea only, no code copied.
  History: 순서 2 (IBP / CROWN), 순서 2b (cone_mask). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def _back_pad(node, lam, inter, graph, opts):
    """Pad의 전치 = 자르기."""
    pads = node.params["pads"]
    rnk = len(pads) // 2
    # Λ의 0번 축(행 R)이 텐서의 배치 축 자리 — 축 d(≥1)는 그대로 d
    sl = [slice(None)] + [slice(pads[d], lam.shape[d] - pads[d + rnk]) for d in range(1, rnk)]
    return [lam[tuple(sl)]], torch.zeros(lam.shape[0], dtype=lam.dtype, device=lam.device)


def cone_pad(node, m, graph):
    """Crop the padded border of the mask."""
    pads = node.params["pads"]
    rnk = len(pads) // 2
    sl = [slice(None)] + [slice(pads[dd], m.shape[dd] - pads[dd + rnk]) for dd in range(1, rnk)]
    return [(node.inputs[0], m[tuple(sl)])]


SPEC = register_op(OpSpec("Pad", engines=("ibp", "crown", "zono"), kind="linear", crown=_back_pad, cone=cone_pad))
