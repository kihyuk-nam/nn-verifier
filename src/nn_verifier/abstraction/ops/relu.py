"""Relu — element-wise rectified linear unit ReLU(z) = max(z, 0).

Guarantees: IBP is exact (clamp at 0). CROWN uses the lower line αz (any α ∈ [0, 1]) and the upper line λ(z − l), λ = u / (u − l),
  on unstable neurons (l < 0 < u); stable neurons are exact. Zonotope uses DeepZ: ReLU(z) ∈ λz + μ ± μ, μ = −λl / 2.
  All hold for every z ∈ [l, u] in real arithmetic. The leaf (z3 / milp) rule lives in leaf/common.encode (leaf=True).
Does not guarantee: tightness (α is a parameter; the optimiser in crown.py chooses it). It does not bound float rounding.

Basis
  Literature: Ehlers, R. (2017). Formal Verification of Piece-Wise Linear Feed-Forward Neural Networks (Planet). ATVA 2017.
    arXiv:1705.01320 (the triangle relaxation: upper chord u(z − l) / (u − l)).
    Zhang, H., Weng, T.-W., Chen, P.-Y., Hsieh, C.-J., Daniel, L. (2018). Efficient Neural Network Robustness Certification with
    General Activation Functions (CROWN). NeurIPS 2018. arXiv:1811.00866 (§3: linear lower / upper lines, backward propagation).
    Xu, K., Zhang, H., Wang, S., Wang, Y., Jana, S., Lin, X., Hsieh, C.-J. (2021). Fast and Complete: Enabling Complete Neural
    Network Verification with Rapid and Massively Parallel Incomplete Verifiers (α-CROWN). ICLR 2021. arXiv:2011.13824.
    Wang, S., Zhang, H., Xu, K., Lin, X., Jana, S., Hsieh, C.-J., Kolter, J. Z. (2021). Beta-CROWN: Efficient Bound Propagation with
    Per-neuron Split Constraints for Complete and Incomplete Neural Network Verification. NeurIPS 2021. arXiv:2103.06624.
    Singh, G., Gehr, T., Mirman, M., Püschel, M., Vechev, M. (2018). Fast and Effective Robustness Certification (DeepZ). NeurIPS 2018.
  Our variant: the lower slope α is a scalar or a per-tensor (or per-row) tensor; α = 0 is the default. The lower intercept is
    None, so base._back_act skips that term and keeps the pre-H-14 kernel order. β (split constraints) is added in base.backward.
    Zonotope fold=True puts the DeepZ error μ into the interval remainder r instead of a new generator (순서 8c).
  Reference code: auto_LiRPA (BoundRelu) — idea only, no code copied.
  History: 순서 2 (IBP / CROWN), 순서 4 (α, β), 순서 8c (zonotope fold), H-14 §2.1 (_back_act generalisation, bit-identical,
    test_act_relu_identical). Moved here unchanged in HANDOFF-17 17-1 (from base.py and zono.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.base import _back_act
from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def relu_relaxation(l: torch.Tensor, u: torch.Tensor, alpha: torch.Tensor | float = 0.0):
    """ReLU relaxation coefficients. Returns (lower slope, upper slope λ, upper intercept −λl).
    l ≥ 0: 1·z / 1·z ; u ≤ 0: 0 / 0 ; unstable: αz / λ(z − l), λ = u / (u − l)."""
    active, inactive = l >= 0, u <= 0
    unstable = ~(active | inactive)
    lam_up = torch.where(unstable, u / torch.where(unstable, u - l, torch.ones_like(u)), active.to(l.dtype))
    icpt = torch.where(unstable, -lam_up * l, torch.zeros_like(l))
    a = alpha.to(l.dtype) if isinstance(alpha, torch.Tensor) else torch.full_like(l, float(alpha))
    lam_lo = torch.where(unstable, a, active.to(l.dtype))
    return lam_lo, lam_up, icpt


def _relu_relax(l: torch.Tensor, u: torch.Tensor, alpha):
    """ReLU relaxation for base._back_act: relu_relaxation unchanged, lower intercept None.
    No term means the expression and kernel order stay the same as the old _back_relu."""
    lam_lo, lam_up, icpt = relu_relaxation(l, u, alpha)
    return lam_lo, None, lam_up, icpt


def _back_relu(node, lam, inter, graph, opts):
    """ReLU backward = base._back_act(relax = _relu_relax). The old expressions unchanged (H-14 §2.1, bit-identical)."""
    return _back_act(node, lam, inter, graph, opts, _relu_relax)


def _deepz(l: torch.Tensor, u: torch.Tensor):
    """DeepZ relaxation. Returns (λ, μ, unstable mask). l ≥ 0: λ = 1, μ = 0; u ≤ 0: λ = 0, μ = 0;
    unstable: λ = u / (u − l), μ = −λl / 2 (ReLU(z) ∈ λz + μ ± μ)."""
    active, unstable = l >= 0, (l < 0) & (u > 0)
    lam = torch.where(unstable, u / torch.where(unstable, u - l, torch.ones_like(u)), active.to(l.dtype))
    mu = torch.where(unstable, -lam * l / 2, torch.zeros_like(l))
    return lam, mu, unstable


def ibp_relu(node, b, graph):
    """Exact interval: clamp both ends at 0."""
    l, u = b[node.inputs[0]]
    return (l.clamp(min=0), u.clamp(min=0))


def zono_relax_relu(l: torch.Tensor, u: torch.Tensor):
    """Zonotope rule for zono._forward: (λ, shift μ, error μ, new-generator mask = unstable). Shift and error are the same tensor."""
    lam, mu, unstable = _deepz(l, u)
    return lam, mu, mu, unstable


def cone_relu(node, m, graph):
    """Element-wise op: the mask passes through unchanged."""
    return [(node.inputs[0], m)]


def live_relu(l, u):
    """Elements whose relaxation matters: unstable neurons (l < 0 < u). Accepts numpy and torch."""
    return (l < 0) & (u > 0)


SPEC = register_op(
    OpSpec(
        "Relu",
        engines=("ibp", "crown", "zono"),
        kind="activation",
        leaf=True,
        ibp=ibp_relu,
        crown=_back_relu,
        zono_relax=zono_relax_relu,
        cone=cone_relu,
        live=live_relu,
        alpha_init=0.0,
    )
)
