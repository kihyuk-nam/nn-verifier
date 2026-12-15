"""Sigmoid — element-wise logistic function σ(z) = 1 / (1 + e^(−z)).

Guarantees: IBP is exact for a monotone function (σ(l), σ(u)). CROWN uses two lines that enclose σ on [l, u] for every α ∈ [0, 1].
  Zonotope uses the DeepZ band λz + c0 ± e. All three hold for every z ∈ [l, u] in real arithmetic.
Does not guarantee: tightness. It also does not bound float64 rounding of the bisection root or of e (e is clipped at 0).
  There is no leaf (z3 / milp) rule: Sigmoid is not an exact-decision op.

Basis
  Literature: Zhang, H., Weng, T.-W., Chen, P.-Y., Hsieh, C.-J., Daniel, L. (2018). Efficient Neural Network Robustness
    Certification with General Activation Functions. NeurIPS 2018. arXiv:1811.00866 (§3.2: tangent and chord lines for
    convex / concave / mixed intervals of a general activation).
    Singh, G., Gehr, T., Mirman, M., Püschel, M., Vechev, M. (2018). Fast and Effective Robustness Certification (DeepZ).
    NeurIPS 2018 (the zonotope transformer for sigmoid: slope λ = min(σ′(l), σ′(u)), band between two parallel lines).
  Our variant: the tangent point is a parameter α ∈ [0, 1] (same dict slot and clamp as the ReLU α). In a mixed interval the
    end-point tangent point is a bisection root; we return the bracket end on the sound side, so an approximate root stays sound.
  Reference code: auto_LiRPA (BoundSigmoid) — idea only, no code copied.
  History: HANDOFF-14 14-1 (DECISIONS -152; HANDOFF-14 §2.2). Moved here unchanged in HANDOFF-17 17-1 (from base.py and zono.py).
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.base import _back_act
from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def _sigmoid_tangent_root(l: torch.Tensor, u: torch.Tensor, lower: bool, iters: int = 40) -> torch.Tensor:
    """Bisection for the tangent point of the line through an end point, in a mixed interval (l < 0 < u). Element-wise, vectorised.
    lower=True: root t_* ∈ [l, 0] of h(t) = σ(t) + σ′(t)(u − t) − σ(u). h increases for t ≤ 0.
      It returns the bracket end with h ≤ 0. This is the sound side: that tangent passes below (u, σ(u)).
    lower=False: root t* ∈ [0, u] of g(t) = σ(t) + σ′(t)(l − t) − σ(l). g increases for t ≥ 0.
      It returns the bracket end with g ≥ 0.
    The caller masks out elements that are not mixed. It also masks out elements whose root is outside the bracket (chord case)."""
    s_end = torch.sigmoid(u if lower else l)
    other = u if lower else l

    def f(t):
        st = torch.sigmoid(t)
        return st + st * (1 - st) * (other - t) - s_end

    lo = l if lower else torch.zeros_like(l)
    hi = torch.zeros_like(u) if lower else u
    for _ in range(iters):
        mid = (lo + hi) / 2
        fm = f(mid)
        if lower:
            ok = fm <= 0  # sound side (h ≤ 0): raise lo
            lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
        else:
            ok = fm >= 0  # sound side (g ≥ 0): lower hi
            lo, hi = torch.where(ok, lo, mid), torch.where(ok, mid, hi)
    return lo if lower else hi


def sigmoid_relaxation(l: torch.Tensor, u: torch.Tensor, alpha: torch.Tensor | float = 0.5):
    """Sigmoid relaxation coefficients (H-14 14-1, HANDOFF-14 §2.2). Returns (lower slope, lower intercept, upper slope, upper intercept).
    For every z ∈ [l, u]: lam_lo·z + icpt_lo ≤ σ(z) ≤ lam_up·z + icpt_up.
    σ is convex on (−∞, 0] and concave on [0, ∞). This is the "two lines" frame of Zhang et al. 2018 CROWN §3.2 for general activations:
      · u ≤ 0 (convex): lower = tangent (any point t ∈ [l, u] is sound), upper = chord.
      · l ≥ 0 (concave): lower = chord, upper = tangent (t ∈ [l, u]).
      · l < 0 < u (mixed): lower = chord when the chord slope k ≤ σ′(l). Then the chord is below σ on the whole interval:
        on the convex part σ ≥ tangent(l) ≥ chord; on the concave part σ − chord is concave and ≥ 0 at both ends.
        Otherwise lower = the line through (u, σ(u)) that touches σ at a convex point t_*, or a tangent left of it (t ∈ [l, t_*]).
        Tangent(t) is below σ on the convex part. On the concave part [0, u], σ − line is concave and ≥ 0 at 0 and at u.
        The upper line is symmetric: chord when k ≤ σ′(u); otherwise the line through (l, σ(l)) that touches σ at a concave
        point t*, or a tangent with t ∈ [t*, u]. t_* and t* come from _sigmoid_tangent_root (bracket end on the sound side).
        So an approximate root still gives a line that does not cross σ.
    alpha (tangent point parameter ∈ [0, 1]; same dict slot and clamp as the ReLU α):
      pure convex / concave interval: t = l + α(u − l) (α = 0.5 → midpoint, the CROWN default).
      mixed interval: lower t_lo = l + min(2α, 1)(t_* − l), upper t_up = u − min(2(1 − α), 1)(u − t*).
      α = 0.5 gives the CROWN end-point tangents. α < 0.5 moves the lower point toward l; α > 0.5 moves the upper point toward u.
      For every α ∈ [0, 1] the tangent point stays in the sound range, so L is sound (same argument as ReLU α ∈ [0, 1]).
      A non-tensor alpha means 0.5 (default). Zero width (u = l): tangent = chord (slope σ′(l)).
    The α tensor shape broadcasts with l (per row (R, *shape) · batch (K, 1|R, *shape)). Slopes and intercepts follow the α shape."""
    s_l, s_u = torch.sigmoid(l), torch.sigmoid(u)
    d_l, d_u = s_l * (1 - s_l), s_u * (1 - s_u)
    w = u - l
    wpos = w > 0
    k = torch.where(wpos, (s_u - s_l) / torch.where(wpos, w, torch.ones_like(w)), d_l)
    convex, concave = u <= 0, l >= 0
    mixed = ~(convex | concave)
    a = alpha.to(l.dtype) if isinstance(alpha, torch.Tensor) else torch.full_like(l, 0.5)
    chord_lo = concave | (mixed & (k <= d_l))
    chord_up = convex | (mixed & (k <= d_u))
    t_star_lo = _sigmoid_tangent_root(l, u, lower=True)
    t_star_up = _sigmoid_tangent_root(l, u, lower=False)
    t_pure = l + a * w
    t_lo = torch.where(mixed, l + torch.clamp(2 * a, max=1.0) * (t_star_lo - l), t_pure)
    t_up = torch.where(mixed, u - torch.clamp(2 * (1 - a), max=1.0) * (u - t_star_up), t_pure)
    st_lo = torch.sigmoid(t_lo)
    st_up = torch.sigmoid(t_up)
    lam_t_lo, lam_t_up = st_lo * (1 - st_lo), st_up * (1 - st_up)
    icpt_k = s_l - k * l
    lam_lo = torch.where(chord_lo, k, lam_t_lo)
    icpt_lo = torch.where(chord_lo, icpt_k, st_lo - lam_t_lo * t_lo)
    lam_up = torch.where(chord_up, k, lam_t_up)
    icpt_up = torch.where(chord_up, icpt_k, st_up - lam_t_up * t_up)
    return lam_lo, icpt_lo, lam_up, icpt_up


def _back_sigmoid(node, lam, inter, graph, opts):
    """Sigmoid backward = base._back_act(relax = sigmoid_relaxation) (H-14 14-1)."""
    return _back_act(node, lam, inter, graph, opts, sigmoid_relaxation)


def _deepz_sigmoid(l: torch.Tensor, u: torch.Tensor):
    """DeepZ Sigmoid relaxation (Singh et al. 2018). Returns (λ, c0, e). For every z ∈ [l, u]: σ(z) ∈ λz + c0 ± e (real arithmetic).
    λ = min(σ′(l), σ′(u)), σ′ = σ(1 − σ). Proof: σ′ is unimodal with its maximum at 0, so its minimum on [l, u] is at an end point.
    So σ′(z) ≥ λ, and f(z) = σ(z) − λz does not decrease on [l, u]. So f(l) ≤ f(z) ≤ f(u).
    c0 = (f(l) + f(u)) / 2 = (σ(l) + σ(u) − λ(l + u)) / 2, e = (f(u) − f(l)) / 2 = (σ(u) − σ(l) − λ(u − l)) / 2 ≥ 0.
    This is the band between the two lines of slope λ through the end points. If u == l then e = 0 (λl + c0 = σ(l)).
    If float64 rounding makes e a very small negative number, we clip it to 0 (the rounding bound is not guaranteed; zono.py rule)."""
    sl, su = torch.sigmoid(l), torch.sigmoid(u)
    lam = torch.minimum(sl * (1 - sl), su * (1 - su))
    c0 = (sl + su - lam * (l + u)) / 2
    e = torch.where(u > l, ((su - sl - lam * (u - l)) / 2).clamp_min(0.0), torch.zeros_like(l))
    return lam, c0, e


def ibp_sigmoid(node, b, graph):
    """σ increases monotonically, so the interval is (σ(l), σ(u)) (H-14 14-1)."""
    l, u = b[node.inputs[0]]
    return (torch.sigmoid(l), torch.sigmoid(u))


def zono_relax_sigmoid(l: torch.Tensor, u: torch.Tensor):
    """Zonotope rule for zono._forward: (λ, shift c0, error e, new-generator mask e > 0)."""
    lam, c0, e = _deepz_sigmoid(l, u)
    return lam, c0, e, e > 0


def cone_sigmoid(node, m, graph):
    """Element-wise op: the mask passes through unchanged."""
    return [(node.inputs[0], m)]


def live_sigmoid(l, u):
    """Elements whose relaxation matters: width > 0 (u > l). Accepts numpy and torch."""
    return u > l


SPEC = register_op(
    OpSpec(
        "Sigmoid",
        engines=("ibp", "crown", "zono"),
        kind="activation",
        leaf=False,
        ibp=ibp_sigmoid,
        crown=_back_sigmoid,
        zono_relax=zono_relax_sigmoid,
        cone=cone_sigmoid,
        live=live_sigmoid,
        alpha_init=0.5,
    )
)
