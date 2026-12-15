"""Mul2 — element-wise product of two variable tensors of the same shape (z = x · y).

Guarantees: IBP gives the exact interval product (min / max of the four corner products). CROWN uses two fixed McCormick planes,
  so every x ∈ B satisfies the linear bound. Zonotope has no rule (engines = ibp, crown only).
Does not guarantee: tightness. The plane choice is fixed (lower L1, upper U1); the plane weights are not optimised.

Basis
  Literature: McCormick, G. P. (1976). Computability of global solutions to factorable nonconvex programs: Part I — Convex
    underestimating problems. Mathematical Programming 10(2):147–175. doi:10.1007/BF01580665 (the four envelope planes, §3).
  Our variant: fixed planes (lower = L1, upper = U1), no α over the planes; the backward rule selects a plane per sign of Λ
    (positive coefficients take the lower plane, negative the upper plane) like the ReLU rule in base._back_act.
  Reference code: none copied; the product rule in auto_LiRPA (BoundMul) is the same McCormick idea.
  History: HANDOFF-16-ext 16e-3 (DECISIONS -167, H16e-3); moved here unchanged in HANDOFF-17 17-1.
"""

from __future__ import annotations

import torch

from nn_verifier.abstraction.base import InterStack, tt
from nn_verifier.abstraction.ops.registry import OpSpec, register_op


def mccormick_planes(l1, u1, l2, u2):
    """Four McCormick planes for z = x·y with x ∈ [l1, u1], y ∈ [l2, u2] (element-wise):
      L1: z ≥ l2·x + l1·y − l1·l2   ((x − l1)(y − l2) ≥ 0)      L2: z ≥ u2·x + u1·y − u1·u2   ((u1 − x)(u2 − y) ≥ 0)
      U1: z ≤ u2·x + l1·y − l1·u2   ((x − l1)(y − u2) ≤ 0)      U2: z ≤ l2·x + u1·y − u1·l2   ((u1 − x)(y − l2) ≤ 0)
    Fixed choice (H16e-3): lower = L1, upper = U1. Returns ((a_x, a_y, c), (b_x, b_y, e)) with a_x·x + a_y·y + c ≤ x·y ≤ b_x·x + b_y·y + e."""
    return (l2, l1, -l1 * l2), (u2, l1, -l1 * u2)


def ibp_mul2(node, b, graph):
    """Interval product: element-wise min / max of the four corner products (exact)."""
    (l1, u1), (l2, u2) = b[node.inputs[0]], b[node.inputs[1]]
    cs = torch.stack([l1 * l2, l1 * u2, u1 * l2, u1 * u2])
    return cs.min(dim=0).values, cs.max(dim=0).values


def back_mul2(node, lam, inter, graph, opts):
    """Backward rule for Mul2 with the fixed McCormick planes.
    sense "lower" (default): Λ⁺ takes the lower plane, Λ⁻ the upper plane → Λ_x = Λ⁺·l2 + Λ⁻·u2, Λ_y = Λ·l1,
      c = Σ(−Λ⁺·l1·l2 − Λ⁻·l1·u2).
    sense "upper": Λ⁺ takes the upper plane, Λ⁻ the lower plane → Λ_x = Λ⁺·u2 + Λ⁻·l2, Λ_y = Λ·l1, c = Σ(−Λ⁺·l1·u2 − Λ⁻·l1·l2).
    If both inputs are the same tensor (x·x) the backward loop adds the two coefficients. Shapes must match (graph._shape_checked).
    InterStack (K > 1) follows the base._back_act convention: Λ (K·R, *s) → (K, R, *s), l·u (K, *shape) → (K, 1, *s)."""
    stack = isinstance(inter, InterStack)
    K = inter.K if stack else 1
    (l1, u1), (l2, u2) = inter.bounds[node.inputs[0]], inter.bounds[node.inputs[1]]
    upper = opts.get("sense", "lower") == "upper"
    KR, s = lam.shape[0], tuple(lam.shape[1:])
    if K == 1:
        if stack:
            l1, u1, l2, u2 = l1[0], u1[0], l2[0], u2[0]
        l1, u1, l2, u2 = (tt(a, lam.dtype, lam.device) for a in (l1, u1, l2, u2))
        lam3 = lam
    else:
        l1, u1, l2, u2 = (tt(a, lam.dtype, lam.device).reshape(K, 1, *s) for a in (l1, u1, l2, u2))
        lam3 = lam.reshape(K, KR // K, *s)
    (ax, ay, ac), (bx, by, bc) = mccormick_planes(l1, u1, l2, u2)
    pos, neg = lam3.clamp(min=0), lam3.clamp(max=0)
    if upper:
        lx, ly, c = pos * bx + neg * ax, pos * by + neg * ay, pos * bc + neg * ac
    else:
        lx, ly, c = pos * ax + neg * bx, pos * ay + neg * by, pos * ac + neg * bc
    return [lx.reshape(KR, *s), ly.reshape(KR, *s)], c.reshape(KR, -1).sum(1)


def zono_mul2(ctx, node, name, numel):
    """No zonotope product rule (SUPPORT (zono, Mul2) = False). Reject even when inter='zono' is requested."""
    raise NotImplementedError(
        f"zonotope: no rule for Mul2 at node {node.params.get('onnx_name', name)!r} (SUPPORT is ibp/crown only; use inter='ibp' or 'crown')"
    )


def cone_mul2(node, m, graph):
    """The output depends on both inputs element-wise: pass the mask to both."""
    return [(node.inputs[0], m), (node.inputs[1], m)]


SPEC = register_op(
    OpSpec("Mul2", engines=("ibp", "crown"), kind="structure", ibp=ibp_mul2, crown=back_mul2, zono=zono_mul2, cone=cone_mul2, reads_inter=True)
)
