"""Pow (file pow_.py, like slice_.py) — forward-only op (y = x ** e with a variable base x and a constant exponent e).

Guarantees: no relaxation rule exists yet (engines empty). check_support raises ForwardOnly, and run.py enters attack-only mode
  (never verified, 개발 규칙 §2-1). The forward rule lives in model/graph.apply_node (torch.pow with the constant exponent broadcast).
  Only "variable base, constant exponent" loads as "Pow"; a variable exponent or a constant base loads as the display name
  "Pow(other)" (check_support → Unsupported).
Does not guarantee: any bound, nor ONNX integer-type semantics (values are float32). No relaxation is scheduled: the HANDOFF-18 18-3
  plan (exponent 2 only) was dropped (DECISIONS -194, 2026-11-11 — collins_aerospace is all-sat, so attack-only already scores full).
  If one is ever added, x² is convex (upper bound = chord (l + u)·x − l·u, lower bound = tangent 2c·x − c²); other exponents stay
  forward-only. Recorded here as a candidate only (HANDOFF-19 19-0 leftover).

Basis
  Literature: ONNX operator specification, Pow (opset 7 / 12 / 13 / 15; numpy-style broadcasting of the exponent).
  Our variant: none (evaluation only).
  Reference code: none.
  History: HANDOFF-18 18-1′ (collins_aerospace_benchmark attack-only — exponent = float32 scalar 2.0 from a Constant node, EXPERIMENTS
    #18-0; DECISIONS -185·-186).
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import OpSpec, register_op

SPEC = register_op(OpSpec("Pow", engines=(), kind="forward_only"))
