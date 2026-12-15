"""Softmax — forward-only op (softmax over one axis, never the batch axis).

Guarantees: no relaxation rule exists (engines empty). check_support raises ForwardOnly, and run.py enters attack-only mode
  (never verified, 개발 규칙 §2-1). The forward rule lives in model/graph.apply_node (opset < 13 coerces to 2-D).
Does not guarantee: any bound on softmax over an interval (a Softmax relaxation is out of scope, 개발 규칙 §7).

Basis
  Literature: ONNX operator specification, Softmax (opset 1 / 11 / 13 semantics).
  Our variant: none (evaluation only).
  Reference code: none.
  History: HANDOFF-14 14-3 (attack-only mode, DECISIONS -151·-152). Registered here in HANDOFF-17 17-1.
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import OpSpec, register_op

SPEC = register_op(OpSpec("Softmax", engines=(), kind="forward_only"))
