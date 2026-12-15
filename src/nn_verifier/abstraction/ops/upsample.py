"""Upsample — forward-only op (nearest neighbour, integer scales).

Guarantees: no relaxation rule exists (engines empty). check_support raises ForwardOnly, and run.py enters attack-only mode
  (never verified, 개발 규칙 §2-1). The forward rule lives in model/graph.apply_node (repeat_interleave, exact).
Does not guarantee: any bound. Nearest upsampling is a pure index map, so a select-style rule is possible later (H-18 candidate).

Basis
  Literature: ONNX operator specification, Upsample (opset 9). (opset 10+ Resize: ops/resize.py, HANDOFF-18 18-1′ — same forward rule.)
  Our variant: none (evaluation only).
  Reference code: none.
  History: HANDOFF-14 14-3 (attack-only mode, DECISIONS -151·-152). Registered here in HANDOFF-17 17-1.
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import OpSpec, register_op

SPEC = register_op(OpSpec("Upsample", engines=(), kind="forward_only"))
