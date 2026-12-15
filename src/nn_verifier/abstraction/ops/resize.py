"""Resize — forward-only op (opset 10+ Resize, only the nearest / asymmetric / floor / integer-scale case).

Guarantees: no relaxation rule exists yet (engines empty). check_support raises ForwardOnly, and run.py enters attack-only mode
  (never verified, 개발 규칙 §2-1). model/graph._normalize_forward_only accepts only: mode "nearest", coordinate_transformation_mode
  "asymmetric" (opset 10 has no such attribute and is asymmetric), nearest_mode "floor" (opset 10 has none; its rule is floor-like —
  see graph.py), constant scales [1, 1, sh, sw] with integers sh, sw ≥ 1, no sizes, empty or absent roi, default antialias /
  exclude_outside / extrapolation_value / axes / keep_aspect_ratio_policy. Then the source index of output index i is
  floor(i / s) and the forward rule is the Upsample rule (repeat_interleave, exact). Anything else loads as "Resize(other)"
  (check_support → Unsupported).
Does not guarantee: any bound. Nearest-floor resizing is a pure index map, so an exact select-style rule (like Slice/Gather) is planned
  for HANDOFF-18 18-3.

Basis
  Literature: ONNX operator specification, Resize (opset 10, 11, 13, 18, 19) — coordinate_transformation_mode "asymmetric":
    x_original = x_resized / scale; nearest_mode "floor".
  Our variant: none (evaluation only; the same params as Upsample so apply_node reuses that rule).
  Reference code: none.
  History: HANDOFF-18 18-1′ (collins_aerospace_benchmark attack-only — Resize nearest·asymmetric·floor·scales [1,1,2,2], EXPERIMENTS
    #18-0; DECISIONS -185·-186).
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import OpSpec, register_op

SPEC = register_op(OpSpec("Resize", engines=(), kind="forward_only"))
