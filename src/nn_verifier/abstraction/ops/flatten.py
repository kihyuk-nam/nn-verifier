"""Flatten — shape change to (batch, rest). The element order stays the same.

Guarantees: all three rules are exact (the Reshape rules). The leaf (z3 / milp) rule lives in leaf/common.encode (leaf=True).
Does not guarantee: anything beyond the shape map.

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3). Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866.
  Our variant: exact linear map, no relaxation. It reuses reshape._back_reshape and reshape.cone_reshape.
  Reference code: auto_LiRPA (BoundFlatten) — idea only, no code copied.
  History: 순서 2 (IBP / CROWN), 순서 2b (cone_mask). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.abstraction.ops.reshape import _back_reshape, cone_reshape

SPEC = register_op(OpSpec("Flatten", engines=("ibp", "crown", "zono"), kind="linear", leaf=True, crown=_back_reshape, cone=cone_reshape))
