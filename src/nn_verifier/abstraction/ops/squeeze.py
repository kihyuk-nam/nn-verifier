"""Squeeze — removes constant axes of size 1 (axes ≥ 1). The element order stays the same.

Guarantees: all three rules are exact (the Reshape rules). There is no leaf (z3 / milp) rule (leaf=False).
Does not guarantee: anything beyond the shape map. graph.py rejects axis 0 and a missing axes list.

Basis
  Literature: Gowal et al. (2018), IBP, arXiv:1810.12715 (§3). Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866.
  Our variant: exact linear map, no relaxation. It reuses reshape._back_reshape and reshape.cone_reshape.
  Reference code: auto_LiRPA (BoundSqueeze) — idea only, no code copied.
  History: F1-A (DECISIONS -98 (1): shape-only op, reuses _back_reshape). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.abstraction.ops.reshape import _back_reshape, cone_reshape

SPEC = register_op(OpSpec("Squeeze", engines=("ibp", "crown", "zono"), kind="linear", crown=_back_reshape, cone=cone_reshape))
