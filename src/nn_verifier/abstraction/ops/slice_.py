"""Slice — constant starts / ends / axes / steps on axes ≥ 1; a pure index map y.flat[j] = x.flat[idx[j]].

Guarantees: all three rules are exact. Backward and cone use the shared select rules in ops/_select.py (index_add adjoint).
Does not guarantee: anything for variable slice parameters or for the batch axis (graph.py rejects them). No leaf rule.

Basis
  Literature: Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix); Gowal et al. (2018), IBP,
    arXiv:1810.12715 (§3: a 0/1 linear map keeps centre and half-width).
  Our variant: pure index map, no relaxation. IBP and zonotope use the generic linear rules (apply_node / apply_abs).
  Reference code: auto_LiRPA (BoundSlice) — idea only, no code copied.
  History: F1-A (DECISIONS -98 (1)). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
  The module name has a trailing underscore so that it does not shadow the builtin slice.
"""

from __future__ import annotations

from nn_verifier.abstraction.ops._select import _back_select, cone_select
from nn_verifier.abstraction.ops.registry import OpSpec, register_op

SPEC = register_op(OpSpec("Slice", engines=("ibp", "crown", "zono"), kind="select", crown=_back_select, cone=cone_select))
