"""Gather — constant indices on one axis ≥ 1; a pure index map y.flat[j] = x.flat[idx[j]] (indices may repeat).

Guarantees: all three rules are exact. Backward and cone use the shared select rules in ops/_select.py. The index_add
  adjoint sums the coefficients of repeated indices.
Does not guarantee: anything for variable indices or for the batch axis (graph.py rejects them). No leaf rule.

Basis
  Literature: Zhang et al. (2018), CROWN, NeurIPS 2018, arXiv:1811.00866 (§3 and Appendix); Gowal et al. (2018), IBP,
    arXiv:1810.12715 (§3: a 0/1 linear map keeps centre and half-width).
  Our variant: pure index map, no relaxation. IBP and zonotope use the generic linear rules (apply_node / apply_abs).
  Reference code: auto_LiRPA (BoundGather) — idea only, no code copied.
  History: F1-A (DECISIONS -98 (1)). Moved here unchanged in HANDOFF-17 17-1 (from base.py).
"""

from __future__ import annotations

from nn_verifier.abstraction.ops._select import _back_select, cone_select
from nn_verifier.abstraction.ops.registry import OpSpec, register_op

SPEC = register_op(OpSpec("Gather", engines=("ibp", "crown", "zono"), kind="select", crown=_back_select, cone=cone_select))
