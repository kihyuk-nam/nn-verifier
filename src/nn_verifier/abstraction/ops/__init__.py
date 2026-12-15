"""Op handlers (HANDOFF-17 17-1, R1): one op = one module, registered into REGISTRY at import time.

Guarantees: this package is light (registry API only). Importing ops.catalog registers every op in table order. That order is the order of support.SUPPORTED_OPS,
  then the partial ops, then the forward-only ops. Each module keeps the pre-R1 tensor expressions, so bounds stay bit-identical.
Does not guarantee: anything about ops that are not registered. check_support rejects them (Unsupported).

Add an op by adding a module here and one import line in ops/catalog.py (order = table order). abstraction/base.py imports the
catalog at its end, so an op module may import base names at module level (they exist by then).

History: HANDOFF-17 17-1 (R1).
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import ENGINES, REGISTRY, OpSpec, on_register, ops_where, register_op, spec_of

__all__ = ["ENGINES", "REGISTRY", "OpSpec", "on_register", "ops_where", "register_op", "spec_of"]
