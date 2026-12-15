"""Op catalog (HANDOFF-17 17-1, R1): importing this module registers every op, in the order below.

Guarantees: the import order is the table order (support.SUPPORTED_OPS, then partial ops, then forward-only ops). base.BACKWARD receives every
  registered crown rule through registry.on_register (no matter which module is imported first). Each op module keeps the pre-R1 tensor expressions, so bounds stay bit-identical.
Does not guarantee: anything about ops that are not listed here. check_support rejects them (Unsupported).

Why a separate module: ops/__init__ must stay light. base.py imports the registry at its top and an op module imports base, so the
op modules can only be imported once base has defined its names. base.py imports this catalog at its end; support.py imports it too.

History: HANDOFF-17 17-1 (R1). HANDOFF-18 18-1: LeakyRelu moved from the forward-only block to after ConvTranspose (rewrite op).
  HANDOFF-18 18-2: MaxPool moved from the forward-only block to after LeakyRelu (rewrite op).
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import REGISTRY

__all__ = ["REGISTRY"]  # re-export: importing REGISTRY from here gives the registry filled with every op

# fmt: off
# Order = support._ORDER (the SUPPORTED_OPS table order), then the partial op Mul2 (ibp·crown).
# Forward-only block order = FORWARD_ONLY_OPS (Sign·Softmax·Upsample, then H-18 18-1′ Pow·Resize).
# HANDOFF-18 18-1 · 18-2: LeakyRelu and MaxPool (rewrite ops, kind "rewrite"; model/lower expands them) sit after ConvTranspose,
# as in _ORDER.
from nn_verifier.abstraction.ops import gemm  # noqa: E402,F401
from nn_verifier.abstraction.ops import matmul  # noqa: E402,F401
from nn_verifier.abstraction.ops import conv  # noqa: E402,F401
from nn_verifier.abstraction.ops import relu  # noqa: E402,F401
from nn_verifier.abstraction.ops import flatten  # noqa: E402,F401
from nn_verifier.abstraction.ops import reshape  # noqa: E402,F401
from nn_verifier.abstraction.ops import affine  # noqa: E402,F401
from nn_verifier.abstraction.ops import add2  # noqa: E402,F401
from nn_verifier.abstraction.ops import averagepool  # noqa: E402,F401
from nn_verifier.abstraction.ops import globalaveragepool  # noqa: E402,F401
from nn_verifier.abstraction.ops import pad  # noqa: E402,F401
from nn_verifier.abstraction.ops import slice_  # noqa: E402,F401
from nn_verifier.abstraction.ops import gather  # noqa: E402,F401
from nn_verifier.abstraction.ops import transpose  # noqa: E402,F401
from nn_verifier.abstraction.ops import squeeze  # noqa: E402,F401
from nn_verifier.abstraction.ops import unsqueeze  # noqa: E402,F401
from nn_verifier.abstraction.ops import concat  # noqa: E402,F401
from nn_verifier.abstraction.ops import matmulleft  # noqa: E402,F401
from nn_verifier.abstraction.ops import sigmoid  # noqa: E402,F401
from nn_verifier.abstraction.ops import convtranspose  # noqa: E402,F401
from nn_verifier.abstraction.ops import leakyrelu  # noqa: E402,F401
from nn_verifier.abstraction.ops import maxpool  # noqa: E402,F401
from nn_verifier.abstraction.ops import mul2  # noqa: E402,F401
# forward-only (no engines; attack-only mode) — order = the pre-R1 FORWARD_ONLY_OPS literal without MaxPool (18-2: rewrite op)
from nn_verifier.abstraction.ops import sign  # noqa: E402,F401
from nn_verifier.abstraction.ops import softmax  # noqa: E402,F401
from nn_verifier.abstraction.ops import upsample  # noqa: E402,F401
# HANDOFF-18 18-1′: collins_aerospace_benchmark forward rules (attack-only; relaxations planned in 18-3). pow_ = op "Pow"
# (file name with _ like slice_, so the builtin pow is not shadowed).
from nn_verifier.abstraction.ops import pow_  # noqa: E402,F401
from nn_verifier.abstraction.ops import resize  # noqa: E402,F401
# fmt: on
