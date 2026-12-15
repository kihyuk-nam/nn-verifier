"""Sign — forward-only op (sign(z) ∈ {−1, 0, 1}) with a straight-through estimator for attack gradients.

Guarantees: no relaxation rule exists (engines empty). check_support raises ForwardOnly, and run.py enters attack-only mode.
  That mode never returns verified (개발 규칙 §2-1). The forward rule and the STE live in model/graph.apply_node and model/ste.py.
Does not guarantee: any bound on sign(z) over an interval.

Basis
  Literature: Bengio, Y., Léonard, N., Courville, A. (2013). Estimating or Propagating Gradients Through Stochastic Neurons for
    Conditional Computation. arXiv:1308.3432 (straight-through estimator). Hubara, I., Courbariaux, M., Soudry, D., El-Yaniv, R.,
    Bengio, Y. (2016). Binarized Neural Networks. NeurIPS 2016. arXiv:1602.02830 (STE with clipping for sign activations).
  Our variant: STE width options identity / clip / clip-median / clip-ibp (model/ste.py, HANDOFF-15 15-1).
  Reference code: none.
  History: HANDOFF-14 14-3 (attack-only mode, DECISIONS -151·-152), HANDOFF-15 15-1 (STE options). Registered here in HANDOFF-17 17-1.
"""

from __future__ import annotations

from nn_verifier.abstraction.ops.registry import OpSpec, register_op

SPEC = register_op(OpSpec("Sign", engines=(), kind="forward_only"))
