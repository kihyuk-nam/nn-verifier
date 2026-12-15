"""LeakyRelu — rewrite op: LeakyRelu_a(z) = a·z + (1 − a)·ReLU(z) (y = z for z ≥ 0, y = a·z for z < 0).

Guarantees: model/lower.lower replaces each LeakyRelu node by four registered nodes (Relu, Affine(1 − a), Affine(a), Add2), with the
  last one keeping the original tensor name. The identity holds for every real a and z (z ≥ 0: a·z + (1 − a)·z = z; z < 0: a·z + 0),
  so no condition on a is needed. Affine and Add2 are exact, and the ReLU rules (ops/relu.py) are sound, so IBP · CROWN (α, β) ·
  zonotope bounds of the rewritten graph are sound for LeakyRelu in real arithmetic. The rewritten Relu is a normal ReLU: activation
  split (BaB), β and the leaf rows (z3 / milp: Relu · Affine · Add2 are leaf ops) apply to it unchanged. Forward evaluation (attack,
  candidate values) uses the original graph (model.graph.forward_graph → apply_node: F.leaky_relu with the ONNX alpha).
Does not guarantee: float equality of the two graphs — in float32 a·z + (1 − a)·ReLU(z) can differ from leaky_relu(z) by a few ulp
  (1 − a is computed in float64 and rounded to float32 once). No tightness beyond the ReLU relaxation (one ReLU per element).

Basis
  Literature: Maas, A. L., Hannun, A. Y., Ng, A. Y. (2013). Rectifier Nonlinearities Improve Neural Network Acoustic Models. ICML
    Workshop on Deep Learning for Audio, Speech and Language Processing (WDLASL) — definition of the leaky rectifier.
    ONNX operator specification, LeakyRelu (opset 6+; attribute alpha, default 0.01).
  Our variant: the rewrite identity a·z + (1 − a)·ReLU(z) is algebra (no source needed); applying it as a graph rewrite before
    bound propagation is our design (docs/analysis/H18-rewrite-design.md §3).
  Reference code: none.
  History: HANDOFF-18 18-1′ (forward-only, collins_aerospace_benchmark attack-only, DECISIONS -185·-186) → 18-1 (rewrite op).
"""

from __future__ import annotations

import numpy as np

from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.model.graph import Node


def _f32(v) -> np.ndarray:
    return np.asarray(v, dtype=np.float32)


def rewrite_leakyrelu(node: Node, graph) -> tuple[list[Node], dict[str, tuple]]:
    """out = Add2(out__lr_lin, out__lr_pos), out__lr_lin = Affine(a·x), out__lr_pos = Affine((1 − a)·out__lr_relu),
    out__lr_relu = Relu(x). Params like model.graph._tanh_nodes (float32 scalar arrays, orig "LeakyRelu", onnx_name copied).
    Every new tensor has the shape of x."""
    out, x = node.name, node.inputs[0]
    a = float(node.params["alpha"])
    oname = node.params.get("onnx_name", out)
    relu, pos, lin = f"{out}__lr_relu", f"{out}__lr_pos", f"{out}__lr_lin"
    nodes = [
        Node(relu, "Relu", [x], {"onnx_name": oname}),
        Node(pos, "Affine", [relu], {"scale": _f32(1.0 - a), "shift": _f32(0.0), "orig": "LeakyRelu", "onnx_name": oname}),
        Node(lin, "Affine", [x], {"scale": _f32(a), "shift": _f32(0.0), "orig": "LeakyRelu", "onnx_name": oname}),
        Node(out, "Add2", [lin, pos], {"onnx_name": oname}),
    ]
    shp = tuple(graph.shapes[x])
    return nodes, {relu: shp, pos: shp, lin: shp, out: tuple(graph.shapes[out])}


SPEC = register_op(OpSpec("LeakyRelu", engines=("ibp", "crown", "zono"), kind="rewrite", leaf=True, rewrite=rewrite_leakyrelu))
