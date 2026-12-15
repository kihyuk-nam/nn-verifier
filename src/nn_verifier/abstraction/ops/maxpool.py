"""MaxPool — rewrite op (HANDOFF-18 18-2, I-19): 2-D max pooling as a running max of ReLUs, max(a, b) = b + ReLU(a − b).

Guarantees: model/lower.lower replaces each MaxPool node (2-D, ceil_mode 0, dilations 1, 0 ≤ pads < kernel — the only form that
  model.graph._normalize_forward_only names "MaxPool") by registered nodes Slice · Affine(−1) · Add2 · Relu · Pad · Add2, the last
  one keeping the original tensor name. For each kernel offset (i, j) the output positions whose window element
  x[oh·sh + i − t, ow·sw + j − l] lies inside the input (not in the −inf padding) form a rectangle rows [r0, r1) × cols [c0, c1).
  A seed offset valid at every output position starts the running max r = Slice(x; seed); every other offset with a non-empty
  rectangle folds in by r ← r + ReLU(xs − r) on its rectangle (partial rectangle: Slice r first, then Pad the ReLU term back with
  zeros — a zero term leaves r unchanged where that offset is padding). In real arithmetic the result is the ONNX MaxPool value
  (−inf padding never wins), so IBP · CROWN (α, β) · zonotope bounds of the rewritten graph are sound for MaxPool. The rewritten
  Relus are normal ReLUs (activation split, β apply). Forward evaluation (attack, candidate values) uses the original graph
  (model.graph.forward_graph → apply_node: F.max_pool2d with −inf padding).
Does not guarantee: float equality of the two graphs (b + ReLU(a − b) can differ from max(a, b) by a few ulp in float32). A leaf
  (z3 / milp) rule: Slice and Pad have no leaf row, so check_support rejects a leaf run on a lowered MaxPool graph (leaf=False).
  An expansion when no offset is valid at every output position (pads too large for the input): the node becomes
  "MaxPool(pad too large)", which check_support rejects (Unsupported). Tightness beyond the ReLU relaxation. Cost: one ReLU per
  output element per non-seed offset rectangle element (params["lowered_relus"] on the final node).

Basis
  Literature: ONNX operator specification, MaxPool (ceil_mode 0, pads filled with −inf).
    Bunel, Lu, Turkaslan, Torr, Kohli, Kumar (2020). Branch and Bound for Piecewise Linear Neural Network Verification. JMLR 21
    (max-pool as a piecewise linear function inside ReLU BaB).
    Katz et al. (2019). The Marabou Framework for Verification and Analysis of Deep Neural Networks. CAV 2019 (max constraints).
    Both: idea only, no code copied.
  Our variant: the identity max(a, b) = b + ReLU(a − b) is algebra (no source needed). The running max over kernel offsets with a
    full-cover seed, per-offset rectangles (Slice with steps = strides) and zero Pad for partial rectangles is our design
    (docs/analysis/H18-rewrite-design.md §4). The DeepPoly max-pool rule (Singh et al. 2019, POPL, §4.3) was NOT adopted: it is one
    relaxation per window that BaB cannot split.
  Reference code: none.
  History: HANDOFF-14 14-3 (forward-only, attack-only mode, DECISIONS -151·-152) → HANDOFF-17 17-1 (registered here) →
    HANDOFF-18 18-2 (rewrite op, DECISIONS -185).
"""

from __future__ import annotations

import numpy as np

from nn_verifier.abstraction.ops.registry import OpSpec, register_op
from nn_verifier.model.graph import Node


def _f32(v) -> np.ndarray:
    return np.asarray(v, dtype=np.float32)


def offset_range(off: int, pad: int, size: int, stride: int, n_out: int) -> tuple[int, int]:
    """One axis: output index range [o0, o1) where the window element at kernel offset `off` lies inside the input,
    0 ≤ o·stride + off − pad ≤ size − 1, clipped to [0, n_out). o1 ≤ o0 means the offset is padding at every output."""
    o0 = max(0, -((off - pad) // stride))  # ceil((pad − off) / stride)
    o1 = min(n_out, (size - 1 + pad - off) // stride + 1)
    return o0, o1


def rewrite_maxpool(node: Node, graph) -> tuple[list[Node], dict[str, tuple]]:
    """Running max over the kernel offsets, seed first, then row-major (see the module docstring). Names start with
    f"{out}__mp{k}_" (k = i·kw + j, the kernel offset index). The last node is `out`, with params lowered_relus and orig "MaxPool".
    A node that cannot be expanded comes back alone, renamed op "MaxPool(pad too large)" / "MaxPool(other)" (check_support rejects it)."""
    out, x = node.name, node.inputs[0]
    p = node.params
    oname = p.get("onnx_name", out)
    in_shape, out_shape = tuple(graph.shapes[x]), tuple(graph.shapes[out])
    if len(in_shape) != 4 or len(out_shape) != 4:
        return [Node(out, "MaxPool(other)", [x], {**p, "detail": f"MaxPool rewrite needs a 4-D input, got {in_shape}"})], {}
    (kh, kw), (sh, sw) = p["kernel"], p["strides"]
    t, lp = p["pads"][0], p["pads"][1]
    C, H, W = in_shape[1], in_shape[2], in_shape[3]
    Ho, Wo = out_shape[2], out_shape[3]
    rows = [offset_range(i, t, H, sh, Ho) for i in range(kh)]
    cols = [offset_range(j, lp, W, sw, Wo) for j in range(kw)]
    offs = [(i, j) for i in range(kh) for j in range(kw) if rows[i][1] > rows[i][0] and cols[j][1] > cols[j][0]]
    full = [(i, j) for (i, j) in offs if rows[i] == (0, Ho) and cols[j] == (0, Wo)]
    if not full:
        detail = f"MaxPool rewrite: no kernel offset lies inside the input at every output (kernel {(kh, kw)}, pads {tuple(p['pads'])})"
        return [Node(out, "MaxPool(pad too large)", [x], {**p, "detail": detail})], {}
    seed = full[0]
    rest = [o for o in offs if o != seed]

    def xslice(name: str, i: int, j: int) -> Node:
        """Strided Slice of x: the window element at offset (i, j) for the output rectangle of that offset."""
        (r0, r1), (c0, c1) = rows[i], cols[j]
        s0, s1 = i - t + r0 * sh, j - lp + c0 * sw
        sp = {
            "starts": [s0, s1],
            "ends": [s0 + (r1 - r0 - 1) * sh + 1, s1 + (c1 - c0 - 1) * sw + 1],
            "axes": [2, 3],
            "steps": [sh, sw],
            "orig": "MaxPool",
            "onnx_name": oname,
        }
        return Node(name, "Slice", [x], sp)

    def affine_neg(name: str, src: str) -> Node:
        return Node(name, "Affine", [src], {"scale": _f32(-1.0), "shift": _f32(0.0), "orig": "MaxPool", "onnx_name": oname})

    r = out if not rest else f"{out}__mp{seed[0] * kw + seed[1]}_r"
    nodes: list[Node] = [xslice(r, *seed)]
    shapes: dict[str, tuple] = {r: out_shape}
    lowered = 0
    for n_, (i, j) in enumerate(rest):
        pre = f"{out}__mp{i * kw + j}_"
        (r0, r1), (c0, c1) = rows[i], cols[j]
        reg = (1, C, r1 - r0, c1 - c0)
        lowered += C * (r1 - r0) * (c1 - c0)
        partial = (r0, r1, c0, c1) != (0, Ho, 0, Wo)
        xs, neg, d, rl = pre + "xs", pre + "neg", pre + "d", pre + "rl"
        nodes.append(xslice(xs, i, j))
        cur = r
        if partial:
            cur = pre + "rs"
            sp = {"starts": [r0, c0], "ends": [r1, c1], "axes": [2, 3], "steps": [1, 1], "orig": "MaxPool", "onnx_name": oname}
            nodes.append(Node(cur, "Slice", [r], sp))
        nodes += [affine_neg(neg, cur), Node(d, "Add2", [xs, neg], {"onnx_name": oname}), Node(rl, "Relu", [d], {"onnx_name": oname})]
        shapes.update({xs: reg, cur: reg, neg: reg, d: reg, rl: reg} if partial else {xs: reg, neg: reg, d: reg, rl: reg})
        term = rl
        if partial:
            term = pre + "pd"
            pads = [0, 0, r0, c0, 0, 0, Ho - r1, Wo - c1]  # ONNX order (begin…, end…) over all 4 axes, like _normalize's Pad
            torch_pads = (c0, Wo - c1, r0, Ho - r1, 0, 0, 0, 0)  # F.pad order: last axis first
            nodes.append(Node(term, "Pad", [rl], {"pads": pads, "torch_pads": torch_pads, "orig": "MaxPool", "onnx_name": oname}))
            shapes[term] = out_shape
        nxt = out if n_ == len(rest) - 1 else pre + "r"
        nodes.append(Node(nxt, "Add2", [r, term], {"onnx_name": oname}))
        shapes[nxt] = out_shape
        r = nxt
    nodes[-1].params.update({"lowered_relus": lowered, "orig": "MaxPool"})
    return nodes, shapes


SPEC = register_op(OpSpec("MaxPool", engines=("ibp", "crown", "zono"), kind="rewrite", leaf=False, rewrite=rewrite_maxpool))
