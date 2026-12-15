"""Lowering (HANDOFF-18 18-1): replace every node whose op is registered with kind "rewrite" by registered ops (graph → graph).

Guarantees: when the graph has no rewrite op, lower returns the same object (`lower(g) is g`), so every existing path stays
  bit-identical. Otherwise the result is a new Graph whose nodes are the old nodes plus, in place of each rewrite node, the nodes
  that its OpSpec.rewrite returns; the last of them keeps the old tensor name (consumers and output_name are unchanged), new tensors
  get their shapes from the rewrite, and `source` is the input graph (the original ops). Forward evaluation (attack, candidate
  values) must use model.graph.forward_graph(g) = g.source or g, so values stay those of the original op (apply_node).
  A rewrite node whose output or input shape is unknown is not expanded: its op becomes f"{op}(shape unknown)", so check_support
  rejects it (Unsupported). Only Node assembly here — no arithmetic, no tensors.
Does not guarantee: that a rewrite is the same function as the original op. That is each op module's identity (real arithmetic)
  and its tests (tests/test_lower.py, test_<op>_sound_grid). In float32 the rewritten graph's forward value can differ from the
  original by a few ulp; the abstraction is sound for the rewritten function in real arithmetic only (개발 규칙 §2-5).

Basis
  Literature: none (graph rewriting; each rewrite op cites its own identity).
  Our variant: two graphs — abstraction reads the rewritten graph, forward reads graph.source (H18-rewrite-design.md §1-2).
  Reference code: none.
  History: HANDOFF-18 18-1 (docs/analysis/H18-rewrite-design.md §2).
"""

from __future__ import annotations

import dataclasses

from nn_verifier.model.graph import Graph, Node, _toposort


def lower(graph: Graph) -> Graph:
    """Expand rewrite ops (see module docstring). Returns graph itself when there is nothing to rewrite."""
    from nn_verifier.abstraction.ops.catalog import REGISTRY  # lazy: the catalog imports base, which imports model.graph

    def is_rewrite(op: str) -> bool:
        spec = REGISTRY.get(op)
        return spec is not None and spec.kind == "rewrite"

    if not any(is_rewrite(graph.nodes[n].op) for n in graph.order):
        return graph
    nodes: dict[str, Node] = {}
    shapes = dict(graph.shapes)
    for n in graph.order:
        node = graph.nodes[n]
        if not is_rewrite(node.op):
            nodes[n] = node
            continue
        if n not in graph.shapes or any(i not in graph.shapes for i in node.inputs):
            p = {**node.params, "detail": f"{node.op}: tensor shape unknown, cannot rewrite (an earlier op is unsupported)"}
            nodes[n] = Node(n, f"{node.op}(shape unknown)", list(node.inputs), p)
            continue
        new_nodes, new_shapes = REGISTRY[node.op].rewrite(node, graph)
        if not new_nodes or new_nodes[-1].name != n:
            raise ValueError(f"rewrite of {node.op!r} at {n!r}: the last node must keep the name {n!r}")
        for m in new_nodes:
            if m.name in nodes or (m.name != n and (m.name in graph.nodes or m.name == graph.input_name)):
                raise ValueError(f"rewrite of {node.op!r} at {n!r}: tensor name {m.name!r} already exists")
            nodes[m.name] = m
        shapes.update(new_shapes)
    order = _toposort(nodes, graph.input_name)
    consumers: dict[str, list[str]] = {graph.input_name: []}
    for nm in order:
        consumers.setdefault(nm, [])
        for i in nodes[nm].inputs:
            consumers.setdefault(i, []).append(nm)
    return dataclasses.replace(graph, nodes=nodes, order=order, consumers=consumers, shapes=shapes, source=graph)
