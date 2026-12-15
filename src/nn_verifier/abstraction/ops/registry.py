"""Op handler registry (HANDOFF-17 17-1, R1): one op = one OpSpec = one file under abstraction/ops/.

Guarantees: REGISTRY keeps insertion order (the order of imports in ops/__init__). An OpSpec only stores callables and flags.
  It does no arithmetic, so registration cannot change any bound.
Does not guarantee: that a registered rule is sound. Soundness is tested per op (tests/test_sound_grid, test_mul2, test_sigmoid_sound).

Fields of OpSpec (every rule keeps the exact tensor expressions of the pre-R1 code, so results stay bit-identical):
  engines      abstractions with a relaxation rule: subset of ("ibp", "crown", "zono"). Empty = forward-only (graph.run only).
  kind         "linear" (exact, apply_node/apply_abs), "activation" (relax rule), "structure" (Add2·Concat·Mul2, several inputs),
               "select" (Slice·Gather·Transpose: pure index map), "forward_only",
               "rewrite" (HANDOFF-18 18-1: model/lower.lower replaces the node by registered ops after loading; no rule of its own).
  leaf         True = z3·milp row (leaf/common.encode has the rule).
  ibp          (node, bounds, graph) → (l, u). None = generic linear rule (centre/half-width) in base.interval_forward.
  crown        backward rule (node, lam, inter, graph, opts) → ([Λ_in per input], const). Goes into base.BACKWARD.
  zono         (ctx, node, name, numel) → (c, G, r) for structure ops. None = generic linear rule in zono._forward.
  zono_relax   activation: (l, u) → (lam, shift, err, mask); zono._forward applies the shared fold / new-generator code.
  cone         (node, m, graph) → [(input name, mask)]. None = not allowed (cone_mask raises NotImplementedError).
  live         activation: (l, u) → mask of elements whose relaxation matters (base.act_live).
  alpha_init   activation: initial α (ReLU 0.0, Sigmoid 0.5; crown._alpha_init).
  reads_inter  True when the crown rule reads inter.bounds of its inputs (base.stack_inputs puts them into the InterStack).
  rewrite      kind "rewrite" only: (node, graph) → (list[Node], {new tensor name: shape}). The last node keeps node.name.
               The engines tuple says which abstractions accept the op (they see only the rewritten nodes); ibp/crown/zono stay None.

History: HANDOFF-17 17-1 (R1). HANDOFF-18 18-1: kind "rewrite" + field rewrite (LeakyRelu; MaxPool in 18-2).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

ENGINES = ("ibp", "crown", "zono")
KINDS = ("linear", "activation", "structure", "select", "forward_only", "rewrite")


@dataclass(frozen=True)
class OpSpec:
    name: str
    engines: tuple[str, ...]
    kind: str
    leaf: bool = False
    ibp: Callable | None = None
    crown: Callable | None = None
    zono: Callable | None = None
    zono_relax: Callable | None = None
    cone: Callable | None = None
    live: Callable | None = None
    alpha_init: float = 0.0
    reads_inter: bool = False  # crown rule reads inter.bounds of its inputs (non-activation ops: Mul2) → base.stack_inputs
    rewrite: Callable | None = None  # HANDOFF-18 18-1: kind "rewrite" only — model/lower.lower calls it

    def __post_init__(self) -> None:
        bad = [e for e in self.engines if e not in ENGINES]
        if bad or self.kind not in KINDS:
            raise ValueError(f"OpSpec {self.name!r}: engines {bad} / kind {self.kind!r} unknown")
        if self.kind == "forward_only" and self.engines:
            raise ValueError(f"OpSpec {self.name!r}: forward-only ops have no engines")
        if self.kind != "forward_only" and not self.engines:
            raise ValueError(f"OpSpec {self.name!r}: a relaxed op needs at least one engine")
        if self.kind == "rewrite":
            if self.rewrite is None:
                raise ValueError(f"OpSpec {self.name!r}: kind 'rewrite' needs a rewrite function")
            return  # the rewritten nodes carry the rules (no crown rule here; base.BACKWARD skips crown None)
        if self.rewrite is not None:
            raise ValueError(f"OpSpec {self.name!r}: a rewrite function needs kind 'rewrite'")
        if "crown" in self.engines and self.crown is None:
            raise ValueError(f"OpSpec {self.name!r}: engine 'crown' needs a backward rule")


REGISTRY: dict[str, OpSpec] = {}
_HOOKS: list[Callable[[OpSpec], None]] = []


def on_register(fn: Callable[[OpSpec], None]) -> None:
    """Call fn for every op registered so far and for every later registration (base.py fills BACKWARD this way,
    whatever the import order)."""
    _HOOKS.append(fn)
    for spec in REGISTRY.values():
        fn(spec)


def register_op(spec: OpSpec) -> OpSpec:
    """Register one op. A second registration of the same name is an error (no silent override)."""
    if spec.name in REGISTRY:
        raise ValueError(f"op {spec.name!r} is registered twice")
    REGISTRY[spec.name] = spec
    for fn in _HOOKS:
        fn(spec)
    return spec


def spec_of(op: str) -> OpSpec | None:
    return REGISTRY.get(op)


def ops_where(pred: Callable[[OpSpec], bool]) -> tuple[str, ...]:
    """Op names in registration order that satisfy pred."""
    return tuple(s.name for s in REGISTRY.values() if pred(s))
