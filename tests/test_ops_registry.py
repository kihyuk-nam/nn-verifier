"""HANDOFF-17 17-1 R1 — op handler registry: the support tables and base.BACKWARD read the registration, whatever the import order.

test_registry_tables: every registered op is in SUPPORTED_OPS ∪ PARTIAL_OPS ∪ FORWARD_ONLY_OPS with the same engines; every
  registered crown rule is BACKWARD[op]; forward-only ops have no SUPPORT row.
test_registry_import_orders: fresh subprocesses that import an op module, base, support, or the catalog first all end with the same
  REGISTRY and BACKWARD (the cycle graph → support → ops → base → graph is broken by model/errors.py and the lazy FORWARD_ONLY_OPS).
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from nn_verifier.abstraction.base import BACKWARD
from nn_verifier.abstraction.ops.catalog import REGISTRY
from nn_verifier.model.support import ABSTRACTIONS, FORWARD_ONLY_OPS, LEAF_OPS, PARTIAL_OPS, SUPPORT, SUPPORTED_OPS

SRC = str(Path(__file__).resolve().parents[1] / "src")


def test_registry_tables():
    assert REGISTRY, "no op registered"
    for name, spec in REGISTRY.items():
        if spec.kind == "forward_only":
            assert name in FORWARD_ONLY_OPS and not spec.engines
            assert not any(SUPPORT.get((e, name), False) for e in ABSTRACTIONS)
            continue
        if set(spec.engines) == set(ABSTRACTIONS):
            assert name in SUPPORTED_OPS and name not in PARTIAL_OPS
        else:
            assert PARTIAL_OPS[name] == spec.engines and name not in SUPPORTED_OPS
        for e in ABSTRACTIONS:
            assert SUPPORT.get((e, name), False) == (e in spec.engines), (name, e)
        if spec.crown is not None:
            assert BACKWARD[name] is spec.crown
        if spec.kind == "rewrite":  # HANDOFF-18 18-1: rules live on the rewritten nodes (model/lower), none on the op itself
            assert spec.rewrite is not None and spec.crown is None and name not in BACKWARD
        else:
            assert spec.rewrite is None
        assert (name in LEAF_OPS) == spec.leaf


def test_registry_import_orders():
    probes = [
        "import nn_verifier.abstraction.ops.mul2",
        "import nn_verifier.abstraction.ops.gemm",
        "import nn_verifier.abstraction.ops.concat",
        "import nn_verifier.abstraction.ops.relu",
        "import nn_verifier.abstraction.ops.sigmoid",
        "import nn_verifier.abstraction.crown",
        "import nn_verifier.abstraction.base",
        "import nn_verifier.model.support",
        "import nn_verifier.model.graph; import nn_verifier.model.support",
        "import nn_verifier.abstraction.ops.catalog",
        "import nn_verifier.abstraction.zono",
        "import nn_verifier.abstraction.ops.leakyrelu",  # HANDOFF-18 18-1: rewrite op module (imports model.graph)
        "import nn_verifier.model.lower",
    ]
    tail = (
        "; from nn_verifier.abstraction.ops.catalog import REGISTRY; from nn_verifier.abstraction.base import BACKWARD"
        "; print(sorted(REGISTRY), sorted(n for n in REGISTRY if BACKWARD.get(n) is REGISTRY[n].crown and REGISTRY[n].crown))"
    )
    outs = set()
    for p in probes:
        env = {**os.environ, "PYTHONPATH": SRC, "PYTHONIOENCODING": "utf-8"}
        r = subprocess.run([sys.executable, "-c", p + tail], capture_output=True, text=True, encoding="utf-8", env=env)
        assert r.returncode == 0, (p, r.stderr[-800:])
        outs.add(r.stdout.strip())
    assert len(outs) == 1, outs
