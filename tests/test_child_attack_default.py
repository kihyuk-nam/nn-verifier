"""순서 7a — 하위 조각 공격 기본값(DECISIONS -56·-59 확정, H4-2): bab()·verify()·run_instance·CLI·presets 모두
상한 0.05 s · frac 0.02 · patience 1이고, 결과의 scope.child_attack과 payload.attack.child_budget에 그대로 기록된다."""

import inspect

from nn_verifier.bab.loop import bab, verify
from nn_verifier.io.vnncomp import presets_to_opts
from nn_verifier.run import build_parser, run_instance

EXPECT = {"child_attack_s": 0.05, "child_attack_frac": 0.02, "child_patience": 1}


def _defaults(fn):
    return {k: p.default for k, p in inspect.signature(fn).parameters.items() if k in EXPECT}


def test_child_attack_default(toy_paths):
    assert _defaults(bab) == EXPECT
    assert _defaults(verify) == EXPECT
    assert _defaults(run_instance) == EXPECT
    ns = build_parser().parse_args(["_onnx", "_vnnlib"])
    assert (ns.child_attack_s, ns.child_attack_frac, ns.child_patience) == (0.05, 0.02, 1)
    for cat in ("default", "yolo_2023", "acasxu_2023", "test", "toy"):
        o = presets_to_opts(cat)
        assert (o["child_attack_s"], o["child_attack_frac"], o["child_patience"]) == (0.05, 0.02, 1), cat
        assert o["samples"] == (5000 if cat == "yolo_2023" else 20000), cat  # H4-7
    res, cases, info = run_instance(toy_paths[0], toy_paths[1], attack="pgd", timeout=30, inter="ibp", abstraction="crown")
    assert res.scope["child_attack"] == {"max_s": 0.05, "frac": 0.02, "patience": 1}
    assert cases[0].payload["attack"]["child_budget"] == {"max_s": 0.05, "frac": 0.02, "patience": 1}
