"""HANDOFF-17 17-3 R3 — VerifyOptions: the option object between run.py / presets.json and bab.verify().

test_options_roundtrip: from_kwargs(**flat) → flat() is the identity on every run_instance option, defaults included.
test_options_keys_match_run_instance: FLAT_KEYS == the keyword parameters of run.run_instance (minus I/O and `options`);
  to_verify_kwargs() keys == the keyword parameters of bab.verify (minus the positional objects, init_tree, store, split_stats, options).
test_presets_unchanged: presets_to_opts(every preset) equals the pre-R3 snapshot tests/data/presets_opts_pre_R3.json (G3).
test_options_vs_kwargs_same_result: run_instance(toy, **flat) and run_instance(toy, options=VerifyOptions.from_kwargs(**flat))
  give the same status, L and scope (same code path; the second is the R3 boundary).
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path

from nn_verifier.bab.loop import verify
from nn_verifier.options import FLAT_KEYS, VerifyOptions
from nn_verifier.run import run_instance

ROOT = Path(__file__).resolve().parents[1]


def test_options_roundtrip():
    o = VerifyOptions.from_kwargs()
    assert o.flat() == VerifyOptions.from_kwargs(**o.flat()).flat()
    o2 = VerifyOptions.from_kwargs(
        abstraction="ibp", local_search=True, local_search_starts=3, attack_step="adam:0.25,0.99", attack_cfg="ste=clip-ibp", timeout=7.5, batch_k=4
    )
    f = o2.flat()
    assert f["abstraction"] == "ibp" and f["local_search"] is True and f["local_search_starts"] == 3 and f["timeout"] == 7.5 and f["batch_k"] == 4
    assert o2.attack.ste == "clip-ibp" and o2.attack.step == "adam:0.25,0.99" and f["attack_cfg"] == "ste=clip-ibp"
    assert VerifyOptions.from_kwargs(**f) == o2
    assert o2.to_verify_kwargs()["local_search_opts"] == {"dtype": "float32", "stop": "time", "starts": 3}


def test_options_keys_match_run_instance():
    ri = [p.name for p in inspect.signature(run_instance).parameters.values() if p.kind is p.KEYWORD_ONLY]
    assert set(ri) - {"prepare_only", "json_path", "vnncomp_out", "options"} == set(FLAT_KEYS)
    vk = [p.name for p in inspect.signature(verify).parameters.values()]
    positional = {"problem", "search", "split", "abstraction", "leaf", "attack", "budget", "init_tree", "store", "split_stats", "options"}
    assert set(vk) - positional == set(VerifyOptions.from_kwargs().to_verify_kwargs())


def test_presets_unchanged():
    from nn_verifier.io.vnncomp import presets_to_opts

    snap = json.loads((ROOT / "tests" / "data" / "presets_opts_pre_R3.json").read_text(encoding="utf-8"))
    presets = json.loads((ROOT / "scripts" / "presets.json").read_text(encoding="utf-8"))
    # entries added after the snapshot: challenging@cuda (DECISIONS -193, values checked in test_presets_device) ·
    # isomorphic_acasxu_2026 = default + --input-axis sum (DECISIONS -208, values checked in test_input_axis_option_defaults)
    # (adaptive_cruise_control_non_linear_2026_vnncomp, added by DECISIONS -251, was removed again by DECISIONS -255)
    added = {"challenging_certified_training_2026@cuda", "isomorphic_acasxu_2026"}
    assert "adaptive_cruise_control_non_linear_2026_vnncomp" not in presets  # -255
    assert set(snap) == {k for k in presets if not k.startswith("_")} - added  # no pre-R3 entry removed, no unlisted entry added
    # value changes approved after the snapshot — listed key by key so that any other drift still fails (DECISIONS -202, human approval 2026-11-16)
    # acasxu_2023 input_axis: DECISIONS -205 (conditional human approval 2026-11-17; condition met in EXPERIMENTS #19-G5 — coefg arm lost 0 verdicts)
    changed = {
        "metaroom_2023@cuda": {"inter_alpha_iters": 5, "inter_alpha_layers": [0, 1, 2]},
        "acasxu_2023": {"input_axis": "coefg"},
        "acasxu_2023_vnncomp": {"input_axis": "coefg"},  # DECISIONS -208 (1): twin follows the base entry
    }
    # DECISIONS -231 (human approval 2026-12-03): the four competition entries *_vnncomp also turn on
    # counterexample input tolerance 0 and the VNN-LIB 2.0 strict-inequality recheck; no other entry changes
    strict = {"cex_input": "strict", "v2_strict_recheck": True}
    for k in ("default_vnncomp", "acasxu_2023_vnncomp", "yolo_2023_vnncomp", "test_vnncomp"):
        changed[k] = {**changed.get(k, {}), **strict}
    # DECISIONS -244 (human approval 2026-12-07): every entry turns on the onnxruntime candidate search before verified in
    # mode "rejected" (N and time share = code defaults 1000 · 0.05; code default mode stays "off")
    ort = {"ort_search": "rejected", "ort_search_n": 1000, "ort_search_frac": 0.05}
    # DECISIONS -251 (human decision 2026-12-07, option (d)): the four *_vnncomp entries drop the output margin
    # (--sat-margin 1e-4 --sat-margin-scaled); DECISIONS -255 (human decision 2026-12-08) removed the adaptive_cruise entry
    # that kept it, so no preset entry carries the margin any more
    no_margin = {"default_vnncomp", "acasxu_2023_vnncomp", "yolo_2023_vnncomp", "test_vnncomp"}
    for k in presets:
        if k.startswith("_"):
            continue
        d = {a: (sorted(v) if isinstance(v, (set, frozenset)) else v) for a, v in presets_to_opts(k).items()}
        if k not in added:
            exp = {**snap[k], **changed.get(k, {}), **ort}
            if k in no_margin:
                assert exp.pop("sat_margin") == 1e-4 and exp.pop("sat_margin_scaled") is True, k  # snapshot had the margin
            assert d == exp, k
        assert "sat_margin" not in d and "sat_margin_scaled" not in d, k  # -255: no entry has the output margin
        o = VerifyOptions.from_kwargs(**presets_to_opts(k))  # every preset dict is a valid option set
        assert o.ort_search.mode == "rejected" and d["ort_search"] == "rejected", k  # -244: every entry, added ones included


def test_options_vs_kwargs_same_result(toy_paths):
    flat = dict(attack="pgd", timeout=20, inter="ibp", samples=100)
    r1, c1, _ = run_instance(toy_paths[0], toy_paths[1], **flat)
    r2, c2, _ = run_instance(toy_paths[0], toy_paths[1], options=VerifyOptions.from_kwargs(**flat))
    drop = {"timeout_s"}  # timeout − prepare time: differs run to run by milliseconds
    assert r1.status is r2.status and {k: v for k, v in r1.scope.items() if k not in drop} == {k: v for k, v in r2.scope.items() if k not in drop}
    assert [c.payload.get("bound", {}).get("L_root") for c in c1] == [c.payload.get("bound", {}).get("L_root") for c in c2]
