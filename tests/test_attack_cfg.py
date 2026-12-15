"""HANDOFF-15 15-4 — AttackConfig·--attack-cfg(H15-1): 공격 옵션 6개를 한 문자열로, 종전 개별 옵션 유지, cfg 우선, 새 프리셋 항목.

보장하는 것: (1) parse_attack_cfg가 쉼표를 품은 값(step adam:0.25,0.99 · lattice 0.5,4,192)을 바르게 자르고 틀린 키·값·예약 키 값을 거부한다.
  (2) attack_cfg 생략과 기본값 전부를 적은 cfg의 run_instance 결과가 시간 키 외에 같고(판정·공격 통계·하한·stats·scope), scope.attack_cfg =
  기본 정규 문자열, scope.attack = "apgd". (3) cfg가 개별 옵션을 이긴다. (4) CLI·presets_to_opts·preset_key가 새 항목을 개별 키로 푼다.
보장하지 않는 것: 새 프리셋의 성능(측정은 EXPERIMENTS #15-2·#15-3) — 여기서는 키·값과 기본 경로 동일성만.
"""

from __future__ import annotations

import json

import pytest

from conftest import testbench_file as tb_file
from nn_verifier.attack.config import AttackConfig, parse_attack_cfg
from nn_verifier.run import build_parser, result_json, run_instance

DEFAULT_SPEC = "method=apgd,init=sample,step=apgd,ste=identity,lattice=none,loss=auto,fallback_on_zero_grad=false,stage1_frac=0"
ATTACK_KEYS = ("ste", "attack_step", "attack_init", "attack_lattice", "attack_stage1_frac")
# HANDOFF-16 -182 (1): default 프리셋 = 종전 + cand2(--attack-step mix:0.25,0.99 --local-search-frac 0.5 --local-search-dtype hybrid --local-search-stop stall:8).
# traffic_signs_recognition_2023은 H-15 측정값 고정(cand2 미적용) → 비교할 때 default에서 cand2 키를 뺀다.
CAND2 = ["--attack-step", "mix:0.25,0.99", "--local-search-frac", "0.5", "--local-search-dtype", "hybrid", "--local-search-stop", "stall:8"]
LS182 = ("local_search_frac", "local_search_dtype", "local_search_stop")


def _strip(o):
    """시간·메모리 키(…_s, …bytes…)를 재귀적으로 뺀 사본(test_attack_stage와 같은 규칙)."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (isinstance(k, str) and (k.endswith("_s") or "bytes" in k))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _json(onnx, vnnlib, **kw):
    combined, cases, info = run_instance(onnx, vnnlib, **kw)
    return json.loads(json.dumps(result_json(combined, cases, info))), cases


def test_parse_attack_cfg():
    assert parse_attack_cfg(None) == {} and parse_attack_cfg("") == {} and parse_attack_cfg("  ") == {}
    d = parse_attack_cfg("step=adam:0.25,0.99,lattice=0.5,ste=clip-ibp")
    assert d == {"step": "adam:0.25,0.99", "lattice": "0.5,4,192", "ste": "clip-ibp"}
    assert parse_attack_cfg("lattice=0.5,4,192,step=adam") == {"lattice": "0.5,4,192", "step": "adam:0.25,0.99"}
    assert parse_attack_cfg("ste=clip:5.0,stage1_frac=0.2,init=vertex,method=pgd") == {
        "ste": "clip:5",
        "stage1_frac": 0.2,
        "init": "vertex",
        "method": "pgd",
    }
    assert parse_attack_cfg("lattice=none,loss=auto,fallback_on_zero_grad=false") == {"lattice": None, "loss": "auto", "fallback_on_zero_grad": False}
    for bad in (
        "foo=1",
        "ste=clip-ibp,",
        "ste",
        "method=cw",
        "init=corner",
        "step=sgd",
        "step=adam:0.25",
        "ste=clip:-1",
        "lattice=1.5",
        "loss=gama",
        "fallback_on_zero_grad=true",
        "fallback_on_zero_grad=maybe",
        "stage1_frac=1.5",
        "ste=identity,ste=clip-ibp",
    ):
        with pytest.raises(ValueError):
            parse_attack_cfg(bad)
    with pytest.raises(ValueError, match="foo"):
        parse_attack_cfg("ste=clip-ibp,foo=1")
    # 정규 문자열: 왕복·차이만
    c = AttackConfig()
    assert c.spec == DEFAULT_SPEC and c.diff_spec == "" and c.is_default
    assert AttackConfig(**parse_attack_cfg(DEFAULT_SPEC)) == c
    c2 = AttackConfig.from_flags(cfg_spec="ste=clip-ibp,step=adam:0.25,0.99,lattice=0.5")
    assert c2.diff_spec == "step=adam:0.25,0.99,ste=clip-ibp,lattice=0.5,4,192" and not c2.is_default
    assert AttackConfig(**parse_attack_cfg(c2.spec)) == c2
    with pytest.raises(ValueError):
        AttackConfig.from_flags(stage1_frac=1.5)


def test_attack_cfg_default_identical(toy_paths, test_dir):
    """attack_cfg 생략 = 기본값 전부 명시 cfg: 결과 JSON(시간 키 제외)이 같다(판정·공격 통계·하한·stats·scope)."""
    sat = (tb_file(test_dir, "test_sat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    unsat = (tb_file(test_dir, "test_unsat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    explicit = "method=apgd,init=sample,step=apgd,ste=identity,lattice=none,stage1_frac=0"
    runs = [
        (toy_paths, dict(inter="ibp", timeout=30, local_search=True)),
        (sat, dict(timeout=20, local_search=True)),
        # test_unsat: 공격은 patience로, BaB는 max_domains로 끝남 — 시간과 무관한 결과(test_stage1_off_identical과 같은 설정)
        (unsat, dict(timeout=100, max_domains=30, local_search=True)),
    ]
    for (o, v), kw in runs:
        d0, c0 = _json(o, v, **kw)
        d1, c1 = _json(o, v, attack_cfg=explicit, **kw)
        for d in (d0, d1):
            assert d["scope"]["attack_cfg"] == DEFAULT_SPEC and d["scope"]["attack"] == "apgd"
            assert not {"attack_ste", "attack_step", "attack_init", "attack_lattice"} & set(d["scope"])
        assert c0[0].status == c1[0].status, kw
        a0, a1 = d0["cases"][0]["payload"].get("attack"), d1["cases"][0]["payload"].get("attack")
        assert _strip(a0) == _strip(a1), kw  # restarts·steps·U_best 등
        assert _strip(d0["cases"][0]["payload"].get("bound")) == _strip(d1["cases"][0]["payload"].get("bound")), kw
        assert _strip(d0["cases"][0]["payload"].get("stats")) == _strip(d1["cases"][0]["payload"].get("stats")), kw
        s0 = {k: v for k, v in d0["scope"].items() if k != "timeout_s"}
        s1 = {k: v for k, v in d1["scope"].items() if k != "timeout_s"}
        assert s0 == s1, kw
        assert _strip(d0) == _strip(d1), kw


def test_attack_cfg_precedence(toy_paths):
    c = AttackConfig.from_flags("apgd", "sample", "apgd", "clip:0.5", None, 0.0, "ste=clip-ibp")
    assert c.ste == "clip-ibp" and c.step == "apgd" and c.lattice is None
    c = AttackConfig.from_flags("apgd", "vertex", "adam", "identity", "0.5", 0.2, "init=sample,lattice=none")
    assert (c.init, c.step, c.lattice, c.stage1_frac) == ("sample", "adam:0.25,0.99", None, 0.2)
    assert AttackConfig.from_flags(None).method == "none" and AttackConfig.from_flags("none").method == "none"
    # run_instance: 종전 옵션 ste clip:0.5 + cfg ste=clip-ibp → 실효 clip-ibp; cfg lattice → scope.attack_lattice
    d, _ = _json(*toy_paths, inter="ibp", timeout=5, samples=200, ste="clip:0.5", attack_cfg="ste=clip-ibp,lattice=0.5")
    sc = d["scope"]
    assert sc["attack_ste"] == "clip-ibp" and sc["attack_lattice"] == "0.5,4,192"
    assert sc["attack_cfg"] == (
        "method=apgd,init=sample,step=apgd,ste=clip-ibp,lattice=0.5,4,192,loss=auto,fallback_on_zero_grad=false,stage1_frac=0"
    )
    d, _ = _json(*toy_paths, inter="ibp", timeout=5, samples=200, ste="clip:0.5")
    assert d["scope"]["attack_ste"] == "clip:0.5" and "attack_lattice" not in d["scope"]


def test_attack_cfg_cli_and_preset():
    from nn_verifier.io.vnncomp import PRESETS, preset_key, presets_to_opts

    ap = build_parser()
    assert ap.parse_args(["a", "b"]).attack_cfg is None
    ns = ap.parse_args(["a", "b", "--ste", "clip:0.5", "--attack-cfg", "ste=clip-ibp,step=adam:0.25,0.99,lattice=0.5"])
    assert ns.attack_cfg == "ste=clip-ibp,step=adam:0.25,0.99,lattice=0.5" and ns.ste == "clip:0.5"
    with pytest.raises(SystemExit):
        ap.parse_args(["a", "b", "--attack-cfg", "loss=gama"])
    o = presets_to_opts("traffic_signs_recognition_2023")
    assert (o["ste"], o["attack_step"], o["attack_lattice"]) == ("clip-ibp", "adam:0.25,0.99", "0.5,4,192")
    assert "attack_cfg" not in o and "attack_init" not in o and "attack_stage1_frac" not in o and o["attack"] == "apgd"
    base = presets_to_opts("default")
    assert base["attack_step"] == "mix:0.25,0.99" and not any(
        k in base for k in ("ste", "attack_init", "attack_lattice", "attack_stage1_frac", "attack_cfg")
    )
    base_pre182 = {k: v for k, v in base.items() if k not in (*ATTACK_KEYS, *LS182)}
    assert {k: v for k, v in o.items() if k not in (*ATTACK_KEYS, *LS182)} == base_pre182  # 나머지는 default(-182 이전)와 같다
    presets = json.loads(PRESETS.read_text(encoding="utf-8"))
    # DECISIONS -244 (사람 승인 2026-12-07): 모든 항목 끝에 --ort-search rejected — 확인한 뒤 떼고 종전 구조 단언을 그대로 본다
    ORT = ["--ort-search", "rejected"]
    assert all(v[-2:] == ORT for k, v in presets.items() if not k.startswith("_"))
    presets = {k: (v[:-2] if not k.startswith("_") else v) for k, v in presets.items()}
    assert preset_key("traffic_signs_recognition_2023", presets) == "traffic_signs_recognition_2023"
    assert preset_key("traffic_signs_recognition_2023", presets, "cuda") == "traffic_signs_recognition_2023"
    tsr = presets["traffic_signs_recognition_2023"]
    assert presets["default"][-len(CAND2) :] == CAND2  # -182 (1)
    assert tsr == presets["default"][: -len(CAND2)] + ["--attack-cfg", "ste=clip-ibp,step=adam:0.25,0.99,lattice=0.5"]
    # 개별 옵션으로 쓴 것과 같은 dict(cfg를 풀어 같은 키; default의 cand2 국소 탐색 키는 traffic_signs에 없음)
    assert {k: v for k, v in o.items() if k not in LS182} == {
        k: v
        for k, v in presets_to_opts("default", extra_args=["--ste", "clip-ibp", "--attack-step", "adam:0.25,0.99", "--attack-lattice", "0.5"]).items()
        if k not in LS182
    }
