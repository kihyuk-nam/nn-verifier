"""순서 9-C F5 — 대회 모드 반례 margin δ(--sat-margin, 리포트 §3.6, HANDOFF-08 H8-5).

보장하는 것: (1) test_sat에서 δ = 0이면 falsified, δ = 2|m|(절대)이면 기준 반례보다 깊거나 같은 얕은 반례(m 최소점; 같은 term, m ≤ m₀,
  m > −δ_eff — 탐색이 계속되므로 플랫폼 탐색량에 따라 δ = 0 반례와 다른 점일 수 있다, DECISIONS -106)가 기록되고 탐색이 계속된 뒤 unknown
  shallow_counterexample(out.txt 첫 줄 unknown), δ = |m|/2면 같은 반례로 falsified(첫 반례에서 멈추므로 결정적); 얕은 반례가 없는 toy(unsat)는 δ = 1에서도 verified.
  (2) δ = 0은 result.json 어디에도 sat_margin·shallow_counterexample 키가 없고 δ 인자 없이 돌린 결과와 시간 키 외에 같다.
  (3) 어떤 프리셋 항목에도 sat_margin 키가 없음(-255로 -251의 adaptive_cruise 전용 항목 삭제; 종전 *_vnncomp 4개 1e-4·scaled(-99)는 -251로 끔) — CONFIG 열 불변.
  (4) _accept_cex: margin None·0은 recheck와 같은 반환, scaled 공식 δ_eff = δ·(1 + ‖y‖∞), 얕은 점 기록(m 최소점).
보장하지 않는 것: δ 값의 타당성(측정 scripts/tools/sat_margin_table.py, EXPERIMENTS #F5) · 시간 수치."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from conftest import testbench_file as tb_file, testbench_problem as tb_problem
from nn_verifier.run import result_json, run_instance


def _strip(o):
    """시간·메모리 키(…_s, …bytes…)를 재귀적으로 뺀 사본(test_attack_first와 같은 규칙)."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (k.endswith("_s") or "bytes" in k)}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _keys(o) -> set:
    """중첩 dict의 모든 키."""
    if isinstance(o, dict):
        return set(o) | set().union(*(_keys(v) for v in o.values()))
    if isinstance(o, list):
        return set().union(*(_keys(v) for v in o)) if o else set()
    return set()


def _json(combined, cases, info) -> dict:
    return json.loads(json.dumps(result_json(combined, cases, info)))


@pytest.fixture(scope="module")
def sat_paths(test_dir):
    return tb_file(test_dir, "test_sat.onnx"), tb_file(test_dir, "test_prop.vnnlib")


@pytest.fixture(scope="module")
def sat_cex(sat_paths, test_dir):
    """δ = 0 기준 실행: (반례 dict, 그 y에서의 m, Problem)."""
    combined, cases, _ = run_instance(*sat_paths, attack="apgd", timeout=20)
    assert combined.status.value == "falsified"
    cx = cases[0].payload["counterexample"]
    p = tb_problem(test_dir, "test_sat")
    m = float(p.objectives[cx["term"]].value(np.array([float(v) for v in cx["y"]])))
    assert m <= 0
    return cx, m, p


def test_sat_margin(sat_paths, sat_cex, toy_paths, tmp_path):
    cx, m, _ = sat_cex
    # δ = 2|m|(절대): 같은 점이 얕은 반례 → 탐색 계속(뿌리 하한·조각) → unknown shallow_counterexample
    out = tmp_path / "out.txt"
    combined, cases, info = run_instance(*sat_paths, attack="apgd", timeout=20, sat_margin=2 * abs(m), vnncomp_out=out)
    d = _json(combined, cases, info)
    assert d["status"] == "unknown" and d["reason"] == "shallow_counterexample", (d["status"], d["reason"])
    pl = d["cases"][0]["payload"]
    assert "counterexample" not in pl
    sc = pl["shallow_counterexample"]
    # 얕은 반례는 탐색이 계속되는 동안의 m 최소점이라 플랫폼 탐색량에 따라 δ = 0 반례와 다른(더 깊은) 점일 수 있다(DECISIONS -106):
    # 같은 term · m ≤ m₀(기준 반례보다 깊거나 같음) · m > −δ_eff(여전히 얕음) · δ_eff = 2|m₀|
    assert sc["term"] == cx["term"] and sc["m"] <= m + 1e-12 and sc["m"] > -sc["delta_eff"] and sc["delta_eff"] == 2 * abs(m)
    sm = pl["stats"]["sat_margin"]
    assert sm["shallow"] >= 1 and sm["delta"] == 2 * abs(m) and sm["scaled"] is False and sm["min_m"] == pytest.approx(sc["m"])
    assert sm["replaced"]["status"] in ("timeout", "unknown", "verified")
    assert "L_root" in pl["bound"] and pl["stats"]["domains"] > 1  # 공격 뒤에도 하한·분할로 탐색이 계속됐다
    assert d["scope"]["sat_margin"] == {"delta": 2 * abs(m), "scaled": False}
    assert out.read_text(encoding="utf-8") == "unknown\n"
    # 종전 순서(attack_first=False — bab가 기록 객체를 만들고 root_falsify에 넘기는 경로)도 같은 판정·같은 얕은 점
    combined, cases, info = run_instance(*sat_paths, attack="apgd", timeout=5, sat_margin=2 * abs(m), attack_first=False)
    d = _json(combined, cases, info)
    sc2 = d["cases"][0]["payload"]["shallow_counterexample"]  # 같은 규칙(-106): term 동일 · m ≤ m₀ · m > −δ_eff
    assert d["reason"] == "shallow_counterexample" and sc2["term"] == cx["term"] and sc2["m"] <= m + 1e-12 and sc2["m"] > -sc2["delta_eff"]
    # δ = |m|/2: 같은 반례로 falsified(얕지 않음)
    combined, cases, info = run_instance(*sat_paths, attack="apgd", timeout=20, sat_margin=abs(m) / 2)
    d = _json(combined, cases, info)
    assert d["status"] == "falsified", d["reason"]
    pl = d["cases"][0]["payload"]
    assert pl["counterexample"]["x"] == cx["x"] and pl["counterexample"]["term"] == cx["term"]
    assert "shallow_counterexample" not in pl and pl["stats"]["sat_margin"]["shallow"] == 0
    # toy(unsat, 반례 없음): δ = 1이어도 판정 불변
    combined, cases, info = run_instance(toy_paths[0], toy_paths[1], attack="pgd", inter="ibp", timeout=30, sat_margin=1.0)
    d = _json(combined, cases, info)
    assert d["status"] == "verified" and d["cases"][0]["reason"] == "bab_exhausted"
    pl = d["cases"][0]["payload"]
    assert pl["stats"]["sat_margin"]["shallow"] == 0 and "shallow_counterexample" not in pl


def test_sat_margin_default_identical(sat_paths, toy_paths):
    """δ = 0(명시)과 δ 인자 없음이 시간 키 외에 같고, sat_margin·shallow_counterexample 키가 어디에도 없다(공격 성공·BaB 증명 두 경로)."""
    runs = [(sat_paths, dict(attack="apgd", timeout=20)), (toy_paths, dict(attack="pgd", inter="ibp", timeout=30, local_search=True))]
    for paths, kw in runs:
        outs = []
        for extra in ({}, {"sat_margin": 0.0, "sat_margin_scaled": False}, {"sat_margin": 0.0, "sat_margin_scaled": True}):
            d = _json(*run_instance(paths[0], paths[1], **kw, **extra))
            assert not ({"sat_margin", "shallow_counterexample"} & _keys(d)), extra
            outs.append(_strip({"status": d["status"], "reason": d["reason"], "case": d["cases"][0], "scope": d["scope"]}))
        assert outs[0] == outs[1] == outs[2]


def test_sat_margin_presets():
    from nn_verifier.io.vnncomp import presets_to_opts

    for cat in ("default", "acasxu_2023", "yolo_2023", "test"):
        base, comp = presets_to_opts(cat), presets_to_opts(f"{cat}_vnncomp")
        assert "sat_margin" not in base and "sat_margin_scaled" not in base, cat
        # DECISIONS -251(사람 결정 2026-12-07 (라)): *_vnncomp 4개는 출력 여유(sat_margin)를 끈다(종전 F5 -99 = 1e-4·scaled)
        assert "sat_margin" not in comp and "sat_margin_scaled" not in comp, cat
        # DECISIONS -231(사람 승인 2026-12-03): 대회 프리셋은 반례 입력 허용오차 0 + 2.0 엄격 부등식 재검사도 켠다
        assert comp["cex_input"] == "strict" and comp["v2_strict_recheck"] is True, cat
        assert "cex_input" not in base and "v2_strict_recheck" not in base, cat
        rest = {k: v for k, v in comp.items() if k not in ("cex_input", "v2_strict_recheck")}
        assert rest == base, cat  # 나머지 옵션은 기본 프리셋 그대로
    # -255(사람 결정 2026-12-08): -251의 adaptive_cruise 전용 항목 삭제 — 어떤 프리셋 항목에도 출력 여유가 없음
    presets = json.loads((Path(__file__).resolve().parents[1] / "scripts" / "presets.json").read_text(encoding="utf-8"))
    assert "adaptive_cruise_control_non_linear_2026_vnncomp" not in presets
    for name in presets:
        if not name.startswith("_"):
            assert "sat_margin" not in presets_to_opts(name) and "sat_margin_scaled" not in presets_to_opts(name), name
    assert "sat_margin" not in presets_to_opts("adaptive_cruise_control_non_linear_2026")  # 기본 이름(= default 후퇴)은 여유 없음
    assert "sat_margin" not in presets_to_opts("toy")


def test_accept_cex(sat_cex):
    from nn_verifier.bab.loop import _accept_cex, _new_margin_stats
    from nn_verifier.result import recheck

    cx, m, p = sat_cex
    x = np.array([float(v) for v in cx["x"]])
    ok0, k0, y0 = recheck(p, x)
    assert ok0
    # margin None·0·delta 0 dict → recheck와 같은 반환, m None, shallow False
    for mg in (None, 0, 0.0, _new_margin_stats(0.0), _new_margin_stats(0.0, True)):
        ok, k, y, mm, sh = _accept_cex(p, x, mg)
        assert (ok, k, mm, sh) == (ok0, k0, None, False)
        np.testing.assert_array_equal(y, y0)
    xc = p.input_set.center  # recheck가 거부하는 점(중심이 반례가 아닐 때)
    okc, kc, yc = recheck(p, xc)
    if not okc:
        assert _accept_cex(p, xc, None)[:2] == (False, None)
        r = _accept_cex(p, xc, _new_margin_stats(1.0, True))
        assert (r[0], r[1], r[3], r[4]) == (False, None, None, False)  # recheck 실패는 얕은 반례가 아니다
    # 절대 δ = |m|/1.01 → 통과; scaled면 δ_eff = δ·(1 + ‖y‖∞) > |m| → 얕은 반례
    yinf = float(np.max(np.abs(y0)))
    d = abs(m) / 1.01
    assert d * (1 + yinf) > abs(m)
    ok, k, _, mm, sh = _accept_cex(p, x, d)
    assert ok and not sh and k == k0 and mm == pytest.approx(m)
    ms = _new_margin_stats(d, scaled=False)
    assert _accept_cex(p, x, ms)[0] and ms["shallow"] == 0 and ms["point"] is None
    ms = _new_margin_stats(d, scaled=True)
    ok, k, _, mm, sh = _accept_cex(p, x, ms)
    assert not ok and sh and k == k0 and mm == pytest.approx(m)
    assert ms["shallow"] == 1 and ms["min_m"] == pytest.approx(m)
    assert ms["point"]["x"] == cx["x"] and ms["point"]["term"] == k0
    assert ms["point"]["delta_eff"] == pytest.approx(d * (1 + yinf), rel=1e-12)
    # 더 깊은 점은 아니므로 두 번째 기록은 횟수만 늘린다
    _accept_cex(p, x, ms)
    assert ms["shallow"] == 2 and ms["min_m"] == pytest.approx(m)
    with pytest.raises(ValueError):
        _new_margin_stats(-1e-4)
