"""순서 13-2 — attack 2단계(HANDOFF-13 §2.2): AttackState로 이어 달리기(resume)와 뿌리 공격 1단계 → 뿌리 하한 → 2단계.

보장하는 것: (1) attack_stage1_frac 기본값과 명시 0.0의 결과 JSON이 시간 키 외에 같고 attack 통계에 단계 키가 없다(종전 경로).
  (2) Apgd·Pgd·Fgsm에서 max_steps로 끊고 state로 이은 실행이 끊지 않은 한 번의 실행과 같은 최선점·U·누적 스텝·재시작 수·종료 사유
  (toy·ACAS 뿌리 상자, 시간 예산 모드와 고정 재시작 모드; APGD 체크포인트에 걸친 k·재시작 경계의 k 포함). 표본 단계는 끊을 수 없으므로
  k는 늘 경사 단계 안이다(표본은 첫 leg에서 끝난다). (3) 뿌리 하한이 증명하는 인스턴스(test_nano·test_tiny·test_small)에서 frac 0.2면
  공격 run 호출 1회(1단계)·VERIFIED root_bound·skipped_stage2·국소 탐색 없음; 하한이 증명하지 못하는 test_unsat에서는 2단계가 1단계
  state를 이어받아 호출 2회; test_sat 반례는 frac 0과 같은 점; 1단계가 놓친 반례를 2단계가 찾으면 FALSIFIED "attack"에 뿌리 L이 남는다.
보장하지 않는 것: 마감(벽시계)으로 끊긴 실행 + resume의 동일성(끊긴 시점이 실행마다 다르다); 큰 인스턴스에서의 시간 이득(측정은 13-3)."""

from __future__ import annotations

import hashlib
import json

import numpy as np
import pytest

import nn_verifier.attack.apgd as apgd_mod
import nn_verifier.attack.fgsm as fgsm_mod
import nn_verifier.attack.pgd as pgd_mod
from conftest import acas_problem, testbench_file as tb_file
from nn_verifier.attack import Apgd, AttackState, Fgsm, Pgd
from nn_verifier.attack.apgd import checkpoints
from nn_verifier.result import recheck
from nn_verifier.run import result_json, run_instance


def _strip(o):
    """시간·메모리 키(…_s, …bytes…)를 재귀적으로 뺀 사본(test_attack_first와 같은 규칙)."""
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if not (isinstance(k, str) and (k.endswith("_s") or "bytes" in k))}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _json(onnx, vnnlib, **kw):
    combined, cases, info = run_instance(onnx, vnnlib, **kw)
    d = json.loads(json.dumps(result_json(combined, cases, info)))
    return d, cases


STAGE_KEYS = ("stage1_s", "stage1_hit", "stage1_stop", "skipped_stage2")


def test_stage1_off_identical(toy_paths, test_dir):
    """frac 기본 = 명시 0.0: 결과(시간 키 제외) 동일, scope.attack_stage1_frac = 0.0, attack 통계에 단계 키 없음, 반례 x 동일."""
    sat = (tb_file(test_dir, "test_sat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    unsat = (tb_file(test_dir, "test_unsat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    runs = [
        (toy_paths, dict(attack="pgd", inter="ibp", timeout=30, local_search=True)),
        (toy_paths, dict(attack="apgd", inter="ibp", timeout=30, local_search=True)),
        (sat, dict(attack="apgd", timeout=20, local_search=True)),
        (sat, dict(attack="pgd", timeout=20, local_search=True, attack_first=False)),
        # test_unsat: 공격은 patience로(예산 10 s ≫ 실측 ≈ 2.5 s), BaB는 max_domains로 끝나게 — 시간과 무관한 결과
        (unsat, dict(attack="apgd", timeout=100, max_domains=30, local_search=True)),
    ]
    for (o, v), kw in runs:
        d0, c0 = _json(o, v, **kw)
        d1, c1 = _json(o, v, attack_stage1_frac=0.0, **kw)
        for d in (d0, d1):
            assert d["scope"]["attack_stage1_frac"] == 0.0
            att = d["cases"][0]["payload"].get("attack") or {}
            assert not any(k in att for k in STAGE_KEYS), (kw, sorted(att))
        assert _strip(d0) == _strip(d1), kw
        if c0[0].status.value == "falsified":
            np.testing.assert_array_equal(
                np.asarray(d0["cases"][0]["payload"]["counterexample"]["x"]), np.asarray(d1["cases"][0]["payload"]["counterexample"]["x"])
            )
    # test_unsat 공격이 정말 patience로 끝났는지(위 비교가 시간에 기대지 않음을 확인)
    att = d0["cases"][0]["payload"]["attack"]
    assert att["stops"] == {"patience": 1}, att["stops"]


def _chained(make, problem, k: int, time_s, patience):
    """max_steps=k로 끊어 terminal까지 잇는다. 반환 (마지막 후보, state, leg 수, 마지막 last_stats)."""
    a = make()
    cand, st = a.run(problem, time_s=time_s, patience=patience, max_steps=k)
    legs = 1
    while not st.terminal:
        assert st.stop == "max_steps", st.stop
        cand, st2 = a.run(problem, time_s=time_s, patience=patience, state=st, max_steps=k)
        assert st2 is st
        legs += 1
        assert legs < 10000
    return cand, st, legs, dict(a.last_stats)


def _same(ref, got, what):
    (c0, s0, ls0), (c1, s1, ls1) = ref, got
    assert (c0 is None) == (c1 is None), what
    np.testing.assert_array_equal(s0.best.x, s1.best.x, err_msg=what)
    assert s0.best.U == s1.best.U and s0.best.term == s1.best.term, what
    for key in ("steps", "restarts", "stop", "samples", "U_best"):
        assert ls0.get(key) == ls1.get(key), (what, key, ls0.get(key), ls1.get(key))
    assert s0.steps == s1.steps and s0.n_restarts == s1.n_restarts, what


def _grad_log(monkeypatch) -> list:
    """세 공격 모듈의 grad_of 입력 x를 차례로 해시해 기록 — 반복 궤적 전체(시작점·매 스텝·APGD 체크포인트 복귀점)의 지문."""
    log = []
    for mod in (apgd_mod, pgd_mod, fgsm_mod):
        real = mod.grad_of

        def wrapped(problem, x, _real=real):
            log.append(hashlib.sha1(x.detach().cpu().numpy().tobytes()).hexdigest())
            return _real(problem, x)

        monkeypatch.setattr(mod, "grad_of", wrapped)
    return log


@pytest.mark.parametrize("cls", [Apgd, Pgd, Fgsm])
def test_attack_resume_equivalent(cls, toy_problem, acas_dir, monkeypatch):
    """같은 seed: "k스텝 + resume(…)" = "한 번에". 시간 예산은 커서 마감이 걸리지 않고, patience(또는 found)로 결정적으로 끝난다.
    최선점·U·누적 스텝·재시작 수·종료 사유에 더해 **grad_of 입력 궤적 전체**가 같아야 한다(끊긴 곳 앞뒤의 반복이 한 번에 돈 것과 같다).
    k: 1·7·37·APGD 첫 체크포인트(22)·재시작 경계(100)·둘째 재시작 안의 체크포인트(100 + 41) — 체인으로 끝까지 이으므로 k의 배수
    지점마다 끊긴다. 고정 재시작 모드(time_s=None)도 같은 규칙. 표본 단계는 끊을 수 없다(설계 — 표본은 첫 leg에서 끝나고 k는 그 뒤
    경사 스텝만 센다). 문제: toy(반례 없음 → patience)·ACAS 1_1 prop 2(반례 없음)·ACAS 2_1 prop 2(표본 없이 경사로 반례 → found)."""
    cps = checkpoints(100)
    ks = [1, 7, 37, cps[0], 100, 100 + cps[1]]
    problems = [
        ("toy", toy_problem, 2000),
        ("acas_1_1_p2", acas_problem(acas_dir, "1_1", 2), 2000),
        ("acas_2_1_p2", acas_problem(acas_dir, "2_1", 2), 0),
    ]
    log = _grad_log(monkeypatch)
    for pname, p, samples in problems:
        make = lambda: cls(seed=7, samples=samples)  # noqa: E731 — 같은 seed·같은 설정의 새 객체
        for time_s, patience in ((1e4, 4), (None, 20)):
            a = make()
            log.clear()
            cand, st = a.run(p, time_s=time_s, patience=patience)
            ref, ref_log = (cand, st, dict(a.last_stats)), list(log)
            assert st.terminal and st.batch is None and st.stop in ("patience", "found", "found_sample", "fixed"), st.stop
            for k in ks:
                log.clear()
                c1, s1, legs, ls1 = _chained(make, p, k, time_s, patience)
                what = f"{cls.name} {pname} time_s={time_s} k={k}"
                _same(ref, (c1, s1, ls1), what)
                assert log == ref_log, (what, len(log), len(ref_log))
                if st.steps > k:
                    assert legs >= 2, (what, legs)  # 실제로 끊겼다가 이어졌다
            print(
                f"\n{cls.name} {pname} time_s={time_s}: stop {st.stop}, steps {st.steps}, restarts {st.n_restarts}, "
                f"U {st.best.U:.5f}, grad calls {len(ref_log)}"
            )


@pytest.mark.parametrize("cls", [Apgd, Pgd])
def test_attack_resume_deadline_batch(cls, acas_dir, monkeypatch):
    """마감으로 끊긴 재시작의 이어 달리기(결정적 판): deadline=0.0(이미 지남)으로 _run_batch를 부르면 매 호출이 한 스텝 뒤 끊긴다
    (APGD는 그 스텝의 체크포인트 처리를 미루고 cp_done False) — state로 끝까지 이은 결과·grad_of 궤적이 deadline 없는 한 번과 같다."""
    import torch
    from nn_verifier.attack.base import _box_t

    p = acas_problem(acas_dir, "1_1", 2)
    lo, hi = _box_t(p.input_set)
    x0 = ((lo + hi) / 2)[None]
    log = _grad_log(monkeypatch)
    a = cls(seed=0, samples=0)
    gen = torch.Generator().manual_seed(0)
    xb0, Ub0, tb0, bs = a._run_batch(p, x0.clone(), lo, hi, gen, None)
    assert bs is None and a.last_stats["steps"] == a.steps
    ref_log = list(log)
    log.clear()
    xb, Ub, tb, bs = a._run_batch(p, x0.clone(), lo, hi, gen, 0.0)
    calls, total = 1, a.last_stats["steps"]
    deferred = 0
    while bs is not None:
        assert bs["reason"] == "time" and a.last_stats["steps"] == 1
        if cls is Apgd:
            assert bs["cp_done"] is False
            deferred += int(bs["k"] in checkpoints(a.steps))
        xb, Ub, tb, bs = a._run_batch(p, None, lo, hi, gen, 0.0, state=bs)
        calls += 1
        total += a.last_stats["steps"]
    assert total == a.steps and calls == a.steps
    if cls is Apgd:
        assert deferred == len([c for c in checkpoints(a.steps) if c < a.steps])
    assert log == ref_log
    assert torch.equal(xb, xb0) and torch.equal(Ub, Ub0) and torch.equal(tb, tb0)


def test_stage1_cli_preset(tmp_path):
    """CLI --attack-stage1-frac → presets_to_opts 키 attack_stage1_frac(> 0일 때만); 저장소 프리셋에는 아직 없다(CONFIG 열 불변)."""
    from nn_verifier.io.vnncomp import presets_to_opts
    from nn_verifier.run import build_parser

    assert build_parser().parse_args(["a", "b"]).attack_stage1_frac == 0.0
    pp = tmp_path / "presets.json"
    pp.write_text(json.dumps({"default": [], "s1": ["--attack-stage1-frac", "0.2"]}), encoding="utf-8")
    assert presets_to_opts("s1", pp)["attack_stage1_frac"] == 0.2
    assert "attack_stage1_frac" not in presets_to_opts("default", pp)
    real = json.loads((__import__("pathlib").Path(__file__).parents[1] / "scripts/presets.json").read_text(encoding="utf-8"))
    for cat in real:  # -146(13-6): @cuda 4항목만 0.2(+ opt_dtype float32), CPU 항목은 키 없음(CONFIG 열 불변)
        if not cat.startswith("_"):
            o = presets_to_opts(cat.split("@")[0], device=(cat.split("@") + [None])[1])
            if cat.endswith("@cuda"):
                assert o["attack_stage1_frac"] == 0.2 and o["opt_dtype"] == "float32", cat
            elif cat == "cgan2026_s1":  # H-14 14-2 ⑦: CPU 비교 짝(default + stage1 0.2; opt_dtype 없음)
                assert o["attack_stage1_frac"] == 0.2 and "opt_dtype" not in o, cat
            else:
                assert "attack_stage1_frac" not in o and "opt_dtype" not in o, cat


def test_attack_state_api(toy_problem):
    """반환 꼴·mode 검사·terminal resume·max_steps 하한."""
    a = Apgd(seed=1, samples=100)
    cand, st = a.run(toy_problem, time_s=1e4, patience=2, max_steps=5)
    assert isinstance(st, AttackState) and st.mode == "time" and not st.terminal and st.batch is not None
    assert st.batch["k"] == 5 and st.batch["reason"] == "max_steps" and a.last_stats["steps"] == 5
    with pytest.raises(ValueError):
        a.run(toy_problem, time_s=None, state=st)  # mode가 다른 resume
    with pytest.raises(ValueError):
        a.run(toy_problem, time_s=1.0, max_steps=0)
    cand, st = a.run(toy_problem, time_s=1e4, patience=2, state=st)
    assert st.terminal and st.stop == "patience"
    n = st.steps
    cand2, st2 = a.run(toy_problem, time_s=1e4, patience=2, state=st)  # terminal: 아무것도 하지 않음
    assert st2 is st and st.steps == n and cand2 is cand


def _count_runs(monkeypatch, cls):
    calls = []
    real = cls.run

    def wrapped(self, *a, **k):
        calls.append(k.get("state"))
        return real(self, *a, **k)

    monkeypatch.setattr(cls, "run", wrapped)
    return calls


@pytest.mark.parametrize("attack_first", [True, False])
def test_stage1_root_verified_skips_attack(test_dir, monkeypatch, attack_first):
    """뿌리 하한이 증명하는 인스턴스(test_nano·test_tiny·test_small — test_unsat은 뿌리 L < 0이라 해당 없음): frac 0.2면 공격 run 1회
    (1단계)·VERIFIED root_bound·skipped_stage2 True·국소 탐색 통계 없음. test_unsat(L ≤ 0)은 2단계가 1단계 state로 이어 run 2회.
    test_sat 반례는 frac 0과 같은 점."""
    calls = _count_runs(monkeypatch, Apgd)
    for name in ("test_nano", "test_tiny", "test_small"):
        calls.clear()
        d, cases = _json(
            tb_file(test_dir, f"{name}.onnx"),
            tb_file(test_dir, f"{name}.vnnlib"),
            attack="apgd",
            timeout=20,
            local_search=True,
            attack_stage1_frac=0.2,
            attack_first=attack_first,
        )
        c = d["cases"][0]
        st = c["payload"]["stats"]
        assert d["status"] == "verified" and c["reason"] == "root_bound", (name, c["reason"])
        assert len(calls) == 1 and calls[0] is None, (name, len(calls))
        att = c["payload"]["attack"]
        assert att["skipped_stage2"] is True and att["stage1_hit"] is False and att["runs"] == 1, att
        assert "local_search" not in st, name
        assert d["scope"]["attack_stage1_frac"] == 0.2
    # test_unsat: 뿌리 L ≤ 0 → 2단계(같은 state 객체로 resume)
    calls.clear()
    d, cases = _json(
        tb_file(test_dir, "test_unsat.onnx"),
        tb_file(test_dir, "test_prop.vnnlib"),
        attack="apgd",
        timeout=20,
        max_domains=10,
        local_search=True,
        attack_stage1_frac=0.2,
        attack_first=attack_first,
    )
    c = d["cases"][0]
    att = c["payload"]["attack"]
    assert len(calls) == 2 and calls[0] is None and isinstance(calls[1], AttackState), [type(x) for x in calls]
    assert att["skipped_stage2"] is False and att["runs"] == 1 and sum(att["stops"].values()) == 1, att
    assert "local_search" in c["payload"]["stats"] and c["payload"]["bound"]["L_root"] <= 0
    # test_sat: 반례는 frac 0과 같은 점
    sat = (tb_file(test_dir, "test_sat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    cx = {}
    for frac in (0.0, 0.2):
        d, cases = _json(*sat, attack="apgd", timeout=20, attack_stage1_frac=frac, attack_first=attack_first)
        c = d["cases"][0]
        assert d["status"] == "falsified" and c["reason"] == "attack", (frac, c["reason"])
        cx[frac] = c["payload"]["counterexample"]
        if frac:
            assert c["payload"]["attack"]["stage1_hit"] is True
    assert cx[0.0]["term"] == cx[0.2]["term"]
    np.testing.assert_array_equal(np.asarray(cx[0.0]["x"]), np.asarray(cx[0.2]["x"]))


def test_stage2_finds_cex(acas_dir, monkeypatch):
    """ACAS 2_1 prop 2(정답 sat, 표본 없이 경사 공격이 반례를 찾음 — test_attack_cex): 1단계 예산이 사실상 0(frac 1e-9, 표본 없음)이면
    1단계는 첫 스텝 뒤 마감으로 끊기고(열린 재시작), 뿌리 하한(L ≤ 0) 뒤 2단계가 같은 재시작을 이어 반례를 찾는다 → FALSIFIED "attack"
    (recheck 통과), bound·tree에 뿌리 L이 남는다. attack_first 두 경로 모두."""
    onnx, vnnlib = acas_dir / "onnx/ACASXU_run2a_2_1_batch_2000.onnx.gz", acas_dir / "vnnlib/prop_2.vnnlib.gz"
    calls = _count_runs(monkeypatch, Apgd)
    for attack_first in (True, False):
        calls.clear()
        d, cases = _json(onnx, vnnlib, attack="apgd", timeout=30, samples=0, attack_stage1_frac=1e-9, attack_first=attack_first)
        c = d["cases"][0]
        att = c["payload"]["attack"]
        assert att["stage1_hit"] is False and att["stage1_stop"] == "time", att
        assert d["status"] == "falsified" and c["reason"] == "attack", c["reason"]
        assert len(calls) == 2 and isinstance(calls[1], AttackState)
        assert att["skipped_stage2"] is False and att["runs"] == 1 and att["stops"] == {"found": 1}, att
        L = c["payload"]["bound"]["L_root"]
        assert L <= 0 and cases[0].payload["tree"][0]["L"] == L  # result.json은 tree를 빼므로 Result에서
        x = np.asarray(c["payload"]["counterexample"]["x"])
        assert recheck(acas_problem(acas_dir, "2_1", 2), x)[0]
