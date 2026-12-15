"""순서 18-4 — attack 1단계 하한(attack_stage1_min_steps, DECISIONS -191 (1)): 1단계가 경사 스텝 N 전에 시간으로 끝나면 같은 공격을
N스텝까지 이어(resume, max_steps) 달린다.

보장하는 것: (1) N = 0(기본)이면 명시 0과 결과 JSON(시간 키 제외)이 같고 stage1_floor_steps·scope 키·attack_cfg 꼬리가 없다.
  (2) 1단계가 시간으로 끊긴(frac 1e-9) 반례 없는 문제에서 하한 leg가 돌아 누적 스텝 ≥ N(또는 patience terminal), stage1_floor_steps ≤ N,
  stage1_s ≥ 하한 leg 시간. (3) 1단계만으로는 못 찾는 반례(ACAS 2_1 prop 2, 표본 없음)를 하한 leg가 찾으면 FALSIFIED "attack"·
  stage1_hit True·recheck 통과. (4) "시간으로 끊긴 1단계 + 하한 leg" = 같은 seed의 끊지 않은 run(max_steps=N)(최선점·U·스텝·재시작·
  grad_of 궤적 동일). (5) 남은 예산 0이면 하한 생략(키 없음). (6) 검사: 음수·비정수 N, frac 0과 N > 0은 ValueError. (7) CLI·presets_to_opts:
  --attack-stage1-min-steps가 verify까지 가고(scope 키) 0이면 opts·CONFIG 키 없음.
보장하지 않는 것: 큰 망에서의 시간 이득(측정은 #18-4 이후); 표본 단계가 시간으로 끊기는 경우의 궤적 동일성(표본 수가 벽시계에 달림 —
  그래서 (4)는 samples = 0)."""

from __future__ import annotations

import json
import time

import numpy as np
import pytest

from conftest import acas_problem, testbench_file as tb_file
from test_attack_stage import _count_runs, _grad_log, _json, _strip
from nn_verifier.attack import Apgd, AttackState
from nn_verifier.attack.config import AttackConfig, parse_attack_cfg
from nn_verifier.bab.loop import Budget, _new_attack_stats, root_falsify, stage1_min_steps_config
from nn_verifier.result import recheck

TINY = 1e-9  # 1단계 예산 ≈ 0 → 첫 스텝 뒤 마감(표본 없으면) — test_stage2_finds_cex와 같은 장치


def _astats(attack):
    return _new_attack_stats(attack, 0.05, 0.02, 1, "candidates", 0, None)[0]


def _timed_runs(monkeypatch, cls=Apgd) -> list:
    """cls.run 호출마다 (state 인자, max_steps 인자, 경과 초)."""
    rec = []
    real = cls.run

    def wrapped(self, *a, **k):
        t = time.perf_counter()
        out = real(self, *a, **k)
        rec.append((k.get("state"), k.get("max_steps"), time.perf_counter() - t))
        return out

    monkeypatch.setattr(cls, "run", wrapped)
    return rec


def test_floor_off_identical(test_dir):
    """N 기본 = 명시 0: 결과(시간 키 제외) 동일, stage1_floor_steps·scope.attack_stage1_min_steps 없음, attack_cfg는 종전 spec."""
    unsat = (tb_file(test_dir, "test_unsat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    sat = (tb_file(test_dir, "test_sat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    for paths, kw in (
        (unsat, dict(attack="apgd", timeout=100, max_domains=10, local_search=True, attack_stage1_frac=0.2)),
        (sat, dict(attack="apgd", timeout=20, attack_stage1_frac=0.2)),
        (unsat, dict(attack="apgd", timeout=100, max_domains=10)),
    ):
        d0, _ = _json(*paths, **kw)
        d1, _ = _json(*paths, attack_stage1_min_steps=0, **kw)
        for d in (d0, d1):
            assert "attack_stage1_min_steps" not in d["scope"]
            assert "stage1_min_steps" not in d["scope"]["attack_cfg"]
            assert "stage1_floor_steps" not in (d["cases"][0]["payload"].get("attack") or {})
        assert _strip(d0) == _strip(d1), kw
    assert AttackConfig().spec == "method=apgd,init=sample,step=apgd,ste=identity,lattice=none,loss=auto,fallback_on_zero_grad=false,stage1_frac=0"


def test_floor_runs_no_cex(toy_problem, acas_dir, monkeypatch):
    """반례 없는 문제(toy·ACAS 1_1 prop 2): 1단계가 시간으로 끊기면 하한 leg(같은 state, max_steps = N − 누적)가 돈다."""
    rec = _timed_runs(monkeypatch)
    N = 60
    for name, p, samples in (("toy", toy_problem, 200), ("acas_1_1_p2", acas_problem(acas_dir, "1_1", 2), 0)):
        rec.clear()
        a = Apgd(seed=3, samples=samples)
        astats = _astats(a)
        out = root_falsify(p, a, Budget(1e4), 0.1, astats, attack_stage1_frac=TINY, attack_stage1_min_steps=N)
        assert out["cex"] is None and out["stage2"] is True, name
        st = out["state"]
        assert len(rec) == 2 and rec[0][0] is None and rec[1][0] is st, name
        s1 = N - int(rec[1][1])  # 1단계 누적 스텝(하한 leg의 max_steps = N − s1)
        assert 0 <= s1 < N, (name, rec[1][1])
        assert st.steps >= N or (st.terminal and st.stop == "patience"), (name, st.steps, st.stop)
        assert astats["stage1_floor_steps"] == st.steps - s1 <= N, (name, astats)
        assert astats["stage1_s"] >= rec[1][2], name
        assert astats["steps"] == st.steps and astats["runs"] == 1 and sum(astats["stops"].values()) == 1, astats
        assert astats["stage1_stop"] == st.stop and astats["stage1_hit"] is False
        print(f"\n{name}: stage1 steps {s1}, floor {astats['stage1_floor_steps']}, stop {st.stop}, stage1_s {astats['stage1_s']:.3f}")


def test_floor_finds_cex(acas_dir, monkeypatch):
    """ACAS 2_1 prop 2(sat, 표본 없이 경사로 반례): 1단계(frac 1e-9)는 첫 스텝 뒤 끊겨 못 찾고, 하한 leg가 찾는다 →
    FALSIFIED "attack"·stage1_hit True·run 2회(둘째는 같은 state)·2단계 없음·recheck 통과. attack_first 두 경로."""
    onnx, vnnlib = acas_dir / "onnx/ACASXU_run2a_2_1_batch_2000.onnx.gz", acas_dir / "vnnlib/prop_2.vnnlib.gz"
    calls = _count_runs(monkeypatch, Apgd)
    for attack_first in (True, False):
        calls.clear()
        d, cases = _json(
            onnx, vnnlib, attack="apgd", timeout=30, samples=0, attack_stage1_frac=TINY, attack_stage1_min_steps=2000, attack_first=attack_first
        )
        c = d["cases"][0]
        att = c["payload"]["attack"]
        assert d["status"] == "falsified" and c["reason"] == "attack", c["reason"]
        assert att["stage1_hit"] is True and att["stage1_stop"] == "found", att
        assert 0 < att["stage1_floor_steps"] <= 2000 and "skipped_stage2" not in att, att
        assert len(calls) == 2 and calls[0] is None and isinstance(calls[1], AttackState)
        assert att["runs"] == 1 and att["stops"] == {"found": 1}, att
        assert d["scope"]["attack_stage1_min_steps"] == 2000 and d["scope"]["attack_cfg"].endswith(",stage1_min_steps=2000")
        x = np.asarray(c["payload"]["counterexample"]["x"])
        assert recheck(acas_problem(acas_dir, "2_1", 2), x)[0]


def test_floor_trajectory_equivalent(toy_problem, acas_dir, monkeypatch):
    """ "시간으로 끊긴 1단계(TINY) + 하한 leg" = 같은 seed의 끊지 않은 run(time_s 큼, max_steps=N): 최선점·U·누적 스텝·재시작 수·
    grad_of 입력 궤적이 정확히 같다(표본 없음 — 표본 수는 벽시계에 달린다)."""
    log = _grad_log(monkeypatch)
    for name, p in (("toy", toy_problem), ("acas_1_1_p2", acas_problem(acas_dir, "1_1", 2)), ("acas_2_1_p2", acas_problem(acas_dir, "2_1", 2))):
        for N in (5, 37, 150):
            log.clear()
            ref = Apgd(seed=11, samples=0)
            c0, s0 = ref.run(p, time_s=1e4, patience=20, max_steps=N)
            ref_log = list(log)
            log.clear()
            a = Apgd(seed=11, samples=0)
            out = root_falsify(p, a, Budget(1e4), 0.1, _astats(a), attack_stage1_frac=TINY, attack_stage1_min_steps=N)
            what = f"{name} N={N}"
            s1 = a.last_state
            assert (c0 is None) == (out["cex"] is None), what
            np.testing.assert_array_equal(s0.best.x, s1.best.x, err_msg=what)
            assert s0.best.U == s1.best.U and s0.best.term == s1.best.term, what
            assert (s0.steps, s0.n_restarts, s0.stop, s0.terminal) == (s1.steps, s1.n_restarts, s1.stop, s1.terminal), what
            assert log == ref_log, (what, len(log), len(ref_log))


def test_floor_skipped_when_budget_spent(toy_problem, monkeypatch):
    """인스턴스 남은 예산 0이면 하한 leg를 건너뛴다(run 1회, stage1_floor_steps 키 없음)."""
    calls = _count_runs(monkeypatch, Apgd)
    a = Apgd(seed=0, samples=0)
    astats = _astats(a)
    b = Budget(1e-6)
    time.sleep(0.01)
    assert b.remaining() == 0.0
    out = root_falsify(toy_problem, a, b, 0.1, astats, attack_stage1_frac=0.5, attack_stage1_min_steps=50)
    assert len(calls) == 1 and out["stage2"] is True
    assert "stage1_floor_steps" not in astats and astats["stage1_stop"] == "time"


def test_floor_validation(toy_problem, toy_paths):
    for bad in (-1, 2.5, True, "3"):
        with pytest.raises(ValueError):
            stage1_min_steps_config(bad, 0.2)
    with pytest.raises(ValueError):
        stage1_min_steps_config(5, 0.0)
    assert stage1_min_steps_config(0, 0.0) == 0 and stage1_min_steps_config(np.int64(4), 0.1) == 4
    a = Apgd(seed=0, samples=0)
    with pytest.raises(ValueError):
        root_falsify(toy_problem, a, Budget(10), 0.1, _astats(a), attack_stage1_frac=0.0, attack_stage1_min_steps=5)
    with pytest.raises(ValueError):
        root_falsify(toy_problem, a, Budget(10), 0.1, _astats(a), attack_stage1_frac=0.2, attack_stage1_min_steps=-1)
    with pytest.raises(ValueError):
        AttackConfig.from_flags(stage1_min_steps=5)  # frac 0
    with pytest.raises(ValueError):
        parse_attack_cfg("stage1_min_steps=-2")
    with pytest.raises(ValueError):
        parse_attack_cfg("stage1_min_steps=2.5")
    c = AttackConfig.from_flags(cfg_spec="stage1_frac=0.2,stage1_min_steps=7")
    assert c.stage1_min_steps == 7 and c.spec.endswith(",stage1_frac=0.2,stage1_min_steps=7")
    assert AttackConfig.from_flags(cfg_spec=c.spec) == c  # spec 왕복
    with pytest.raises(ValueError):
        _json(*toy_paths, attack="apgd", timeout=10, attack_stage1_min_steps=5)  # frac 0 → 거부


def test_floor_cli(tmp_path, test_dir):
    """--attack-stage1-min-steps: 파서 기본 0, presets_to_opts 키는 > 0일 때만(CONFIG 열 불변), main → scope 키."""
    from nn_verifier.io.vnncomp import presets_to_opts
    from nn_verifier.run import build_parser, main

    assert build_parser().parse_args(["a", "b"]).attack_stage1_min_steps == 0
    pp = tmp_path / "presets.json"
    pp.write_text(json.dumps({"default": [], "f": ["--attack-stage1-frac", "0.2", "--attack-stage1-min-steps", "5"]}), encoding="utf-8")
    o = presets_to_opts("f", pp)
    assert o["attack_stage1_min_steps"] == 5 and o["attack_stage1_frac"] == 0.2
    assert "attack_stage1_min_steps" not in presets_to_opts("default", pp)
    assert "attack_stage1_min_steps" not in presets_to_opts("default", pp, extra_args=["--attack-stage1-min-steps", "0"])
    real = json.loads((__import__("pathlib").Path(__file__).parents[1] / "scripts/presets.json").read_text(encoding="utf-8"))
    floor = {"challenging_certified_training_2026@cuda": 20}  # DECISIONS -193(사람 승인 2026-11-11): 하한을 쓰는 유일한 항목
    for cat in real:  # 그 밖의 저장소 프리셋에는 없다(CONFIG 열 불변)
        if not cat.startswith("_"):
            o = presets_to_opts(cat.split("@")[0], device=(cat.split("@") + [None])[1])
            assert o.get("attack_stage1_min_steps") == floor.get(cat), cat
    unsat = (tb_file(test_dir, "test_unsat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    for extra, want in (([], None), (["--attack-stage1-frac", "0.2", "--attack-stage1-min-steps", "5"], 5)):
        js = tmp_path / f"r{want}.json"
        rc = main([str(unsat[0]), str(unsat[1]), "--attack", "apgd", "--timeout", "100", "--max-domains", "10", "--json", str(js), *extra])
        assert rc == 0
        d = json.loads(js.read_text(encoding="utf-8"))
        assert d["scope"].get("attack_stage1_min_steps") == want, d["scope"]
        att = d["cases"][0]["payload"]["attack"]
        if want:
            assert d["scope"]["attack_cfg"].endswith(",stage1_min_steps=5")
            assert att["steps"] >= 5 or att["stage1_stop"] in ("patience", "found"), att
        else:
            assert "stage1_min_steps" not in d["scope"]["attack_cfg"] and "stage1_floor_steps" not in att
