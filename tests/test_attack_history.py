"""HANDOFF-15 15-5 — 공격 개선 기록(DECISIONS -158 (2)): 시간 예산 모드 Attack.run의 last_stats["history"]·last_improve_r·last_improve_s와
뿌리 astats(payload.attack) 사본.

보장하는 것: (1) 반례를 찾는 실행(test_sat, 표본 없음 → found; 표본 → found_sample r = 0)과 patience로 끝나는 실행(test_unsat)에서
  history가 비지 않고 U 엄격 감소·r 비감소·t_s 비감소, 마지막 기록 U = U_best, last_improve_r·_s = 마지막 기록, patience 종료면
  restarts − last_improve_r = patience (2) 고정 재시작 모드(time_s=None)는 history·last_improve_* 키가 없고 state.history도 빈 목록
  (3) resume: max_steps로 끊어 이은 기록은 누적이고(t_s 비감소) 끊지 않은 실행의 (r, U)를 모두 품으며 마지막 (r, U)가 같다; 벽시계로 끊은
  leg 1 + resume leg 2는 leg 1 기록을 접두로 갖는다 (4) run_instance(test_unsat)의 payload.attack에 history·last_improve_*가 있고,
  그 키를 빼면 종전 키 집합(_new_attack_stats + candidates)과 같으며, attack 2단계(stage1 0.2)에서는 leg 2의 누적 기록으로 교체된다
  (5) child_mode "attack"의 하위 조각 공격(시간 예산 모드)은 뿌리 기록을 덮지 않는다(뿌리 단독 실행과 (r, U)가 같다).
보장하지 않는 것: t_s 값 자체(벽시계 — 기계·부하마다 다름). 판정·공격 계산 불변은 기존 동일성 테스트(test_attack_stage·test_attack_cfg 등)가 본다.
"""

from __future__ import annotations

import json

import pytest

from conftest import testbench_file as tb_file, testbench_problem as tb_problem
from nn_verifier.attack import Apgd, Pgd
from nn_verifier.bab.loop import Budget, verify
from nn_verifier.run import result_json, run_instance

NEW_KEYS = ("history", "last_improve_r", "last_improve_s")


def _check_history(ls: dict) -> list:
    h = ls["history"]
    assert h, ls
    assert all(set(e) == {"r", "t_s", "U"} for e in h), h
    Us, rs, ts = [e["U"] for e in h], [e["r"] for e in h], [e["t_s"] for e in h]
    assert all(a > b for a, b in zip(Us, Us[1:])), Us  # 개선만: U 엄격 감소
    assert all(a <= b for a, b in zip(rs, rs[1:])), rs  # r 비감소
    assert all(a <= b for a, b in zip(ts, ts[1:])), ts  # 누적 시간 비감소
    assert Us[-1] == ls["U_best"]
    assert ls["last_improve_r"] == rs[-1] and ls["last_improve_s"] == ts[-1]
    assert 0 <= rs[-1] <= ls["restarts"]
    return h


@pytest.mark.parametrize("cls", [Apgd, Pgd])
def test_history_found(test_dir, cls):
    p = tb_problem(test_dir, "test_sat")
    a = cls(seed=0, samples=0)
    cand, st = a.run(p, time_s=20.0, patience=20)
    ls = a.last_stats
    assert cand is not None and ls["stop"] == "found"
    h = _check_history(ls)
    assert h[-1]["U"] <= 0 and h[-1]["r"] >= 1 and st.history == h
    print(f"\n{cls.name} test_sat found: history {h}")
    # 표본 최선점이 곧 반례(found_sample): r = 0 한 줄
    a = cls(seed=0, samples=2000)
    cand, st = a.run(p, time_s=20.0, patience=20)
    ls = a.last_stats
    assert cand is not None and ls["stop"] == "found_sample"
    h = _check_history(ls)
    assert len(h) == 1 and h[0]["r"] == 0 and ls["last_improve_r"] == 0


@pytest.mark.parametrize("cls", [Apgd, Pgd])
def test_history_patience(test_dir, cls):
    p = tb_problem(test_dir, "test_unsat")
    a = cls(seed=0, samples=0)
    cand, _ = a.run(p, time_s=20.0, patience=20)
    ls = a.last_stats
    assert cand is None and ls["stop"] == "patience"
    h = _check_history(ls)
    assert ls["restarts"] - ls["last_improve_r"] == 20  # 마지막 개선 뒤 정확히 patience회 무개선
    assert len(h) <= ls["restarts"]
    print(f"\n{cls.name} test_unsat patience: restarts {ls['restarts']}, history {h}")


def test_history_fixed_mode(test_dir):
    """고정 재시작(time_s=None, 하위 조각 공격 꼴): 키 없음 — 종전 last_stats 그대로."""
    for name in ("test_sat", "test_unsat"):
        p = tb_problem(test_dir, name)
        for samples in (0, 2000):
            a = Apgd(restarts=3, seed=0, samples=samples)
            _, st = a.run(p)
            assert not set(NEW_KEYS) & set(a.last_stats), (name, samples, sorted(a.last_stats))
            assert st.history == []


def test_history_resume(test_dir):
    p = tb_problem(test_dir, "test_unsat")
    make = lambda: Apgd(seed=7, samples=0)  # noqa: E731
    a = make()
    a.run(p, time_s=1e4, patience=4)
    ref = a.last_stats
    ref_ru = [(e["r"], e["U"]) for e in _check_history(ref)]
    for k in (7, 37, 100):
        b = make()
        _, st = b.run(p, time_s=1e4, patience=4, max_steps=k)
        legs = 1
        while not st.terminal:
            _, st = b.run(p, time_s=1e4, patience=4, state=st, max_steps=k)
            legs += 1
        ls = b.last_stats
        assert legs >= 2 and ls["stop"] == ref["stop"] == "patience"
        h = _check_history(ls)  # 누적·t_s 비감소
        ru = [(e["r"], e["U"]) for e in h]
        assert set(ref_ru) <= set(ru), (k, ref_ru, ru)  # 끊긴 재시작의 중간 최선만 더 있을 수 있다
        assert ru[-1] == ref_ru[-1] and ls["last_improve_r"] == ref["last_improve_r"]
    # 벽시계로 끊은 leg 1 + resume leg 2: leg 1 기록이 접두, leg 2 기록이 이어짐
    c = Apgd(seed=0, samples=0)
    _, st = c.run(p, time_s=0.3, patience=20)
    h1 = [dict(e) for e in c.last_stats["history"]]
    assert c.last_stats["stop"] == "time" and h1
    _, st = c.run(p, time_s=20.0, patience=20, state=st)
    h2 = _check_history(c.last_stats)
    assert h2[: len(h1)] == h1 and st.history == h2
    assert c.last_stats["stop"] == "patience" and c.last_stats["last_improve_s"] >= h1[-1]["t_s"]


def _json(onnx, vnnlib, **kw):
    combined, cases, info = run_instance(onnx, vnnlib, **kw)
    return json.loads(json.dumps(result_json(combined, cases, info))), cases


OLD_ATTACK_KEYS = {
    "name",
    "runs",
    "steps",
    "restarts",
    "samples",
    "stops",
    "time_s",
    "rejected",
    "U_best",
    "child_budget",
    "child_mode",
    "child_steps",
    "candidates",
}
STAGE_KEYS = {"stage1_s", "stage1_hit", "stage1_stop", "skipped_stage2"}


def test_history_run_instance(test_dir):
    unsat = (tb_file(test_dir, "test_unsat.onnx"), tb_file(test_dir, "test_prop.vnnlib"))
    d, cases = _json(*unsat, timeout=100, max_domains=30, local_search=True)
    att = d["cases"][0]["payload"]["attack"]
    assert set(NEW_KEYS) <= set(att), sorted(att)
    assert set(att) - set(NEW_KEYS) == OLD_ATTACK_KEYS, sorted(att)  # 종전 키 집합 + 새 키 3개뿐
    assert att["stops"] == {"patience": 1} and att["runs"] == 1
    h = _check_history(att)
    assert att["restarts"] - att["last_improve_r"] == 20
    print(f"\npayload.attack.history (test_unsat): {h}")
    # attack 2단계: leg 2의 누적 기록으로 교체(덧붙이지 않음) — 1단계가 짧아 끊기고 2단계가 patience로 끝남
    d2, _ = _json(*unsat, timeout=100, max_domains=30, local_search=True, attack_stage1_frac=0.02)
    att2 = d2["cases"][0]["payload"]["attack"]
    assert set(att2) - set(NEW_KEYS) - STAGE_KEYS == OLD_ATTACK_KEYS, sorted(att2)
    assert att2["skipped_stage2"] is False and att2["stage1_stop"] == "time"  # test_unsat: 뿌리 하한이 증명 못 함 → 2단계
    assert att2["runs"] == 1 and att2["stops"] == {"patience": 1}
    h2 = _check_history(att2)
    assert len({(e["r"], e["U"]) for e in h2}) == len(h2)  # 같은 기록이 두 번 들어가지 않음
    assert att2["restarts"] - att2["last_improve_r"] == 20


def test_history_child_attack_does_not_overwrite(test_dir):
    """child_mode "attack": 하위 조각 공격(시간 예산 모드, depth ≥ 1)은 astats 기록을 바꾸지 않는다 — 뿌리 단독 실행과 같은 (r, U)."""
    p = tb_problem(test_dir, "test_unsat")
    r = verify(p, None, "activation", None, None, Apgd(seed=0, samples=0), Budget(100.0, max_domains=30), inter="crown", child_mode="attack")
    att = r.payload["attack"]
    assert att["runs"] > 1, att["runs"]  # 하위 조각 공격이 실제로 돌았다
    solo = Apgd(seed=0, samples=0)
    solo.run(p, time_s=100.0 * 0.1, patience=20)
    assert [(e["r"], e["U"]) for e in att["history"]] == [(e["r"], e["U"]) for e in solo.last_stats["history"]]
    assert att["last_improve_r"] == solo.last_stats["last_improve_r"]
