"""엔진 매개변수 테스트 골격(HANDOFF-08-L F14-5): crown(스크래치, 기준 경로)과 lirpa(auto_LiRPA 오라클, 선택 의존)를 같은 문제·
같은 Inter에서 비교한다. lirpa는 `pip install .[lirpa]`(별도 venv, pyproject 주석)가 없으면 skip.
F14-0에서는 skip 장치와 `test_lirpa_skip_without_extra`만 두고, 나머지(`test_engine_sound_grid`·`test_engine_oracle_agreement`·
`test_engine_unsupported_returns_unknown`)는 F14-5에서 채운다."""

from __future__ import annotations

import importlib.util

import pytest

HAS_LIRPA = importlib.util.find_spec("auto_LiRPA") is not None
skip_without_extra = pytest.mark.skipif(not HAS_LIRPA, reason="auto_LiRPA not installed (pip install .[lirpa])")

ENGINES = ["crown", pytest.param("lirpa", marks=skip_without_extra)]


def test_lirpa_skip_without_extra():
    """extra가 없으면 lirpa 어댑터 import가 ImportError가 아니라 명시적 사유를 가진 skip으로 끝나야 한다(미설치 환경의 전체 테스트가 깨지지 않게)."""
    if not HAS_LIRPA:
        with pytest.raises(ImportError):
            import auto_LiRPA  # noqa: F401
        pytest.skip("auto_LiRPA not installed — lirpa tests skipped (expected on the torch 2.14 venv)")
    import auto_LiRPA  # noqa: F401

    assert HAS_LIRPA


# ---------------------------------------------------------------- F14-1: 건전성 격자 · 오라클 일치 · 지원 밖 op


def _engine(name: str):
    """backward·α0 엔진: crown은 CrownAbstraction(α 0, β 0), lirpa는 LirpaAbstraction("backward")(zero-lb = α0와 같은 완화)."""
    if name == "crown":
        from nn_verifier.abstraction.crown import CrownAbstraction

        return CrownAbstraction(alpha_iters=0, beta_iters=0)
    from nn_verifier.abstraction.lirpa import LirpaAbstraction

    return LirpaAbstraction("backward")


def _random_problems(tmp_path, n_chain: int = 12, n_dag: int = 6, seed: int = 20261002):
    """test_sound_grid와 같은 무작위 소형 망(사슬 + 잔차·Pad·AvgPool DAG)·상자·목적 — (Problem, 표본 최솟값) 목록."""
    import numpy as np
    from _nets import random_chain_net, random_dag_net, save
    from test_sound_grid import _samples
    from nn_verifier.model.graph import load_graph
    from nn_verifier.spec.types import Box, Objective, Problem

    rng = np.random.default_rng(seed)
    out = []
    for i in range(n_chain + n_dag):
        model, n_out = random_chain_net(rng)[::2] if i < n_chain else random_dag_net(rng)
        g = load_graph(save(model, tmp_path / f"e{i}.onnx"))
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        eps = (0.05, 0.25, 1.0)[i % 3]
        c = rng.uniform(-1, 1, g.input_dim)
        box = Box(c - eps, c + eps)
        m_min = float(obj.value(g.forward(_samples(box, rng))).min())
        out.append((Problem(g, box, [obj], f"e{i}"), m_min))
    return out


@pytest.mark.parametrize("engine", ENGINES)
def test_engine_sound_grid(engine, tmp_path):
    """격자(입력 2) 또는 무작위 20,000점 + 꼭짓점 최솟값 m_min ≥ 엔진 L (backward·α0, IBP 중간 구간 주입)."""
    from test_sound_grid import _tol
    from nn_verifier.prepare import prepare

    env = _engine(engine)
    bad = []
    for problem, m_min in _random_problems(tmp_path):
        p, inter = prepare(problem, "crown", inter="ibp")
        L = env.bound(p, None, inter).L
        if m_min < L - _tol(m_min):
            bad.append(f"{problem.id}: sampled min {m_min:.6g} < L {L:.6g}")
    assert not bad, "\n".join(bad)


@skip_without_extra
def test_engine_oracle_agreement(tmp_path, toy_problem):
    """(a) IBP: 우리 IbpAbstraction vs LirpaAbstraction("IBP") L_rows 상대오차 ≤ 1e-6(toy).
    (b) 같은 IBP Inter 주입 backward: 우리 CrownAbstraction(α0) vs LirpaAbstraction("backward") — 1차 최종 L, 2차 행별,
    |Δ| ≤ 1e-4·(1+|L|). 우리 L > 그들 L이면 SOUNDNESS-SUSPECT(우리 쪽이 더 조였다 — 같은 완화이므로 의심)."""
    import numpy as np
    from nn_verifier.abstraction.crown import CrownAbstraction
    from nn_verifier.abstraction.ibp import IbpAbstraction
    from nn_verifier.abstraction.lirpa import LirpaAbstraction
    from nn_verifier.prepare import prepare

    cases = [toy_problem] + [p for p, _ in _random_problems(tmp_path, n_chain=4, n_dag=4, seed=7)]
    msgs = []
    for problem in cases:
        p, inter = prepare(problem, "crown", inter="ibp")
        a, b = IbpAbstraction().bound(p, None, inter), LirpaAbstraction("IBP").bound(p, None, inter)
        rel = np.abs(a.L_rows - b.L_rows) / (1 + np.abs(a.L_rows))
        if problem is toy_problem and rel.max() > 1e-6:
            msgs.append(f"{problem.id} IBP rel {rel.max():.3g}: ours {a.L_rows} lirpa {b.L_rows}")
        ours, theirs = CrownAbstraction(alpha_iters=0).bound(p, None, inter), LirpaAbstraction("backward").bound(p, None, inter)
        pairs = [("L", ours.L, theirs.L)] + [(f"row{i}", x, y) for i, (x, y) in enumerate(zip(ours.L_rows, theirs.L_rows))]
        for tag, x, y in pairs:
            if abs(x - y) > 1e-4 * (1 + abs(x)):
                side = "SOUNDNESS-SUSPECT ours > lirpa" if x > y else "ours < lirpa"
                msgs.append(f"{problem.id} backward {tag}: ours {x:.9g} lirpa {y:.9g} ({side})")
    assert not msgs, "\n".join(msgs)


@pytest.mark.parametrize("engine", ENGINES)
def test_engine_unsupported_returns_unknown(engine, tmp_path):
    """지원 밖 op 망: lirpa는 bound에서 EngineUnsupported(reason 'lirpa_unsupported_op:…'; 예시 op Sigmoid — lirpa 엔진 표 밖),
    crown은 check_support가 Unsupported(예시 op Elu — 14-1부터 Sigmoid는 지원, 18-1′부터 LeakyRelu는 forward-only라 바꿈).
    Result(unknown/error) 변환은 run 경로 연결(범위 밖) — 여기서는 예외와 reason만."""
    import numpy as np
    from _nets import save, single_op_net
    from nn_verifier.model.graph import load_graph
    from nn_verifier.model.support import Unsupported, check_support
    from nn_verifier.spec.types import Box, Objective, Problem

    op = "Sigmoid" if engine == "lirpa" else "Elu"
    g = load_graph(save(single_op_net(op), tmp_path / f"{op}.onnx"))
    problem = Problem(g, Box(-np.ones(4), np.ones(4)), [Objective(np.eye(4)[:1], np.zeros(1))], "sig")
    if engine == "lirpa":
        from nn_verifier.abstraction.lirpa import EngineUnsupported

        with pytest.raises(EngineUnsupported) as ei:
            _engine(engine).bound(problem, None, None)
        assert ei.value.reason.startswith("lirpa_unsupported_op:") and "Sigmoid" in ei.value.reason
    else:
        with pytest.raises(Unsupported) as ei:
            check_support(g, _engine(engine))
        assert ei.value.op == op
