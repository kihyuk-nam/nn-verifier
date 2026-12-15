"""순서 8f — `--device`(HANDOFF-05 §6.1): (1) test_device_cpu_identical: toy와 무작위 소형 망 3개에서 verify(device="cpu")가 device 인자
없는 호출과 결과(판정·하한·트리 L·조각 통계·반례)가 같고, `run.py --device cpu`의 result.json이 인자 없는 실행과 시간 필드 밖에서 같다
(env.device = "cpu"); (2) CUDA가 없는 기계에서 `--device cuda`는 예외 없이 error(reason no_cuda), set_device("cuda:0")는 NoCuda;
(3) 틀린 장치 이름은 ValueError(CLI는 argparse 오류). HEAD(8d)와의 비트 동일 대조는 일회성 스크립트로 했다(보고에 기록)."""

from __future__ import annotations

import json

import numpy as np
import pytest
import torch

from _nets import random_chain_net, random_dag_net, save
from nn_verifier.abstraction import base
from nn_verifier.abstraction.base import NoCuda, device_name, parse_device, set_device
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.attack import ATTACKS
from nn_verifier.bab import Budget, verify
from nn_verifier.model.graph import load_graph
from nn_verifier.result import Status
from nn_verifier.spec.types import Box, Objective, Problem

HAS_CUDA = torch.cuda.is_available()
TIME_KEYS = {
    "time_s",
    "prepare_s",
    "root_bound_s",
    "sample_time_s",
    "zono_time_s",
    "crown_time_s",
    "tail_time_s",
    "timeout_s",
    "t_s",
    "last_improve_s",
}  # 15-5: payload.attack.history[*].t_s·last_improve_s(벽시계)


@pytest.fixture(autouse=True)
def _cpu_after():
    yield
    set_device("cpu")  # 모듈 전역 장치를 다른 테스트에 남기지 않는다


def _digest(r) -> dict:
    p = r.payload
    tree = [(n["id"], n["parent"], tuple(map(tuple, n["splits"])), n["L"], n["status"], tuple(n["children"])) for n in p.get("tree", [])]
    st = p.get("stats", {})
    bound = {k: v for k, v in (p.get("bound") or {}).items() if k != "root_bound_s"}
    att = p.get("attack") or {}
    return {
        "status": r.status,
        "reason": r.reason,
        "bound": bound,
        "tree": tree,
        "stats": {k: st.get(k) for k in ("domains", "max_depth", "queue", "split")},
        "cex": p.get("counterexample"),
        "U_best": att.get("U_best"),
        "inter_unstable": (st.get("inter") or {}).get("unstable_after"),
    }


def _strip(o):
    if isinstance(o, dict):
        return {k: _strip(v) for k, v in o.items() if k not in TIME_KEYS and k != "env"}
    if isinstance(o, list):
        return [_strip(v) for v in o]
    return o


def _problems(tmp_path, toy_graph, toy_paths):
    from nn_verifier.spec.vnnlib import load_box

    out = [Problem(toy_graph, load_box(toy_paths[1], 2), [Objective([[1.0]], [0.0])], id="toy")]
    rng = np.random.default_rng(20261001)
    for i in range(2):
        model, layers, n_out = random_chain_net(rng)
        g = load_graph(save(model, tmp_path / f"c{i}.onnx"))
        n_in = layers[0][0].shape[1]
        c, eps = rng.uniform(-1, 1, n_in), float(rng.choice([0.25, 0.5, 1.0]))
        rows = int(rng.integers(1, 3))
        out.append(Problem(g, Box(c - eps, c + eps), [Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))], f"c{i}"))
    model, n_out = random_dag_net(rng)
    g = load_graph(save(model, tmp_path / "d0.onnx"))
    c = rng.uniform(-1, 1, 4)
    out.append(Problem(g, Box(c - 0.5, c + 0.5), [Objective(rng.normal(size=(1, n_out)), rng.normal(size=1))], "d0"))
    return out


def test_device_cpu_identical(tmp_path, toy_graph, toy_paths):
    assert base.DEVICE == torch.device("cpu") and device_name() == "cpu"
    n_split = 0
    for p in _problems(tmp_path, toy_graph, toy_paths):
        for att, kw in ((None, {}), ("apgd", {"child_steps": 2}), (None, {"inter": "zono"})):
            runs = []
            for dev in ("default", "cpu", "cpu"):
                a = ATTACKS[att](seed=1, samples=200) if att else None
                env = CrownAbstraction(alpha_iters=3, beta_iters=5)
                extra = {} if dev == "default" else {"device": dev}
                r = verify(p, None, None, env, None, a, Budget(1000.0, 30), **kw, **extra)
                assert r.env["device"] == "cpu"
                runs.append(_digest(r))
            assert runs[0] == runs[1] == runs[2], (p.id, att, kw)
            n_split += len(runs[0]["tree"]) > 1
    assert n_split >= 3  # 분할 트리가 있는 경우도 대조했다


def test_device_cli_cpu_identical(tmp_path, toy_paths):
    from nn_verifier.run import main

    out = {}
    for name, extra in (("none", []), ("cpu", ["--device", "cpu"])):
        js = tmp_path / f"{name}.json"
        rc = main([str(toy_paths[0]), str(toy_paths[1]), "--attack", "apgd", "--samples", "200", "--timeout", "1000", "--json", str(js), *extra])
        assert rc == 0
        out[name] = json.loads(js.read_text(encoding="utf-8"))
        assert out[name]["env"]["device"] == "cpu"
    assert _strip(out["none"]) == _strip(out["cpu"])


@pytest.mark.skipif(HAS_CUDA, reason="CUDA가 있는 기계에서는 no_cuda 경로를 볼 수 없다")
def test_device_no_cuda(tmp_path, toy_paths, toy_graph):
    from nn_verifier.prepare import prepare
    from nn_verifier.run import main

    with pytest.raises(NoCuda):
        set_device("cuda:0")
    with pytest.raises(NoCuda):
        set_device("cuda")
    assert base.DEVICE == torch.device("cpu")  # 실패한 set_device는 장치를 바꾸지 않는다
    js, ot = tmp_path / "cuda.json", tmp_path / "cuda.out.txt"
    rc = main([str(toy_paths[0]), str(toy_paths[1]), "--device", "cuda", "--json", str(js), "--vnncomp-out", str(ot)])
    assert rc == 1  # error 판정의 종료 코드(종전 규칙 그대로)
    d = json.loads(js.read_text(encoding="utf-8"))
    assert d["status"] == "error" and d["reason"] == "no_cuda" and d["cases"][0]["payload"]["device"] == "cuda"
    assert ot.read_text(encoding="utf-8").strip() == "error"
    from nn_verifier.spec.vnnlib import load

    p = load(toy_paths[1], toy_graph)
    r = verify(p, device="cuda")
    assert r.status is Status.ERROR and r.reason == "no_cuda"
    r = prepare(p, "crown", device="cuda:0")
    assert r.status is Status.ERROR and r.reason == "no_cuda"


def test_device_invalid_name():
    from nn_verifier.io.vnncomp import presets_to_opts
    from nn_verifier.run import build_parser

    for bad in ("gpu", "mps", "cuda:x", "cuda0", ""):
        with pytest.raises(ValueError):
            parse_device(bad)
        with pytest.raises(ValueError):
            set_device(bad)
    assert parse_device(" CUDA:1 ") == torch.device("cuda", 1) and parse_device(None) == torch.device("cpu")
    with pytest.raises(SystemExit):
        build_parser().parse_args(["a.onnx", "b.vnnlib", "--device", "gpu"])
    assert build_parser().parse_args(["a.onnx", "b.vnnlib"]).device == "cpu"
    assert "device" not in presets_to_opts("default")  # cpu 프리셋의 CONFIG 열은 종전 그대로
