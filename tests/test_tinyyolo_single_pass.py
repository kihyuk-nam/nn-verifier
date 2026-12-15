"""순서 2 스모크 — TinyYOLO conftest TINYYOLO_PROP(순서 9-A-0부터 2026 prop_000221, 종전 2024 prop_000034): prepare + IBP + CROWN 단일 패스가 예외 없이 끝나고 L_rows 5개·시간을 기록;
상자 안 무작위 200점(+중심)의 m ≥ L(ibp), L(crown). 조노토프는 메모리 추정이 한도를 넘으면 생략하고 그 사실을 기록."""

from __future__ import annotations

import time

import numpy as np

from conftest import tinyyolo_objective
from nn_verifier.abstraction.crown import CrownAbstraction
from nn_verifier.abstraction.ibp import IbpAbstraction
from nn_verifier.abstraction.zono import ZonoAbstraction, ZonoTooLarge
from nn_verifier.prepare import prepare
from nn_verifier.spec.types import Problem


def test_tinyyolo_single_pass(tinyyolo):
    g, box, _ = tinyyolo
    obj = tinyyolo_objective(21125)
    t0 = time.perf_counter()
    out = prepare(
        Problem(g, box, [obj], "TinyYOLO_prop_000221"), "crown", inter="ibp"
    )  # 사양 §4.3·§5 수치(prop_000034)는 IBP 중간 구간 기준(순서 6b 이후 기본은 crown)
    t_prep = time.perf_counter() - t0
    assert isinstance(out, tuple), out
    problem, inter = out
    unstable = sum(
        int(np.sum((inter.bounds[g.nodes[n].inputs[0]][0] < 0) & (inter.bounds[g.nodes[n].inputs[0]][1] > 0)))
        for n in g.order
        if g.nodes[n].op == "Relu"
    )
    t0 = time.perf_counter()
    ibp = IbpAbstraction().bound(problem, None, inter)
    t_ibp = time.perf_counter() - t0
    t0 = time.perf_counter()
    crown = CrownAbstraction().bound(problem, None, inter)
    t_crown = time.perf_counter() - t0
    try:
        t0 = time.perf_counter()
        zono = ZonoAbstraction().bound(problem, None, inter)
        t_zono = time.perf_counter() - t0
        zono_msg = f"zono L_rows {np.array2string(zono.L_rows, precision=4)} ({t_zono:.2f}s)"
    except ZonoTooLarge as e:
        zono, zono_msg = None, f"zono skipped: {e}"

    rng = np.random.default_rng(0)
    xs = np.concatenate([box.center[None], rng.uniform(box.lo, box.hi, (200, box.lo.size))])
    m = obj.value(g.forward(xs))
    print(f"\nprepare(IBP inter) {t_prep:.3f}s; unstable ReLU (IBP) {unstable} / 167648")
    print(f"IBP   L_rows {np.array2string(ibp.L_rows, precision=4)}  L {ibp.L:.4f}  ({t_ibp:.3f}s)")
    print(f"CROWN L_rows {np.array2string(crown.L_rows, precision=4)}  L {crown.L:.4f}  ({t_crown:.3f}s)")
    print(zono_msg)
    print(f"sampled m: min {m.min():.4f}, center {m[0]:.4f}")
    assert ibp.L_rows.shape == (5,) and crown.L_rows.shape == (5,)
    assert np.all(np.isfinite(ibp.L_rows)) and np.all(np.isfinite(crown.L_rows))
    assert m.min() >= ibp.L - 1e-4 and m.min() >= crown.L - 1e-4
    if zono is not None:
        assert m.min() >= zono.L - 1e-4
