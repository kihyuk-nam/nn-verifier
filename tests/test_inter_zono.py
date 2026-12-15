"""순서 8c — inter="zono"(조노토프 순전파 중간 구간, HANDOFF-05 §3.1·§3.4).

test_inter_zono_sound: 무작위 소형 망 30개(사슬 20 + DAG 10: Conv 3×3 ∥ 1×1 → Add2, 절반은 잔차 Add2)에서
  (a) zono-fold(float32 + 여유, 기본) 구간 ⊇ 표본(입력 2차원 201² 격자, 그 밖 20,000점 + 꼭짓점) 관측 범위 — 모든 텐서, 위반 0
  (b) zono-fold 구간 ⊇ zono(DeepZ, fold 없음) 구간 — 모든 텐서, 상대 1e-6 허용(fold는 더 헐거워야 정상)
  (c) fold chunk=1과 chunk=큰 값이 1e-6 안에서 같다
  (d) float32 + 여유 구간 ⊇ float64(여유 0) 구간, 그리고 여유 없는 float32의 부족분 / (pad·(1+|b|)) ≤ 0.1
      (crown의 test_inter_f32_pad와 같은 규약·한계 — 여유 1e-5는 경험값)
  (e) 모든 구간 ⊆ IBP(교집합), stats 키(method·fold·chunk·dtype·pad·k_generators·layers)
test_inter_zono_run_toy: run.py --inter zono(fold·DeepZ, 입력 분할 포함)가 toy에서 끝까지 돌고 판정이 --inter crown과 같다;
  InputBisect가 prepare_kw 없이 Inter.stats에서 zono 설정(fold·chunk·dtype)을 복원한다.
test_inter_zono_too_large: DeepZ 메모리 한도 초과가 예외 대신 Result(error, zono_too_large)로 나온다(배치 실행기가 죽지 않음).
"""

from __future__ import annotations

import itertools
import json

import numpy as np
import torch

from _nets import random_chain_net, random_dag_net, save
from nn_verifier.abstraction.zono import ZonoAbstraction
from nn_verifier.model.graph import load_graph
from nn_verifier.prepare import INTER_PAD, prepare
from nn_verifier.result import Status
from nn_verifier.spec.types import Box, Objective, Problem


def _samples(box: Box, rng) -> np.ndarray:
    n = box.lo.size
    if n == 2:
        g0, g1 = (np.linspace(box.lo[i], box.hi[i], 201) for i in range(2))
        return np.stack(np.meshgrid(g0, g1), -1).reshape(-1, 2)
    corners = np.array(list(itertools.product(*zip(box.lo, box.hi))))
    return np.concatenate([rng.uniform(box.lo, box.hi, (20000, n)), corners])


def _tol(v: np.ndarray) -> np.ndarray:
    # 표본은 float32 순전파, 구간은 float64 보관 — float32 반올림 여유(test_sound_grid와 같은 1e-5·(1+|v|))
    return 1e-5 * (1 + np.abs(v))


def test_inter_zono_sound(tmp_path):
    rng = np.random.default_rng(20260930)
    fails: list[str] = []
    n_elems, n_dag_add = 0, 0
    ratio_fold = []  # (fold 폭 / DeepZ 폭) 중앙값 기록용
    worst_pad = (0.0, 0.0, "")  # (부족분/여유 비율, 부족분, 위치) — 여유 없는 float32 vs float64
    for net_id in range(30):
        kind = "chain" if net_id < 20 else "dag"
        model, n_out = random_chain_net(rng)[::2] if kind == "chain" else random_dag_net(rng)
        g = load_graph(save(model, tmp_path / f"net{net_id}.onnx"))
        n_dag_add += sum(1 for n in g.order if g.nodes[n].op == "Add2")
        rows = int(rng.integers(1, 4))
        obj = Objective(rng.normal(size=(rows, n_out)), rng.normal(size=rows))
        c = rng.uniform(-1, 1, g.input_dim)
        eps = float(rng.choice([0.05, 0.25, 1.0]))
        p = Problem(g, Box(c - eps, c + eps), [obj], f"{kind}{net_id}")
        _, fold = prepare(p, "crown", inter="zono")  # 기본: fold, chunk 1024, float32 + 여유
        _, deepz = prepare(p, "crown", inter="zono", zono_fold=False)
        _, ch1 = prepare(p, "crown", inter="zono", zono_chunk=1)
        _, chbig = prepare(p, "crown", inter="zono", zono_chunk=10**6)
        _, f64 = prepare(p, "crown", inter="zono", inter_dtype="float64")
        _, ibp = prepare(p, "crown", inter="ibp")
        raw32 = ZonoAbstraction().intermediate(p, ibp, fold=True, chunk=1024, dtype=torch.float32, pad=0.0)
        st = fold.stats
        assert st["method"] == "zono" and st["fold"] is True and st["chunk"] == 1024
        assert st["dtype"] == "float32" and st["pad"] == INTER_PAD and f64.stats["pad"] == 0.0
        assert st["k_generators"] == int((p.input_set.radius > 0).sum()) == st["k_final"]
        assert deepz.stats["fold"] is False and deepz.stats["k_final"] >= deepz.stats["k_generators"]
        assert len(st["layers"]) == sum(1 for n in g.order if g.nodes[n].op == "Relu")
        assert set(fold.bounds) == set(ibp.bounds)  # 모든 텐서
        with torch.no_grad():
            xs = _samples(p.input_set, rng)
            vals = g.run(torch.as_tensor(xs.reshape(-1, *g.input_shape[1:]), dtype=torch.float32), keep_all=True)
        for t, (l, u) in fold.bounds.items():
            v = vals[t].numpy().reshape(len(xs), *l.shape[1:])
            lo_obs, hi_obs = v.min(0, keepdims=True), v.max(0, keepdims=True)
            n_elems += l.size
            if np.any(lo_obs < l - _tol(lo_obs)) or np.any(hi_obs > u + _tol(hi_obs)):  # (a)
                j = int(np.argmax(np.maximum(l - lo_obs, hi_obs - u).ravel()))
                fails.append(
                    f"(a) {kind}{net_id} {t}[{j}]: observed [{lo_obs.ravel()[j]:.6g}, {hi_obs.ravel()[j]:.6g}] "
                    f"not in [{l.ravel()[j]:.6g}, {u.ravel()[j]:.6g}]"
                )
            ld, ud = deepz.bounds[t]
            rel = 1e-6 * (1 + np.maximum(np.abs(ld), np.abs(ud)))
            if np.any(l > ld + rel) or np.any(u < ud - rel):  # (b)
                j = int(np.argmax(np.maximum(l - ld, ud - u).ravel()))
                fails.append(
                    f"(b) {kind}{net_id} {t}[{j}]: fold [{l.ravel()[j]:.9g}, {u.ravel()[j]:.9g}] ⊉ DeepZ [{ld.ravel()[j]:.9g}, {ud.ravel()[j]:.9g}]"
                )
            w, wd = (u - l).ravel(), (ud - ld).ravel()
            ratio_fold += list(w[wd > 1e-9] / wd[wd > 1e-9])
            for name, other in (("chunk=1", ch1), ("chunk=1e6", chbig)):  # (c)
                lo2, hi2 = other.bounds[t]
                tol = 1e-6 * (1 + np.maximum(np.abs(l), np.abs(u)))
                if np.any(np.abs(lo2 - l) > tol) or np.any(np.abs(hi2 - u) > tol):
                    fails.append(f"(c) {kind}{net_id} {t}: {name} differs from chunk=1024 by {max(np.abs(lo2 - l).max(), np.abs(hi2 - u).max()):.3g}")
            l64, u64 = f64.bounds[t]
            if np.any(l > l64) or np.any(u < u64):  # (d)
                j = int(np.argmax(np.maximum(l - l64, u64 - u).ravel()))
                fails.append(
                    f"(d) {kind}{net_id} {t}[{j}]: f32+pad [{l.ravel()[j]!r}, {u.ravel()[j]!r}] ⊉ f64 [{l64.ravel()[j]!r}, {u64.ravel()[j]!r}]"
                )
            lr, ur = raw32.bounds[t]
            short = np.maximum(np.maximum(lr - l64, 0.0), np.maximum(u64 - ur, 0.0))
            ref = np.where(lr - l64 >= u64 - ur, np.abs(l64), np.abs(u64))
            ratio = short / (INTER_PAD * (1 + ref))
            if ratio.max() > worst_pad[0]:
                j = int(np.argmax(ratio.ravel()))
                worst_pad = (float(ratio.ravel()[j]), float(short.ravel()[j]), f"{kind}{net_id} {t}")
            li, ui = ibp.bounds[t]
            if np.any(l < li) or np.any(u > ui):  # (e)
                fails.append(f"(e) {kind}{net_id} {t}: not ⊆ IBP")
    print(
        f"\n30 nets, {n_elems} tensor elements, {n_dag_add} Add2 nodes; width fold/DeepZ median "
        f"{np.median(ratio_fold):.4f}, max {np.max(ratio_fold):.4f}; float32 without pad: max shortfall vs float64 "
        f"{worst_pad[1]:.3e} (ratio to pad {worst_pad[0]:.4f}) at {worst_pad[2]}"
    )
    assert n_dag_add > 0
    assert worst_pad[0] <= 0.1, f"shortfall/pad ratio {worst_pad} > 0.1 — stop and report (HANDOFF-03 §1 규약)"
    assert not fails, "\n".join(fails[:20])


def _run(paths, tmp_path, tag, *extra):
    from nn_verifier.run import main

    out = tmp_path / f"{tag}.json"
    rc = main([str(paths[0]), str(paths[1]), "--attack", "none", "--timeout", "30", "--json", str(out), *extra])
    return rc, json.loads(out.read_text(encoding="utf-8"))


def test_inter_zono_run_toy(toy_paths, tmp_path):
    rc_c, crown = _run(toy_paths, tmp_path, "crown", "--inter", "crown")
    rc_z, zono = _run(toy_paths, tmp_path, "zono", "--inter", "zono")
    rc_d, deepz = _run(toy_paths, tmp_path, "deepz", "--inter", "zono", "--no-zono-fold", "--zono-chunk", "1")
    rc_i, zin = _run(toy_paths, tmp_path, "zono_input", "--inter", "zono", "--split", "input")
    print(
        f"\ntoy: crown {crown['status']} ({crown['reason']}), zono {zono['status']} ({zono['reason']}), DeepZ {deepz['status']} ({deepz['reason']})"
    )
    assert rc_c == rc_z == rc_d == rc_i == 0
    assert zono["status"] == crown["status"] == deepz["status"] == zin["status"]
    assert zono["scope"]["inter"] == "zono" and zono["scope"]["zono"] == {"fold": True, "chunk": 1024, "crown_layers": None}
    assert zono["scope"]["inter_dtype"] == "float32" and "intermediate bounds (zono)" in zono["scope"]["arithmetic"]
    assert deepz["scope"]["zono"] == {"fold": False, "chunk": 1, "crown_layers": None}
    st = zono["cases"][0]["payload"]["stats"]["inter"]
    assert st["method"] == "zono" and st["fold"] is True and st["k_generators"] == 2
    from nn_verifier.bab.split import InputBisect
    from nn_verifier.model.graph import load_graph as _lg
    from nn_verifier.spec.vnnlib import load_box

    g = _lg(toy_paths[0])
    p = Problem(g, load_box(toy_paths[1], 2), [Objective([[1.0]], [0.0])], "toy")
    _, inter = prepare(p, "crown", inter="zono", zono_fold=False, zono_chunk=7)
    kw = InputBisect()._prepare_kw(inter)
    assert (kw["inter"], kw["zono_fold"], kw["zono_chunk"], kw["inter_dtype"]) == ("zono", False, 7, "float32")


def test_inter_zono_too_large(toy_paths, monkeypatch):
    import nn_verifier.abstraction.zono as zmod
    from nn_verifier.run import run_instance

    orig = zmod.ZonoAbstraction.__init__
    monkeypatch.setattr(zmod.ZonoAbstraction, "__init__", lambda self, max_bytes=1.0: orig(self, max_bytes))
    res, cases, info = run_instance(toy_paths[0], toy_paths[1], attack="none", timeout=10, inter="zono", zono_fold=False)
    assert res.status is Status.ERROR and res.reason == "zono_too_large", (res.status, res.reason)
    assert "generators" in cases[0].payload["detail"]


def test_inter_zono_mix(toy_paths, tmp_path):
    """혼합(zono_crown_layers, HANDOFF-05 §3.3 규칙 (2)): toy에서 run.py --inter zono --zono-crown-layers가 끝까지 돌고 판정이 crown과
    같다; 무작위 사슬 망 5개에서 혼합 구간 ⊆ zono-fold 구간(교집합)이고 표본 관측 범위를 포함하며 stats가 zono+crown·layers_sel을 담는다."""
    rc_c, crown = _run(toy_paths, tmp_path, "crown_m", "--inter", "crown")
    rc_m, mix = _run(toy_paths, tmp_path, "mix", "--inter", "zono", "--zono-crown-layers", "1,2")
    assert rc_c == rc_m == 0 and mix["status"] == crown["status"]
    assert mix["scope"]["zono"]["crown_layers"] == [1, 2]
    assert mix["cases"][0]["payload"]["stats"]["inter"]["method"] == "zono+crown"
    rng = np.random.default_rng(81)
    for net_id in range(5):
        model, n_out = random_chain_net(rng)[::2]
        g = load_graph(save(model, tmp_path / f"mix{net_id}.onnx"))
        obj = Objective(rng.normal(size=(2, n_out)), rng.normal(size=2))
        c = rng.uniform(-1, 1, g.input_dim)
        p = Problem(g, Box(c - 0.5, c + 0.5), [obj], f"mix{net_id}")
        _, z = prepare(p, "crown", inter="zono")
        _, m = prepare(p, "crown", inter="zono", zono_crown_layers={1, 2})
        assert m.stats["method"] == "zono+crown" and m.stats["layers_sel"] == [1, 2] and m.stats["fold"] is True
        assert m.stats["unstable_after"] <= z.stats["unstable_after"]
        from nn_verifier.bab.split import InputBisect

        assert InputBisect()._prepare_kw(m)["zono_crown_layers"] == {1, 2}
        with torch.no_grad():
            xs = _samples(p.input_set, rng)
            vals = g.run(torch.as_tensor(xs.reshape(-1, *g.input_shape[1:]), dtype=torch.float32), keep_all=True)
        for t, (l, u) in m.bounds.items():
            lz, uz = z.bounds[t]
            assert np.all(l >= lz) and np.all(u <= uz), (net_id, t)
            v = vals[t].numpy().reshape(len(xs), *l.shape[1:])
            assert np.all(v.min(0, keepdims=True) >= l - _tol(v.min(0, keepdims=True))), (net_id, t)
            assert np.all(v.max(0, keepdims=True) <= u + _tol(v.max(0, keepdims=True))), (net_id, t)
