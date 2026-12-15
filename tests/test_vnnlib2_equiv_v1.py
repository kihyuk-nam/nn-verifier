"""HANDOFF-20 20-2(방안 A, DECISIONS -214): VNN-LIB 2.0 단일 망 직접 경로 — 합성 ONNX 없이 원 ONNX + 1.0 꼴 명세.

test_vnnlib2_equiv_v1: 벤치마크마다 1.0 명세와 2.0 환원 결과가 같은 문제(case 수 · 입력 상자 차이 0 · 행 집합 동일 · 표본점 위반 판정 일치).
test_vnnlib2_direct_blocked_benchmarks: 20-2 전에 합성 opset 검사에서 막히던 6개가 2.0 명세로 준비 단계(prepare-only)를 통과.
나머지: 조건에 어긋날 때의 분기(합성 경로 / UnsupportedSpec)와 캐시.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from nn_verifier.io.vnncomp import benchmark_dir
from nn_verifier.spec import vnnlib, vnnlib2

ROOT = Path(__file__).resolve().parents[1]


def _probe():
    spec = importlib.util.spec_from_file_location("h20_equiv_v1", ROOT / "scripts" / "tools" / "h20_equiv_v1.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# 1.0·2.0 두 폴더가 있는 지원 벤치마크(큰 명세 collins_aerospace·vggnet16은 탐침 전수 실행으로만 — EXPERIMENTS #20-2)
EQUIV = [
    "acasxu_2023",
    "cersyve",
    "cgan2026",
    "challenging_certified_training_2026",
    "cifar100_2024",
    "collins_rul_cnn_2022",
    "cora_2024",
    "dist_shift_2023",
    "linearizenn_2024",
    "lsnc_relu",
    "malbeware",
    "metaroom_2023",
    "relusplitter_2026",
    "safenlp_2024",
    "sat_relu",
    "soundnessbench_2026",
    "tinyimagenet_2024",
    "tllverifybench_2023",
    "traffic_signs_recognition_2023",
    "yolo_2023",
]
BLOCKED = ["yolo_2023", "cifar100_2024", "tinyimagenet_2024", "cgan2026", "collins_rul_cnn_2022", "malbeware"]


@pytest.mark.parametrize("bench", EQUIV)
def test_vnnlib2_equiv_v1(bench, tmp_path):
    m = _probe()
    d1, d2, pairs = m.pairs_of(bench)
    if d1 is None or d2 is None:
        pytest.skip(f"{bench}: 1.0 or 2.0 folder not downloaded")
    assert pairs, "1.0과 2.0 instances.csv에 같은 줄이 없다"
    done = 0
    for onnx_field, v in (pairs[0], pairs[-1]):
        r = m.compare_pair(d1, d2, onnx_field, v, tmp_path / "cache")
        if r["status"] == "missing_file":  # 받지 않은 망(cgan2026 transformer)
            continue
        done += 1
        assert r["status"] == "same", r
        assert r["direct"] == 1 and r["onnx_is_original"] == 1, r  # 망 1개 + 상자 + 선형 출력 행 → 합성하지 않음
        assert r["cases_v1"] == r["cases_v2"] and float(r["box_maxdiff"]) == 0.0 and r["sample_mismatch"] == 0
        assert r["rows_same"] == 1, r
    assert done, "대조한 짝이 없다(망 파일 없음)"


@pytest.mark.parametrize("bench", BLOCKED)
def test_vnnlib2_direct_blocked_benchmarks(bench, tmp_path):
    """막히던 6개: 2.0 명세로 run_instance(prepare_only)가 error 없이 끝나고, 엔진이 읽은 망의 해시가 1.0 경로와 같다."""
    from nn_verifier.io.vnncomp import read_instances
    from nn_verifier.run import run_instance

    d1, d2 = benchmark_dir(bench, version="1.0"), benchmark_dir(bench, version="2.0")
    if d1 is None or d2 is None:
        pytest.skip(f"{bench}: 1.0 or 2.0 folder not downloaded")
    (o2, v2, _), (o1, v1, _) = read_instances(d2 / "instances.csv")[0], read_instances(d1 / "instances.csv")[0]
    assert vnnlib2.sniff_v2(v2) and not vnnlib2.sniff_v2(v1)
    r2, _, info2 = run_instance(o2, v2, prepare_only=True, timeout=30.0)
    r1, _, info1 = run_instance(o1, v1, prepare_only=True, timeout=30.0)
    assert r2.reason == "prepare_only" and r1.reason == "prepare_only", (r2.reason, r2.payload)
    assert info2["lowered"].get("direct") is True
    assert info2["onnx_sha256"] == info1["onnx_sha256"] and info2["cases"] == info1["cases"]


# ---------------------------------------------------------------- 분기·캐시(toy)

V2_BOX = """(vnnlib-version <2.0>)
(declare-network N
  (declare-input X float32 [1,2])
  (declare-output Y float32 [1,2]))
(assert (and (>= X[0,0] -1.0) (<= X[0,0] 1.0)))
(assert (and (>= X[0,1] -0.5) (<= X[0,1] 0.5)))
"""
V2_LINEAR = V2_BOX + "(assert (or (<= Y[0,0] Y[0,1]) (>= Y[0,1] 2.0)))\n"
V2_EXPR = V2_BOX + "(assert (<= (+ Y[0,0] X[0,0]) 0.0))\n"  # 입력이 섞인 원자 → 식 노드 → 합성 경로


def _net(path: Path, n_in: int = 2, n_out: int = 2, opset: int = 9, elem=TensorProto.FLOAT) -> None:
    W = helper.make_tensor("W", TensorProto.FLOAT, [n_in, n_out], np.arange(n_in * n_out, dtype=np.float32) / 4 - 0.3)
    nodes = [helper.make_node("MatMul", ["X", "W"], ["H"]), helper.make_node("Relu", ["H"], ["Y"])]
    g = helper.make_graph(
        nodes, "toy", [helper.make_tensor_value_info("X", elem, [1, n_in])], [helper.make_tensor_value_info("Y", elem, [1, n_out])], [W]
    )
    m = helper.make_model(g, opset_imports=[helper.make_opsetid("", opset)])
    m.ir_version = 8
    onnx.save(m, str(path))


def _bench(tmp_path: Path, text: str, **net_kw) -> Path:
    (tmp_path / "vnnlib").mkdir()
    (tmp_path / "onnx").mkdir()
    (tmp_path / "vnnlib" / "p.vnnlib").write_text(text, encoding="utf-8")
    _net(tmp_path / "onnx" / "n.onnx", **net_kw)
    return tmp_path


def test_direct_path_uses_original_onnx_and_cache(tmp_path):
    d = _bench(tmp_path, V2_LINEAR)
    L = vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    assert L.scope.get("direct") is True and L.scope["extra_outputs"] == 0 and L.scope["substituted"] == 0
    assert Path(L.composite_onnx_path) == d / "onnx" / "n.onnx"
    assert not list((tmp_path / "cache").glob("*.onnx"))  # 합성본을 만들지 않는다
    assert [im["idx"] for im in L.input_map] == [[0, 1]] and L.output_map[0]["offset"] == 0
    ((box, objs),) = vnnlib._cases(L.vnnlib1_text, 2, 2)
    assert box.lo.tolist() == [-1.0, -0.5] and box.hi.tolist() == [1.0, 0.5] and len(objs) == 2
    meta = json.loads(next((tmp_path / "cache").glob("*.json")).read_text(encoding="utf-8"))
    assert meta["mode"] == "direct"
    L2 = vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")  # 캐시 재사용
    assert L2.scope == L.scope and L2.vnnlib1_text == L.vnnlib1_text and Path(L2.composite_onnx_path) == d / "onnx" / "n.onnx"


def test_direct_path_old_cache_without_mode_is_not_reused(tmp_path):
    """20-2 전의 sidecar(mode 없음, 단일 망도 합성)는 망 1개면 다시 환원한다 — 옛 합성본으로 돌지 않게."""
    d = _bench(tmp_path, V2_LINEAR)
    L = vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    side = next((tmp_path / "cache").glob("*.json"))
    meta = json.loads(side.read_text(encoding="utf-8"))
    del meta["mode"]
    meta["scope"].pop("direct")
    side.write_text(json.dumps(meta), encoding="utf-8")
    side.with_suffix(".onnx").write_bytes(b"stale composite")
    L2 = vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    assert L2.scope.get("direct") is True and Path(L2.composite_onnx_path) == d / "onnx" / "n.onnx"
    assert L2.scope["cache_key"] == L.scope["cache_key"]


def test_expression_atom_falls_back_to_composite(tmp_path):
    d = _bench(tmp_path, V2_EXPR, opset=13)
    L = vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    assert "direct" not in L.scope and L.scope["extra_outputs"] == 1
    assert Path(L.composite_onnx_path).parent == tmp_path / "cache" and Path(L.composite_onnx_path).exists()
    assert json.loads(next((tmp_path / "cache").glob("*.json")).read_text(encoding="utf-8"))["mode"] == "composite"


def test_direct_path_rejects_shape_or_type_mismatch(tmp_path):
    d = _bench(tmp_path, V2_LINEAR, n_in=3)  # 선언 입력 2개, 망 입력 3개
    with pytest.raises(vnnlib.UnsupportedSpec, match="declared input"):
        vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    _net(d / "onnx" / "n.onnx", n_out=3)  # 선언 출력 2개, 망 출력 3개
    with pytest.raises(vnnlib.UnsupportedSpec, match="declared output"):
        vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    _net(d / "onnx" / "n.onnx", elem=TensorProto.DOUBLE)
    with pytest.raises(vnnlib.UnsupportedSpec, match="not float32"):
        vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")


def test_hidden_declaration_is_unsupported(tmp_path):
    text = V2_LINEAR.replace("(declare-output Y float32 [1,2]))", '(declare-hidden H float32 [1,2] "H")\n  (declare-output Y float32 [1,2]))')
    d = _bench(tmp_path, text)
    with pytest.raises(vnnlib.UnsupportedSpec, match="declare-hidden"):
        vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")


def test_direct_path_run_matches_v1_run(tmp_path):
    """같은 문제의 1.0 명세와 2.0 명세를 run_instance로 돌리면 판정·L·반례가 같다(옛 opset 9 망 — 20-2 전에는 합성 뒤 opset 13)."""
    from nn_verifier.run import run_instance

    d = _bench(tmp_path, V2_LINEAR, opset=9)
    v1 = tmp_path / "vnnlib" / "p1.vnnlib"
    low = vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    v1.write_text(low.vnnlib1_text, encoding="utf-8")
    r2, c2, i2 = run_instance(str(d / "onnx" / "n.onnx"), str(d / "vnnlib" / "p.vnnlib"), timeout=20.0, vnncomp_out=str(tmp_path / "o2.txt"))
    r1, c1, i1 = run_instance(str(d / "onnx" / "n.onnx"), str(v1), timeout=20.0, vnncomp_out=str(tmp_path / "o1.txt"))
    assert r2.status == r1.status and r2.reason == r1.reason and i2["onnx_sha256"] == i1["onnx_sha256"]
    assert r2.payload.get("bound") == r1.payload.get("bound")
    if r1.payload.get("counterexample"):
        assert r2.payload["counterexample"] == r1.payload["counterexample"]
        o2 = (tmp_path / "o2.txt").read_text(encoding="utf-8").splitlines()
        assert o2[0] == "sat" and o2[1].startswith("X ")  # 2.0 텍스트 할당 형식(텐서 이름) 유지


def test_single_disjunct_or_and_zero_bound(tmp_path):
    """항이 하나뿐인 or 안의 입력 범위도 상자로 읽고(test 벤치마크 2.0 꼴), 경계 0은 −0.0이 아니라 0.0으로 쓴다."""
    text = """(vnnlib-version <2.0>)
(declare-network N
  (declare-input X float32 [1,2])
  (declare-output Y float32 [1,2]))
(assert (or
  (and (>= X[0,0] 0.0) (<= X[0,0] 1.0) (>= X[0,1] -0.5) (<= X[0,1] 0) (>= Y[0,0] 100.0))
))
"""
    d = _bench(tmp_path, text)
    L = vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    assert L.scope.get("direct") is True
    ((box, objs),) = vnnlib._cases(L.vnnlib1_text, 2, 2)
    assert box.lo.tolist() == [0.0, -0.5] and box.hi.tolist() == [1.0, 0.0] and len(objs) == 1
    # 환원 텍스트의 경계 0은 '0.0'으로 쓴다 — 그 뒤 부호 비트는 1.0 파서가 정한다(1.0 명세를 읽을 때와 같은 파서라 두 경로가 같다)
    assert "(assert (>= X_0 0.0))" in L.vnnlib1_text and "(assert (<= X_1 0.0))" in L.vnnlib1_text


# ---------------------------------------------------------------- 규칙 3: 상자 여러 개(`or` 안의 입력 원자 — acasxu prop_6 꼴)

V2_TWO_BOXES = """(vnnlib-version <2.0>)
(declare-network N
  (declare-input X float32 [1,2])
  (declare-output Y float32 [1,2]))
(assert (or
  (and (<= X[0,0] 1.0) (>= X[0,0] 0.0) (<= X[0,1] 0.5) (>= X[0,1] -0.5) (>= Y[0,0] 3.0))
  (and (<= X[0,0] 0.0) (>= X[0,0] -1.0) (<= (* 2.0 X[0,1]) 1.0) (> X[0,1] -0.5) (<= Y[0,1] Y[0,0]))
))
"""
V1_TWO_BOXES = """(declare-const X_0 Real)
(declare-const X_1 Real)
(declare-const Y_0 Real)
(declare-const Y_1 Real)
(assert (or
  (and (<= X_0 1.0) (>= X_0 0.0) (<= X_1 0.5) (>= X_1 -0.5) (>= Y_0 3.0))
  (and (<= X_0 0.0) (>= X_0 -1.0) (<= X_1 0.5) (>= X_1 -0.5) (<= Y_1 Y_0))
))
"""


def test_direct_path_multiple_boxes(tmp_path):
    """최상위 or 두 항이 각자 입력 범위 + 출력 원자: 직접 경로, case 2개, 같은 내용의 1.0 텍스트와 compare_pair가 same."""
    (tmp_path / "v2").mkdir()
    d2 = _bench(tmp_path / "v2", V2_TWO_BOXES)
    L = vnnlib2.lower(d2 / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    assert L.scope.get("direct") is True and L.scope["extra_outputs"] == 0 and L.scope["or_input_atoms"] == 8
    cases = vnnlib._cases(L.vnnlib1_text, 2, 2)
    assert [(b.lo.tolist(), b.hi.tolist()) for b, _ in cases] == [([0.0, -0.5], [1.0, 0.5]), ([-1.0, -0.5], [0.0, 0.5])]
    assert [[o.C.tolist() for o in objs] for _, objs in cases] == [[[[-1.0, 0.0]]], [[[-1.0, 1.0]]]]
    assert [[o.d.tolist() for o in objs] for _, objs in cases] == [[[-3.0]], [[0.0]]]
    d1 = tmp_path / "v1"
    (d1 / "vnnlib").mkdir(parents=True)
    (d1 / "vnnlib" / "p.vnnlib").write_text(V1_TWO_BOXES, encoding="utf-8")
    r = _probe().compare_pair(d1, d2, "onnx/n.onnx", "vnnlib/p.vnnlib", tmp_path / "cache2")
    assert r["status"] == "same" and r["direct"] == 1 and r["cases_v1"] == r["cases_v2"] == 2 and r["rows_same"] == 1, r


def test_direct_path_box_missing_in_one_term(tmp_path):
    """or 항 하나에 X[0,1] 범위가 빠지면 1.0 파서가 거부 → UnsupportedSpec."""
    text = V2_TWO_BOXES.replace("(<= (* 2.0 X[0,1]) 1.0) (> X[0,1] -0.5) ", "")
    d = _bench(tmp_path, text)
    with pytest.raises(vnnlib.UnsupportedSpec, match="input bounds missing"):
        vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")


def test_direct_path_top_level_boxes_text_unchanged(tmp_path):
    """최상위에 범위가 다 있는 명세(`or` 안 입력 원자 없음)는 규칙 3에서도 텍스트가 종전 꼴(경계 줄 2개씩 + 출력 행)."""
    d = _bench(tmp_path, V2_LINEAR)
    L = vnnlib2.lower(d / "vnnlib" / "p.vnnlib", "onnx/n.onnx", cache_dir=tmp_path / "cache")
    assert "or_input_atoms" not in L.scope
    assert sum(1 for ln in L.vnnlib1_text.splitlines() if ln.startswith("(assert (>= X_") or ln.startswith("(assert (<= X_")) == 4


def test_acasxu_prop6_multiple_boxes(tmp_path):
    """acasxu_2023 prop_6(입력 상자 2개): 1.0 대 2.0 same · direct · case 수 같음, run_instance(prepare_only)가 error 없이 끝남."""
    from nn_verifier.run import run_instance

    m = _probe()
    d1, d2, pairs = m.pairs_of("acasxu_2023")
    if d1 is None or d2 is None:
        pytest.skip("acasxu_2023: 1.0 or 2.0 folder not downloaded")
    hits = [(o, v) for o, v in pairs if "prop_6" in v]
    if not hits:
        pytest.skip("acasxu_2023: no prop_6 pair")
    o, v = hits[0]
    r = m.compare_pair(d1, d2, o, v, tmp_path / "cache")
    assert r["status"] == "same" and r["direct"] == 1 and r["cases_v1"] == r["cases_v2"] == 2, r
    from nn_verifier.io.vnncomp import resolve_path

    r2, _, info = run_instance(str(d2 / o), str(resolve_path(d2 / v)), prepare_only=True, timeout=30.0)
    assert r2.reason == "prepare_only" and info["cases"] == 2 and info["lowered"].get("direct") is True, (r2.reason, r2.payload)
