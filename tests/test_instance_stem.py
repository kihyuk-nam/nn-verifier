"""DECISIONS -123 — 인스턴스별 result.json·out.txt 이름(`instance_stem`): `.gz`를 뗀 뒤 마지막 확장자만 제거하므로 이름에 '.'이 든
인스턴스(relusplitter `d0_eps_0.04_…`)끼리 서로 다른 파일을 얻고, scoring_9f.py의 탐색 이름(`Path(onnx).stem`)과 같다.
DECISIONS -137(-135 채택): `onnx/`·`vnnlib/` 아래 하위 폴더가 있으면 `<폴더>_<줄기>`(safenlp_2024 medical/·ruarobot/ 겹침 해소),
없으면 종전 키 그대로; 주최 측 반례 이름(organizer_ce_name, safenlp만 접두); CSV 열(instance_csv_names)에서 같은 키 복원.
보장하는 것: 이 줄기 규칙뿐. 보장하지 않는 것: 실제 verify·채점 실행(여기서는 하지 않는다)."""

from __future__ import annotations

import csv
from pathlib import Path

import pytest

from nn_verifier.io.vnncomp import benchmark_dir, instance_csv_names, instance_stem, organizer_ce_name


def test_instance_stem_dots():
    # relusplitter_2026: 종전 split('.')[0]는 둘 다 "model_0_0__d0_eps_0"으로 잘라 같은 파일을 덮어썼다
    a = instance_stem(Path("onnx/model_0_0.onnx.gz"), Path("vnnlib/d0_eps_0.04_sample_18_label_3.vnnlib.gz"))
    b = instance_stem(Path("onnx/model_0_0.onnx.gz"), Path("vnnlib/d0_eps_0.06_sample_18_label_4.vnnlib.gz"))
    assert a == "model_0_0__d0_eps_0.04_sample_18_label_3"
    assert b == "model_0_0__d0_eps_0.06_sample_18_label_4"
    assert a != b
    v = instance_stem("model_0_0~d0_eps_0.04_sample_18_label_3~pct0.2~cnt25~seed157191271.onnx.gz", "d0_eps_0.04_sample_18_label_3.vnnlib.gz")
    assert v == "model_0_0~d0_eps_0.04_sample_18_label_3~pct0.2~cnt25~seed157191271__d0_eps_0.04_sample_18_label_3"
    # scoring_9f.py의 탐색 이름과 같은 꼴: .gz 없는 instances.csv 경로의 Path.stem
    onnx, vnn = "onnx/model_0_0~d0_eps_0.04_sample_18_label_3~pct0.2~cnt25~seed157191271.onnx", "vnnlib/d0_eps_0.04_sample_18_label_3.vnnlib"
    assert instance_stem(onnx + ".gz", vnn + ".gz") == f"{Path(onnx).stem}__{Path(vnn).stem}" == instance_stem(onnx, vnn)
    # '.'이 없는 이름(ACAS·yolo·cora)은 종전 꼴 그대로 → 기존 CSV·--only 키 불변
    assert instance_stem(Path("ACASXU_run2a_1_1_batch_2000.onnx.gz"), Path("prop_1.vnnlib.gz")) == "ACASXU_run2a_1_1_batch_2000__prop_1"
    assert instance_stem("mnist-point.onnx", "mnist-img0.vnnlib") == "mnist-point__mnist-img0"


# ---------------------------------------------------------------- DECISIONS -137(-135 채택): 하위 폴더를 키에 포함


def test_instance_stem_subfolder():
    # safenlp_2024: medical/·ruarobot/에 같은 파일 이름 → 종전 키가 겹쳤다
    m = instance_stem("onnx/medical/perturbations_0.onnx.gz", "vnnlib/medical/hyperrectangle_1008.vnnlib")
    r = instance_stem("onnx/ruarobot/perturbations_0.onnx", "vnnlib/ruarobot/hyperrectangle_1008.vnnlib.gz")
    assert m == "medical_perturbations_0__medical_hyperrectangle_1008"
    assert r == "ruarobot_perturbations_0__ruarobot_hyperrectangle_1008"
    # `./` 접두·절대 경로(가장 오른쪽 onnx/vnnlib 구성 요소 뒤만)·Windows 구분자
    assert instance_stem("./onnx/medical/perturbations_0.onnx", "./vnnlib/medical/hyperrectangle_1008.vnnlib") == m
    absp = "C:/x/onnx/benchmarks/safenlp_2024/1.0"  # 더 위에 `onnx` 폴더가 있어도 가장 오른쪽 것을 쓴다
    assert instance_stem(f"{absp}/onnx/medical/perturbations_0.onnx.gz", f"{absp}/vnnlib/medical/hyperrectangle_1008.vnnlib.gz") == m
    assert (
        instance_stem(
            Path(absp) / "onnx" / "medical" / "perturbations_0.onnx.gz", Path(absp) / "vnnlib" / "medical" / "hyperrectangle_1008.vnnlib.gz"
        )
        == m
    )
    assert (
        instance_stem(
            "C:\\b\\safenlp_2024\\1.0\\onnx\\medical\\perturbations_0.onnx.gz",
            "C:\\b\\safenlp_2024\\1.0\\vnnlib\\medical\\hyperrectangle_1008.vnnlib.gz",
        )
        == m
    )
    # 주최 측 results.csv 경로(버전 폴더는 onnx/ 앞이라 키에 들지 않음)
    assert (
        instance_stem(
            "vnncomp2026_benchmarks/benchmarks/safenlp_2024/2.0/onnx/medical/perturbations_0.onnx",
            "vnncomp2026_benchmarks/benchmarks/safenlp_2024/2.0/vnnlib/medical/hyperrectangle_1008.vnnlib",
        )
        == m
    )
    # 겹 폴더·한쪽만 폴더(soundnessbench: vnnlib/properties)·양쪽 다른 폴더
    assert instance_stem("onnx/a/b/net.onnx", "vnnlib/p.vnnlib") == "a_b_net__p"
    assert instance_stem("onnx/model.onnx", "vnnlib/properties/property_000.vnnlib") == "model__properties_property_000"
    assert instance_stem("onnx/x/net.onnx", "vnnlib/y/z/p.vnnlib") == "x_net__y_z_p"
    # 하위 폴더 없음·anchor 없음(파일 이름만, 벤치마크 바로 아래, anchor 없는 상대 폴더) → 종전 꼴
    assert instance_stem("onnx/ACASXU_run2a_1_1_batch_2000.onnx", "vnnlib/prop_1.vnnlib") == "ACASXU_run2a_1_1_batch_2000__prop_1"
    assert instance_stem("C:/b/test/test_nano.onnx.gz", "C:/b/test/test_nano.vnnlib.gz") == "test_nano__test_nano"
    assert instance_stem("medical/perturbations_0.onnx.gz", "medical/hyperrectangle_1008.vnnlib") == "perturbations_0__hyperrectangle_1008"
    assert instance_stem("vnnlib/net.onnx", "onnx/p.vnnlib") == "net__p"  # anchor는 쪽마다(onnx 쪽은 `onnx`, vnnlib 쪽은 `vnnlib`)
    # CSV 열(instance_csv_names): 하위 폴더가 있으면 anchor부터, 없으면 파일 이름 → instance_stem(열) == instance_stem(경로)
    p_on = Path(absp) / "onnx" / "medical" / "perturbations_0.onnx.gz"
    p_vn = Path(absp) / "vnnlib" / "medical" / "hyperrectangle_1008.vnnlib.gz"
    cols = instance_csv_names(p_on, p_vn)
    assert cols == ("onnx/medical/perturbations_0.onnx.gz", "vnnlib/medical/hyperrectangle_1008.vnnlib.gz")
    assert instance_stem(*cols) == m
    a_on, a_vn = Path("C:/b/acas/onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz"), Path("C:/b/acas/vnnlib/prop_1.vnnlib.gz")
    assert instance_csv_names(a_on, a_vn) == (a_on.name, a_vn.name)  # 다른 벤치마크 CSV 비트 동일
    s_on, s_vn = Path("C:/b/sb/onnx/model.onnx.gz"), Path("C:/b/sb/vnnlib/properties/property_000.vnnlib.gz")
    assert instance_csv_names(s_on, s_vn) == ("model.onnx.gz", "vnnlib/properties/property_000.vnnlib.gz")
    assert instance_stem(*instance_csv_names(s_on, s_vn)) == instance_stem(s_on, s_vn) == "model__properties_property_000"


def test_organizer_ce_name():
    base = "vnncomp2026_benchmarks/benchmarks/safenlp_2024/2.0"
    assert (
        organizer_ce_name("safenlp_2024", f"{base}/onnx/medical/perturbations_0.onnx", f"{base}/vnnlib/medical/hyperrectangle_1008.vnnlib")
        == "medical_perturbations_0_hyperrectangle_1008.counterexample.gz"
    )
    assert (
        organizer_ce_name("safenlp_2024", "onnx/ruarobot/perturbations_0.onnx.gz", "vnnlib/ruarobot/hyperrectangle_257.vnnlib.gz")
        == "ruarobot_perturbations_0_hyperrectangle_257.counterexample.gz"
    )
    # safenlp 밖: 접두 없음, 하위 폴더도 이름에 넣지 않음(주최 측 net·prop = Path.stem)
    assert (
        organizer_ce_name("soundnessbench_2026", "onnx/model.onnx", "vnnlib/properties/property_000.vnnlib") == "model_property_000.counterexample.gz"
    )
    assert (
        organizer_ce_name("acasxu_2023", "onnx/ACASXU_run2a_1_1_batch_2000.onnx.gz", "vnnlib/prop_1.vnnlib")
        == "ACASXU_run2a_1_1_batch_2000_prop_1.counterexample.gz"
    )
    assert (
        organizer_ce_name("relusplitter_2026", "onnx/model_0_0.onnx", "vnnlib/d0_eps_0.04_sample_18_label_3.vnnlib")
        == "model_0_0_d0_eps_0.04_sample_18_label_3.counterexample.gz"
    )
    with pytest.raises(ValueError):  # 주최 측은 medical 아니면 ruarobot을 assert
        organizer_ce_name("safenlp_2024", "onnx/other/perturbations_0.onnx", "vnnlib/other/h.vnnlib")


def _instances(name: str) -> list[list[str]]:
    d = benchmark_dir(name, 2026)
    if d is None or not (d / "instances.csv").is_file():
        pytest.skip(f"{name} (2026) not cloned — see benchmarks/README.md")
    return [r for r in csv.reader(open(d / "instances.csv", newline="", encoding="utf-8")) if r and not r[0].startswith("#")]


def test_instance_stem_real_benchmarks():
    """safenlp_2024: 1,080개 키가 모두 다름(종전 규칙 1,054개); acasxu_2023: 키가 종전 `<stem>__<stem>`과 같음."""
    rows = _instances("safenlp_2024")
    keys = [instance_stem(o.strip(), v.strip()) for o, v, *_ in rows]
    assert len(keys) == 1080 and len(set(keys)) == 1080
    assert len({f"{Path(o.strip()).stem}__{Path(v.strip()).stem}" for o, v, *_ in rows}) == 1054  # 종전 규칙의 겹침(26쌍)
    assert "medical_perturbations_0__medical_hyperrectangle_1008" in keys
    rows = _instances("acasxu_2023")
    assert [instance_stem(o.strip(), v.strip()) for o, v, *_ in rows] == [f"{Path(o.strip()).stem}__{Path(v.strip()).stem}" for o, v, *_ in rows]
