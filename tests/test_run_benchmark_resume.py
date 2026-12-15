"""순서 7c — 이어 달리기(resume, H4-8): run_benchmark(resume=True)는 기존 CSV의 (ONNX, VNNLIB) 쌍을 건너뛰고 빠진 인스턴스만
돌려 머리행 없이 덧붙인다. toy 모델 1개 + vnnlib 사본 2개(이름이 달라 재개 열쇠가 다르다)로 만든 임시 벤치마크를 쓴다."""

from __future__ import annotations

import csv
import shutil

from nn_verifier.io.vnncomp import CSV_HEADER, presets_to_opts, run_benchmark


def test_run_benchmark_resume(tmp_path, toy_paths):
    onnx, vnnlib = toy_paths
    bench = tmp_path / "toybench"
    bench.mkdir()
    shutil.copy(onnx, bench / onnx.name)
    shutil.copy(vnnlib, bench / "toyA.vnnlib")
    shutil.copy(vnnlib, bench / "toyB.vnnlib")
    (bench / "instances.csv").write_text(f"{onnx.name},toyA.vnnlib,10\n{onnx.name},toyB.vnnlib,10\n", encoding="utf-8")
    opts = presets_to_opts("toy")
    out_csv, res_dir = tmp_path / "toy.csv", tmp_path / "res"
    stem = onnx.name.split(".")[0]

    run_benchmark(bench, opts, out_csv, limit=1, results_dir=res_dir, workers=1)  # 중단된 실행을 흉내: 첫 인스턴스만
    rows = list(csv.reader(out_csv.read_text(encoding="utf-8").splitlines()))
    assert rows[0] == CSV_HEADER and len(rows) == 2 and rows[1][2] == "toyA.vnnlib"
    (res_dir / f"{stem}__toyA.json").unlink()  # 재실행되면 다시 생기므로, 건너뛰었는지 확인하는 표지

    run_benchmark(bench, opts, out_csv, results_dir=res_dir, workers=1, resume=True)
    lines = out_csv.read_text(encoding="utf-8").splitlines()
    rows = list(csv.reader(lines))
    assert len(lines) == 3 and sum(r == CSV_HEADER for r in rows) == 1  # 머리행 1번 + 2행
    assert [r[2] for r in rows[1:]] == ["toyA.vnnlib", "toyB.vnnlib"]
    assert all(r[4] == "unsat" for r in rows[1:])
    assert (res_dir / f"{stem}__toyB.json").exists()  # 빠진 인스턴스만 돌았다
    assert not (res_dir / f"{stem}__toyA.json").exists()  # 이미 있던 쌍은 건너뛰었다

    run_benchmark(bench, opts, out_csv, results_dir=res_dir, workers=1, resume=True)  # 다 끝난 CSV: 아무것도 덧붙이지 않는다
    assert out_csv.read_text(encoding="utf-8").splitlines() == lines


def test_run_benchmark_resume_subfolders(tmp_path, toy_paths):
    """DECISIONS -137: safenlp_2024처럼 `onnx/<폴더>/`·`vnnlib/<폴더>/` 두 곳에 같은 파일 이름이 있어도 두 인스턴스가 모두 돌고,
    결과 파일이 따로 남고(종전: 두 번째가 덮어씀), CSV 열에 하위 폴더가 남아 resume·대조·채점 키(instance_stem)가 복원된다."""
    import sys
    from pathlib import Path

    from nn_verifier.io.vnncomp import instance_stem, organizer_ce_name, read_instances

    onnx, vnnlib = toy_paths
    bench = tmp_path / "subbench"
    for sub in ("medical", "ruarobot"):
        (bench / "onnx" / sub).mkdir(parents=True)
        (bench / "vnnlib" / sub).mkdir(parents=True)
        shutil.copy(onnx, bench / "onnx" / sub / "net.onnx")
        shutil.copy(vnnlib, bench / "vnnlib" / sub / "prop.vnnlib")
    (bench / "instances.csv").write_text(
        "onnx/medical/net.onnx,vnnlib/medical/prop.vnnlib,5\n./onnx/ruarobot/net.onnx,./vnnlib/ruarobot/prop.vnnlib,5\n", encoding="utf-8"
    )
    opts = presets_to_opts("toy")
    out_csv, res_dir = tmp_path / "sub.csv", tmp_path / "res"
    want = ["medical_net__medical_prop", "ruarobot_net__ruarobot_prop"]
    assert [instance_stem(o, v) for o, v, _ in read_instances(bench / "instances.csv")] == want

    run_benchmark(bench, opts, out_csv, limit=1, results_dir=res_dir, workers=1)  # 중단된 실행을 흉내: 첫 인스턴스만
    run_benchmark(bench, opts, out_csv, results_dir=res_dir, workers=1, resume=True)  # 같은 파일 이름의 두 번째도 돈다
    rows = list(csv.reader(out_csv.read_text(encoding="utf-8").splitlines()))
    assert rows[0] == CSV_HEADER and len(rows) == 3
    assert [(r[1], r[2]) for r in rows[1:]] == [
        ("onnx/medical/net.onnx", "vnnlib/medical/prop.vnnlib"),
        ("onnx/ruarobot/net.onnx", "vnnlib/ruarobot/prop.vnnlib"),
    ]
    assert all(r[4] == "unsat" for r in rows[1:])
    assert [instance_stem(r[1], r[2]) for r in rows[1:]] == want  # CSV 열 → 같은 키
    for k in want:  # 결과 파일이 따로 남는다
        assert (res_dir / f"{k}.json").is_file() and (res_dir / f"{k}.out.txt").is_file()

    before = out_csv.read_text(encoding="utf-8")
    run_benchmark(bench, opts, out_csv, results_dir=res_dir, workers=1, resume=True)  # 다 끝남: 0개 실행
    assert out_csv.read_text(encoding="utf-8") == before

    # 대조(vnncomp_compare)·정답표(vnncomp_truth)의 키 = 우리 CSV 열 키 = 주최 측 경로 키; 반례 이름은 주최 측 규칙
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts" / "tools"))
    import vnncomp_truth as vt

    assert [vt.instance_key(r[1], r[2]) for r in rows[1:]] == want
    org = "vnncomp2026_benchmarks/benchmarks/subbench/1.0"
    assert vt.instance_key(f"{org}/onnx/medical/net.onnx", f"{org}/vnnlib/medical/prop.vnnlib") == want[0]
    assert (
        vt.ce_path(tmp_path, "tool", "safenlp_2024", f"{org}/onnx/medical/net.onnx", f"{org}/vnnlib/medical/prop.vnnlib", 2026).name
        == "medical_net_prop.counterexample.gz"
    )
    assert organizer_ce_name("subbench", rows[2][1], rows[2][2]) == "net_prop.counterexample.gz"  # safenlp 밖은 접두 없음
