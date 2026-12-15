"""순서 9d·9e 탐침 인자 연결(HANDOFF-07 §6.3·§7.3): acas_run.py·split_compare.py의 --leaf·--cand-extra·--local-search가
기본값이 아닐 때만 opts에 들어가고(생략 = 프리셋 opts 그대로 → CONFIG 불변; 9e 채택 뒤 acasxu_2023 프리셋은 local_search를 이미 켬), run_benchmark CSV의 CONFIG 열에 남으며,
leaf_stats_table.py가 그 결과 폴더를 읽는지 본다. 벤치마크 없이 toy만 쓴다."""

from __future__ import annotations

import csv
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import acas_run  # noqa: E402
import leaf_stats_table  # noqa: E402
from probe_opts import search_opts  # noqa: E402
from nn_verifier.io.vnncomp import presets_to_opts, run_benchmark  # noqa: E402

NEW_KEYS = {"leaf", "leaf_max", "leaf_time", "backend", "cand_extra", "local_search", "local_search_frac"}


def _opts(argv):
    ap = acas_run.build_parser()
    return acas_run.make_opts(ap.parse_args(argv), ap)


def test_probe_opts_default_unchanged():
    base = presets_to_opts("acasxu_2023")
    assert _opts([]) == base
    assert _opts(["--cand-extra", "none", "--leaf", "none"]) == base
    # 순서 9e 채택(§7.4): 프리셋이 local_search·local_search_frac을 이미 담는다 — 탐침 --local-search는 같은 opts(CONFIG 불변)
    assert NEW_KEYS & set(base) == {"local_search", "local_search_frac"}
    assert (base["local_search"], base["local_search_frac"]) == (True, 0.05)
    assert _opts(["--local-search"]) == base


def test_probe_opts_values():
    o = _opts(["--leaf", "milp", "--leaf-max", "12", "--leaf-time", "5", "--backend", "scip", "--child-steps", "2"])
    assert (o["leaf"], o["leaf_max"], o["leaf_time"], o["backend"], o["child_steps"]) == ("milp", 12, 5.0, "scip", 2)
    o = _opts(["--leaf", "z3"])  # 하위 인자 생략 = run.py 기본값
    assert (o["leaf"], o["leaf_max"], o["leaf_time"], o["backend"]) == ("z3", 40, None, "highs")
    o = _opts(["--cand-extra", "upper,rows", "--local-search"])
    assert o["cand_extra"] == "rows,upper" and o["local_search"] is True and o["local_search_frac"] == 0.05
    assert "leaf" not in o
    assert _opts(["--local-search", "--local-search-frac", "0.1"])["local_search_frac"] == 0.1
    for bad in (["--leaf-max", "12"], ["--backend", "scip"], ["--local-search-frac", "0.1"], ["--cand-extra", "bogus"]):
        with pytest.raises(SystemExit):
            _opts(bad)


def test_probe_only_names(tmp_path):
    ap = acas_run.build_parser()
    a = ap.parse_args(["--only-names", "1_3:prop_2, 5_3:prop_2,ACASXU_run2a_1_5_batch_2000__prop_2"])
    assert acas_run.select_only(a) == {f"ACASXU_run2a_{n}_batch_2000__prop_2" for n in ("1_3", "1_5", "5_3")}
    prev = tmp_path / "prev.csv"  # --only-from과 함께면 교집합
    prev.write_text(
        "CATEGORY,ONNX,VNNLIB,PREPARE_RUNTIME,RESULT_STR,RUNTIME,STATUS_REASON,CONFIG\n"
        "a,ACASXU_run2a_1_3_batch_2000.onnx.gz,prop_2.vnnlib.gz,0,timeout,1,timeout,x\n"
        "a,ACASXU_run2a_2_2_batch_2000.onnx.gz,prop_2.vnnlib.gz,0,timeout,1,timeout,x\n",
        encoding="utf-8",
    )
    a = ap.parse_args(["--only-from", str(prev), "--only-names", "1_3:prop_2,1_5:prop_2"])
    assert acas_run.select_only(a) == {"ACASXU_run2a_1_3_batch_2000__prop_2"}


def test_probe_config_and_table(tmp_path, toy_paths, capsys):
    onnx, vnnlib = toy_paths
    bench = tmp_path / "toybench"
    bench.mkdir()
    shutil.copy(onnx, bench / onnx.name)
    shutil.copy(vnnlib, bench / vnnlib.name)
    (bench / "instances.csv").write_text(f"{onnx.name},{vnnlib.name},20\n", encoding="utf-8")
    ap = acas_run.build_parser()
    extra = search_opts(ap.parse_args(["--leaf", "milp", "--cand-extra", "rows,upper", "--local-search"]), ap)
    out_csv, res = tmp_path / "toy_9d.csv", tmp_path / "toy_9d"
    run_benchmark(bench, {**presets_to_opts("toy"), **extra}, out_csv, results_dir=res, workers=1)
    row = list(csv.DictReader(out_csv.open(encoding="utf-8")))[0]
    assert row["RESULT_STR"] == "unsat"
    cfg = dict(kv.split("=", 1) for kv in row["CONFIG"].split(";"))
    assert (cfg["leaf"], cfg["leaf_max"], cfg["backend"], cfg["cand_extra"], cfg["local_search"]) == ("milp", "40", "highs", "rows,upper", "True")
    for kind in ("leaf", "cand", "local"):
        rows, info = leaf_stats_table.read_rows(res, kind)
        assert info["files"] == 1 and info["cases"] == 1
        assert len(rows) + info["no_record_on"] == 1 and info["no_record_off"] == 0
    rows, _ = leaf_stats_table.read_rows(res, "leaf")  # toy 프리셋(inter ibp): 뿌리 L ≤ 0 → 잎 MILP가 뿌리에서 증명(root_leaf)
    assert len(rows) == 1 and rows[0]["reason"] == "root_leaf" and rows[0]["proved"] == 1
    r = rows[0]
    assert r["calls"] >= r["applicable"] == r["proved"] + r["falsified"] + r["rejected"] + r["timeouts"] + r["undecided"]
    assert leaf_stats_table.main(["--results-dir", str(res), "--kind", "leaf", "--out", str(tmp_path / "t.csv")]) == 0
    assert "TOTAL" in (tmp_path / "t.csv").read_text(encoding="utf-8")
