"""HANDOFF-15 15-1 T1 요인 표 스크립트(scripts/tools/h15_T1_table.py) — 합성 CSV(found 패턴을 아는 16 cfg × 17건)로 집계·표 확인."""

from __future__ import annotations

import csv
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

import h15_T1_table as T  # noqa: E402
from attack_compare_bench import cfg_slug, cfg_str  # noqa: E402
from nn_verifier.io.vnncomp import instance_stem  # noqa: E402

EPS = [1, 3, 3, 3, 5, 10, 3, 5, 5, 10, 15, 3, 5, 3, 5, 3, 5]  # results/15/missed17.csv와 같은 분포(≤3: 8, >3: 9)
COLS = ["instance", "attack", "found", "recheck_pass", "time_s", "restarts", "U_best", "stop", "cases", "truth", "cfg", "first_found_s"]
CIA = ("clip-ibp", "adam:0.25,0.99")


def _make(tmp: Path, skip_cfgs: int = 0, keep_rows: int | None = None) -> tuple[Path, Path, list[str]]:
    """패턴: (clip-ibp, adam) 두 조합은 17건 모두 찾음(…|sample 첫 행만 recheck 실패), identity|apgd|vertex는 eps > 3 9건만 찾음."""
    only = tmp / "missed17.csv"
    keys = []
    with open(only, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["net", "idx", "eps", "vnnlib", "onnx", "truth", "ours", "U_best"])
        for i, e in enumerate(EPS):
            vn, ox = f"model_{30 + i}_idx_{i}_eps_{e}.00000.vnnlib.gz", f"net{30 + i}.onnx.gz"
            w.writerow([30 + i, i, e, vn, ox, "sat", "unknown", 100])
            keys.append(instance_stem(ox, vn))
    rd = tmp / "res"
    rd.mkdir()
    for c in T.all_combos()[skip_cfgs:]:
        with open(rd / f"T1_{cfg_slug(c)}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(COLS)
            for i, (k, e) in enumerate(zip(keys, EPS)):
                if keep_rows is not None and i >= keep_rows:
                    break
                found = c[:2] == CIA or (c == ("identity", "apgd", "vertex") and e > 3)
                rp = found and not (c == CIA + ("sample",) and i == 0)
                w.writerow(
                    [
                        k,
                        "adam",
                        int(found),
                        int(rp),
                        "60.0",
                        3,
                        "-1" if found else f"{50 + i}",
                        "found" if found else "time",
                        1,
                        "sat",
                        cfg_str(c),
                        f"{10 + i}.4" if found else "",
                    ]
                )
    return rd, only, keys


def test_aggregate_known_pattern(tmp_path):
    rd, only, keys = _make(tmp_path)
    md, a = T.build(rd, only)
    fp, s = a["fp"], a["summ"]
    assert fp["clip-ibp|adam:0.25,0.99|sample"] == (17, 16) and fp["clip-ibp|adam:0.25,0.99|vertex"] == (17, 17)
    assert fp["identity|apgd|vertex"] == (9, 9) and sum(v[0] for v in fp.values()) == 43
    assert s["clip-ibp|adam:0.25,0.99|vertex"]["first_found_median_s"] == 18.4  # 10.4..26.4, [17//2]
    assert s["identity|apgd|sample"]["U_best_median_missed"] == 58 and s["identity|apgd|sample"]["restarts_sum"] == 51
    m = a["main"]
    assert m["ste"] == {"identity": (9, 9), "clip:5": (0, 0), "clip-median:0.1": (0, 0), "clip-ibp": (34, 33)}
    assert m["step"] == {"apgd": (9, 9), "adam:0.25,0.99": (34, 33)} and m["init"] == {"sample": (17, 16), "vertex": (26, 26)}
    assert a["eps_split"] == 3 and (a["n_le"], a["n_gt"]) == (8, 9)
    assert a["eps_layer"]["identity|apgd|vertex"]["le"] == 0 and a["eps_layer"]["identity|apgd|vertex"]["gt"] == 9
    assert a["eps_layer"]["clip-ibp|adam:0.25,0.99|sample"]["by_eps"] == {1: 1, 3: 7, 5: 6, 10: 2, 15: 1}
    lo = sorted(k for k, e in zip(keys, EPS) if e <= 3)
    assert len(a["single_union"]) == 9  # init만 바꾼 id·a·v의 9건
    assert a["only_multi"]["clip-ibp|adam:0.25,0.99|sample"] == lo and a["only_multi"]["clip-ibp|adam:0.25,0.99|vertex"] == lo
    assert [a["n_found_by"][k] for k in keys] == [2 if e <= 3 else 3 for e in EPS]
    assert "| `clip-ibp\\|adam:0.25,0.99\\|sample` | 17/17 | 17 | 16 |" in md
    assert "| clip-ibp | 0(0) | 17(16) | 17(16) |" in md  # init = sample 표
    assert "| **found 수** | 0 | 9 | 0 |" in md and "(진행 중" not in md


def test_partial_results(tmp_path):
    rd, only, keys = _make(tmp_path, skip_cfgs=1, keep_rows=5)  # 기준선 CSV 없음, 나머지 5행씩
    md, a = T.build(rd, only, eps_split=5)
    assert a["summ"]["identity|apgd|sample"]["done"] == 0 and a["summ"]["identity|apgd|vertex"]["done"] == 5
    assert a["fp"]["identity|apgd|vertex"] == (1, 1)  # 앞 5건 중 eps > 3은 1건(eps 5)
    assert (a["n_le"], a["n_gt"]) == (14, 3) and a["eps_layer"]["clip-ibp|adam:0.25,0.99|vertex"]["le"] == 5
    assert "| `identity\\|apgd\\|sample` (기준선) | 미실행 0/17 | – | – |" in md
    assert "(진행 중 5/17)" in md and "읽은 CSV 15/16 · 완료 행 합 75/272" in md
    row0 = next(ln for ln in md.splitlines() if ln.startswith("| 30/0/1 |"))
    assert row0.split(" | ")[1:3] == ["–", "50"] and "✓ 10s" in row0  # 미실행 · U_best · 찾은 시각
