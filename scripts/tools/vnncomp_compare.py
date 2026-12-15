"""순서 7c 실험 코드 — 우리 벤치마크 결과 CSV(run_benchmark)와 정답표(vnncomp_truth.py)를 대조한다. 제품 코드 아님.

acas_compare.py(순서 6c)를 `--benchmark <이름>`으로 일반화한 것(HANDOFF-04 §4). 분류 규칙·출력 열은 acas_compare.py와 같다.
순서 8a: `--year {2024,2025,2026}`(기본 2026 — 순서 8g·H6-1; 8a~8b′은 기본 2024) — 반례 조사에 `_vnncomp<연도>_results`의 도구 목록(자동 탐색)·`<도구>/<연도>_<벤치마크>/`
반례·그 연도 벤치마크 파일(benchmark_dir(name, year))을 쓴다. 정답표에 없는 인스턴스(예: yolo는 연도마다 무작위 인스턴스가 다름)는
멈추지 않고 `no_truth_<연도>`로 분류한다(순서 7c까지는 `truth_missing`).
출력: 성질(vnnlib stem)별 × 판정 5종 개수 · 시간 합/중앙값 · 정답 대조(일치 / 우리 unknown·timeout(정답 있음) / **잘못된 인증**(우리 unsat, 정답 sat) /
우리 sat·정답 unsat) · 불일치 목록. 잘못된 인증은 HANDOFF-03 §4 순서로 조사: 정답 쪽 반례 x를 onnxruntime으로 실행해 m 계산 →
m ≤ 0이면 잘못된 인증(즉시 보고), 0 < m ≤ 1e-4 또는 상자 밖(상대 1e-3 이내)이면 "허용오차 경계 사례".
사용:  python scripts/tools/vnncomp_compare.py --benchmark yolo_2023 [--year 2026] [--ours results/yolo_2023.csv]
                                                [--truth results/yolo_2023_truth_2026.csv] [--results-dir results/yolo_2023]
                                                [--out results/yolo_2023_compare_2026.csv]
       --year 2024에서 --truth·--out 기본값은 순서 7c까지와 같은 results/<벤치마크>_truth.csv·_compare.csv.
--conflict-as-sat(순서 9f, HANDOFF-08-win; 기본 꺼짐 = 종전과 비트 동일): 정답 `conflict`는 한 도구 이상이 **유효한 반례**(onnxruntime·
VNN-COMP 허용오차로 확인, vnncomp_truth.py 규칙 1·3)를 냈는데 다른 도구가 unsat이라 한 경우다. 종전에는 우리 unsat·정답 conflict가
`truth_conflict`로만 분류되어 조사되지 않았으므로, 그런 인스턴스에서의 잘못된 인증이 종료 코드 2를 일으키지 못했다(개발 규칙 §2 규칙 1·2;
soundnessbench_2026처럼 건전성 함정 벤치마크에서는 conflict 행이 바로 확인해야 할 행이다). 켜면 우리 unsat·정답 conflict를 정답 sat과
같이 다룬다: `WRONG_CERTIFICATION?` 경로(investigate_sat_truth)로 반례를 재실행해 같은 재분류(WRONG_CERTIFICATION → 종료 코드 2,
tolerance_boundary / unconfirmed_mismatch / unconfirmed_mismatch(no_ce_file))를 하고 불일치 목록에 넣는다. 우리 sat·정답 conflict는
`agree_conflict_sat`(조사 없음). 그 밖의 conflict 행(우리 unknown·timeout·error)은 `truth_conflict` 그대로.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

from nn_verifier.model.graph import load_graph  # noqa: E402
from nn_verifier.result import ort_forward  # noqa: E402
from nn_verifier.spec.vnnlib import load_cases  # noqa: E402
from vnncomp_truth import (  # noqa: E402
    TOOLS,
    YEAR,
    YEARS,
    ce_path,
    discover_tools,
    instance_key,
    CeChecker,
    instance_paths,
    parse_ce,
    parse_ce_named,
    results_dir as vnncomp_results_dir,
    v2_point,
)

VNNCOMP_ATOL = 1e-4
BOX_RTOL = 1e-3


def natural_key(s: str):
    """prop_2 < prop_10 (숫자 부분은 정수로 비교)."""
    return [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", s)]


def investigate_sat_truth(key: str, rdir: Path, benchmark: str, paths: dict, year: str = YEAR, tools: list[str] = TOOLS) -> dict:
    """우리 unsat·정답 sat: 도구별 반례 x로 m(onnxruntime)·상자 여부를 계산."""
    onnx_p, vnnlib_p = paths[key]  # key = instance_stem(-137)
    lowered = None
    if CeChecker.is_v2(vnnlib_p):  # 2026-12-03: 2.0 명세는 1.0 파서가 못 읽음 → CeChecker._check_v2와 같은 환원(합성 ONNX + 1.0 case 텍스트)
        from nn_verifier.spec.vnnlib2 import lower

        lowered = lower(vnnlib_p, str(onnx_p))
        g = load_graph(lowered.composite_onnx_path)
        cases = load_cases(lowered.vnnlib1_path, g)
    else:
        g = load_graph(onnx_p)
        cases = load_cases(vnnlib_p, g)
    out = {}
    for tool in tools:
        ce = ce_path(rdir, tool, benchmark, onnx_p, vnnlib_p, year)  # 반례 이름 = organizer_ce_name(우리 경로에도 하위 폴더가 있음)
        if not ce.exists():
            continue
        if lowered is not None:
            try:
                x, why = v2_point(lowered, parse_ce_named(ce))
            except (ValueError, KeyError) as e:
                x, why = None, f"parse_error({type(e).__name__})"
            if x is None:  # 반례 텐서를 합성 입력으로 못 옮김(치환 등식 위반·형식 오류) → 검사 불가로 기록
                out[tool] = {"m": float("inf"), "inside_strict": False, "inside_rel": False, "class": f"ce_unusable:{why}"}
                continue
        else:
            x, _ = parse_ce(ce)
        x32 = np.asarray(x, np.float32)
        y = ort_forward(g, x32).astype(np.float64)
        best = None
        for p in cases:
            box = p.input_set
            inside_strict = bool(np.all(x32 >= box.lo) and np.all(x32 <= box.hi))
            inside_rel = bool(np.all(x32 >= box.lo - BOX_RTOL * (1 + np.abs(box.lo))) and np.all(x32 <= box.hi + BOX_RTOL * (1 + np.abs(box.hi))))
            m = min(float(np.max(o.C @ y - o.d)) for o in p.objectives)
            if best is None or m < best["m"]:
                best = {"m": m, "inside_strict": inside_strict, "inside_rel": inside_rel}
        if best["m"] <= 0 and best["inside_strict"]:
            best["class"] = "WRONG_CERTIFICATION"
        elif (0 < best["m"] <= VNNCOMP_ATOL) or (not best["inside_strict"] and best["inside_rel"]):
            best["class"] = "tolerance_boundary"
        elif not best["inside_rel"]:
            best["class"] = "outside_box"
        else:
            best["class"] = "m_positive"
        out[tool] = best
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, help="VNN-COMP 벤치마크 이름(예: acasxu_2023, yolo_2023)")
    ap.add_argument("--year", default=YEAR, choices=YEARS, help="정답 연도(기본 2026, 순서 8g) — 반례 조사용 결과 저장소·벤치마크 파일")
    ap.add_argument("--ours", default=None, help="기본 results/<benchmark>.csv")
    ap.add_argument("--truth", default=None, help="기본 results/<benchmark>_truth.csv(2024) · _truth_<year>.csv(그 외)")
    ap.add_argument("--results-dir", default=None, help="기본 results/<benchmark> (인스턴스별 result.json)")
    ap.add_argument("--vnncomp-results", default=None, help="기본 benchmarks/_vnncomp<year>_results")
    ap.add_argument("--out", default=None, help="기본 results/<benchmark>_compare.csv(2024) · _compare_<year>.csv(그 외)")
    ap.add_argument(
        "--conflict-as-sat",
        action="store_true",
        help="정답 conflict를 sat처럼 대조: 우리 unsat이면 반례 조사(잘못된 인증 → 종료 코드 2), 우리 sat이면 agree_conflict_sat",
    )
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    name = args.benchmark
    res_root = ROOT / "results"
    ours_p = Path(args.ours) if args.ours else res_root / f"{name}.csv"
    year = args.year
    sfx = "" if year == "2024" else f"_{year}"
    truth_p = Path(args.truth) if args.truth else res_root / f"{name}_truth{sfx}.csv"
    results_dir = Path(args.results_dir) if args.results_dir else res_root / name
    out = Path(args.out) if args.out else res_root / f"{name}_compare{sfx}.csv"

    truth = {r["instance"]: r for r in csv.DictReader(open(truth_p, newline="", encoding="utf-8"))}
    ours = []
    for r in csv.DictReader(open(ours_p, newline="", encoding="utf-8")):
        ours.append((instance_key(r["ONNX"], r["VNNLIB"]), r))  # -137: instance_stem(열) — 하위 폴더 벤치마크는 열에 `onnx/<폴더>/…`
    dup = [k for k, c in Counter(k for k, _ in ours).items() if c > 1]
    if dup:  # -137 이전 safenlp CSV(열 = 파일 이름만)면 하위 폴더 쌍이 같은 키가 된다
        print(f"WARNING {len(dup)} duplicate instance keys in {ours_p} (e.g. {dup[0]}) — CSV written before DECISIONS -137?")
    _, paths = instance_paths(name, year)  # 순서 8g: 2024도 명시(기본 연도가 2026으로 바뀜)
    rdir = Path(args.vnncomp_results) if args.vnncomp_results else vnncomp_results_dir(year)
    tools = discover_tools(rdir)
    print(f"[{year}] truth={truth_p} tools ({len(tools)}): {' '.join(tools)}")

    by_prop = defaultdict(Counter)
    times = defaultdict(list)
    match = Counter()
    rows, wrong, mism = [], [], []
    for key, r in ours:
        prop = key.split("__")[1]
        res, t = r["RESULT_STR"], float(r["RUNTIME"])
        by_prop[prop][res] += 1
        times[prop].append(t)
        tr = truth[key]["truth"] if key in truth else f"no_truth_{year}"
        if key not in truth:
            cls = tr
        elif tr == "conflict" and args.conflict_as_sat and res == "unsat":
            cls = "WRONG_CERTIFICATION?"  # 정답 sat과 같은 조사(유효 반례가 있는 정답)
        elif tr == "conflict" and args.conflict_as_sat and res == "sat":
            cls = "agree_conflict_sat"
        elif tr in ("none", "conflict"):
            cls = f"truth_{tr}"
        elif res == tr:
            cls = "agree"
        elif res in ("unknown", "timeout", "error"):
            cls = "ours_undecided"
        elif res == "unsat" and tr == "sat":
            cls = "WRONG_CERTIFICATION?"
        elif res == "sat" and tr == "unsat":
            cls = "ours_sat_truth_unsat"
        else:
            cls = "other"
        match[cls] += 1
        detail = ""
        if cls == "WRONG_CERTIFICATION?":
            inv = investigate_sat_truth(key, rdir, name, paths, year, tools)
            classes = {v["class"] for v in inv.values()}
            if "WRONG_CERTIFICATION" in classes:
                cls = "WRONG_CERTIFICATION"
                wrong.append((key, inv))
            elif classes and classes <= {"tolerance_boundary", "outside_box", "m_positive"}:
                cls = "tolerance_boundary" if "tolerance_boundary" in classes else "unconfirmed_mismatch"
            else:
                cls = "unconfirmed_mismatch(no_ce_file)"
            detail = json.dumps({k: {"m": round(v["m"], 8), "cls": v["class"], "in": v["inside_strict"]} for k, v in inv.items()})
            match["WRONG_CERTIFICATION?"] -= 1
            match[cls] += 1
            mism.append((key, res, tr, cls, detail))
        elif cls == "ours_sat_truth_unsat":
            jp = results_dir / f"{key}.json"
            if jp.exists():
                d = json.loads(jp.read_text(encoding="utf-8"))
                cx = next((c["payload"].get("counterexample") for c in d["cases"] if c["status"] == "falsified"), None)
                detail = json.dumps({"x": cx["x"], "y": cx["y"]}) if cx else ""
            mism.append((key, res, tr, cls, f"truth_unsat_tools={truth[key]['tools_unsat']} {detail}"))
        rows.append([key, res, r["STATUS_REASON"], f"{t:.3f}", tr, cls, detail])

    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["instance", "ours", "reason", "runtime_s", "truth", "class", "detail"])
        w.writerows(rows)

    print("=== per-property verdicts (ours) ===")
    width = max([8] + [len(p) for p in by_prop])
    print(
        f"{'prop':{width}s} {'unsat':>6s} {'sat':>5s} {'unknown':>8s} {'timeout':>8s} {'error':>6s} {'n':>4s} {'sum_s':>9s} {'median_s':>9s} | truth unsat/sat"
    )
    tot = Counter()
    for prop in sorted(by_prop, key=natural_key):
        c = by_prop[prop]
        tot.update(c)
        tu = sum(1 for k, v in truth.items() if k.endswith("__" + prop) and v["truth"] == "unsat")
        ts = sum(1 for k, v in truth.items() if k.endswith("__" + prop) and v["truth"] == "sat")
        print(
            f"{prop:{width}s} {c['unsat']:6d} {c['sat']:5d} {c['unknown']:8d} {c['timeout']:8d} {c['error']:6d} {sum(c.values()):4d} "
            f"{sum(times[prop]):9.1f} {float(np.median(times[prop])):9.1f} | {tu}/{ts}"
        )
    allt = [t for v in times.values() for t in v]
    print(
        f"{'total':{width}s} {tot['unsat']:6d} {tot['sat']:5d} {tot['unknown']:8d} {tot['timeout']:8d} {tot['error']:6d} {sum(tot.values()):4d} "
        f"{sum(allt):9.1f} {float(np.median(allt)):9.1f}"
    )
    print("\n=== vs truth ===", dict(match))
    if wrong:
        print("\n!!! WRONG CERTIFICATION (ours unsat, truth sat with m <= 0 inside box) — STOP:")
        for k, inv in wrong:
            print("   ", k, inv)
    if mism:
        print("\n=== mismatches ===")
        for m in mism:
            print("   ", m)
    print(f"\nwrote {out}")
    return 2 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
