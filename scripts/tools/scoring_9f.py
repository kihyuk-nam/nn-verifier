"""VNN-COMP 2026 채점 경로 드라이런(순서 9f 과제 C): 우리 일괄 실행 CSV를 2026 도구 형식 results.csv로 바꿔, 결과 저장소의 **복사본**에서
주최 측 SCORING/process_results.py(main, 도구 간 비교)를 돌린다.

보장하는 것: 클론(benchmarks/_vnncomp2026_results·_vnncomp2026)은 읽기만 한다 — 복사본 results/scoring_9f/<variant>/ 아래에
  vnncomp2026_results/{SCORING 사본, <도구>/results.csv(선택 범주만), <도구>/2026_<범주>/ 반례·check.json 사본, nn_verifier/…}와
  vnncomp2026_benchmarks/benchmarks/{30개 instances.csv, 선택 범주·test 전체 사본}을 만든다. 우리 행은 instances.csv 순서로 정렬하고
  (주최 측은 범주 안 위치 색인으로 도구를 비교한다), sat 행은 out.txt 둘째 줄 이후를 `<net>_<prop>.counterexample.gz`로 넣는다
  (run_single_instance.sh의 `tail --lines=+2 out.txt`와 같음). --flip FROM N이면 판정 FROM인 N번째 행(unsat↔sat)을 뒤집은 오답 사본을 만든다
  (sat→unsat이면 다른 도구의 올바른 반례로, unsat→sat이면 반례 파일이 없어 걸려야 한다).
  우리 행 ↔ instances.csv 행 대응은 nn_verifier.io.vnncomp.instance_stem(DECISIONS -137: `onnx/`·`vnnlib/` 아래 하위 폴더를 키에 포함)
  — 우리 CSV 열(하위 폴더가 있으면 `onnx/<폴더>/…`)과 instances.csv 경로가 같은 키를 준다. 우리 out.txt = `<ours-dir>/<instance_stem>.out.txt`,
  넣는 반례 이름 = organizer_ce_name(process_results 규칙: safenlp만 `medical_`/`ruarobot_` 접두). 13-5 거두기의 임시 위치 기준 매핑·
  `--ce-dir-extra`는 -137로 없앴다(-137 이전 safenlp CSV는 열에 하위 폴더가 없어 26쌍이 같은 키 → stats dup_keys 경고, 재실행 필요).
  stats: dup_keys(우리 CSV의 중복 키 수)·sat_no_outtxt(out.txt가 없는 sat 행 수).
  late verified 수집(2026-10-23, 개발용 — 대회 기준 채점은 1×): --timeout-scale M이면 **선택 범주의 instances.csv 사본만**(모든 버전 폴더)
  timeout 열 × M(scale_instances_text, 주석·빈 줄 보존; 다른 29개는 원본 그대로), variant 기본 "main"은 `main_x<M>`. M = 1이면 종전 비트 동일.
  --late-verified OUT.csv: 1×에서 판정 못 냈고(--base-csv 1× CSV의 RESULT_STR이 sat/unsat이 아님; 없으면 RUNTIME > 1× timeout) --ours에서
  sat/unsat인 인스턴스 목록(late_verified_rows, instances.csv 순서, 1× timeout은 클론 원본 1.0 instances.csv). --no-score면 목록만(사본·채점 생략).
  VNN-LIB 2.0 범주(16e-2): 버전 폴더는 `1.0`이 있으면 1.0(종전), 없으면 가장 낮은 버전(isomorphic·monotonic·adaptive_cruise = 2.0).
  다중 망 칸(`[('f', 'onnx/…'), …]`)은 칸 안 경로마다 `vnncomp2026_benchmarks/benchmarks/<범주>/<버전>/` 접두를 붙인 목록 문자열로 쓴다
  (주최 측 results.csv와 같은 꼴). 2.0 범주에서는 우리 반례(out.txt 둘째 줄 이후)를 vnncomp_truth.CeChecker(정답표와 같은 함수 —
  환원 합성 ONNX·1.0 case 재검증)로도 다시 검사해 stats ce_ours_valid·ce_ours_invalid에 센다(1.0 범주는 종전 그대로, 키 없음).
  주최 측 2.0 반례 검사는 `vnnlib` 패키지(pip `vnnlib`)가 필요 — 없으면 주최 측 코드가 UNSUPPORTED(감점 없음·점수 0)로 둔다; PYTHONPATH로 넘긴다.
보장하지 않는 것: 주최 측 실행 환경(run_single_instance.sh·Linux) 재현 — 시간 열은 우리 일괄 실행의 인스턴스 내부 시간(파이썬 기동 제외,
  병렬 workers×threads)이고 test_nano 기동 행은 없다(측정하지 않은 값은 만들지 않는다). 사본에서 바꾼 것(아래 PATCHES)은 Windows·의존성
  차이 우회뿐이며 채점 규칙(get_score·counterexample 검사)은 그대로다.

PATCHES(사본 실행 시에만, 원본 파일 수정 없음):
  (1) cachier 미설치 → SCORING 사본에 no-op `cachier.py`.
  (2) Windows glob이 `..\\tool/results.csv`를 돌려 도구 이름을 못 자름 → glob.glob 결과의 `\\`를 `/`로.
  (3) 다른 도구의 반례 판정 캐시(check.json)는 주최 측 환경(python 3.12.13·onnx 1.21.0·onnxruntime 1.26.0)에서 만든 것 → 캐시 유효성
      검사에서 dependency_versions 키만 무시(나머지 키 — witness sha256·행 identity·checker 버전 — 는 그대로 비교). 새로 검사하는 우리
      반례의 check.json에는 이 환경의 실제 버전이 적힌다. (VNN-LIB 2.0 도구의 반례를 다시 검사하려면 `vnnlib` 패키지가 필요해서다.)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_verifier.io.vnncomp import instance_stem, is_network_list, organizer_ce_name, parse_network_field  # noqa: E402  (torch·onnx를 불러오지 않는다)
from nn_verifier.spec.vnnlib2 import format_network_field  # noqa: E402  (16e-2; torch를 불러오지 않는다)

RES_CLONE = ROOT / "benchmarks" / "_vnncomp2026_results"
BENCH_CLONE = ROOT / "benchmarks" / "_vnncomp2026"
OUT = ROOT / "results" / "scoring_9f"

CACHIER_STUB = '''"""no-op stand-in for the `cachier` package (scoring_9f copy only)."""
def cachier(*args, **kwargs):
    def deco(f):
        return f
    return deco
'''


def _instances_csv_text(name: str, ver: str) -> str | None:
    p = BENCH_CLONE / "benchmarks" / name / ver / "instances.csv"
    if p.is_file():
        return p.read_text(encoding="utf-8")
    r = subprocess.run(
        ["git", "-C", str(BENCH_CLONE), "show", f"HEAD:benchmarks/{name}/{ver}/instances.csv"], capture_output=True, text=True, encoding="utf-8"
    )  # 체크아웃 안 된 벤치마크(metaroom): 작은 blob 하나만 받음
    return r.stdout if r.returncode == 0 else None


def _versions(name: str) -> list[str]:
    r = subprocess.run(["git", "-C", str(BENCH_CLONE), "ls-tree", "--name-only", f"HEAD:benchmarks/{name}"], capture_output=True, text=True)
    return [v for v in r.stdout.split() if v[:1].isdigit()]


def scale_instances_text(text: str, m: float) -> str:
    """instances.csv 본문의 timeout 열(행의 마지막 쉼표 뒤)만 × m(`f"{t * m:g}"`). 주석(`#`)·빈 줄·줄 끝·다른 열 표기는 그대로.
    m = 1이면 입력 문자열 그대로(비트 동일). 마지막 쉼표 기준이라 onnx 열에 쉼표가 든 다중 망 행도 timeout만 바뀐다."""
    if m == 1.0:
        return text
    out = []
    for line in text.splitlines(keepends=True):
        body = line.rstrip("\r\n")
        end = line[len(body) :]
        if not body.strip() or body.lstrip().startswith("#") or "," not in body:
            out.append(line)
            continue
        head, t = body.rsplit(",", 1)
        out.append(f"{head},{float(t.strip()) * m:g}{end}")
    return "".join(out)


LATE_FIELDS = ["category", "onnx", "vnnlib", "result", "runtime", "timeout_1x", "ratio", "base_result", "base_runtime"]


def late_verified_rows(
    ours: dict[str, dict], inst: list[tuple[str, str, float]], base: dict[str, dict] | None, category: str | None = None
) -> list[dict]:
    """late verified 목록(instances.csv 순서): ours[key]의 RESULT_STR이 sat/unsat이고, base가 있으면 base[key]의 RESULT_STR이 sat/unsat이
    아닌(행 없음 포함) 인스턴스, base가 없으면 RUNTIME > timeout_1x인 인스턴스. key = instance_stem(onnx, vnnlib)(`./` 떼고).
    ratio = runtime / timeout_1x(소수 3자리). category 없으면 ours 행의 CATEGORY. base 없으면 base_* 열은 빈칸."""
    out = []
    for onnx, vnn, t1 in inst:
        onnx, vnn = onnx.strip().removeprefix("./"), vnn.strip().removeprefix("./")
        key = instance_stem(onnx, vnn)
        r = ours.get(key)
        if r is None or r["RESULT_STR"] not in ("sat", "unsat"):
            continue
        rt, t1 = float(r["RUNTIME"]), float(t1)
        b = base.get(key) if base is not None else None
        if base is not None:
            if b is not None and b["RESULT_STR"] in ("sat", "unsat"):
                continue
        elif not rt > t1:
            continue
        out.append(
            {
                "category": category if category is not None else r.get("CATEGORY", ""),
                "onnx": onnx,
                "vnnlib": vnn,
                "result": r["RESULT_STR"],
                "runtime": r["RUNTIME"],
                "timeout_1x": f"{t1:g}",
                "ratio": f"{rt / t1:.3f}",
                "base_result": b["RESULT_STR"] if b is not None else "",
                "base_runtime": b["RUNTIME"] if b is not None else "",
            }
        )
    return out


def late_summary(rows: list[dict]) -> str:
    """요약 한 줄: 건수, sat/unsat 수, ratio 구간 (…,1.5] / (1.5,2] / (2,3] / >3 건수."""
    rs = [float(r["ratio"]) for r in rows]
    bins = [sum(x <= 1.5 for x in rs), sum(1.5 < x <= 2 for x in rs), sum(2 < x <= 3 for x in rs), sum(x > 3 for x in rs)]
    return (
        f"late_verified={len(rows)} sat={sum(r['result'] == 'sat' for r in rows)} "
        f"unsat={sum(r['result'] == 'unsat' for r in rows)} ratio<=1.5:{bins[0]} <=2:{bins[1]} <=3:{bins[2]} >3:{bins[3]}"
    )


def _load_ours(path: Path) -> dict[str, dict]:
    """우리 일괄 실행 CSV → {instance_stem: 행}(같은 키는 뒤 행이 이김 — build와 같은 규칙)."""
    with open(path, newline="", encoding="utf-8") as f:
        return {instance_stem(r["ONNX"], r["VNNLIB"]): r for r in csv.DictReader(f)}


def _longpath(p: Path) -> str:
    r"""Windows MAX_PATH(260) 우회(H-14 14-0, vnncomp_truth.longpath와 같은 규칙): 절대 경로가 길면 `\\?\` 접두 문자열로(copytree의 src·dst 모두).
    다른 OS는 그대로 str(p)."""
    if sys.platform != "win32":
        return str(p)
    a = str(p.resolve()) if p.exists() else str(Path.cwd() / p) if not p.is_absolute() else str(p)
    return "\\\\?\\" + a if not a.startswith("\\\\?\\") else a


def variant_dir(out_root: Path, variant: str, cat: str) -> Path:
    """채점 사본 폴더. Windows MAX_PATH(260) 대비(H-14 14-0): 주최 측 채점 스크립트(process_results·cex_checks)는 사본 안 반례 파일을 보통
    경로로 열고 `.check.json`을 쓰므로(접두 경로를 못 씀) 가장 긴 파일 경로가 255자를 넘으면 폴더 이름을 `v<sha1 6자>`로 줄인다
    (traffic_signs_recognition_2023: 파일 이름 150자). 요약 CSV·로그 이름은 variant 그대로. 다른 OS·짧은 범주는 out_root/variant."""
    d = out_root / variant
    if sys.platform != "win32":
        return d
    tool_len = max((len(t.parent.name) for t in RES_CLONE.glob(f"*/2026_{cat}")), default=0)
    name_len = max((len(n) for t in RES_CLONE.glob(f"*/2026_{cat}") for n in os.listdir(t)), default=0)
    if len(str((d / "vnncomp2026_results").resolve())) + 1 + tool_len + 1 + len(f"2026_{cat}") + 1 + name_len < 255:
        return d
    import hashlib

    short = out_root / ("v" + hashlib.sha1(variant.encode("utf-8")).hexdigest()[:6])
    print(f"variant dir shortened for Windows MAX_PATH: {d} -> {short}", flush=True)
    return short


def build(variant: Path, cats: list[str], ours_csv: Path, ours_dir: Path, flip: tuple[str, int] | None, timeout_scale: float = 1.0) -> dict:
    if variant.exists():
        shutil.rmtree(variant)
    rr = variant / "vnncomp2026_results"
    bb = variant / "vnncomp2026_benchmarks" / "benchmarks"
    # --- SCORING 사본
    sc = rr / "SCORING"
    sc.mkdir(parents=True)
    for f in (RES_CLONE / "SCORING").glob("*.py"):
        shutil.copy2(f, sc / f.name)
    (sc / "cachier.py").write_text(CACHIER_STUB, encoding="utf-8")
    (sc / "latex").mkdir()
    (sc / "plots").mkdir()
    # --- 벤치마크: 30개 instances.csv(write_benchmark_stats용) + 선택 범주·test 전체
    names = subprocess.run(
        ["git", "-C", str(BENCH_CLONE), "ls-tree", "--name-only", "HEAD:benchmarks"], capture_output=True, text=True
    ).stdout.split()
    for n in names:
        for v in _versions(n):
            t = _instances_csv_text(n, v)
            if t is not None:
                (bb / n / v).mkdir(parents=True, exist_ok=True)
                (bb / n / v / "instances.csv").write_text(t, encoding="utf-8", newline="")
    for n in set(cats) | {"test"}:
        shutil.copytree(BENCH_CLONE / "benchmarks" / n, bb / n, dirs_exist_ok=True)
    if timeout_scale != 1.0:  # late verified 수집: 선택 범주 instances.csv 사본만 timeout × M(copytree 뒤)
        for c in cats:
            for p in sorted((bb / c).glob("*/instances.csv")):
                p.write_text(scale_instances_text(p.read_bytes().decode("utf-8"), timeout_scale), encoding="utf-8", newline="")
    # --- 다른 도구: results.csv(선택 범주 + test만), 반례 폴더
    keep = set(cats) | {"test"}
    for tool_csv in sorted(RES_CLONE.glob("*/results.csv")):
        tool = tool_csv.parent.name
        rows = [r for r in csv.reader(open(tool_csv, newline="", encoding="utf-8")) if r and r[0] in keep]
        (rr / tool).mkdir()
        with open(rr / tool / "results.csv", "w", newline="", encoding="utf-8") as f:
            csv.writer(f, lineterminator="\n").writerows(rows)
        for c in cats:
            src = tool_csv.parent / f"2026_{c}"
            if src.is_dir():
                shutil.copytree(
                    _longpath(src), _longpath(rr / tool / f"2026_{c}")
                )  # H-14 14-0: 반례 파일 이름이 길어(traffic_signs 280자) 접두 경로로
    # --- 우리(nn_verifier): 일괄 실행 CSV → 2026 형식, instances.csv 순서로
    assert len(cats) == 1, "우리 CSV는 범주 하나"
    cat = cats[0]
    want = (os.environ.get("NN_VERIFIER_BENCH_VERSION") or "").strip()  # HANDOFF-20 20-0: --bench-version(없으면 종전 규칙)
    if want:
        if not (bb / cat / want / "instances.csv").is_file():
            raise SystemExit(f"{cat}: version folder {want!r} has no instances.csv (no fallback)")
        ver = want
    else:
        ver = (
            "1.0"
            if (bb / cat / "1.0" / "instances.csv").is_file()
            else min((q.parent.name for q in (bb / cat).glob("*/instances.csv")), key=lambda v: [int(t) for t in v.split(".")])
        )  # 16e-2: 2.0만 있는 범주
    inst = [t for t in csv.reader((bb / cat / ver / "instances.csv").open(encoding="utf-8")) if t and not t[0].startswith("#")]
    checker, local = None, {}
    if ver != "1.0":  # 16e-2: 2.0 범주 — 우리 반례를 정답표와 같은 함수로 재검사
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from vnncomp_truth import CeChecker, instance_paths

        checker, local = CeChecker(), instance_paths(cat, 2026)[1]
    ours: dict[str, dict] = {}
    dup_keys = 0
    for r in csv.DictReader(open(ours_csv, newline="", encoding="utf-8")):
        key = instance_stem(r["ONNX"], r["VNNLIB"])  # -137: 열에 하위 폴더(`onnx/medical/…`)가 있으면 키에 들어간다
        dup_keys += key in ours
        ours[key] = r  # 같은 키가 또 있으면(-137 이전 safenlp CSV) 뒤 행이 이긴다 → dup_keys로 경고
    out_rows, n_flip_seen, flipped = [], 0, None
    ce_dir = rr / "nn_verifier" / f"2026_{cat}"
    ce_dir.mkdir(parents=True)
    stats = {"rows": 0, "sat": 0, "unsat": 0, "other": 0, "ce_written": 0, "missing": 0, "dup_keys": dup_keys, "sat_no_outtxt": 0}
    for onnx, vnn, _to in inst:
        onnx, vnn = onnx.strip().removeprefix("./"), vnn.strip().removeprefix("./")
        key = instance_stem(onnx, vnn)
        r = ours.get(key)
        if r is None:  # 순서 9f (2)(3): 우리 CSV에 행이 없는 인스턴스(벤치마크 상한으로 끊긴 경우) —
            stats["missing"] += 1  # 주최 측은 범주 안 위치 색인으로 도구를 비교하므로 행을 빠뜨리면 어긋난다 →
            r = {"RESULT_STR": "unknown", "PREPARE_RUNTIME": "0", "RUNTIME": _to.strip()}  # 판정 없음(unknown)·시간 = 인스턴스 timeout
        res = r["RESULT_STR"]
        net_stem, prop_stem = (("_".join(n for n, _ in parse_network_field(onnx)) if is_network_list(onnx) else Path(onnx).stem), Path(vnn).stem)
        if flip is not None and res == flip[0]:  # flip = (원 판정, 그 판정 안에서의 순번)
            if n_flip_seen == flip[1]:
                flipped = (net_stem, prop_stem, res)
                res = "sat" if res == "unsat" else "unsat"
            n_flip_seen += 1
        prep = (
            r.get("PREPARE_RUNTIME") or ""
        ).strip() or "0"  # H-14 14-5: 예외 error 행(_run_one, 파일 없음)은 준비 시간이 빈칸 → 주최 측 float('')이 죽어 도구 전체가 빠짐
        rt = (r.get("RUNTIME") or "").strip() or "0"
        pre = f"vnncomp2026_benchmarks/benchmarks/{cat}/{ver}/"
        net_field = (
            format_network_field([(n, pre + q.strip().removeprefix("./")) for n, q in parse_network_field(onnx)])
            if is_network_list(onnx)
            else pre + onnx
        )  # 16e-2: 다중 망 칸은 경로마다 접두
        out_rows.append([cat, net_field, pre + vnn, prep, res, rt])
        stats["rows"] += 1
        stats[res if res in ("sat", "unsat") else "other"] += 1
        if res == "sat":
            out_txt = ours_dir / f"{key}.out.txt"  # 우리 out.txt 이름 = instance_stem(-137, 하위 폴더 포함)
            if out_txt.is_file() and r["RESULT_STR"] == "sat":
                lines = out_txt.read_text(encoding="utf-8").splitlines(keepends=True)
                ce_file = ce_dir / organizer_ce_name(cat, out_rows[-1][1], out_rows[-1][2])
                with gzip.open(ce_file, "wt", encoding="utf-8") as f:
                    f.write("".join(lines[1:]))  # tail --lines=+2 out.txt; 이름 = 주최 측 규칙(safenlp 접두)
                stats["ce_written"] += 1
                if checker is not None:  # 16e-2: 정답표와 같은 재검사(합성 ONNX·1.0 case)
                    lo, lv = local[key]
                    ok, m, why = checker.check(key, lo, lv, ce_file)
                    stats["ce_ours_valid" if ok else "ce_ours_invalid"] = stats.get("ce_ours_valid" if ok else "ce_ours_invalid", 0) + 1
                    if not ok:
                        print(f"WARNING: our counterexample for {key} did not re-check: {why} m={m}", flush=True)
            elif r["RESULT_STR"] == "sat":
                stats["sat_no_outtxt"] += 1
    with open(rr / "nn_verifier" / "results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f, lineterminator="\n").writerows(out_rows)
    stats["flipped"] = flipped
    return stats


def run(variant: Path, log: Path) -> int:
    """사본 SCORING에서 process_results.main()을 PATCHES와 함께 같은 프로세스로 실행, 출력은 log로."""
    sc = variant / "vnncomp2026_results" / "SCORING"
    code = f"""
import glob, os, sys, runpy
sys.path.insert(0, {str(sc)!r}); os.chdir({str(sc)!r})
_g = glob.glob
glob.glob = lambda p, *a, **k: [x.replace("\\\\", "/") for x in _g(p, *a, **k)]
import cex_checks
_orig = cex_checks.is_valid_cached_check
def _valid(check, expected):
    c = dict(check); e = dict(expected); c.pop("dependency_versions", None); e.pop("dependency_versions", None)
    return _orig(c, e)
cex_checks.is_valid_cached_check = _valid
if sys.platform == "win32":                       # H-14 14-0: .check.json 쓰기 경로가 MAX_PATH(260)를 넘는 범주(traffic_signs) → 접두 절대 경로
    from pathlib import Path as _P
    _B = chr(92); _PRE = _B * 2 + "?" + _B
    _cp = cex_checks.check_path_for
    def _cp_long(ce_path):
        q = _cp(ce_path); a = str(_P(q).resolve())
        return _P(_PRE + a) if len(a) >= 240 and not a.startswith(_PRE) else q
    cex_checks.check_path_for = _cp_long
sys.argv = ["process_results.py"]
runpy.run_path("process_results.py", run_name="__main__")
"""
    env = dict(os.environ, PYTHONIOENCODING="utf-8", OMP_NUM_THREADS="2")
    with open(log, "w", encoding="utf-8") as f:
        p = subprocess.run([sys.executable, "-c", code], stdout=f, stderr=subprocess.STDOUT, env=env, cwd=sc)
    return p.returncode


def summarize(variant: str, cat: str, log: Path, stats: dict) -> list[dict]:
    """log의 마지막 `Category 2026_<cat>:` 점수 블록 → 도구별 (점수, %, 순위) + 오답·반례 판정 수."""
    lines = log.read_text(encoding="utf-8").splitlines()
    start = max(i for i, l in enumerate(lines) if l.strip() == f"Category 2026_{cat}:")
    rows = []
    for l in lines[start + 1 :]:
        if not l.strip() or ":" not in l or "(" not in l:
            break
        tool, rest = l.split(":", 1)
        score, pct = rest.strip().split(" ", 1)
        rows.append({"variant": variant, "category": cat, "tool": tool.strip(), "score": int(score), "percent": float(pct.strip("()%"))})
    for r in rows:
        r["rank"] = 1 + sum(1 for q in rows if q["score"] > r["score"])
    errs = [l for l in lines if l.startswith("defaultdict(")]
    for r in rows:
        r["errors"] = errs[-1].split("{", 1)[1].rstrip("})") if errs else ""
        r["flipped"] = stats.get("flipped") or ""
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cat", default="acasxu_2023")
    ap.add_argument("--ours", default=str(ROOT / "results" / "acasxu_2023_8b2.csv"))
    ap.add_argument("--ours-dir", default=str(ROOT / "results" / "acasxu_2023_8b2"))
    ap.add_argument("--variant", default="main")
    ap.add_argument(
        "--flip",
        nargs=2,
        default=None,
        metavar=("FROM", "N"),
        help="오답 사본: 판정이 FROM(sat|unsat)인 행 중 N번째(0부터, instances.csv 순서)를 반대로 뒤집는다",
    )
    ap.add_argument(
        "--out-root",
        default=None,
        help="사본 폴더의 부모(기본 results/scoring_9f). 순서 9f (2)(3): 저장소 안 경로로는 collins_rul_cnn_2022·malbeware·"
        "relusplitter_2026의 check.json 경로가 Windows MAX_PATH(260)를 넘어 process_results가 FileNotFoundError로 "
        "죽으므로 체인은 짧은 경로(예: C:\\Users\\<user>\\v9f)를 준다. 요약 CSV는 그대로 results/scoring_9f_summary.csv",
    )
    ap.add_argument(
        "--timeout-scale",
        type=float,
        default=1.0,
        help="late verified 수집: 선택 범주 instances.csv 사본만 timeout × M(기본 1 = 종전). M ≠ 1이고 variant가 main이면 main_x<M>",
    )
    ap.add_argument(
        "--late-verified",
        default=None,
        metavar="OUT.csv",
        help="--ours에서 sat/unsat이고 1×에서 판정 못 낸 인스턴스 목록을 쓴다(--base-csv 없으면 RUNTIME > 1× timeout 기준)",
    )
    ap.add_argument("--base-csv", default=None, help="1× 일괄 실행 CSV(late verified 기준)")
    ap.add_argument("--no-score", action="store_true", help="사본 만들기·채점 생략(--late-verified 목록만)")
    ap.add_argument("--bench-version", default=None, help="명세 버전 폴더(HANDOFF-20 20-0; 예 2.0). 기본 없음 = 종전(1.0이 있으면 1.0)")
    a = ap.parse_args()
    if a.bench_version:
        os.environ["NN_VERIFIER_BENCH_VERSION"] = a.bench_version
    if not a.timeout_scale > 0:
        ap.error(f"--timeout-scale must be > 0 (got {a.timeout_scale})")
    if a.timeout_scale != 1.0 and a.variant == "main":
        a.variant = f"main_x{a.timeout_scale:g}"
    if a.late_verified:
        text = _instances_csv_text(a.cat, "1.0")  # 1× timeout = 클론 원본(사본 아님)
        if text is None:
            raise SystemExit(f"instances.csv not found for {a.cat}/1.0 in {BENCH_CLONE}")
        inst = [(t[0], t[1], float(t[2])) for t in csv.reader(text.splitlines()) if t and not t[0].startswith("#")]
        base = _load_ours(Path(a.base_csv)) if a.base_csv else None
        late = late_verified_rows(_load_ours(Path(a.ours)), inst, base, category=a.cat)
        Path(a.late_verified).parent.mkdir(parents=True, exist_ok=True)
        with open(a.late_verified, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=LATE_FIELDS)
            w.writeheader()
            w.writerows(late)
        print(
            f"[late] {a.cat} {late_summary(late)} base={'csv ' + a.base_csv if a.base_csv else 'runtime>timeout_1x'} → {a.late_verified}", flush=True
        )
    if a.no_score:
        return
    out_root = Path(a.out_root) if a.out_root else OUT
    variant = variant_dir(out_root, a.variant, a.cat)
    flip = (a.flip[0], int(a.flip[1])) if a.flip else None
    st = build(variant, [a.cat], Path(a.ours), Path(a.ours_dir), flip, timeout_scale=a.timeout_scale)
    print("built", variant, st, flush=True)
    if st.get("dup_keys"):
        print(
            f"WARNING: {st['dup_keys']} duplicate instance keys in {a.ours} (CSV written before DECISIONS -137? "
            "subfolder instances then collide — rerun the benchmark)",
            flush=True,
        )
    if st.get("missing"):
        print(f"WARNING: {st['missing']} instances had no row in {a.ours} — written as unknown with the instance timeout", flush=True)
    log = out_root / f"{a.variant}.log"
    rc = run(variant, log)
    print("process_results exit", rc, "log", log)
    if rc == 0:
        summ = OUT.parent / "scoring_9f_summary.csv"
        prev = [r for r in csv.DictReader(open(summ, encoding="utf-8"))] if summ.exists() else []
        rows = [r for r in prev if r["variant"] != a.variant] + summarize(a.variant, a.cat, log, st)
        with open(summ, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["variant", "category", "tool", "score", "percent", "rank", "errors", "flipped"])
            w.writeheader()
            w.writerows(rows)
        print("summary", summ, [(r["tool"], r["score"], r["percent"], r["rank"]) for r in rows if r["tool"] == "nn_verifier" and r["variant"] == a.variant])


if __name__ == "__main__":
    main()
