"""순서 7c·8a 실험 코드 — VNN-COMP 결과 저장소(vnncomp<연도>_results, sparse clone)에서 벤치마크 하나의 정답표를 만든다. 제품 코드 아님.

acas_truth.py(순서 6c)를 `--benchmark <이름>`으로 일반화한 것(HANDOFF-04 §4)을 순서 8a에서 `--year {2024,2025,2026}`으로 다시
일반화했다(HANDOFF-05 §1). 정답 규칙·출력 열은 acas_truth.py와 같다(연도와 무관).
저장소 구조(2024: 커밋 9a8fb29, 2026-09-29 확인; 2025·2026: 2026-09-30 확인): `<도구>/results.csv`(열: category, onnx 경로,
vnnlib 경로, prepare 시간, 결과, 실행 시간; 헤더 없음), `<도구>/<연도>_<벤치마크>/<onnx stem>_<vnnlib stem>.counterexample.gz`
(이름 규칙은 SCORING/process_results.py의 `{net}_{prop}`, net·prop = Path(...).stem). 도구 목록은 결과 저장소 최상위 폴더에서
자동으로 찾는다(`SCORING*`·`.`으로 시작하는 폴더 제외; 저장소가 없으면 2024 목록 TOOLS).
반례 형식: (a) VNN-LIB 1.0 S-식 ((X_i v) … (Y_j w)); (b) 2026의 VNN-LIB 2.0 텍스트 할당(`X float32 [shape]` 또는
`X [shape] float32` 머리줄 + 값 한 줄씩, 행 우선(row-major) 평탄화 — SCORING/counterexamples_v2.py parse_text_assignment).
2026 벤치마크 저장소에는 `1.0`(VNN-LIB 1.0 문법)·`2.0`(VNN-LIB 2.0 문법) 두 버전이 있고 도구마다 쓴 버전이 다르다. 인스턴스 키는
(onnx stem, vnnlib stem)이라 두 버전의 행이 같은 키로 합쳐지고, 반례 재검증은 `benchmark_dir(name, year)`가 고르는 가장 낮은
버전(1.0, 우리 파서가 읽는 문법)의 onnx·vnnlib로 한다. 두 버전이 같은 문제라는 근거는 benchmark_diff.py의 버전 교차 비교(순서 8a).
주의: 도구마다 벤치마크 행에 대회 점검용 `test/test_nano` 행이 하나 섞여 있다(category 열은 그 벤치마크). instances.csv에 없는
행이므로 건너뛰고 개수만 출력한다. 같은 (onnx, vnnlib) 행이 한 도구에 두 번 나오면 경고를 출력하고 **마지막 행**을 쓴다(acas_truth.py와 같은 동작).

정답 규칙(HANDOFF-03 §4):
  1. 어느 도구든 **유효한 반례**로 sat → `sat`. 유효 = 반례 파일이 있고 onnxruntime(우리 고정 버전)으로 원 모델을 실행해
     VNN-COMP 허용오차(입력 상자 절대 1e-4, 출력 제약 절대 1e-4 — SCORING/settings.py COUNTEREXAMPLE_ATOL)로 위반이 확인됨.
     반례 파일이 없거나 검증 실패인 sat은 `sat(unverified)`로 따로 센다(정답 sat 근거로 쓰지 않음).
  2. 유효 sat이 없고 한 도구 이상 unsat → `unsat`.
  3. 유효 sat과 unsat이 충돌 → `conflict`(따로 기록).
  4. 그 외(모두 unknown·timeout·error) → `none`.
출력: results/<벤치마크>_truth_<연도>.csv (instance, truth, n_sat_valid, n_sat_unverified, n_unsat, n_other, tools_sat_valid,
      tools_sat_unverified, tools_unsat, min_m_valid, invalid_reasons). instance = nn_verifier.io.vnncomp.instance_stem
      (`<onnx stem>__<vnnlib stem>`; DECISIONS -137부터 `onnx/`·`vnnlib/` 아래 하위 폴더가 있으면 `<폴더>_<stem>` — safenlp_2024
      `medical_perturbations_0__medical_hyperrectangle_1008`, soundnessbench_2026 `model__properties_property_000`; 다른 벤치마크 불변).
      반례 파일 이름은 nn_verifier.io.vnncomp.organizer_ce_name(주최 측 규칙: safenlp만 `medical_`/`ruarobot_` 접두)으로 주최 측 경로에서 만든다.
      `results/<벤치마크>_truth.csv`(2024, 순서 6c~7c가 쓴 파일)는 덮어쓰지 않는다 — `--out`으로 그 이름을 주면 거부한다.
      results/truth_name_map.json: 연도별 저장소 벤치마크 이름 목록·우리 이름 → 저장소 이름 매핑·클론 커밋(연도 키만 갱신).
      2026처럼 반례 옆에 주최 측 검사 결과(`*.counterexample.check.json`)가 있으면 우리 유효 판정과의 일치 여부를 출력한다(표에는 넣지 않음).
사용:  python scripts/tools/vnncomp_truth.py --benchmark yolo_2023 --year 2026 [--results-dir benchmarks/_vnncomp2026_results]
                                              [--out results/yolo_2023_truth_2026.csv] [--name-map results/truth_name_map.json]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import re
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_verifier.io.vnncomp import benchmark_dir, instance_stem, organizer_ce_name, read_instances  # noqa: E402
from nn_verifier.model.graph import load_graph  # noqa: E402
from nn_verifier.result import ort_forward  # noqa: E402
from nn_verifier.spec.types import Problem  # noqa: E402
from nn_verifier.spec.vnnlib import load_cases  # noqa: E402

TOOLS = ["alpha_beta_crown", "cora", "marabou", "neuralsat", "never2", "nnenum", "nnv", "pyrat"]  # 2024 목록(대체값)
ATOL = 1e-4  # VNN-COMP COUNTEREXAMPLE_ATOL (입력 상자·출력 제약)
YEAR = "2026"  # 기본 연도(순서 8g·H6-1부터 2026; 순서 7c까지는 2024 — 2024는 --year 2024로 명시)
YEARS = ("2024", "2025", "2026")
OUR_BENCHMARKS = ("acasxu_2023", "yolo_2023")
REPO_URL = "https://github.com/VNN-COMP/vnncomp{year}_results.git"


def results_dir(year: str | int = YEAR) -> Path:
    """연도별 결과 저장소 클론 폴더: benchmarks/_vnncomp<연도>_results."""
    return ROOT / "benchmarks" / f"_vnncomp{year}_results"


def discover_tools(rdir: Path) -> list[str]:
    """결과 저장소 최상위 폴더 = 도구(`SCORING*`·`.`으로 시작하는 것 제외, 이름순). 저장소가 없으면 TOOLS(2024)."""
    if not rdir.is_dir():
        return list(TOOLS)
    return sorted(d.name for d in rdir.iterdir() if d.is_dir() and not d.name.startswith(("SCORING", ".")))


def instance_key(onnx: str | Path, vnnlib: str | Path) -> str:
    """인스턴스 키 = nn_verifier.io.vnncomp.instance_stem(DECISIONS -137): `<onnx 줄기>__<vnnlib 줄기>`, `onnx/`·`vnnlib/` 아래 하위 폴더가 있으면
    줄기 앞에 `<폴더>_`(safenlp_2024 `medical_perturbations_0__medical_hyperrectangle_1008`). 주최 측 results.csv 경로(하위 폴더 포함)·
    우리 instances.csv 경로·일괄 실행 CSV 열 모두 같은 키를 준다. 하위 폴더가 없는 벤치마크는 종전 키 그대로."""
    return instance_stem(onnx, vnnlib)


def ce_path(rdir: Path, tool: str, benchmark: str, onnx: str | Path, vnnlib: str | Path, year: str | int = YEAR) -> Path:
    """`<도구>/<연도>_<벤치마크>/<주최 측 반례 이름>` — 이름은 nn_verifier.io.vnncomp.organizer_ce_name(process_results.py 규칙:
    `{net}_{prop}.counterexample.gz`, safenlp만 `medical_`/`ruarobot_` 접두; DECISIONS -137)."""
    return rdir / tool / f"{year}_{benchmark}" / organizer_ce_name(benchmark, onnx, vnnlib)


def longpath(p: Path) -> Path:
    """Windows MAX_PATH(260) 우회(H-14 14-0): traffic_signs_recognition_2023의 주최 측 반례 파일은 절대 경로가 280자라 LongPathsEnabled=0인
    기계에서 Path.exists()·open()이 실패한다 → 248자 이상이면 `\\?\\` 접두 절대 경로로 바꾼다(exists·gzip.open·read_text 통과 확인). 다른 OS·짧은 경로는 그대로."""
    if sys.platform != "win32" or str(p).startswith("\\\\?\\"):
        return p
    a = str(p.resolve())
    return Path("\\\\?\\" + a) if len(a) >= 248 else p


def instance_paths(benchmark: str, year: str | int | None = None) -> tuple[Path, dict[str, tuple[Path, Path]]]:
    """(벤치마크 폴더, {key: (onnx 경로, vnnlib 경로)}) — instances.csv 순서 유지(.gz 해석은 read_instances).
    year = benchmark_dir(name, year); None = nn_verifier 기본 연도(2026, 순서 8g). 2024는 year=2024로 명시한다(순서 7c까지와 같은 폴더
    _vnncomp2024/benchmarks/<이름>)."""
    bench = benchmark_dir(benchmark, year)
    if bench is None:
        raise SystemExit(f"benchmark dir not found: {benchmark} (year={year})")
    out = {}
    for o, v, _ in read_instances(bench / "instances.csv"):
        out[instance_key(o, v)] = (o, v)
    return bench, out


_V2_HEADER = re.compile(r"^([A-Za-z_][\w.]*)\s+(?:float32|real)\s*\[([^\]]*)\]$|^([A-Za-z_][\w.]*)\s*\[([^\]]*)\]\s*(?:float32|real)$")
_V2_EQ_TOL = 1e-6  # 16e-2: 2.0 반례가 치환된 입력 등식(X_f == X_g)을 이 값보다 크게 어기면 유효 아님


def _ce_text(path: Path) -> str:
    return gzip.open(path, "rt", encoding="utf-8").read() if path.suffix == ".gz" else path.read_text(encoding="utf-8")


def parse_ce(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """반례 파일 → (x, y) 평탄화 배열. VNN-LIB 1.0 S-식과 2.0 텍스트 할당(행 우선 평탄화) 둘 다 읽는다(2.0은 텐서 이름 X·Y)."""
    text = _ce_text(path)
    if re.search(r"\(\s*[XY]_\d+\s", text):
        xs, ys = {}, {}
        for kind, i, v in re.findall(r"\(\s*([XY])_(\d+)\s+([^\s()]+)\s*\)", text):
            (xs if kind == "X" else ys)[int(i)] = float(v)
        return np.array([xs[i] for i in range(len(xs))]), np.array([ys[j] for j in range(len(ys))])
    vals = parse_ce_named(path, text)
    return vals["X"], vals.get("Y", np.array([]))


def parse_ce_named(path: Path, text: str | None = None) -> dict[str, np.ndarray]:
    """2.0 텍스트 할당 → {텐서 이름: 평탄 값}(16e-2: 다중 망 `X_f`·`Y_f`·`X_g`·`Y_g` 등 임의 이름; `sat` 첫 줄은 뗌)."""
    text = _ce_text(path) if text is None else text
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if lines and lines[0] == "sat":
        lines.pop(0)
    vals: dict[str, np.ndarray] = {}
    pos = 0
    while pos < len(lines):
        m = _V2_HEADER.match(lines[pos])
        if not m:
            raise ValueError(f"{path}: invalid assignment header {lines[pos]!r}")
        name = m.group(1) or m.group(3)
        dims = m.group(2) if m.group(1) else m.group(4)
        n = int(np.prod([int(d) for d in dims.split(",") if d.strip()])) if dims.strip() else 1
        vals[name] = np.array([float(v) for v in lines[pos + 1 : pos + 1 + n]])
        if len(vals[name]) != n:
            raise ValueError(f"{path}: not enough values for {name}")
        pos += 1 + n
    return vals


def v2_point(lowered, tensors: dict[str, np.ndarray]) -> tuple[np.ndarray | None, str]:
    """2.0 반례의 입력 텐서 → 합성 입력 x′(Lowered.input_map; 합성 좌표마다 선언 순서 첫 텐서 좌표의 값 = 대표 좌표).
    같은 합성 좌표로 치환된 좌표끼리 |차| > _V2_EQ_TOL이면 (None, 'input_equality_violated(<최대 차>)')."""
    n_in = int(lowered.scope["n_in"])
    x = np.full(n_in, np.nan)
    worst = 0.0
    for im in lowered.input_map:
        v = tensors[im["name"]]  # 없으면 KeyError → parse_error
        idx = np.asarray(im["idx"], int)
        if v.size != idx.size:
            raise ValueError(f"tensor {im['name']} has {v.size} values, expected {idx.size}")
        for i, val in zip(idx, v):
            if np.isnan(x[i]):
                x[i] = val
            else:
                worst = max(worst, abs(float(val) - float(x[i])))
    if np.isnan(x).any():
        raise ValueError("composite input coordinate without value")
    if worst > _V2_EQ_TOL:
        return None, f"input_equality_violated({worst:.3g})"
    return x, "ok"


class CeChecker:
    """반례 유효 판정(정답표·채점 공용, 16e-2). 1.0 인스턴스는 종전 경로(load_graph(onnx) + cases_any + parse_ce + valid_ce),
    VNN-LIB 2.0 인스턴스(sniff_v2)는 vnnlib2.lower → 합성 ONNX + 1.0 case 텍스트, 반례 텐서 → x′(v2_point) → valid_ce(합성 그래프
    onnxruntime 실행, 상자 절대 1e-4·어느 항의 모든 행 ≤ 1e-4 — 1.0과 같은 규약; 반례 파일의 Y 값은 쓰지 않음). 망·case·환원은 캐시."""

    def __init__(self):
        self.graphs, self.cases, self.lowered = {}, {}, {}

    @staticmethod
    def is_v2(vnnlib_p) -> bool:
        from nn_verifier.spec.vnnlib2 import sniff_v2

        return Path(vnnlib_p).is_file() and sniff_v2(vnnlib_p)

    def check(self, key: str, onnx_field, vnnlib_p: Path, ce: Path) -> tuple[bool, float | None, str]:
        if self.is_v2(vnnlib_p):
            return self._check_v2(key, onnx_field, vnnlib_p, ce)
        onnx_p = onnx_field
        gk = str(onnx_p)  # 망 캐시 열쇠 = 경로(-137: medical/·ruarobot/의 같은 이름 망은 다른 망)
        if gk not in self.graphs:
            self.graphs[gk] = load_graph(onnx_p) if onnx_p.is_file() else None  # H-14 14-0: 없는 망(large_models 미수신)은 None
        if key not in self.cases:
            self.cases[key] = cases_any(vnnlib_p, self.graphs[gk]) if self.graphs[gk] is not None else None
        try:
            if self.graphs[gk] is None:
                raise FileNotFoundError(onnx_p)
            x, _ = parse_ce(ce)
            return valid_ce(self.cases[key], self.graphs[gk], x)
        except (ValueError, KeyError) as e:  # 형식 오류·차원 불일치 → 유효 아님(사유 기록)
            return False, None, f"parse_error({type(e).__name__})"
        except FileNotFoundError:  # H-14 14-0: onnx 없음 → 검증 불가(사유 기록; 정답은 다른 도구 행으로)
            return False, None, "onnx_missing"

    def _check_v2(self, key: str, onnx_field, vnnlib_p: Path, ce: Path) -> tuple[bool, float | None, str]:
        from nn_verifier.spec.vnnlib import UnsupportedSpec
        from nn_verifier.spec.vnnlib2 import lower

        if key not in self.lowered:
            try:
                L = lower(vnnlib_p, str(onnx_field))
                g = load_graph(L.composite_onnx_path)
                self.lowered[key] = (L, g, cases_any(L.vnnlib1_path, g))
            except (UnsupportedSpec, FileNotFoundError) as e:
                self.lowered[key] = f"lower_error({type(e).__name__})"
        if isinstance(self.lowered[key], str):
            return False, None, self.lowered[key]
        L, g, cs = self.lowered[key]
        try:
            x, why = v2_point(L, parse_ce_named(ce))
        except (ValueError, KeyError) as e:
            return False, None, f"parse_error({type(e).__name__})"
        if x is None:
            return False, None, why
        return valid_ce(cs, g, x)


def cases_any(vnnlib_p: Path, graph) -> list:
    """load_cases — 우리 그래프가 출력 모양을 모르는 망(지원 밖 op 뒤는 모양 추론을 멈춤: H-14 14-0 시점의 Sigmoid·Sign 망)이면
    onnxruntime 영입력 출력 크기로 n_out을 정해 같은 Problem 목록을 만든다(반례 검증은 어차피 onnxruntime 순전파)."""
    try:
        return load_cases(vnnlib_p, graph)
    except KeyError:
        from nn_verifier.result import ort_forward
        from nn_verifier.spec.vnnlib import _cases, read_text

        n_out = int(ort_forward(graph, np.zeros(graph.input_dim, dtype=np.float32)).size)
        cs = _cases(read_text(vnnlib_p), graph.input_dim, n_out)
        name = Path(vnnlib_p).name
        return [Problem(graph, box, objs, id=f"{name}#case{i}" if len(cs) > 1 else name) for i, (box, objs) in enumerate(cs)]


def valid_ce(cases, graph, x: np.ndarray) -> tuple[bool, float, str]:
    """(유효, 최소 m, 사유). 어느 case(입력 상자)든 상자 안(절대 1e-4)이고 어느 위반 항의 모든 행이 ≤ +1e-4이면 유효."""
    x32 = np.asarray(x, dtype=np.float32)
    y = ort_forward(graph, x32).astype(np.float64)
    best_m, reason = np.inf, "outside_box"
    for p in cases:
        box = p.input_set
        if not (np.all(x32 >= box.lo - ATOL) and np.all(x32 <= box.hi + ATOL)):
            continue
        reason = "no_violation"
        for obj in p.objectives:
            m = float(np.max(obj.C @ y - obj.d))  # m ≤ 0 ⇔ 이 항의 모든 행 위반
            best_m = min(best_m, m)
            if m <= ATOL:
                return True, m, "ok"
    return False, best_m, reason


def _git_head(d: Path) -> str | None:
    try:
        return subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def repo_benchmarks(rdir: Path, tools: list[str]) -> dict[str, dict[str, Counter]]:
    """{category: {tool: Counter(벤치마크 버전 폴더)}} — 모든 results.csv의 category 값(버전 폴더는 경로에 있으면, 없으면 '')."""
    out: dict[str, dict[str, Counter]] = defaultdict(lambda: defaultdict(Counter))
    for tool in tools:
        f = rdir / tool / "results.csv"
        if not f.exists():
            continue
        for row in csv.reader(open(f, newline="", encoding="utf-8")):
            if not row:
                continue
            m = re.search(r"/benchmarks/" + re.escape(row[0]) + r"/([^/]+)/onnx/", row[1]) if len(row) > 1 else None
            out[row[0]][tool][m.group(1) if m else ""] += 1
    return out


def write_name_map(year: str, rdir: Path, tools: list[str], path: Path, ours=OUR_BENCHMARKS, verbose: bool = True) -> dict:
    """저장소 벤치마크 이름 목록을 출력하고 우리 이름 → 저장소 이름 매핑을 path(JSON)의 year 키에 기록한다.
    같은 이름이 있으면 그대로(identity), 없으면 None + 후보(첫 토큰이 같은 이름들) — 멈추지 않고 보고."""
    cats = repo_benchmarks(rdir, tools)
    names = sorted(cats)
    if verbose:
        print(f"[{year}] benchmark names in {rdir.name} ({len(names)}): {' '.join(names)}")
    mapping, candidates, versions = {}, {}, {}
    for ours_name in ours:
        if ours_name in cats:
            mapping[ours_name] = ours_name
            versions[ours_name] = {t: dict(c) for t, c in sorted(cats[ours_name].items())}
        else:
            mapping[ours_name] = None
            head = ours_name.split("_")[0]
            candidates[ours_name] = [n for n in names if n.split("_")[0] == head or head in n]
            if verbose:
                print(f"   WARNING {ours_name} not in {year} results; candidates: {candidates[ours_name]}")
    bench_repo = ROOT / "benchmarks" / (f"_vnncomp{year}")
    data = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
    data[str(year)] = {
        "results_repo": REPO_URL.format(year=year),
        "results_dir": rdir.name,
        "results_commit": _git_head(rdir),
        "benchmarks_dir": bench_repo.name,
        "benchmarks_commit": _git_head(bench_repo) if bench_repo.is_dir() else None,
        "tools": tools,
        "repo_benchmarks": names,
        "map": mapping,
        "candidates": candidates,
        "result_versions": versions,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(sorted(data.items())), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    if verbose:
        print(f"   name map {mapping} → {path}")
    return data


def build_truth(name: str, year: str = YEAR, rdir: Path | None = None, out: Path | None = None, verbose: bool = True) -> dict:
    """정답표 하나를 만든다. 인스턴스는 그 연도 폴더(benchmark_dir(name, year); 2024는 순서 7c와 같은 폴더). 반환: 정답 개수."""
    year = str(year)
    rdir = results_dir(year) if rdir is None else Path(rdir)
    out = ROOT / "results" / f"{name}_truth_{year}.csv" if out is None else Path(out)
    say = print if verbose else (lambda *a, **k: None)
    tools = discover_tools(rdir)
    say(f"[{year}] tools ({len(tools)}): {' '.join(tools)}")
    bench, paths = instance_paths(name, year)  # 순서 8g: 2024도 명시(기본 연도가 2026으로 바뀜)
    say(f"[{year}] instances: {bench} ({len(paths)})")
    keys = list(paths)
    per: dict[tuple, dict] = {k: {} for k in keys}
    checker = CeChecker()
    check = Counter()
    v2_cls = Counter()
    check_diff = []
    for tool in tools:
        f = rdir / tool / "results.csv"
        if not f.exists():
            say(f"missing {f}")
            continue
        n, skipped, dups = 0, [], []
        for row in csv.reader(open(f, newline="", encoding="utf-8")):
            if not row or row[0] != name:
                continue
            k = instance_key(row[1], row[2])
            if k not in per:
                skipped.append(k)
                continue
            n += 1
            if tool in per[k]:
                dups.append(k)
            res = row[4].strip()
            rec = {"result": res, "time": float(row[5]) if row[5] else None, "valid": None, "m": None, "why": None}
            if res == "sat":
                ce = longpath(ce_path(rdir, tool, name, row[1], row[2], year))  # 주최 측 경로(하위 폴더 포함)로 반례 이름(-137); 긴 경로 우회(H-14)
                if ce.exists():
                    onnx_p, vnnlib_p = paths[k]
                    ok, m, why = checker.check(k, onnx_p, vnnlib_p, ce)  # 16e-2: 1.0 종전 경로 그대로 · 2.0은 환원 경로(CeChecker)
                    rec.update(valid=ok, m=m, why=why)
                    cj = ce.with_name(ce.name[: -len(".gz")] + ".check.json")
                    if cj.exists():
                        cjd = json.loads(cj.read_text(encoding="utf-8"))
                        theirs = bool(cjd.get("establishes_sat"))
                        check["agree" if theirs == ok else "disagree"] += 1
                        if theirs != ok:
                            check_diff.append((k, tool, ok, theirs, m, why))
                        if checker.is_v2(vnnlib_p):
                            v2_cls[f"{cjd.get('classification')}/{'valid' if ok else 'invalid'}"] += 1
                else:
                    rec.update(valid=False, why="no_ce_file")
            per[k][tool] = rec  # 중복 행이면 마지막 행이 남는다(acas_truth.py와 같음)
        msg = f"{tool}: {n} {name} rows"
        if skipped:
            msg += f" (skipped {len(skipped)} not in instances.csv: {', '.join(skipped)})"
        say(msg)
        for k in dups:
            say(f"   WARNING duplicate row for {k} in {tool} — last row kept")
    counts = defaultdict(int)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "instance",
                "truth",
                "n_sat_valid",
                "n_sat_unverified",
                "n_unsat",
                "n_other",
                "tools_sat_valid",
                "tools_sat_unverified",
                "tools_unsat",
                "min_m_valid",
                "invalid_reasons",
            ]
        )
        for k in keys:
            recs = per[k]
            sat_valid = sorted(t for t, r in recs.items() if r["result"] == "sat" and r["valid"])
            sat_unv = sorted(t for t, r in recs.items() if r["result"] == "sat" and not r["valid"])
            unsat = sorted(t for t, r in recs.items() if r["result"] == "unsat")
            other = [t for t in recs if t not in sat_valid + sat_unv + unsat]
            if sat_valid and unsat:
                truth = "conflict"
            elif sat_valid:
                truth = "sat"
            elif unsat:
                truth = "unsat"
            else:
                truth = "none"
            counts[truth] += 1
            mm = min((recs[t]["m"] for t in sat_valid), default=None)
            inv = ";".join(f"{t}:{recs[t]['why']}" for t in sat_unv)
            w.writerow(
                [
                    k,
                    truth,
                    len(sat_valid),
                    len(sat_unv),
                    len(unsat),
                    len(other),
                    " ".join(sat_valid),
                    " ".join(sat_unv),
                    " ".join(unsat),
                    "" if mm is None else f"{mm:.6g}",
                    inv,
                ]
            )
    say(f"truth counts: {dict(counts)} → {out}")
    unv = [(k, t, r["why"], r["m"]) for k, recs in per.items() for t, r in recs.items() if r["result"] == "sat" and not r["valid"]]
    say(f"sat rows whose counterexample did not verify under VNN-COMP tolerance: {len(unv)}")
    for k, t, why, m in unv[:20]:
        say("   ", k, t, why, m)
    if check:
        say(f"organizer check.json vs our validity (establishes_sat == valid): {dict(check)}")
        for d in check_diff:
            say("    DIFF instance/tool/ours_valid/theirs_establishes_sat/m/why:", d)
    if v2_cls:
        say(f"organizer check.json classification/our validity (VNN-LIB 2.0 instances): {dict(sorted(v2_cls.items()))}")
    return dict(counts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True, help="VNN-COMP 벤치마크 이름(예: acasxu_2023, yolo_2023)")
    ap.add_argument("--year", default=YEAR, choices=YEARS, help="결과 저장소 연도(기본 2026, 순서 8g)")
    ap.add_argument("--results-dir", default=None, help="기본 benchmarks/_vnncomp<year>_results")
    ap.add_argument("--out", default=None, help="기본 results/<benchmark>_truth_<year>.csv")
    ap.add_argument("--name-map", default=str(ROOT / "results" / "truth_name_map.json"))
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    name, year = args.benchmark, args.year
    rdir = Path(args.results_dir) if args.results_dir else results_dir(year)
    out = Path(args.out) if args.out else ROOT / "results" / f"{name}_truth_{year}.csv"
    legacy = (ROOT / "results" / f"{name}_truth.csv").resolve()
    if out.resolve() == legacy:
        raise SystemExit(f"refusing to overwrite {legacy} (2024 truth used by earlier steps); choose another --out")
    write_name_map(year, rdir, discover_tools(rdir), Path(args.name_map), ours=tuple(dict.fromkeys(OUR_BENCHMARKS + (name,))))
    build_truth(name, year, rdir, out)


if __name__ == "__main__":
    main()
