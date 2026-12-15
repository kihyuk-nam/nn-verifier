"""VNN-COMP 입출력: Result ↔ out.txt(첫 줄 + sat 반례 S-식), instances.csv 읽기·.gz 경로 해석, 벤치마크 폴더 탐색, 일괄 실행 CSV,
presets.json → run_instance 옵션(presets_to_opts; 선택 옵션은 기본값이 아닐 때만 키 — 순서 9e부터 default·acasxu_2023·test는
local_search=True·local_search_frac 0.05), 병렬 일괄 실행(workers 프로세스 × threads 스레드, H3-6).

보장하는 것: out.txt 첫 줄은 Status 5종의 1:1 대응(unsat/sat/unknown/timeout/error); sat이면 둘째 줄 S-식에 입력 X 전부(repr 17자리,
  float32 값)와 출력 Y 전부(**onnxruntime 출력**, 우리 계산 아님)를 쓴다. instances.csv의 경로가 없으면 `.gz`를 붙여 찾는다(사실 4).
  병렬 실행의 인스턴스별 timeout은 instances.csv 값이고 CSV 각 행의 CONFIG 열에 workers·threads·옵션을 적는다(순차 시간과 섞지 않도록).
  일괄 실행 timeout_scale(기본 1.0 = 종전)은 인스턴스별 timeout에 곱하고 1이 아니면 CONFIG에 적는다(late verified 수집).
  벤치마크 기본 연도는 DEFAULT_BENCHMARK_YEAR(2026, 순서 8g·H6-1)이고, 일괄 실행 CSV의 CONFIG 열에 그 폴더의 연도·저장소 커밋을 적는다.
  인스턴스 키(instance_stem)는 `onnx/`·`vnnlib/` 아래 하위 폴더를 이름에 넣어(-137) 한 벤치마크 안에서 겹치지 않는다(safenlp_2024).
보장하지 않는 것: 주최 측 채점 스크립트(run_single_instance.sh)의 실행 — 그것은 scripts/와 bash 환경의 몫; 병렬 실행의 시간 재현성;
  벤치마크 저장소 커밋이 README에 적힌 값과 같다는 것(기록만 한다 — git이 없거나 클론이 아니면 None).
"""

from __future__ import annotations

import csv
import json
import os
import re
import subprocess
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from nn_verifier.result import Counterexample, Result, Status

ROOT = Path(__file__).resolve().parents[3]
BENCH = ROOT / "benchmarks"


DEFAULT_BENCHMARK_YEAR = 2026  # 순서 8g(H6-1): year 없음 = 2026 폴더의 가장 낮은 버전(1.0/)
_FALLBACK_WARNED: set[str] = set()
_VERSION_WARNED: set[tuple[str, str]] = set()
_COMMIT_CACHE: dict[int, str | None] = {}
_YEAR_RE = re.compile(r"_vnncomp(\d{4})(?![0-9_])")  # _vnncomp2026 (O) · _vnncomp2026_results (X)


BENCH_VERSION_ENV = "NN_VERIFIER_BENCH_VERSION"  # HANDOFF-20 20-0: 명세 버전 폴더 선택(예 "2.0"); 없음·빈 값 = 종전(가장 낮은 버전)


def bench_version(version: str | None = None) -> str | None:
    """명세 버전 선택값: 인자 → 환경 변수 NN_VERIFIER_BENCH_VERSION → None(종전 = 가장 낮은 버전 폴더). 환경 변수라서 일괄 실행의 작업자·체인의
    하위 프로세스가 같은 값을 물려받는다."""
    v = version if version is not None else os.environ.get(BENCH_VERSION_ENV)
    v = str(v).strip() if v is not None else ""
    return v or None


def _year_dir(name: str, year: int | str, version: str | None = None) -> Path | None:
    """benchmarks/_vnncomp<year>/benchmarks/<name> — instances.csv가 바로 있으면 그 폴더, 없으면 instances.csv를 가진 버전 하위 폴더 중
    가장 낮은 버전(2026: `1.0` = VNN-LIB 1.0 문법, `2.0` = VNN-LIB 2.0 문법, 순서 8a).
    version(HANDOFF-20 20-0; bench_version 규칙)이 있으면 그 버전 폴더만 — 없으면 None이고 이름마다 한 번 경고한다(다른 버전으로 후퇴하지
    않는다: "2.0으로 쟀다"는 기록이 1.0 파일로 만들어지지 않게). 버전 폴더가 아예 없는 벤치마크(instances.csv가 바로 있음)는 그대로."""
    base = BENCH / f"_vnncomp{year}" / "benchmarks" / name
    if not base.is_dir():
        return None
    if (base / "instances.csv").is_file():
        return base
    version = bench_version(version)
    if version is not None:
        d = base / version
        if (d / "instances.csv").is_file():
            return d
        if (name, version) not in _VERSION_WARNED:
            _VERSION_WARNED.add((name, version))
            warnings.warn(f"benchmark {name!r}: version folder {version!r} not found under {base} (no fallback to another version)", stacklevel=3)
        return None

    def _ver(d: Path) -> tuple:
        return tuple((0, int(t), "") if t.isdigit() else (1, 0, t) for t in d.name.split("."))

    versions = sorted((d for d in base.iterdir() if d.is_dir() and (d / "instances.csv").is_file()), key=_ver)
    return versions[0] if versions else None


def benchmark_dir(name: str, year: int | str | None = None, version: str | None = None) -> Path | None:
    """year 없음: DEFAULT_BENCHMARK_YEAR(2026)의 _vnncomp2026/benchmarks/<name>(버전 폴더면 가장 낮은 버전 `1.0/`, 순서 8g·H6-1).
    그 폴더가 없으면 종전 규칙 benchmarks/<name>(링크·정션) → benchmarks/_vnncomp2024/benchmarks/<name>(DECISIONS -5)으로 후퇴하고
    이름마다 한 번 경고한다. year 있음: benchmarks/_vnncomp<year>/benchmarks/<name>(같은 버전 규칙, 후퇴 없음 — 순서 8a와 같음).
    version(HANDOFF-20 20-0): 명세 버전 폴더 선택(인자 → 환경 변수 NN_VERIFIER_BENCH_VERSION → 없음 = 종전). 버전을 골랐는데 2026 폴더에 그 버전이
    없으면 None(종전 규칙의 다른 폴더·다른 버전으로 후퇴하지 않는다)."""
    if year is not None:
        return _year_dir(name, year, version)
    d = _year_dir(name, DEFAULT_BENCHMARK_YEAR, version)
    if d is not None:
        return d
    if bench_version(version) is not None and (BENCH / f"_vnncomp{DEFAULT_BENCHMARK_YEAR}" / "benchmarks" / name).is_dir():
        return None  # 버전 폴더가 있는 벤치마크에서 고른 버전이 없음 — 1.0 문법 폴더로 후퇴하지 않는다
    for p in (BENCH / name, BENCH / "_vnncomp2024" / "benchmarks" / name):
        if p.is_dir():
            if name not in _FALLBACK_WARNED:
                _FALLBACK_WARNED.add(name)
                warnings.warn(
                    f"benchmark {name!r}: _vnncomp{DEFAULT_BENCHMARK_YEAR} folder not found — falling back to {p} (see benchmarks/README.md)",
                    stacklevel=2,
                )
            return p
    return None


def benchmark_year_of(path: str | Path | None) -> int | None:
    """경로 안의 `_vnncomp<연도>` 폴더 이름에서 연도를 읽는다(여럿이면 마지막). 없으면 None(toy·임시 폴더·링크 benchmarks/<이름>)."""
    if path is None:
        return None
    m = _YEAR_RE.findall(Path(path).as_posix())
    return int(m[-1]) if m else None


def benchmark_commit(year: int | str | None) -> str | None:
    """`git -C benchmarks/_vnncomp<year> rev-parse HEAD`(40자). 폴더·git이 없거나 실패하면 None. 연도별로 캐시한다."""
    if year is None:
        return None
    y = int(year)
    if y not in _COMMIT_CACHE:
        d = BENCH / f"_vnncomp{y}"
        sha = None
        if d.is_dir():
            try:
                out = subprocess.run(["git", "-C", str(d), "rev-parse", "HEAD"], capture_output=True, text=True, timeout=10)
                sha = out.stdout.strip() if out.returncode == 0 and out.stdout.strip() else None
            except (OSError, subprocess.SubprocessError):
                sha = None
        _COMMIT_CACHE[y] = sha
    return _COMMIT_CACHE[y]


_VERSION_DIR = re.compile(r"^\d+(\.\d+)*$")


def benchmark_name(bench: str | Path) -> str:
    """벤치마크 폴더 → 이름. 버전 하위 폴더(2026의 `.../<이름>/1.0`)면 부모 이름(순서 8g: CSV CATEGORY·기본 출력 이름이 '1.0'이 되지 않게)."""
    bench = Path(bench)
    return bench.parent.name if _VERSION_DIR.match(bench.name) else bench.name


def benchmark_record(path: str | Path | None) -> dict:
    """{"benchmark_year": 연도 | None, "benchmark_commit": 커밋 | None} — path(벤치마크 폴더·onnx 경로)에서 읽는다(순서 8g)."""
    y = benchmark_year_of(path)
    return {"benchmark_year": y, "benchmark_commit": benchmark_commit(y)}


def resolve_path(p: str | Path) -> Path:
    """p가 있으면 p, 없으면 p + '.gz' (HANDOFF-02 사실 4)."""
    p = Path(p)
    if p.exists():
        return p
    gz = p.with_name(p.name + ".gz")
    if gz.exists():
        return gz
    raise FileNotFoundError(f"{p} (nor {gz})")


def read_instances(csv_path: str | Path, missing_ok: bool = True) -> list[tuple[Path, Path, float]]:
    """instances.csv(onnx, vnnlib, timeout) → 절대 경로(.gz 해석)와 초.
    missing_ok(HANDOFF-14 14-0): 파일이 없는 행(cgan2026 `small_transformer` — `large_models.zip` 미수신)은 CSV에 적힌 경로를 그대로
    돌려준다 — 일괄 실행(_run_one)에서 load_graph의 FileNotFoundError가 `error` 행으로 남고 나머지 인스턴스는 계속된다(인스턴스 수는
    instances.csv와 같게 유지). False면 종전대로 FileNotFoundError.
    다중 망 칸(HANDOFF-16-ext 16e-1, `[`로 시작)은 Path가 아니라 **원 문자열**로 돌려준다 — 칸 안 경로(instances.csv 폴더 기준, `.gz`)는
    spec.vnnlib2.lower가 vnnlib 경로의 `vnnlib/` 부모(= instances.csv 폴더)에서 해석한다."""
    csv_path = Path(csv_path)
    out = []

    def res(p: Path) -> Path:
        try:
            return resolve_path(p)
        except FileNotFoundError:
            if not missing_ok:
                raise
            return p

    with open(csv_path, newline="", encoding="utf-8") as f:
        for row in csv.reader(f):
            if not row or row[0].startswith("#"):
                continue
            onnx, vnnlib, timeout = (c.strip() for c in row[:3])
            if is_network_list(onnx):  # 16e-1: 다중 망 `[('f', …), ('g', …)]` — 칸 그대로(문자열),
                out.append((onnx, res(csv_path.parent / vnnlib), float(timeout)))  # 경로 해석은 spec.vnnlib2.lower
                continue
            out.append((res(csv_path.parent / onnx), res(csv_path.parent / vnnlib), float(timeout)))
    return out


def is_network_list(cell) -> bool:
    """instances.csv onnx 칸이 다중 망 목록(`[('f', …), …]`, VNN-LIB 2.0 벤치마크)인가."""
    return isinstance(cell, str) and cell.lstrip().startswith("[")


def parse_network_field(cell) -> list[tuple[str | None, str]]:
    """onnx 칸 → [(망 이름, 경로)]; 단일 경로는 [(None, 경로)](주최 측 benchmark_instances.parse_network_field와 같은 규칙).
    망 이름은 2.0 명세의 declare-network 이름과 같아야 한다(spec.vnnlib2.lower가 확인)."""
    from nn_verifier.spec.vnnlib2 import parse_network_field as _p

    return _p(str(cell)) if is_network_list(cell) else [(None, str(cell))]


def cex_sexpr(x: np.ndarray, y: np.ndarray) -> str:
    """((X_0 v) … (X_{n−1} v) (Y_0 w) … (Y_{m−1} w)) — 05 §11.2."""
    xs = " ".join(f"(X_{i} {repr(float(v))})" for i, v in enumerate(np.asarray(x).ravel()))
    ys = " ".join(f"(Y_{j} {repr(float(v))})" for j, v in enumerate(np.asarray(y).ravel()))
    return f"({xs} {ys})"


def write_out(result: Result, path: str | Path, problem=None, lowered=None) -> None:
    """out.txt: 첫 줄 판정, sat이면 둘째 줄에 반례 S-식(Counterexample의 x·y — y는 onnxruntime 출력).
    lowered(16e-1, spec.vnnlib2.Lowered; 기본 None = 종전): 2.0 명세에서 환원한 결과면 sat 반례를 2.0 텍스트 할당 형식
    (선언 순서 망마다 `X_f real [1,1,1,5]` + 값 줄, 그다음 출력 텐서)으로 쓴다 — x는 치환을 되돌린 합성 입력, y는 합성 ONNX의
    onnxruntime 출력 중 그 망의 구간(식 출력 좌표는 쓰지 않음)."""
    lines = [result.to_vnncomp()]
    if result.status is Status.FALSIFIED:
        cd = result.payload.get("counterexample")
        if cd is None:
            raise ValueError("FALSIFIED result without counterexample payload")
        cx = Counterexample.from_dict(cd)
        if lowered is not None:
            from nn_verifier.spec.vnnlib2 import assignment_text

            lines.append(assignment_text(lowered, cx.x, cx.y))
        else:
            lines.append(cex_sexpr(cx.x, cx.y))
    Path(path).write_text("\n".join(lines) + "\n", encoding="utf-8")


_PAIR = re.compile(r"\(\s*([XY])_(\d+)\s+([^\s()]+)\s*\)")


def parse_out(path: str | Path) -> tuple[str, tuple[np.ndarray, np.ndarray] | None]:
    """out.txt → (첫 줄, (X 배열, Y 배열) | None)."""
    text = Path(path).read_text(encoding="utf-8").strip().split("\n", 1)
    status = text[0].strip()
    if len(text) < 2 or status != "sat":
        return status, None
    xs, ys = {}, {}
    for kind, i, v in _PAIR.findall(text[1]):
        (xs if kind == "X" else ys)[int(i)] = float(v)
    x = np.array([xs[i] for i in range(len(xs))])
    y = np.array([ys[j] for j in range(len(ys))])
    return status, (x, y)


CSV_HEADER = ["CATEGORY", "ONNX", "VNNLIB", "PREPARE_RUNTIME", "RESULT_STR", "RUNTIME", "STATUS_REASON", "CONFIG"]
PRESETS = ROOT / "scripts" / "presets.json"


def preset_key(category: str, presets: dict, device: str | None = None) -> str:
    """presets.json에서 고를 항목 이름(순서 10-4, H10-9): device가 있고 "<category>@<device>"가 있으면 그것, 아니면 category가 있으면
    category, 아니면 "default". 프리셋 선택만 device별이다 — verify는 device를 보고 값을 바꾸지 않는다(§3.8 옵션 직교 원칙)."""
    if device and f"{category}@{device}" in presets:
        return f"{category}@{device}"
    return category if category in presets else "default"


def presets_to_opts(category: str, presets_path: str | Path = PRESETS, device: str | None = None, extra_args: list[str] | None = None) -> dict:
    """scripts/presets.json의 CLI 인자 목록(run_instance.sh용)을 run.py의 argparse로 파싱해 run_instance 키워드 dict로 바꾼다
    (HANDOFF-03 §4). timeout·json·vnncomp-out·prepare-only는 넣지 않는다(인스턴스별 timeout은 instances.csv 값).
    선택 옵션(retighten·device·dump_open·split_layers·leaf·cand_extra·local_search)은 기본값이 아닐 때만 키를 넣는다(끈 프리셋의 CONFIG 열 불변):
    --leaf는 leaf·leaf_max·leaf_time·backend 넷을, --local-search(순서 9e 채택: default·acasxu_2023·test)는 local_search·local_search_frac
    둘을 함께 넣고, --cand-extra는 정렬 문자열("rows,upper")로 넣는다. --sat-margin(순서 9-C F5)은 δ > 0일 때만 sat_margin·
    sat_margin_scaled 둘을 넣는다(대회 프리셋 접미 *_vnncomp).
    device(순서 10-4, H10-9): 주면 "<category>@<device>" 항목이 있을 때 그것을 고른다(preset_key; 없으면 category → default — device를
    주지 않은 호출과 같은 dict). 고른 항목의 --inter-alpha-*(iters > 0일 때만 inter_alpha_iters, layers는 None이 아닐 때, lr·granularity는
    기본값이 아닐 때)·--batch-k(None이 아닐 때만 batch_k)·--opt-dtype(float64가 아닐 때만 opt_dtype, 13-1 F9b)도 같은 규칙으로 키를 넣는다(cpu 프리셋의 CONFIG 열 불변). device 값 자체는
    넣지 않는다 — 항목의 --device(기본 cpu)는 종전 규칙 그대로이고, cuda로 돌릴 호출 쪽이 opts에 {"device": "cuda"}를 더한다.
    --attack-stage1-frac(순서 13-2)·--attack-stage1-min-steps(18-4)도 > 0일 때만 attack_stage1_frac·attack_stage1_min_steps 키(0이면 키 없음 — CONFIG 열 불변). --no-deadline-cut(F9b-5 스위치)은
    끈 항목만 deadline_cut = False. HANDOFF-15 15-1: --ste·--attack-step·--attack-init도 기본(identity·apgd·sample)이 아닐 때만 키
    (ste·attack_step·attack_init); 15-3 --attack-lattice도 켰을 때만 attack_lattice. 15-4 --attack-cfg: 있으면 개별 옵션 값 위에 덮어쓴
    실효 AttackConfig(cfg 우선)를 풀어 **같은 개별 키**(attack = method, ste·attack_step·attack_init·attack_lattice·attack_stage1_frac — 같은
    "기본이 아닐 때만" 규칙)로 넣는다 — attack_cfg 키는 없다(run_instance가 같은 값으로 cfg를 다시 만든다; 없는 항목의 dict·CONFIG 열 불변). extra_args(기본 None = 종전): 프리셋 인자 뒤에 덧붙이는 run.py 인자 목록(bench_run --extra-args — 프리셋
    **값**을 바꾸지 않고 실행 인자로 시험할 때; 뒤에 온 값이 이긴다)."""
    from nn_verifier.run import build_parser

    presets = json.loads(Path(presets_path).read_text(encoding="utf-8"))
    args = presets[preset_key(category, presets, device)]
    ns = build_parser().parse_args(["_onnx", "_vnnlib", *args, *(extra_args or [])])
    if ns.attack_cfg:  # HANDOFF-15 15-4: cfg를 개별 값으로 풀어 아래 규칙 그대로
        from nn_verifier.attack.config import AttackConfig

        c = AttackConfig.from_flags(
            ns.attack,
            ns.attack_init,
            ns.attack_step,
            ns.ste,
            ns.attack_lattice,
            ns.attack_stage1_frac,
            ns.attack_cfg,
            stage1_min_steps=ns.attack_stage1_min_steps,
        )
        ns.attack, ns.attack_init, ns.attack_step, ns.ste = c.method, c.init, c.step, c.ste
        ns.attack_lattice, ns.attack_stage1_frac, ns.attack_stage1_min_steps = c.lattice, c.stage1_frac, c.stage1_min_steps
    extra = {"retighten": ns.retighten} if ns.retighten is not None else {}  # 순서 8d: 켤 때만(끈 프리셋의 CONFIG 열은 종전 그대로)
    if ns.device != "cpu":  # 순서 8f: cpu가 아닐 때만(같은 이유)
        extra["device"] = ns.device
    if ns.dump_open:  # 순서 9b·9c: 기본값이 아닐 때만(같은 이유)
        extra["dump_open"] = ns.dump_open
    if ns.split_layers is not None:
        extra["split_layers"] = ns.split_layers
    if ns.leaf != "none":  # 순서 9d: 잎을 켤 때만(같은 이유)
        extra.update(leaf=ns.leaf, leaf_max=ns.leaf_max, leaf_time=ns.leaf_time, backend=ns.backend)
    if ns.cand_extra:  # 순서 9e: 켤 때만(frozenset → 정렬 문자열, 탐침과 같은 꼴)
        extra["cand_extra"] = ",".join(sorted(ns.cand_extra))
    if ns.local_search:  # 순서 9e(§7.4 채택): 켤 때만 local_search·frac 둘 다
        extra.update(local_search=True, local_search_frac=ns.local_search_frac)
    for k in ("local_search_dtype", "local_search_stop", "local_search_starts"):  # 16-6: 기본이 아닐 때만 키(CONFIG 열 불변)
        if getattr(ns, k) != build_parser().get_default(k):
            extra[k] = getattr(ns, k)
    if not ns.attack_first:  # 순서 9-C F4: 기본(켬)이 아닐 때만(CONFIG 열 불변)
        extra["attack_first"] = False
    elif ns.local_search_frac != build_parser().get_default("local_search_frac"):
        extra["local_search_frac"] = ns.local_search_frac
    if ns.sat_margin:  # 순서 9-C F5: δ > 0일 때만 둘 다(CONFIG 열 불변)
        extra.update(sat_margin=ns.sat_margin, sat_margin_scaled=ns.sat_margin_scaled)
    if ns.inter_alpha_iters:  # 순서 10-4(H10-9): 켠 항목(<name>@cuda)만(CONFIG 열 불변)
        extra["inter_alpha_iters"] = ns.inter_alpha_iters
        if ns.inter_alpha_layers is not None:
            extra["inter_alpha_layers"] = ns.inter_alpha_layers
        if ns.inter_alpha_lr != build_parser().get_default("inter_alpha_lr"):
            extra["inter_alpha_lr"] = ns.inter_alpha_lr
        if ns.inter_alpha_granularity != "target":
            extra["inter_alpha_granularity"] = ns.inter_alpha_granularity
    if ns.batch_k is not None:  # 순서 10-4(H10-9): 준 항목만(None = 장치 기본, 키 없음)
        extra["batch_k"] = ns.batch_k
    if ns.opt_dtype != "float64":  # 순서 13-1 F9b: float32 항목만(CONFIG 열 불변;
        extra["opt_dtype"] = ns.opt_dtype  # 프리셋 파일에는 아직 넣지 않음 — H13-4)
    if ns.attack_stage1_frac:  # 순서 13-2: > 0일 때만(0 = 종전, CONFIG 열 불변)
        extra["attack_stage1_frac"] = ns.attack_stage1_frac
    if ns.attack_stage1_min_steps:  # 순서 18-4: > 0일 때만(0 = 종전, CONFIG 열 불변)
        extra["attack_stage1_min_steps"] = ns.attack_stage1_min_steps
    if not ns.deadline_cut:  # F9b-5 스위치(-149): 끈 항목만(기본 켬 = 키 없음, CONFIG 열 불변)
        extra["deadline_cut"] = False
    if ns.input_axis != "width":  # 순서 19-2a: coefg일 때만(기본 width = 키 없음, CONFIG 열 불변)
        extra["input_axis"] = ns.input_axis
    if getattr(ns, "cex_input", "legacy") != "legacy":  # 제안 -212: strict일 때만(기본 = 키 없음, CONFIG 열 불변)
        extra["cex_input"] = ns.cex_input
    if getattr(ns, "v2_strict_recheck", False):  # HANDOFF-20 20-4: 켰을 때만(기본 = 키 없음, CONFIG 열 불변)
        extra["v2_strict_recheck"] = True
    if getattr(ns, "ort_search", "off") != "off":  # HANDOFF-21 21-2: 켰을 때만 세 키(기본 = 키 없음, CONFIG 열 불변)
        extra.update(ort_search=ns.ort_search, ort_search_n=ns.ort_search_n, ort_search_frac=ns.ort_search_frac)
    if ns.ste != "identity":  # HANDOFF-15 15-1: 기본이 아닐 때만(CONFIG 열 불변)
        extra["ste"] = ns.ste
    if ns.attack_step != "apgd":
        extra["attack_step"] = ns.attack_step
    if ns.attack_init != "sample":
        extra["attack_init"] = ns.attack_init
    if ns.attack_lattice is not None:  # HANDOFF-15 15-3: 켰을 때만(CONFIG 열 불변)
        extra["attack_lattice"] = ns.attack_lattice
    return {
        **extra,
        "abstraction": ns.abstraction,
        "attack": ns.attack,
        "max_domains": ns.max_domains,
        "alpha_iters": ns.alpha_iters,
        "beta_iters": ns.beta_iters,
        "inter": ns.inter,
        "cone": ns.cone,
        "batch": ns.batch,
        "inter_dtype": ns.inter_dtype,
        "seed": ns.seed,
        "samples": ns.samples,
        "child_attack_s": ns.child_attack_s,
        "child_attack_frac": ns.child_attack_frac,
        "child_patience": ns.child_patience,
        "inter_layers": ns.inter_layers,
        "split": ns.split,
        "child_mode": ns.child_mode,
        "child_steps": ns.child_steps,
        "alpha_child_iters": ns.alpha_child_iters,
        "zono_fold": ns.zono_fold,
        "zono_chunk": ns.zono_chunk,
        "zono_crown_layers": ns.zono_crown_layers,
    }


def _path_parts(p: str | Path) -> list[str]:
    """경로 → 구성 요소(`\\`·`/` 둘 다 구분자, 빈 것·`.` 제외). Windows 경로를 다른 OS에서 읽어도 같은 결과."""
    return [s for s in str(p).replace("\\", "/").split("/") if s not in ("", ".")]


def _anchor_index(parts: list[str], anchor: str) -> int | None:
    """디렉터리 구성 요소(파일 이름 제외) 중 이름이 anchor(`onnx`·`vnnlib`)인 **가장 오른쪽** 것의 위치, 없으면 None."""
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == anchor:
            return i
    return None


def _stem_part(p: str | Path, anchor: str) -> str:
    """파일 줄기(`.gz`를 뗀 뒤 마지막 확장자만 제거, -123) 앞에 anchor 폴더 **뒤** 하위 폴더들을 `_`로 이어 붙인다(-137)."""
    parts = _path_parts(p)
    base = Path(parts[-1].removesuffix(".gz")).stem if parts else ""
    i = _anchor_index(parts, anchor)
    sub = parts[i + 1 : -1] if i is not None else []
    return "_".join(sub + [base])


def instance_stem(onnx: str | Path, vnnlib: str | Path) -> str:
    """인스턴스별 result.json·out.txt·--only·resume·정답표·대조·채점 키의 줄기: "<onnx 줄기>__<vnnlib 줄기>".
    줄기 = `.gz`를 뗀 뒤 **마지막 확장자만** 제거(Path.stem) — DECISIONS -123: 종전 `name.split('.')[0]`는 이름에 '.'이 든 인스턴스
    (relusplitter `d0_eps_0.04_…`, cifar100·metaroom·tinyimagenet·malbeware)를 첫 '.'에서 잘라 여러 인스턴스가 같은 파일을 덮어썼다.
    DECISIONS -137(-135 채택): 경로의 디렉터리 구성 요소 중 이름이 `onnx`(onnx 쪽)·`vnnlib`(vnnlib 쪽)인 **가장 오른쪽** 것 뒤에 폴더가
    더 있으면 그 폴더들을 `_`로 이어 줄기 앞에 붙인다(`onnx/medical/perturbations_0.onnx.gz` → `medical_perturbations_0`, 겹 폴더
    `onnx/a/b/x.onnx` → `a_b_x`). safenlp_2024는 medical/·ruarobot/ 양쪽에 같은 파일 이름이 있어 종전 키 26개(52행)가 겹쳤다.
    그 폴더가 없거나(파일 이름만, 벤치마크 바로 아래 파일) 그 뒤 하위 폴더가 없으면 종전과 같다(2026 30개 중 safenlp_2024·
    soundnessbench_2026(vnnlib/properties)·challenging_certified_training_2026 밖의 벤치마크는 키 불변). 상대(`./` 포함)·절대 경로,
    `\\`·`/` 구분자 모두 같은 결과. 주의: anchor 없는 상대 경로의 폴더(`medical/x.onnx`)는 하위 폴더로 치지 않는다 — 그래서 일괄 실행 CSV
    열은 하위 폴더가 있을 때 `onnx/medical/x.onnx.gz`처럼 anchor부터 쓴다(instance_csv_names).
    다중 망 칸(16e-1)은 onnx 줄기 = 망 이름을 `_`로 이은 것(주최 측 network_stem, 예 `f_g`) → `f_g__instance_0`."""
    if is_network_list(onnx):
        return "_".join(n for n, _ in parse_network_field(onnx)) + f"__{_stem_part(vnnlib, 'vnnlib')}"
    return f"{_stem_part(onnx, 'onnx')}__{_stem_part(vnnlib, 'vnnlib')}"


def instance_csv_names(onnx: str | Path, vnnlib: str | Path) -> tuple[str, str]:
    """일괄 실행 CSV의 ONNX·VNNLIB 열 값(-137): anchor(`onnx`·`vnnlib`) 뒤 하위 폴더가 있으면 anchor부터의 상대 경로(`/` 구분,
    예 `onnx/medical/perturbations_0.onnx.gz`) — instance_stem(열 값) == instance_stem(원 경로)가 되도록; 없으면 종전처럼 파일 이름만
    (다른 벤치마크 CSV 비트 동일). 다중 망 칸(16e-1)은 칸 문자열 그대로(주최 측 results.csv와 같은 꼴, csv가 따옴표로 감쌈)."""

    def one(p: str | Path, anchor: str) -> str:
        parts = _path_parts(p)
        i = _anchor_index(parts, anchor)
        return "/".join(parts[i:]) if i is not None and len(parts) - i > 2 else Path(p).name

    return (onnx if is_network_list(onnx) else one(onnx, "onnx")), one(vnnlib, "vnnlib")


def organizer_ce_name(category: str, onnx: str | Path, vnnlib: str | Path) -> str:
    """주최 측 반례 파일 이름(SCORING/process_results.py ~423–440·benchmark_instances.network_stem/property_stem):
    `{net}_{prop}.counterexample.gz`, net·prop = 파일 줄기(`.gz`를 떼고 Path.stem — 주최 측 경로에는 `.gz`가 없어 같은 값).
    **safenlp만**(범주 이름 또는 onnx 경로에 "safenlp") 접두 `medical_`(onnx 경로에 "medical") / `ruarobot_`(그 밖 — 주최 측은
    "ruarobot"를 assert, 여기서는 ValueError). 하위 폴더 접두가 instance_stem과 다른 점(vnnlib 쪽에는 붙지 않음)에 주의.
    다중 망(onnx 열이 `[('f', …), ('g', …)]` 꼴인 isomorphic·monotonic, 16e-1): net = 망 이름을 `_`로 이은 것(network_stem) →
    `f_g_instance_14.counterexample.gz`."""
    if is_network_list(onnx):
        return "_".join(n for n, _ in parse_network_field(onnx)) + f"_{Path(_path_parts(vnnlib)[-1].removesuffix('.gz')).stem}.counterexample.gz"

    def base(p: str | Path) -> str:
        parts = _path_parts(p)
        return Path(parts[-1].removesuffix(".gz")).stem if parts else ""

    full = str(onnx)
    pre = ""
    if "safenlp" in category or "safenlp" in full:
        if "medical" in full:
            pre = "medical_"
        elif "ruarobot" in full:
            pre = "ruarobot_"
        else:
            raise ValueError(f"safenlp onnx path has neither medical nor ruarobot: {full}")
    return f"{pre}{base(onnx)}_{base(vnnlib)}.counterexample.gz"


def _run_one(job: tuple) -> list:
    """작업자 하나: (category, onnx, vnnlib, timeout, opts, results_dir, threads, config) → CSV 행."""
    import torch
    from nn_verifier.run import run_instance

    category, onnx, vnnlib, timeout, opts, results_dir, threads, config = job
    if threads:
        torch.set_num_threads(int(threads))
    stem = instance_stem(onnx, vnnlib)
    onnx_col, vnnlib_col = instance_csv_names(onnx, vnnlib)  # -137: 하위 폴더가 있으면 `onnx/<폴더>/<파일>`, 없으면 파일 이름(종전)
    t0 = time.perf_counter()
    kw = {"timeout": timeout, **opts}  # opts의 timeout이 있으면 CSV 값을 덮는다
    try:
        res, cases, info = run_instance(
            onnx, vnnlib, json_path=Path(results_dir) / f"{stem}.json", vnncomp_out=Path(results_dir) / f"{stem}.out.txt", **kw
        )
    except Exception as e:  # 예외는 error 행으로 남기고 나머지 인스턴스를 계속한다
        # HANDOFF-16 16-2 (c)(-157 (3)): PREPARE_RUNTIME은 빈칸 대신 0.000(채점 스크립트의 임시 0 채움(f3c5fcb)과 같은 값을 원천에서)
        return [
            category,
            onnx_col,
            vnnlib_col,
            "0.000",
            "error",
            f"{time.perf_counter() - t0:.3f}",
            f"exception:{type(e).__name__}:{str(e)[:120]}",
            config,
        ]
    return [
        category,
        onnx_col,
        vnnlib_col,
        f"{info.get('prepare_s', 0.0):.3f}",
        res.to_vnncomp(),
        f"{time.perf_counter() - t0:.3f}",
        res.reason,
        config,
    ]


def run_benchmark(
    bench: str | Path,
    opts: dict | None = None,
    out_csv: str | Path | None = None,
    limit: int | None = None,
    category: str | None = None,
    results_dir: str | Path | None = None,
    workers: int = 1,
    threads: int | None = None,
    resume: bool = False,
    only: set[str] | None = None,
    timeout_scale: float = 1.0,
) -> Path:
    """우리 방식의 일괄 실행: instances.csv를 돌며 run.run_instance를 부르고 주최 측 CSV 열 + STATUS_REASON·CONFIG를 쓴다.
    workers > 1이면 ProcessPoolExecutor(작업자마다 torch.set_num_threads(threads)) — 시간 열은 병렬 실행 값이므로 순차와 비교하지 않는다.
    resume=True이고 out_csv가 이미 있으면 이어 달리기(H4-8): 기존 행의 instance_stem(ONNX 열, VNNLIB 열)(-137; 하위 폴더가 없는
    벤치마크에서는 종전 (ONNX, VNNLIB) 이름 쌍 거르기와 같음)에 든 인스턴스는 건너뛰고 나머지만 돌려 머리행 없이 덧붙인다("a").
    기존 행 중 이 벤치마크의 어느 instance_stem에도 맞지 않는 행이 있으면(-137 이전 하위 폴더 벤치마크 CSV 등) 경고만 한다.
    out_csv가 없으면(또는 비었으면) 새로 쓴다. resume=False는 종전대로 "w" + 머리행.
    CSV ONNX·VNNLIB 열: instance_csv_names(-137) — 하위 폴더가 있으면 `onnx/<폴더>/<파일>`, 없으면 파일 이름(종전).
    only(순서 9b): 있으면 instance_stem("<onnx>__<vnnlib>", -123: .gz를 뗀 뒤 마지막 확장자만 제거 — result.json 파일 이름과 같은 꼴)이
    이 집합에 든 인스턴스만(limit 전에).
    timeout_scale(late verified 수집, 2026-10-23): instances.csv의 인스턴스별 timeout × timeout_scale을 jobs에 넣는다(> 0, 아니면 ValueError).
    opts["timeout"](고정값)이 있으면 종전대로 그것이 덮고 scale은 곱하지 않는다. 1.0이 아니면 CONFIG 끝에 `;timeout_scale=<m:g>`
    (기본 1.0 = CONFIG·jobs 종전과 비트 동일)."""
    if not timeout_scale > 0:
        raise ValueError(f"timeout_scale must be > 0 (got {timeout_scale!r})")
    bench = Path(bench)
    category = category or benchmark_name(bench)
    opts = dict(opts or {})
    inst = read_instances(bench / "instances.csv")
    all_stems = {instance_stem(o, v) for o, v, _ in inst}
    if only is not None:
        inst = [t for t in inst if instance_stem(t[0], t[1]) in only]
    if limit is not None:
        inst = inst[:limit]
    out_csv = Path(out_csv) if out_csv else ROOT / "results" / f"{category}.csv"
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    results_dir = Path(results_dir) if results_dir else out_csv.parent / category
    results_dir.mkdir(parents=True, exist_ok=True)
    rec = benchmark_record(bench)  # 순서 8g: 어느 연도·커밋의 인스턴스 집합인지
    config = (
        f"workers={workers};threads={threads if threads else 'default'};"
        + ";".join(f"{k}={v}" for k, v in sorted(opts.items()))
        + f";bench_year={rec['benchmark_year']};bench_commit={(rec['benchmark_commit'] or 'None')[:12]}"
    )
    if timeout_scale != 1.0:  # late verified 수집: 1× CSV와 구분(기본은 CONFIG 비트 동일)
        config += f";timeout_scale={timeout_scale:g}"
    appending = resume and out_csv.exists() and out_csv.stat().st_size > 0
    if appending:  # 이어 달리기(H4-8): 이미 쓴 인스턴스(instance_stem, -137)는 건너뛴다
        with open(out_csv, newline="", encoding="utf-8") as f:
            done = {instance_stem(r[1], r[2]) for r in csv.reader(f) if len(r) >= 3 and r != CSV_HEADER}
        stray = done - all_stems
        if stray:
            warnings.warn(
                f"resume {out_csv}: {len(stray)} row key(s) match no instance of {category} "
                f"(e.g. {sorted(stray)[0]}; CSV of another instance set, or written before DECISIONS -137?)"
            )
        inst = [t for t in inst if instance_stem(t[0], t[1]) not in done]
    jobs = [
        (category, onnx, vnnlib, timeout * timeout_scale, opts, results_dir, threads, config)  # × 1.0은 float 비트 동일
        for onnx, vnnlib, timeout in inst
    ]  # opts["timeout"]이 있으면 _run_one에서 그것이 덮는다(scale 미적용)
    with open(out_csv, "a" if appending else "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if not appending:
            w.writerow(CSV_HEADER)
        if workers <= 1:
            for job in jobs:
                w.writerow(_run_one(job))
                f.flush()
        else:
            with ProcessPoolExecutor(max_workers=int(workers)) as ex:
                for row in ex.map(_run_one, jobs):  # 입력 순서대로 기록
                    w.writerow(row)
                    f.flush()
    return out_csv


def rows_with_status(csv_path: str | Path, statuses: set[str]) -> set[str]:
    """우리 일괄 실행 CSV(CSV_HEADER 열)에서 RESULT_STR이 statuses에 든 행의 instance_stem(ONNX, VNNLIB) 집합 — run_benchmark(only=)용
    (late verified 수집: 1× CSV의 timeout 행만 ×m으로 다시 돈다). acas_run.select_only --only-from과 같은 키(-137)."""
    with open(csv_path, newline="", encoding="utf-8") as f:
        return {instance_stem(r["ONNX"], r["VNNLIB"]) for r in csv.DictReader(f) if r.get("RESULT_STR") in statuses}
