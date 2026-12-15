"""골든 묶음(golden set) 실행·비교 — HANDOFF-17 17-0 G2(동작 불변 리팩터링의 증거). 제품 코드 아님.

보장하는 것: `results/17/golden_set.csv`의 인스턴스를 벤치마크별 현행 프리셋(scripts/presets.json, bench_run.preset_for와 같은 규칙)으로
  `nn_verifier.io.vnncomp.run_benchmark`(workers 1, threads 고정, resume)로 돌려 `<out>/<bench>/<stem>.json`을 남기고(run),
  두 폴더의 result.json을 **시간 필드를 뺀 뒤** 파이썬 동치(==)로 비교한다(compare) — float은 json repr 왕복이라 비트 동일 검사와 같다.
  뺴는 것(DROP): 키 이름이 `time_s`·`started`·`git_commit`이거나 `_s`로 끝나는 것(time_s·prepare_s·root_bound_s·t_s·last_improve_s·
  budget_s·timeout_s·max_s 등 시간·예산 필드 — 공격·국소 탐색은 시간 예산형이라 반복 수가 실행마다 다를 수 있다)과 절대 경로·환경 필드
  (problem.onnx·problem.vnnlib·problem.lowered.*·env.platform·env.cpu), 그리고 시간 예산형이라 실행마다 다른 공격·국소 탐색 통계 부분 트리
  (cases[].payload.attack · stats.attack · stats.local_search — 자기 비교 실측 2026-11-06: 41건 중 8건이 여기서만 달랐다; counterexample·
  bound·stats.domains·certificate는 본다). compare 열이 `root`(TinyYOLO, CPU 300 s timeout)면 판정·
  cases[].status·reason·payload.bound.{L_root, L_rows_root, alpha_history_root}만 본다(열린 domain 수·L_last는 시간 경계라 비교하지 않음).
  자기 비교(같은 코드 두 번 실행)에서 더 다른 필드가 나오면 그 필드를 `--drop-extra`로 더 빼고 EXPERIMENTS에 사유를 적는다.
보장하지 않는 것: 성적 동일(G5 전수 재채점) · 시간 경계 인스턴스(골든 묶음은 예산 50 % 안에서 끝나는 건만) · GPU 경로.

사용(저장소 루트, PYTHONPATH 불필요):
  .venv/Scripts/python scripts/tools/golden_compare.py list
  .venv/Scripts/python scripts/tools/golden_compare.py run --out results/17/golden [--only acasxu_2023 lsnc_relu] [--threads 8]
  .venv/Scripts/python scripts/tools/golden_compare.py compare results/17/golden <다른 폴더> [--drop-extra key1 key2]
  compare 종료 코드: 0 = 전부 동일, 1 = 다른 인스턴스 있음, 2 = 빠진 파일 있음. 로그는 --log(기본 results/logs/17-golden.log)에 덧붙인다.

counters(HANDOFF-19 19-5, 결정적 게이트 지표 A′ — 게이트 G2c 후보; 벽시계 대신 호출 수):
보장하는 것: COUNTER_SET(골든 묶음 중 unsat·all_cases 5건)을 인스턴스마다 **자식 프로세스**(PYTHONHASHSEED=0, OMP_NUM_THREADS = --threads)에서
  run과 같은 경로(벤치마크 현행 프리셋 → presets_to_opts → run_benchmark(workers 1, only = 그 인스턴스))로 cProfile 아래 돌리고, 덮어쓰기는
  COUNTER_OVERRIDES(attack none · local_search 끔 — 시간 예산형 반복을 없앤다; src 변경 없음)뿐이다. 자식은 cProfile 항목 중 파일이
  nn_verifier 패키지 폴더 안인 것만 **함수 이름**(code.co_qualname, Python ≥ 3.11 — 예 `InputBisect.children`, 중첩 함수는 `f.<locals>.g`;
  파일·줄은 키에 넣지 않음 → 함수를 다른 파일로 옮겨도 표 불변, 같은 qualname은 합산)으로 primitive 호출 수(callcount − reccallcount)를 합친다.
  "일 함수" 화이트리스트(work_counts: WORK_NAMES 정확 이름 + WORK_PATTERNS 정규식 — op crown 규칙 `_?back_*` 등)는 기준과 **정확 일치**,
  nn_verifier 전체 호출 수(nn_verifier_total_calls)는 경고 열. 판정(status/reason)이 바뀌어도 차이로 센다. env(python·torch·numpy·platform·PYTHONHASHSEED)가
  다르면 실패가 아니라 "재기준 필요"(종료 코드 3).
보장하지 않는 것: 시간 증거(cProfile 오버헤드로 느리다 — 시간은 보지 않음) · 시간 예산형 경로(공격·국소 탐색은 옵션으로 끔; deadline 검사는
  예산을 --timeout-scale배로 늘려 멀리 둠 — 예산 근처에서 끝나는 인스턴스는 비결정) · 다른 스레드에서 불린 nn_verifier 함수(cProfile은 자식의
  주 스레드만 봄; CPU autograd는 호출 스레드에서 돈다고 가정) · torch 내부 연산 수(파이썬 nn_verifier 함수 호출 수만) · GPU 경로 · 활성 분할 BaB
  (골든 묶음에 unsat 활성 분할 건이 없어 COUNTER_SET은 입력 분할 BaB 2건 + 뿌리 증명 3건).
  화이트리스트 밖 함수만 바뀐 변경은 전체 호출 수(nn_verifier_total_calls) 상대 변화로 본다: ≤ --total-tol(기본 2 %)이면 WARN, 넘으면 OVERHEAD(실패)
  — 검증(2026-11-17, EXPERIMENTS #19-5): act_ops 캐시 전후 c2eb130 ↔ 4295031은 일 함수 동일·전체 −23~−38 % → OVERHEAD 5/5.

사용(counters; 기준 파일 관례 경로 results/19/counters_base.json — `git add -f`):
  .venv/Scripts/python scripts/tools/golden_compare.py counters run --out results/19/counters_base.json [--only <stem|bench> …] [--threads 1]
      [--timeout-scale 4] [--src <다른 워크트리>/src]   (--src: 그 src·그 저장소의 presets.json·benchmarks로 돈다 — 옛 커밋 측정용)
  .venv/Scripts/python scripts/tools/golden_compare.py counters compare results/19/counters_base.json <새 JSON>
  counters compare 종료 코드: 0 = env 같고 전 인스턴스 화이트리스트·판정 동일 + 전체 호출 수 변화 ≤ --total-tol(기본 2 %; 그 안의 차이는 WARN),
  1 = 다른 인스턴스 있음(화이트리스트·판정 차이, 측정 실패, 또는 전체 호출 수 변화 > 허용 오차 = OVERHEAD), 2 = 빠진 인스턴스 있음,
  3 = env 다름(재기준 필요). 인스턴스별 자식 실행 산출물(CSV·result.json·<stem>.counts.json)은 `<out 이름>_runs/`에 남는다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GOLDEN = ROOT / "results" / "17" / "golden_set.csv"
LOG = ROOT / "results" / "logs" / "17-golden.log"
DROP_KEYS = {"time_s", "started", "git_commit"}
DROP_SUFFIX = "_s"
DROP_PATHS = {
    "problem.onnx",
    "problem.vnnlib",
    "problem.lowered.composite_onnx",
    "problem.lowered.vnnlib1",
    "env.platform",
    "env.cpu",
    # 자기 비교 실측(2026-11-06, 41건 중 8건): 시간 예산형 뿌리 공격·국소 탐색의 통계(steps·restarts·samples·history·U_best·
    # last_improve_r·U_start·phase2)는 실행마다 다르다 → 그 부분 트리 전체를 뺀다. 판정·counterexample(x·y·term)·bound·domains는 본다.
    "cases[].payload.attack",
    "cases[].payload.stats.attack",
    "cases[].payload.stats.local_search",
}
ROOT_PATHS = (
    "status",
    "reason",
    "cases[].status",
    "cases[].reason",
    "cases[].payload.bound.L_root",
    "cases[].payload.bound.L_rows_root",
    "cases[].payload.bound.alpha_history_root",
)

# ---- counters(19-5 A′) 설정
# 골든 묶음의 unsat·all_cases 중 빨리 끝나고 벤치마크·경로가 갈리는 5건(골든 RUNTIME은 공격 포함, results/17/golden/*.csv;
# timeout은 instances.csv). attack none이면 공격·국소 탐색 몫이 빠져 BaB·뿌리 하한만 남는다 — 예산에서 멀다.
COUNTER_SET = (
    ("acasxu_2023", "ACASXU_run2a_5_3_batch_2000__prop_3"),  # 입력 분할 BaB 145 domains, 4.8 s / 116 s
    ("acasxu_2023", "ACASXU_run2a_1_3_batch_2000__prop_4"),  # 입력 분할 BaB 219 domains, 7.4 s / 116 s
    (
        "adaptive_cruise_control_non_linear_2026",
        "acc-2000000-64-64-64-64-retrain-100000-200000-0.9__instance_1",
    ),  # VNN-LIB 2.0 환원, 뿌리 증명, 10.2 s / 100 s
    ("soundnessbench_2026", "model_residual__properties_property_001"),  # Add2 잔차, 뿌리 증명(0.19 s), 31.0 s / 150 s
    ("soundnessbench_2026", "model__properties_property_011"),  # 뿌리 증명(0.10 s), 27.4 s / 150 s
)
# 시간 예산형 반복을 끄는 덮어쓰기(run_instance 키워드 — 기존 옵션만): 뿌리·하위 조각 공격(attack None이면 후보점 검사는 순전파만),
# 뿌리 국소 탐색(attack none이어도 상자 중심에서 시간 예산으로 돈다 → 끔).
COUNTER_OVERRIDES = {"attack": "none", "local_search": False}
# "일 함수"(co_qualname). 정확 이름은 0회여도 표에 남긴다; 패턴은 불린 것만(op crown 규칙 — 현 catalog의 crown 규칙 전부가 `_?back_*`이고
# base._back_act(활성 공통 핵)도 걸린다; 레지스트리를 읽지 않으므로 R1 이전·이후 커밋에 같은 규칙).
WORK_NAMES = (
    "backward",  # abstraction/base.py — CROWN backward(역전파)
    "_back_relu",  # abstraction/ops/relu.py (패턴에도 걸림 — 0회여도 남기려고 명시)
    "CrownAbstraction.bound",  # abstraction/crown.py
    "CrownAbstraction.bound_batch",
    "CrownAbstraction.intermediate",
    "ActivationSplit.children",  # bab/split.py
    "InputBisect.children",
    "_candidates",  # bab/loop.py — 후보점 검사(순전파)
    "Graph.run",  # model/graph.py — 순전파(torch)
    "Graph.forward",  # model/graph.py — 순전파(numpy 래퍼)
    "apply_node",  # model/graph.py — 노드 하나 순전파
    "interval_forward",  # abstraction/base.py — IBP 순전파
)
WORK_PATTERNS = (
    re.compile(r"^_?back_\w+$"),  # op crown 규칙(module 수준 함수만 — 중첩 함수 qualname에는 '.'이 있어 안 걸림)
    re.compile(r"^\w+Abstraction\.(bound|bound_batch|intermediate)$"),  # 다른 추상화(Ibp·Zono·Lirpa)의 같은 일
)
COUNTERS_BASE = ROOT / "results" / "19" / "counters_base.json"  # 관례 경로(이 스크립트는 만들지 않음)


def _log(path: Path, msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(line + "\n")


def _commit(root: Path = ROOT) -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain", "src"], cwd=root, capture_output=True, text=True).stdout.strip()
        return h + ("+dirty" if d else "")
    except OSError:
        return "unknown"


def read_set(path: Path = GOLDEN) -> list[dict]:
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    for r in rows:
        r["timeout_scale"] = float(r["timeout_scale"])
    return rows


def stem_of(r: dict) -> str:
    from nn_verifier.io.vnncomp import instance_stem

    return instance_stem(r["onnx"], r["vnnlib"])


# ---------------------------------------------------------------- run


def cmd_run(a: argparse.Namespace) -> int:
    os.environ["OMP_NUM_THREADS"] = str(a.threads)  # torch를 불러오기 전에(bench_run과 같은 순서)
    sys.path.insert(0, str(ROOT / "src"))
    from nn_verifier.io.vnncomp import benchmark_dir, presets_to_opts, run_benchmark

    sys.path.insert(0, str(ROOT / "scripts" / "tools"))
    from bench_run import preset_for

    rows = read_set(Path(a.set))
    benches = []
    for r in rows:
        if r["benchmark"] not in benches:
            benches.append(r["benchmark"])
    if a.only:
        benches = [b for b in benches if b in a.only]
    out, log = Path(a.out), Path(a.log)
    out.mkdir(parents=True, exist_ok=True)
    _log(log, f"golden run start: commit={_commit()} out={out} benches={benches} threads={a.threads} python={sys.executable}")
    t_all = time.perf_counter()
    for b in benches:
        rs = [r for r in rows if r["benchmark"] == b]
        scales = {r["timeout_scale"] for r in rs}
        if len(scales) != 1:
            raise ValueError(f"{b}: timeout_scale must be the same within a benchmark, got {scales}")
        bdir = benchmark_dir(b)
        if bdir is None or not (bdir / "instances.csv").is_file():
            _log(log, f"{b}: benchmark folder not found ({bdir}) — skipped")
            continue
        preset = preset_for(b)
        opts = presets_to_opts(preset)
        only = {stem_of(r) for r in rs}
        t0 = time.perf_counter()
        csv_path = run_benchmark(
            bdir,
            opts,
            out / f"{b}.csv",
            category=b,
            results_dir=out / b,
            workers=1,
            threads=a.threads,
            resume=True,
            only=only,
            timeout_scale=scales.pop(),
        )
        got = [r for r in csv.DictReader(open(csv_path, newline="", encoding="utf-8"))]
        cnt = Counter(r["RESULT_STR"] for r in got)
        _log(
            log,
            f"{b}: preset={preset} instances={len(rs)} rows={len(got)} verdicts={dict(sorted(cnt.items()))} wall={time.perf_counter() - t0:.1f} s",
        )
    _log(log, f"golden run done: {time.perf_counter() - t_all:.0f} s → {out}")
    return 0


# ---------------------------------------------------------------- compare


def strip(o, path: str = "", extra: set[str] | None = None):
    """DROP 규칙으로 가지치기한 사본. path는 'a.b[].c' 꼴(리스트 원소는 '[]')."""
    if isinstance(o, dict):
        out = {}
        for k, v in o.items():
            p = f"{path}.{k}" if path else k
            if k in DROP_KEYS or k.endswith(DROP_SUFFIX) or p in DROP_PATHS or (extra and (k in extra or p in extra)):
                continue
            out[k] = strip(v, p, extra)
        return out
    if isinstance(o, list):
        return [strip(v, path + "[]", extra) for v in o]
    return o


def pick(o, path: str):
    """'cases[].payload.bound.L_root' 같은 경로의 값(리스트는 원소별 리스트). 없으면 '<missing>'."""
    parts = re.split(r"\.(?![^\[]*\])", path)
    cur = [o]
    for part in parts:
        nxt = []
        for c in cur:
            key = part.removesuffix("[]")
            if not isinstance(c, dict) or key not in c:
                nxt.append("<missing>")
                continue
            v = c[key]
            if part.endswith("[]"):
                nxt.extend(v if isinstance(v, list) else ["<not-a-list>"])
            else:
                nxt.append(v)
        cur = nxt
    return cur


def diff_paths(x, y, path: str = "", out: list | None = None, limit: int = 8) -> list:
    out = [] if out is None else out
    if len(out) >= limit:
        return out
    if isinstance(x, dict) and isinstance(y, dict):
        for k in sorted(set(x) | set(y)):
            p = f"{path}.{k}" if path else k
            if k not in x or k not in y:
                out.append(f"{p}: {'missing in A' if k not in x else 'missing in B'}")
            else:
                diff_paths(x[k], y[k], p, out, limit)
    elif isinstance(x, list) and isinstance(y, list):
        if len(x) != len(y):
            out.append(f"{path}: len {len(x)} vs {len(y)}")
        for i, (xi, yi) in enumerate(zip(x, y)):
            diff_paths(xi, yi, f"{path}[{i}]", out, limit)
    elif x != y:
        out.append(f"{path}: {x!r} vs {y!r}"[:160])
    return out


def cmd_compare(a: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    rows = read_set(Path(a.set))
    if a.only:
        rows = [r for r in rows if r["benchmark"] in a.only]
    A, B, log = Path(a.dir_a), Path(a.dir_b), Path(a.log)
    extra = set(a.drop_extra or [])
    n_eq = n_diff = n_miss = 0
    lines = []
    for r in rows:
        stem = stem_of(r)
        fa, fb = A / r["benchmark"] / f"{stem}.json", B / r["benchmark"] / f"{stem}.json"
        if not fa.is_file() or not fb.is_file():
            n_miss += 1
            lines.append(f"MISSING {r['benchmark']}/{stem}: A={fa.is_file()} B={fb.is_file()}")
            continue
        ja, jb = (json.load(open(f, encoding="utf-8")) for f in (fa, fb))
        if r["compare"] == "root":
            xa = {p: pick(ja, p) for p in ROOT_PATHS}
            xb = {p: pick(jb, p) for p in ROOT_PATHS}
        else:
            xa, xb = strip(ja, extra=extra), strip(jb, extra=extra)
        if xa == xb:
            n_eq += 1
            lines.append(f"EQUAL   {r['benchmark']}/{stem} [{ja['status']}]")
        else:
            n_diff += 1
            d = diff_paths(xa, xb)
            lines.append(f"DIFF    {r['benchmark']}/{stem} [{ja['status']} vs {jb['status']}] " + " | ".join(d))
    summary = f"golden compare: A={A} B={B} equal={n_eq} diff={n_diff} missing={n_miss} of {len(rows)}" + (
        f" drop_extra={sorted(extra)}" if extra else ""
    )
    for ln in lines:
        print(ln)
    _log(log, summary)
    if n_diff or (a.verbose_log and lines):
        with open(log, "a", encoding="utf-8") as f:
            f.write("\n".join(ln for ln in lines if a.verbose_log or not ln.startswith("EQUAL")) + "\n")
    return 1 if n_diff else (2 if n_miss else 0)


def cmd_list(a: argparse.Namespace) -> int:
    sys.path.insert(0, str(ROOT / "src"))
    rows = read_set(Path(a.set))
    cnt = Counter((r["benchmark"], r["expect"]) for r in rows)
    for r in rows:
        print(f"{r['benchmark']:40s} {stem_of(r):60s} x{r['timeout_scale']:g} {r['compare']:4s} {r['expect']}")
    print(f"{len(rows)} instances; " + ", ".join(f"{b}:{e}={n}" for (b, e), n in sorted(cnt.items())))
    return 0


# ---------------------------------------------------------------- counters (19-5 A′)


def work_counts(by_name: dict) -> dict:
    """by_name(co_qualname → 호출 수)에서 화이트리스트만: WORK_NAMES는 0회여도 키, WORK_PATTERNS에 맞는 이름은 불린 것만."""
    w = {n: int(by_name.get(n, 0)) for n in WORK_NAMES}
    for n, c in by_name.items():
        if any(p.match(n) for p in WORK_PATTERNS):
            w[n] = int(c)
    return dict(sorted(w.items()))


def _counter_picks(a: argparse.Namespace) -> list[tuple[str, str]]:
    return [(b, s) for b, s in COUNTER_SET if not a.only or b in a.only or s in a.only]


def cmd_counters_child(a: argparse.Namespace) -> int:
    """(숨은 하위 명령) 인스턴스 하나를 cProfile 아래 run_benchmark로 돌리고 이름별 호출 수를 --stats-out JSON에 쓴다."""
    os.environ["OMP_NUM_THREADS"] = str(a.threads)  # torch를 불러오기 전에(cmd_run과 같은 순서)
    sys.path.insert(0, str(Path(a.src)))
    import cProfile
    import platform

    import numpy
    import torch

    import nn_verifier
    from nn_verifier.io import vnncomp

    sys.path.insert(0, str(ROOT / "scripts" / "tools"))
    from bench_run import preset_for

    bdir = vnncomp.benchmark_dir(a.bench)
    if bdir is None or not (bdir / "instances.csv").is_file():
        raise SystemExit(f"{a.bench}: benchmark folder not found ({bdir}) — <src>/../benchmarks links needed")
    preset = preset_for(a.bench, vnncomp.PRESETS)  # --src 저장소의 presets.json(옛 커밋이면 그 커밋의 프리셋)
    opts = vnncomp.presets_to_opts(preset)
    if opts.get("leaf", "none") != "none":
        raise SystemExit(f"{a.bench}: preset uses leaf {opts['leaf']} (time-budgeted) — not a counters instance")
    opts.update(COUNTER_OVERRIDES)
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    prof = cProfile.Profile()
    t0 = time.perf_counter()
    csv_path = prof.runcall(
        vnncomp.run_benchmark,
        bdir,
        opts,
        work / f"{a.stem}.csv",
        category=a.bench,
        results_dir=work,
        workers=1,
        threads=a.threads,
        resume=False,
        only={a.stem},
        timeout_scale=a.timeout_scale,
    )
    wall = time.perf_counter() - t0
    rows = list(csv.DictReader(open(csv_path, newline="", encoding="utf-8")))
    jf = work / f"{a.stem}.json"
    if len(rows) != 1 or not jf.is_file():
        raise SystemExit(f"{a.bench}/{a.stem}: expected 1 CSV row and {jf.name}, got {len(rows)} rows, json={jf.is_file()}")
    j = json.load(open(jf, encoding="utf-8"))
    vroot = os.path.normcase(os.path.realpath(os.path.dirname(nn_verifier.__file__))) + os.sep
    inside: dict[str, bool] = {}
    by_name: Counter = Counter()
    for e in prof.getstats():
        code = e.code
        if isinstance(code, str):  # 내장 함수
            continue
        fn = code.co_filename
        if fn not in inside:
            inside[fn] = os.path.normcase(os.path.realpath(fn)).startswith(vroot)
        if inside[fn]:
            by_name[getattr(code, "co_qualname", code.co_name)] += e.callcount - e.reccallcount
    stats = {
        "env": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "numpy": numpy.__version__,
            "platform": platform.platform(),
            "PYTHONHASHSEED": os.environ.get("PYTHONHASHSEED"),
        },
        "torch_threads": torch.get_num_threads(),
        "preset": preset,
        "opts": {k: str(v) for k, v in sorted(opts.items())},
        "verdict": f"{j.get('status')}/{j.get('reason')}",
        "csv_result": rows[0].get("RESULT_STR"),
        "wall_s": wall,
        "nn_verifier_total_calls": int(sum(by_name.values())),
        "by_name": dict(sorted(by_name.items())),
    }
    Path(a.stats_out).write_text(json.dumps(stats, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"counters child {a.bench}/{a.stem}: {stats['verdict']} nn_verifier_total_calls={stats['nn_verifier_total_calls']} wall={wall:.1f} s", flush=True)
    return 0


def cmd_counters_run(a: argparse.Namespace) -> int:
    src = Path(a.src).resolve()
    sys.path.insert(0, str(src))
    rows = read_set(Path(a.set))
    by_stem = {stem_of(r): r for r in rows}
    picks = _counter_picks(a)
    out, log = Path(a.out), Path(a.log)
    work = out.parent / f"{out.stem}_runs"
    work.mkdir(parents=True, exist_ok=True)
    res = {
        "env": None,
        "commit": _commit(src.parent),
        "tool_commit": _commit(),
        "src": str(src),
        "config": {
            "threads": a.threads,
            "timeout_scale": a.timeout_scale,
            "overrides": COUNTER_OVERRIDES,
            "work_names": list(WORK_NAMES),
            "work_patterns": [p.pattern for p in WORK_PATTERNS],
        },
        "instances": {},
    }
    _log(log, f"counters run start: commit={res['commit']} src={src} out={out} n={len(picks)} threads={a.threads} python={sys.executable}")
    n_bad = 0
    t_all = time.perf_counter()
    for b, s in picks:
        r = by_stem.get(s)
        if r is None or r["benchmark"] != b:
            raise ValueError(f"{b}/{s}: not in golden set {a.set}")
        stats_path = work / f"{s}.counts.json"
        if stats_path.exists():
            stats_path.unlink()  # 앞 실행의 결과를 이번 것으로 읽지 않게
        cmd = [
            sys.executable,
            str(Path(__file__).resolve()),
            "--set",
            str(a.set),
            "--log",
            str(a.log),
            "counters",
            "child",
            "--bench",
            b,
            "--stem",
            s,
            "--src",
            str(src),
            "--work",
            str(work),
            "--stats-out",
            str(stats_path),
            "--threads",
            str(a.threads),
            "--timeout-scale",
            repr(float(r["timeout_scale"]) * a.timeout_scale),
        ]
        pp = [str(src)] + [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
        env = dict(os.environ, PYTHONHASHSEED="0", OMP_NUM_THREADS=str(a.threads), PYTHONIOENCODING="utf-8", PYTHONPATH=os.pathsep.join(pp))
        t0 = time.perf_counter()
        try:
            rc = subprocess.run(cmd, cwd=str(ROOT), env=env, timeout=a.child_timeout).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
        if rc != 0 or not stats_path.is_file():
            n_bad += 1
            res["instances"][s] = {"benchmark": b, "verdict": f"child_error/{rc}", "whitelist": {}, "nn_verifier_total_calls": None, "by_name": {}}
            _log(log, f"counters {b}/{s}: child failed rc={rc}")
            continue
        st = json.load(open(stats_path, encoding="utf-8"))
        if res["env"] is None:
            res["env"] = st["env"]
        elif st["env"] != res["env"]:  # 한 실행 안에서는 있을 수 없음(같은 python) — 남기고 실패로 센다
            n_bad += 1
            _log(log, f"counters {b}/{s}: child env {st['env']} differs from first child {res['env']}")
        res["instances"][s] = {
            "benchmark": b,
            "verdict": st["verdict"],
            "preset": st["preset"],
            "torch_threads": st["torch_threads"],
            "whitelist": work_counts(st["by_name"]),
            "nn_verifier_total_calls": st["nn_verifier_total_calls"],
            "by_name": st["by_name"],
        }
        _log(
            log,
            f"counters {b}/{s}: {st['verdict']} nn_verifier_total_calls={st['nn_verifier_total_calls']} wall={time.perf_counter() - t0:.1f} s (profiled, not timing evidence)",
        )
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=1, ensure_ascii=False), encoding="utf-8")
    _log(log, f"counters run done: {time.perf_counter() - t_all:.0f} s → {out} (child errors {n_bad})")
    return 1 if n_bad else 0


def cmd_counters_compare(a: argparse.Namespace) -> int:
    A, B = (json.load(open(f, encoding="utf-8")) for f in (a.base, a.new))
    ea, eb = A.get("env") or {}, B.get("env") or {}
    env_diff = [k for k in sorted(set(ea) | set(eb)) if ea.get(k) != eb.get(k)]
    lines = []
    n_eq = n_diff = n_miss = n_warn = n_over = 0
    for stem in sorted(set(A["instances"]) | set(B["instances"])):
        ia, ib = A["instances"].get(stem), B["instances"].get(stem)
        if ia is None or ib is None:
            n_miss += 1
            lines.append(f"MISSING {stem}: base={ia is not None} new={ib is not None}")
            continue
        wa, wb = work_counts(ia.get("by_name") or {}), work_counts(ib.get("by_name") or {})  # 화이트리스트는 이 스크립트의 정의로 다시 셈
        d = [f"{n}: {wa.get(n, 0)} vs {wb.get(n, 0)}" for n in sorted(set(wa) | set(wb)) if wa.get(n, 0) != wb.get(n, 0)]
        if ia.get("verdict") != ib.get("verdict"):
            d.insert(0, f"verdict: {ia.get('verdict')} vs {ib.get('verdict')}")
        bad = [str(i.get("verdict")) for i in (ia, ib) if str(i.get("verdict", "")).startswith("child_error") or i.get("nn_verifier_total_calls") is None]
        if bad:  # 실패한 측정끼리는 같아 보여도 같다고 하지 않는다(검증 2026-11-17: 양쪽 child_error가 EQUAL·종료 0으로 나오던 결함)
            d.insert(0, f"no measurement: {' / '.join(bad)}")
        if d:
            n_diff += 1
            lines.append(f"DIFF    {stem} " + " | ".join(d))
        else:
            n_eq += 1
            lines.append(f"EQUAL   {stem} [{ia.get('verdict')}]")
        ta, tb = ia.get("nn_verifier_total_calls"), ib.get("nn_verifier_total_calls")
        if ta != tb:
            n_warn += 1
            ba, bb = ia.get("by_name") or {}, ib.get("by_name") or {}
            delta = {n: bb.get(n, 0) - ba.get(n, 0) for n in set(ba) | set(bb)}
            top = sorted(((n, v) for n, v in delta.items() if v), key=lambda t: (-abs(t[1]), t[0]))[:8]
            rel = (tb - ta) / ta if ta and tb is not None else float("inf")
            over = abs(rel) > a.total_tol  # 일 함수는 같아도 전체 호출 수가 허용 오차를 넘으면 과부하 변화(예 act_ops 캐시 전후 −38 %) — 실패로 센다
            n_over += over
            tag = "OVERHEAD" if over else "WARN    "
            lines.append(
                f"{tag}{' ' if over else ''}{stem} nn_verifier_total_calls {ta} vs {tb} ({rel:+.2%}); top by_name Δ: "
                + ", ".join(f"{n} {v:+d}" for n, v in top)
            )
    ca, cb = A.get("config") or {}, B.get("config") or {}
    for k in ("threads", "timeout_scale", "overrides"):
        if ca.get(k) != cb.get(k):
            lines.append(f"WARN    config.{k}: {ca.get(k)!r} vs {cb.get(k)!r}")
    for ln in lines:
        print(ln)
    summary = (
        f"counters compare: base={a.base} ({A.get('commit')}) new={a.new} ({B.get('commit')}) "
        f"equal={n_eq} diff={n_diff} missing={n_miss} warn_total={n_warn} overhead={n_over} (total_tol {a.total_tol:g})"
    )
    if env_diff:
        summary += " env_diff=" + ",".join(env_diff) + " → re-baseline needed"
        for k in env_diff:
            print(f"ENV     {k}: {ea.get(k)!r} vs {eb.get(k)!r}")
        print("re-baseline needed: env differs (" + ", ".join(env_diff) + ")")
    _log(Path(a.log), summary)
    if n_diff or n_over or env_diff:
        with open(a.log, "a", encoding="utf-8") as f:
            f.write("\n".join(ln for ln in lines if not ln.startswith("EQUAL")) + "\n")
    if env_diff:
        return 3
    return 1 if (n_diff or n_over) else (2 if n_miss else 0)


def cmd_counters(a: argparse.Namespace) -> int:
    return {"run": cmd_counters_run, "compare": cmd_counters_compare, "child": cmd_counters_child}[a.ccmd](a)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--set", default=str(GOLDEN))
    ap.add_argument("--log", default=str(LOG))
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run")
    p.add_argument("--out", required=True)
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--threads", type=int, default=8)
    p = sub.add_parser("compare")
    p.add_argument("dir_a")
    p.add_argument("dir_b")
    p.add_argument("--only", nargs="*", default=None)
    p.add_argument("--drop-extra", nargs="*", default=None, help="더 뺄 키 이름 또는 경로(자기 비교에서 비결정이 확인된 필드)")
    p.add_argument("--verbose-log", action="store_true", help="EQUAL 줄도 로그에")
    sub.add_parser("list")
    p = sub.add_parser("counters", help="19-5 A′: 이름별 호출 수(결정적 게이트 지표)")
    csub = p.add_subparsers(dest="ccmd", required=True)
    q = csub.add_parser("run")
    q.add_argument("--out", required=True, help=f"결과 JSON(기준 관례 경로 {COUNTERS_BASE.relative_to(ROOT).as_posix()})")
    q.add_argument("--only", nargs="*", default=None, help="COUNTER_SET 중 stem 또는 benchmark 이름")
    q.add_argument("--threads", type=int, default=1)
    q.add_argument("--timeout-scale", type=float, default=4.0, help="골든 행 timeout_scale에 곱함(deadline을 멀리 — cProfile 오버헤드 대비)")
    q.add_argument("--src", default=str(ROOT / "src"), help="돌릴 nn_verifier의 src(다른 워크트리면 그 커밋 코드·presets·benchmarks)")
    q.add_argument("--child-timeout", type=float, default=3600.0, help="자식 하나의 벽시계 상한(초)")
    q = csub.add_parser("compare")
    q.add_argument("base")
    q.add_argument("new")
    q.add_argument(
        "--total-tol", type=float, default=0.02, help="nn_verifier_total_calls 상대 변화 허용 오차(기본 0.02; 넘으면 OVERHEAD = 실패, 이하는 WARN)"
    )
    q = csub.add_parser("child")  # 숨은 하위 명령(counters run이 자식 프로세스로 부름)
    q.add_argument("--bench", required=True)
    q.add_argument("--stem", required=True)
    q.add_argument("--src", required=True)
    q.add_argument("--work", required=True)
    q.add_argument("--stats-out", required=True)
    q.add_argument("--threads", type=int, default=1)
    q.add_argument("--timeout-scale", type=float, default=1.0)
    a = ap.parse_args()
    return {"run": cmd_run, "compare": cmd_compare, "list": cmd_list, "counters": cmd_counters}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
