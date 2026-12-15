"""순서 9f (2)(3) 실험 코드 — 벤치마크 하나를 `nn_verifier.io.vnncomp.run_benchmark`로 순차 실행하는 얇은 CLI(HANDOFF-08-win §2 W0 1). 제품 코드 아님.
보장하는 것: instances.csv의 인스턴스별 timeout·이어 달리기(resume, 기본 켬)·presets.json 프리셋(이름 없으면 default)을 그대로 쓰고, 시작 전 한 줄(시각·커밋·폴더·프리셋·옵션·인스턴스·완료 수)과 끝에 판정 분포·wall을 출력한다.
  late verified 수집(2026-10-23): --timeout-scale M(기본 1 = 종전 비트 동일)이면 인스턴스별 timeout × M, 기본 출력은 `<bench>_9f_x<M>.csv`·
  `<bench>_x<M>/`(1× CSV와 resume가 섞이지 않음); --only-from CSV(+ --only-status, 기본 timeout)는 그 CSV의 해당 판정 행만 돈다(--only와 교집합).
  HANDOFF-15: --extra-args "<run.py 인자>"(기본 없음 = 종전)는 프리셋 인자 뒤에 덧붙여 presets_to_opts로 해석한다(예 --ste·--attack-step·
  --attack-init — 프리셋 값은 그대로 두고 실행 인자로 시험; CONFIG 열에 기본이 아닌 키가 남는다). 결과가 섞이지 않게 --out·--results-dir를 따로 준다.
보장하지 않는 것: 벤치마크 전체 시간 상한(체인 `scripts/tools/chain_9f.py`가 프로세스 트리를 끊는다)·정답 대조·채점 — 여기서는 실행과 CSV·result.json 기록만 한다.

사용: PYTHONPATH=src .venv/Scripts/python.exe scripts/tools/bench_run.py --bench cersyve [--out results/9f/cersyve_9f.csv]
      [--results-dir results/9f/cersyve] [--threads 8] [--workers 1] [--no-resume] [--preset NAME] [--limit N] [--only a,b]
      [--timeout-scale 3 --only-from results/9f/cersyve_9f.csv [--only-status timeout]]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shlex
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PRESETS = ROOT / "scripts" / "presets.json"


def git_commit(root: Path = ROOT) -> str:
    """`git rev-parse HEAD`(40자) + `src/`에 커밋 안 된 변경이 있으면 `+dirty`. git이 없으면 'unknown'."""
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True, timeout=60).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain", "src"], cwd=root, capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (h or "unknown") + ("+dirty" if d else "")


def preset_for(bench: str, presets_path: Path = PRESETS) -> str:
    """벤치마크 이름이 presets.json 키에 있으면 그 이름, 없으면 'default'(presets_to_opts의 후퇴 규칙과 같음)."""
    keys = json.loads(presets_path.read_text(encoding="utf-8"))
    return bench if bench in keys and not bench.startswith("_") else "default"


def scaled_name(m: float) -> str:
    """timeout_scale M → 기본 출력 이름 꼬리: 1이면 '', 아니면 `_x<M:g>`(예 3 → `_x3`, 1.5 → `_x1.5`)."""
    return "" if m == 1.0 else f"_x{m:g}"


def only_set(only: str | None, only_from: str | None, only_status: str = "timeout") -> set[str] | None:
    """--only(쉼표 목록)·--only-from CSV(+ --only-status 쉼표, 기본 timeout) → run_benchmark(only=) 집합.
    둘 다면 교집합, 하나면 그것, 둘 다 없으면 None(전체). --only-from 키 = vnncomp.rows_with_status(instance_stem, -137)."""
    from nn_verifier.io.vnncomp import rows_with_status

    names = set(s.strip() for s in only.split(",") if s.strip()) if only else None
    if not only_from:
        return names
    sts = {s.strip() for s in only_status.split(",") if s.strip()}
    picked = rows_with_status(only_from, sts)
    return picked if names is None else picked & names


def main() -> int:
    ap = argparse.ArgumentParser(description="벤치마크 하나를 run_benchmark로 순차 실행(순서 9f)")
    ap.add_argument("--bench", required=True, help="VNN-COMP 벤치마크 이름(2026 1.0 폴더, benchmark_dir)")
    ap.add_argument("--out", default=None, help="기본 results/9f/<bench>_9f.csv")
    ap.add_argument("--results-dir", default=None, help="기본 results/9f/<bench> (인스턴스별 result.json·out.txt)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--no-resume", action="store_true", help="이어 달리기 끔(기존 CSV를 덮어쓴다)")
    ap.add_argument("--preset", default=None, help="presets.json 키(기본: 벤치마크 이름이 있으면 그것, 없으면 default)")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--only", default=None, help="쉼표 목록 '<onnx stem>__<vnnlib stem>'")
    ap.add_argument(
        "--timeout-scale",
        type=float,
        default=1.0,
        help="인스턴스별 timeout × M(late verified 수집, 기본 1). M ≠ 1이면 기본 --out·--results-dir 이름에 _x<M>",
    )
    ap.add_argument("--only-from", default=None, help="우리 결과 CSV: 그 RESULT_STR이 --only-status인 인스턴스만(--only와 교집합)")
    ap.add_argument("--only-status", default="timeout", help="--only-from 거르기 판정(쉼표, 기본 timeout)")
    ap.add_argument(
        "--extra-args",
        default=None,
        help='프리셋 인자 뒤에 덧붙일 run.py 인자(따옴표 한 덩어리, 예 "--ste clip-ibp --attack-step adam:0.25,0.99"; '
        "HANDOFF-15 — 프리셋 값은 그대로 두고 실행 인자로 시험). 기본 없음 = 종전. --out을 따로 주는 것이 유리",
    )
    ap.add_argument(
        "--bench-version",
        default=None,
        help="명세 버전 폴더(HANDOFF-20 20-0; 예 2.0). 기본 없음 = 종전(가장 낮은 버전 = 1.0; 환경 변수 NN_VERIFIER_BENCH_VERSION이 있으면 그 값). "
        "고른 버전 폴더가 없으면 오류로 끝난다(다른 버전으로 후퇴하지 않음)",
    )
    a = ap.parse_args()
    if a.bench_version:  # 작업자 프로세스도 물려받게 환경 변수로(nn_verifier.io.vnncomp.bench_version)
        os.environ["NN_VERIFIER_BENCH_VERSION"] = a.bench_version
    if not a.timeout_scale > 0:
        ap.error(f"--timeout-scale must be > 0 (got {a.timeout_scale})")

    os.environ["OMP_NUM_THREADS"] = str(a.threads)  # torch를 불러오기 전에(작업자 프로세스도 이 환경을 물려받는다)
    sys.path.insert(0, str(ROOT / "src"))
    from nn_verifier.io.vnncomp import benchmark_dir, instance_stem, presets_to_opts, read_instances, run_benchmark

    bdir = benchmark_dir(a.bench)
    if bdir is None or not (bdir / "instances.csv").is_file():
        print(f"ERROR benchmark {a.bench!r}: folder/instances.csv not found ({bdir})", flush=True)
        return 1
    if os.environ.get("NN_VERIFIER_BENCH_VERSION"):
        print(f"[bench_run] bench-version {os.environ['NN_VERIFIER_BENCH_VERSION']}: {bdir}", flush=True)
    tail = scaled_name(a.timeout_scale)  # 1×이면 '' → 기본 이름 종전 그대로
    out = Path(a.out) if a.out else ROOT / "results" / "9f" / f"{a.bench}_9f{tail}.csv"
    rdir = Path(a.results_dir) if a.results_dir else ROOT / "results" / "9f" / f"{a.bench}{tail}"
    preset = a.preset or preset_for(a.bench)
    opts = presets_to_opts(preset, extra_args=shlex.split(a.extra_args) if a.extra_args else None)
    only = only_set(a.only, a.only_from, a.only_status)
    if a.only_from:
        print(f"[bench_run] only-from {a.only_from} status={a.only_status}: {len(only)} instances", flush=True)

    inst = read_instances(bdir / "instances.csv")  # run_benchmark와 같은 거르기(only → limit)로 완료 수를 센다
    if only is not None:
        inst = [t for t in inst if instance_stem(t[0], t[1]) in only]
    if a.limit is not None:
        inst = inst[: a.limit]
    resume = not a.no_resume
    done = 0
    if resume and out.exists() and out.stat().st_size > 0:
        with open(out, newline="", encoding="utf-8") as f:
            keys = {instance_stem(r[1], r[2]) for r in csv.reader(f) if len(r) >= 3 and r[0] != "CATEGORY"}
        done = sum(1 for o, v, _ in inst if instance_stem(o, v) in keys)  # -137: run_benchmark resume와 같은 키
    note = "" if a.preset or preset == a.bench else " (fallback: not in presets.json)"
    print(
        f"[bench_run] {datetime.now().isoformat(timespec='seconds')} commit={git_commit()} bench={a.bench} dir={bdir} "
        f"preset={preset}{note} opts={opts} instances={len(inst)} already_done={done} resume={resume} "
        f"threads={a.threads} workers={a.workers} timeout_sum_s={sum(t for _, _, t in inst) * a.timeout_scale:.0f} "
        f"{f'timeout_scale={a.timeout_scale:g} ' if a.timeout_scale != 1.0 else ''}out={out} results_dir={rdir}",
        flush=True,
    )

    t0 = time.perf_counter()
    run_benchmark(
        bdir,
        opts,
        out,
        limit=a.limit,
        category=a.bench,
        results_dir=rdir,
        workers=a.workers,
        threads=a.threads,
        resume=resume,
        only=only,
        timeout_scale=a.timeout_scale,
    )
    wall = time.perf_counter() - t0

    want = {instance_stem(o, v) for o, v, _ in inst}
    with open(out, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if instance_stem(r["ONNX"], r["VNNLIB"]) in want]
    cnt = Counter(r["RESULT_STR"] for r in rows)
    print(
        f"[bench_run] {datetime.now().isoformat(timespec='seconds')} done bench={a.bench} rows={len(rows)}/{len(inst)} "
        f"verdicts={dict(sorted(cnt.items()))} wall_s={wall:.1f}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
