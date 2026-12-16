"""벤치마크 일괄 실행기 — scripts/benchmarks.json의 벤치마크를 하나씩 받아(sparse clone) scripts/tools/bench_run.py로 돌린다.

보장하는 것: 벤치마크 단위 실행(--bench 이름들 | --group cpu|gpu | --all), 이어 달리기(같은 --out-dir로 다시 실행하면 끝난
  인스턴스를 건너뜀 — bench_run.py의 resume), 벤치마크 하나가 실패해도 다음으로 넘어감, 끝에 벤치마크별 판정 수 요약.
  실행 설정은 docs/RESULTS.md의 측정과 같은 규칙: 명세 VNN-LIB 2.0, 프리셋 = presets.json의 `<이름>`(GPU는 `<이름>@cuda`,
  없으면 default) + `--cex-input strict --v2-strict-recheck`.
보장하지 않는 것: 점수 재현(기계가 다르면 제한 시간 근처 판정이 달라진다), 채점(scripts/tools/scoring_9f.py가 따로 한다),
  git 밖 망 파일 내려받기(cgan2026 1개 · challenging_certified_training_2026 3개 — 주최 측 저장소의 setup.sh).

사용:
  python scripts/run_benchmarks.py --list
  python scripts/run_benchmarks.py --bench cersyve,lsnc_relu            # 지정한 것만
  python scripts/run_benchmarks.py --group cpu                          # CPU 19개
  python scripts/run_benchmarks.py --group gpu --device cuda            # GPU 5개(T4 등)
  python scripts/run_benchmarks.py --all [--device cpu]                 # 24개 전부
  선택: --out-dir DIR(기본 results/run) · --threads N · --workers N · --limit N(벤치마크마다 앞의 N건만) · --no-fetch
  기록: --push-to DIR — 자기 결과 저장소의 로컬 clone 폴더. 벤치마크 하나가 끝날 때마다 그 CSV를 DIR/<--push-subdir>/에 복사해
        commit·push한다(자기 git 인증을 그대로 쓴다). 이 저장소 안의 폴더는 받지 않는다. push가 실패해도 실행은 계속한다.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = ROOT / "scripts" / "benchmarks.json"
PRESETS = ROOT / "scripts" / "presets.json"
CLONE = ROOT / "benchmarks" / "_vnncomp2026"
EXTRA = "--cex-input strict --v2-strict-recheck"


def load_table() -> dict:
    return json.loads(TABLE.read_text(encoding="utf-8"))


def pick_preset(name: str, device: str) -> str:
    keys = json.loads(PRESETS.read_text(encoding="utf-8"))
    if device != "cpu" and f"{name}@cuda" in keys:
        return f"{name}@cuda"
    return name if name in keys else "default"


def fetch(name: str, version: str, repo: str) -> None:
    """benchmarks/_vnncomp2026에 그 벤치마크의 버전 폴더만 sparse로 받는다(이미 있으면 아무것도 안 함)."""
    if (CLONE / "benchmarks" / name / version / "instances.csv").is_file():
        return
    if not (CLONE / ".git").is_dir():
        CLONE.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", "--depth", "1", "--filter=blob:none", "--sparse", "--branch", "main", repo, str(CLONE)], check=True)
        subprocess.run(["git", "sparse-checkout", "set", "--no-cone", f"/benchmarks/{name}/{version}/"], cwd=CLONE, check=True)
    else:
        subprocess.run(["git", "sparse-checkout", "add", f"/benchmarks/{name}/{version}/"], cwd=CLONE, check=True)


def missing_models(name: str, version: str) -> list[str]:
    """instances.csv가 가리키는데 폴더에 없는 onnx(주최 측 setup.sh가 따로 받는 큰 망)."""
    bdir = CLONE / "benchmarks" / name / version
    out = []
    with open(bdir / "instances.csv", newline="", encoding="utf-8") as f:
        for onnx in sorted({r[0].strip() for r in csv.reader(f) if len(r) >= 3}):
            p = bdir / onnx
            if not (p.is_file() or Path(str(p) + ".gz").is_file()):
                out.append(onnx)
    return out


def summarize(csv_path: Path) -> Counter:
    c: Counter = Counter()
    if csv_path.is_file():
        with open(csv_path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                c[r.get("RESULT_STR") or "?"] += 1  # 잘린 줄(중간에 꺼진 경우)은 "?"로 센다
    return c


def push_result(repo: Path, subdir: str, csv_path: Path, name: str) -> None:
    """결과 CSV 하나를 사용자의 결과 저장소(로컬 clone)에 복사해 commit·push한다. 실패하면 경고만 하고 돌아온다."""
    if not csv_path.is_file():
        return
    dst = repo / subdir
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy2(csv_path, dst / csv_path.name)

    def git(*args: str) -> subprocess.CompletedProcess:
        return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True)

    git("add", "--", str(Path(subdir) / csv_path.name))
    changed = git("diff", "--cached", "--quiet").returncode != 0
    r = git("commit", "-q", "-m", f"nn-verifier results: {name}") if changed else None
    if r is None or r.returncode == 0:
        r = git("push", "-q")  # 바뀐 것이 없어도 push는 한다 — 앞에서 push에 실패한 커밋이 남아 있을 수 있다
    if r.returncode != 0:
        print(f"[warn] --push-to: git failed for {name} (the run continues; the CSV stays in {dst}): {(r.stderr or r.stdout).strip()[-300:]}", flush=True)
    elif not changed:
        return
    else:
        print(f"[push] {name} -> {repo} ({subdir}/{csv_path.name})", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="벤치마크 일괄 실행(벤치마크 단위, 이어 달리기)")
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--list", action="store_true", help="벤치마크 표를 보여 주고 끝")
    g.add_argument("--all", action="store_true", help="24개 전부")
    g.add_argument("--group", choices=["cpu", "gpu"], help="cpu = 19개, gpu = 5개")
    g.add_argument("--bench", help="쉼표 목록")
    ap.add_argument("--device", default="cpu", help="cpu(기본) | cuda")
    ap.add_argument("--out-dir", default=str(ROOT / "results" / "run"), help="결과 폴더(이어 달리기의 기준)")
    ap.add_argument("--threads", type=int, default=None, help="기본: 표의 값과 이 기계 코어 수 중 작은 쪽")
    ap.add_argument("--workers", type=int, default=None, help="기본: 표의 값(코어가 모자라면 1)")
    ap.add_argument("--limit", type=int, default=None, help="벤치마크마다 앞의 N건만")
    ap.add_argument("--no-fetch", action="store_true", help="내려받지 않음(이미 받은 것만)")
    ap.add_argument("--push-to", default=None, help="자기 결과 저장소의 로컬 clone 폴더 — 벤치마크마다 CSV를 복사해 commit·push")
    ap.add_argument("--push-subdir", default="nn-verifier-results", help="--push-to 저장소 안의 하위 폴더(기본 nn-verifier-results)")
    a = ap.parse_args()
    push_repo = None
    if a.push_to and not a.list:
        push_repo = Path(a.push_to).resolve()
        if not (push_repo / ".git").exists():
            ap.error(f"--push-to {push_repo}: not a git clone (clone your own results repository first)")
        if push_repo == ROOT or ROOT in push_repo.parents:
            ap.error("--push-to must be outside this repository — results are not committed to nn-verifier itself")

    tab = load_table()
    rows = {b["name"]: b for b in tab["benchmarks"]}
    if a.list:
        print(f"{'name':42s} {'group':5s} {'n':>5s} {'timeout_h':>9s} {'measured_h':>10s}  category")
        for b in tab["benchmarks"]:
            m = "-" if b["measured_h"] is None else f"{b['measured_h']:.2f}"
            print(f"{b['name']:42s} {b['group']:5s} {b['instances']:5d} {b['timeout_sum_h']:9.2f} {m:>10s}  {b['category']}" + (f"  [{b['note']}]" if b["note"] else ""))
        return 0
    if a.all:
        names = list(rows)
    elif a.group:
        names = [n for n, b in rows.items() if b["group"] == a.group]
    else:
        names = [n.strip() for n in a.bench.split(",") if n.strip()]
        bad = [n for n in names if n not in rows]
        if bad:
            ap.error(f"unknown benchmark(s): {bad} — see --list")

    version = tab["bench_version"]
    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ncpu = os.cpu_count() or 1
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
    report = []
    for i, name in enumerate(names, 1):
        b = rows[name]
        workers = a.workers if a.workers is not None else (b["workers"] if b["workers"] * b["threads"] <= ncpu else 1)
        threads = a.threads if a.threads is not None else min(b["threads"] if workers == b["workers"] else ncpu, ncpu)
        preset = pick_preset(name, a.device)
        extra = EXTRA + (f" --device {a.device}" if a.device != "cpu" else "")
        out_csv = out_dir / f"{name}.csv"
        print(f"\n===== [{i}/{len(names)}] {name} | device {a.device} | preset {preset} | workers {workers} × threads {threads} | "
              f"instances {b['instances']} | timeout sum {b['timeout_sum_h']} h =====", flush=True)
        try:
            if not a.no_fetch:
                fetch(name, version, tab["benchmark_repo"])
            miss = missing_models(name, version)
            if miss:
                print(f"[warn] {name}: {len(miss)} model file(s) are not in git (organisers' setup.sh): {miss[:3]}{' …' if len(miss) > 3 else ''} "
                      f"— their instances will end as error", flush=True)
        except Exception as e:  # 받기 실패: 이 벤치마크만 건너뛴다
            print(f"[skip] {name}: fetch failed: {e}", flush=True)
            report.append((name, "fetch-failed", Counter(), 0.0))
            continue
        cmd = [sys.executable, str(ROOT / "scripts" / "tools" / "bench_run.py"), "--bench", name, "--bench-version", version,
               "--preset", preset, "--extra-args", extra, "--out", str(out_csv), "--results-dir", str(out_dir / name),
               "--threads", str(threads), "--workers", str(workers)]
        if a.limit is not None:
            cmd += ["--limit", str(a.limit)]
        t0 = time.perf_counter()
        rc = subprocess.run(cmd, env=env, cwd=ROOT).returncode
        report.append((name, "ok" if rc == 0 else f"exit {rc}", summarize(out_csv), time.perf_counter() - t0))
        if push_repo is not None:
            push_result(push_repo, a.push_subdir, out_csv, name)

    print("\n===== summary =====")
    for name, st, c, wall in report:
        tot = sum(c.values())
        print(f"{name:42s} {st:12s} rows {tot:5d}/{rows[name]['instances']:<5d} " + " ".join(f"{k}={v}" for k, v in sorted(c.items())) + f"  wall {wall / 60:.1f} min")
    print(f"results: {out_dir}")
    return 0 if all(st == "ok" for _, st, _, _ in report) else 1


if __name__ == "__main__":
    raise SystemExit(main())
