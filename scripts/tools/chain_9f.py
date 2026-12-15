"""순서 9f (2)(3) 무인 측정 체인(HANDOFF-08-win §2 W0 1·§3·§4·§5): 벤치마크 11개 순차·단독 1×8 → 정답 대조 → 요약·PROGRESS(커밋·push)
→ W3 E1 β sweep → W4 E2 공격 비교 → W5 채점 → 00_STATUS 표식·gh 이슈. 실행은 `scripts/tools/9f_run_all.sh`(같은 명령 = resume).
보장하는 것: 단계마다 워커 서브프로세스 + 시간 상한(넘으면 taskkill /F /T 트리 종료 후 다음 단계)·프로세스 트리 RSS 피크 기록, 정답 대조 종료 코드 2(잘못된 인증)이면 표식 파일·경고·커밋 후 종료 코드 2로 멈춤, 끝난 벤치마크·인스턴스는 다시 돌리지 않음(resume), git/gh 실패는 기록만 하고 체인을 멈추지 않음.
보장하지 않는 것: 검증 결과 자체의 건전성(대조는 정답표와의 일치 검사일 뿐 증명이 아니다 — 개발 규칙 §2.6)·시간 수치의 재현성(Windows 단독 1회 측정)·정답표 생성(W0에서 사람이 만든 results/<bench>_truth_2026.csv를 읽기만 한다).

사용: PYTHONPATH=src .venv/Scripts/python.exe scripts/tools/chain_9f.py [--benches a,b] [--limit N] [--only x]
      [--results-root results/9f] [--cap-override S] [--no-git] [--no-push] [--skip-benches] [--skip-e1] [--skip-e2] [--skip-scoring]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
from nn_verifier.io.vnncomp import benchmark_commit, benchmark_dir, instance_stem, read_instances  # noqa: E402  (torch를 불러오지 않는다)

BENCHES = [
    "acasxu_2023",
    "cersyve",
    "sat_relu",
    "tllverifybench_2023",
    "collins_rul_cnn_2022",
    "metaroom_2023",
    "soundnessbench_2026",
    "cora_2024",
    "malbeware",
    "relusplitter_2026",
    "safenlp_2024",
]
# 2차 체인 A(HANDOFF-08 H8-6, 순서 9-C F1 뒤 참가 가능해진 벤치마크; Windows, 08-win 체인 뒤): cifar100·tinyimagenet(BatchNormalization 접기),
# linearizenn(Slice·Concat). 2차 체인 B(dist_shift·adaptive·challenging)는 HANDOFF-11. --set second 로 고른다(요약 CSV·PROGRESS는 1차와 공유).
SECOND_BENCHES = ["cifar100_2024", "tinyimagenet_2024", "linearizenn_2024"]
H12_BENCHES = [
    "cersyve",
    "sat_relu",
    "malbeware",
    "soundnessbench_2026",
]  # HANDOFF-12 12-1(Windows 야간, 짧은 것부터; soundnessbench는 잘못된 인증 정지 규칙 때문에 마지막)
H13_BENCHES = [
    "tllverifybench_2023",
    "collins_rul_cnn_2022",
    "safenlp_2024",
    "linearizenn_2024",
]  # HANDOFF-13 13-5(이월 4개, 짧은 것부터; H13-5 — linearizenn 900 s 제한이라 마지막)
H14_BENCHES = [
    "dist_shift_2023",
    "cgan2026",
    "traffic_signs_recognition_2023",
]  # HANDOFF-14 14-5(Windows 야간, A→B→C 순: Sigmoid/Tanh → ConvTranspose → attack-only)
BENCH_SETS = {"first": BENCHES, "second": SECOND_BENCHES, "h12": H12_BENCHES, "h13": H13_BENCHES, "h14": H14_BENCHES}
RUN_ID = "08-win"
DEVICE = "cpu (Windows i7-10700, 1x8 단독)"
YEAR = "2026"
COMPARE_EXTRA_ARGS = ["--conflict-as-sat"]
COMPARE_CAP_S = 1800
SCORING_CAP_S = 1800
# W5 채점 사본의 부모 폴더: 저장소 안(results/scoring_9f)으로는 collins_rul_cnn_2022·malbeware·relusplitter_2026의 check.json 경로가
# Windows MAX_PATH(260)를 넘어(실측 262·266·287자) process_results가 죽는다 → 사용자 홈 아래 짧은 경로(최장 ≈ 233자). 요약 CSV는 그대로 results/.
SCORING_OUT_ROOT = Path.home() / "v9f"
POLL_S = 5.0
E1_INSTANCES = "000375,000221,000052,000079,000305,000082"
E1_CONFIGS = "B10,B40"
E1_TIMEOUT = 300
E2_BUDGET = 10
E2_LIMIT = {"safenlp_2024": 200}
E2_TRUTH_FILTER = "sat"  # E2 대상 = 정답 sat 전부 + 정답 unsat 표본(recheck 거부 검사용)
E2_UNSAT_SAMPLE = 20
L_OPEN_THRESHOLD = -0.1
DEFAULT_ROOT = ROOT / "results" / "9f"
STATUS_MD = ROOT / "docs" / "00_STATUS.md"
STATUS_RE = re.compile(r"^\*\*9f 체인 (완료|중단)[^\n]*\*\*$")
PY = sys.executable

SUMMARY_FIELDS = [
    "run_id",
    "benchmark",
    "participated",
    "instances",
    "n_rows",
    "unsat",
    "sat",
    "unknown",
    "timeout",
    "error",
    "compare",
    "agree",
    "ours_undecided",
    "truth_none",
    "truth_conflict",
    "wrong_cert",
    "ours_sat_truth_unsat",
    "tolerance_boundary",
    "n_timeout_Lopen_ge_m0p1",
    "wall_s",
    "timeout_sum_s",
    "cap_s",
    "cap_hit",
    "peak_rss_MB",
    "device",
    "threads",
    "commit",
    "bench_commit",
    "preset",
    "start",
    "end",
    "score",
    "percent",
    "rank",
    "scoring_variant",
]
PROGRESS_COLS = [
    "benchmark",
    "participated",
    "instances",
    "n_rows",
    "unsat",
    "sat",
    "unknown",
    "timeout",
    "error",
    "compare",
    "agree",
    "wrong_cert",
    "n_timeout_Lopen_ge_m0p1",
    "cap_hit",
    "wall_s",
    "peak_rss_MB",
    "start",
    "end",
    "score",
    "rank",
]


def now(fmt: str = "%Y-%m-%d %H:%M:%S") -> str:
    return datetime.now().strftime(fmt)


# ---------------------------------------------------------------- 기록


class Log:
    """체인 로그: 모든 줄을 `[YYYY-MM-DD HH:MM:SS]` 접두로 chain 로그에 덧붙이고(append) 표준 출력에도 낸다. 표준 출력이 이미 같은
    파일로 돌려져 있으면(`nohup … >> results/logs/9f_chain.log`) 같은 줄이 두 번 들어가지 않도록 파일에만 쓴다."""

    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        self.echo = True
        try:
            path.touch(exist_ok=True)
            self.echo = not os.path.samestat(os.fstat(sys.stdout.fileno()), os.stat(path))
        except (OSError, ValueError, AttributeError):
            pass

    def __call__(self, msg: str) -> None:
        lines = [f"[{now()}] {s}" for s in str(msg).split("\n")]
        with open(self.path, "a", encoding="utf-8") as f:
            f.write("\n".join(lines) + "\n")
        if self.echo:
            print("\n".join(lines), flush=True)


def _tree(p: psutil.Process) -> list[psutil.Process]:
    try:
        return [p, *p.children(recursive=True)]
    except psutil.Error:
        return [p]


def _rss(procs: list[psutil.Process]) -> int:
    tot = 0
    for q in procs:
        try:
            tot += q.memory_info().rss
        except psutil.Error:
            pass
    return tot


def kill_tree(proc: subprocess.Popen, known: list[psutil.Process]) -> None:
    """support_table.py `_kill_tree`와 같은 방식: Windows venv의 python.exe는 실제 인터프리터를 자식으로 띄우는 런처라 taskkill /F /T로
    트리 전체를 끊는다. 그 뒤 마지막 감시에서 본 자손 중 아직 살아 있는 것(부모가 먼저 죽어 트리에서 떨어진 것)도 psutil로 끊는다
    (psutil은 생성 시각으로 PID 재사용을 걸러 낸다)."""
    if os.name == "nt":
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True)
    else:
        proc.kill()
    for q in known:
        try:
            if q.is_running():
                q.kill()
        except psutil.Error:
            pass
    try:
        proc.wait(timeout=30)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


def child_env(threads: int) -> dict:
    env = dict(os.environ)
    src = str(ROOT / "src")
    env["PYTHONPATH"] = src + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.update(PYTHONIOENCODING="utf-8", OMP_NUM_THREADS=str(threads))
    return env


def run_stage(cmd: list[str], log_path: Path, cap_s: float, log: Log, label: str, threads: int) -> dict:
    """서브프로세스 하나를 상한 cap_s 아래 돌린다(stdout+stderr는 log_path에 덧붙임). POLL_S마다 프로세스 트리 RSS 합의 피크를 잰다.
    → {rc(None이면 강제 종료), cap_hit, wall_s, peak_rss_MB}."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"{label}: 시작(상한 {cap_s:.0f} s) — {' '.join(str(c) for c in cmd)}")
    t0 = time.perf_counter()
    peak, known = 0, []
    with open(log_path, "a", encoding="utf-8") as lf:
        lf.write(f"\n===== [{now()}] {label} start (cap {cap_s:.0f} s): {' '.join(str(c) for c in cmd)}\n")
        lf.flush()
        proc = subprocess.Popen([str(c) for c in cmd], stdout=lf, stderr=subprocess.STDOUT, cwd=str(ROOT), env=child_env(threads))
        try:
            ps = psutil.Process(proc.pid)
        except psutil.Error:
            ps = None
        rc, cap_hit = None, False
        while True:
            if ps is not None:
                procs = _tree(ps)
                known = procs[1:] or known
                peak = max(peak, _rss(procs))
            elapsed = time.perf_counter() - t0
            if elapsed > cap_s:
                cap_hit = True
                break
            try:
                step = 1.0 if elapsed < 60 else POLL_S  # 처음 1분은 1 s 간격(짧은 단계의 피크도 잡히도록)
                rc = proc.wait(timeout=min(step, max(0.1, cap_s - elapsed)))
                break
            except subprocess.TimeoutExpired:
                continue
        if cap_hit:
            kill_tree(proc, known)
            msg = f"CAP EXCEEDED: {label} — {cap_s:.0f} s 초과, 프로세스 트리 강제 종료(taskkill /F /T /PID {proc.pid})"
            lf.write(f"[{now()}] {msg}\n")
            log(msg)
        wall = time.perf_counter() - t0
        lf.write(f"===== [{now()}] {label} end rc={'killed' if cap_hit else rc} wall_s={wall:.1f} peak_rss_MB={peak / 2**20:.0f}\n")
    log(f"{label}: 끝 rc={'killed' if cap_hit else rc} wall {wall:.1f} s, 트리 RSS 피크 {peak / 2**20:.0f} MB")
    return {"rc": None if cap_hit else rc, "cap_hit": cap_hit, "wall_s": wall, "peak_rss_MB": peak / 2**20}


def git(args: list[str], log: Log) -> bool:
    try:
        cp = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        log(f"git {' '.join(args)} 실패: {type(e).__name__}: {e}")
        return False
    if cp.returncode != 0:
        log(f"git {' '.join(args)} 실패 rc={cp.returncode}: {(cp.stderr or cp.stdout).strip()[:400]}")
        return False
    return True


def git_head() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=60).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain", "src"], cwd=str(ROOT), capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (h or "unknown") + ("+dirty" if d else "")


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


# ---------------------------------------------------------------- 요약 CSV·PROGRESS


def read_summary(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_summary(path: Path, rows: list[dict]) -> None:
    keys = list(SUMMARY_FIELDS)
    for r in rows:
        keys += [k for k in r if k not in keys]
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in keys})
    try:
        os.replace(tmp, path)
    except OSError:  # 다른 프로그램이 열어 둔 경우(Windows) — 덮어쓰기로 후퇴
        shutil.copyfile(tmp, path)
        tmp.unlink(missing_ok=True)


def upsert_summary(path: Path, row: dict) -> None:
    rows = read_summary(path)
    order = {b: i for i, b in enumerate(BENCHES + SECOND_BENCHES + [x for x in H12_BENCHES if x not in BENCHES + SECOND_BENCHES])}
    rows = [r for r in rows if r.get("benchmark") != row["benchmark"]] + [row]
    rows.sort(key=lambda r: order.get(r.get("benchmark"), len(order)))
    write_summary(path, rows)


def write_progress(root: Path, state: dict) -> Path:
    rows = read_summary(root / "summary_9f.csv")
    lines = [
        "# 9f 체인 진행(HANDOFF-08-win)",
        "",
        f"- 상태: **{state.get('status', '')}** · 시작 {state.get('started', '')} · 현재 단계 {state.get('current', '')} · "
        f"다음 {state.get('next', '')}",
        f"- 커밋 `{state.get('commit', '')}` · run_id `{RUN_ID}` · 장치 `{DEVICE}` · 갱신 {now()}",
        "",
        "| " + " | ".join(PROGRESS_COLS) + " |",
        "|" + "---|" * len(PROGRESS_COLS),
    ]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in PROGRESS_COLS) + " |")
    tot = Counter()
    for r in rows:
        for c in ("instances", "n_rows", "unsat", "sat", "unknown", "timeout", "error", "agree", "wrong_cert"):
            try:
                tot[c] += int(r.get(c) or 0)
            except ValueError:
                pass
    lines += [
        "",
        "합계: " + ", ".join(f"{k} {v}" for k, v in tot.items()),
        "",
        "열 설명: compare = 정답 대조 상태(ok / skipped(no_truth) / error / UNSOUND), wrong_cert = 잘못된 인증 수(0이어야 함), "
        "n_timeout_Lopen_ge_m0p1 = timeout 중 열린 최소 L ≥ −0.1 건수, cap_hit = 벤치마크 상한 초과로 강제 종료. "
        "전체 열은 summary_9f.csv.",
    ]
    for extra in state.get("notes", []):
        lines.append(f"- {extra}")
    p = root / "PROGRESS.md"
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return p


# ---------------------------------------------------------------- 벤치마크 단계


def instances_for(name: str, limit: int | None, only: set[str] | None) -> tuple[Path | None, list]:
    bdir = benchmark_dir(name)
    if bdir is None or not (bdir / "instances.csv").is_file():
        return None, []
    inst = read_instances(bdir / "instances.csv")
    if only is not None:
        inst = [t for t in inst if instance_stem(t[0], t[1]) in only]
    if limit is not None:
        inst = inst[:limit]
    return bdir, inst


def csv_rows(out_csv: Path, inst: list) -> list[dict]:
    if not out_csv.is_file() or out_csv.stat().st_size == 0:
        return []
    want = {instance_stem(o, v) for o, v, _ in inst}  # -137: 하위 폴더 벤치마크도 겹치지 않는 키(열 = `onnx/<폴더>/…`)
    seen, rows = set(), []
    with open(out_csv, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not r.get("ONNX") or not r.get("VNNLIB"):
                continue
            k = instance_stem(r["ONNX"], r["VNNLIB"])
            if k in want and k not in seen:
                seen.add(k)
                rows.append(r)
    return rows


def count_open_timeouts(results_dir: Path, inst: list) -> int:
    """status timeout인 result.json 중 cases의 payload.bound.L_min_open 최댓값 ≥ −0.1인 건수(HANDOFF-09 입력 (a))."""
    n = 0
    for o, v, _ in inst:
        jp = results_dir / f"{instance_stem(o, v)}.json"
        if not jp.is_file():
            continue
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if d.get("status") != "timeout":
            continue
        vals = []
        for c in d.get("cases") or []:
            x = ((c.get("payload") or {}).get("bound") or {}).get("L_min_open")
            try:
                vals.append(float(x))
            except (TypeError, ValueError):
                pass
        if vals and max(vals) >= L_OPEN_THRESHOLD:
            n += 1
    return n


def compare_counts(cmp_csv: Path) -> dict:
    with open(cmp_csv, newline="", encoding="utf-8") as f:
        c = Counter(r.get("class", "") for r in csv.DictReader(f))
    # agree_conflict_sat(--conflict-as-sat: 우리 sat·정답 conflict = 유효 반례가 있는 정답과 일치)는 agree에 합산한다
    return {
        "agree": c["agree"] + c["agree_conflict_sat"],
        "ours_undecided": c["ours_undecided"],
        "truth_none": c["truth_none"],
        "truth_conflict": c["truth_conflict"],
        "wrong_cert": c["WRONG_CERTIFICATION"],
        "ours_sat_truth_unsat": c["ours_sat_truth_unsat"],
        "tolerance_boundary": c["tolerance_boundary"],
    }


def truth_csv(name: str) -> Path:
    return ROOT / "results" / f"{name}_truth_{YEAR}.csv"


def preset_name(name: str) -> str:
    keys = json.loads((ROOT / "scripts" / "presets.json").read_text(encoding="utf-8"))
    return name if name in keys and not name.startswith("_") else "default"


BANNER = "\n".join(["!" * 100] + ["!!! WRONG CERTIFICATION — {name} — 체인 중단(종료 코드 2). 사람 검토 필요: {cmp}"] * 3 + ["!" * 100])


class Chain:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.root = Path(a.results_root).resolve()
        self.default_root = self.root == DEFAULT_ROOT.resolve()
        self.logs = (ROOT / "results" / "logs") if self.default_root else (self.root / "logs")
        self.root.mkdir(parents=True, exist_ok=True)
        self.logs.mkdir(parents=True, exist_ok=True)
        self.log = Log(self.logs / "9f_chain.log")
        self.benches = (
            [b.strip() for b in a.benches.split(",") if b.strip()] if a.benches else list(BENCH_SETS[getattr(a, "set", "first") or "first"])
        )
        self.only = set(s.strip() for s in a.only.split(",") if s.strip()) if a.only else None
        self.commit = git_head()
        self.state = {
            "status": "실행 중",
            "started": now("%Y-%m-%d %H:%M"),
            "current": "시작",
            "next": self.benches[0] if self.benches else "",
            "commit": self.commit,
            "notes": [],
        }
        self.summary = self.root / "summary_9f.csv"

    # -- 공통
    def cap(self, cap_s: float) -> float:
        return float(self.a.cap_override) if self.a.cap_override else cap_s

    def check_stop(self) -> None:
        if (self.root / "STOP").exists():
            self.log(f"수동 중지: {self.root / 'STOP'} 있음 → 종료(0). 지우고 같은 명령으로 다시 시작하면 이어 달린다.")
            sys.exit(0)

    def progress_commit(self, msg: str, extra: list[Path] = ()) -> None:
        write_progress(self.root, self.state)
        if self.a.no_git:
            return
        paths = [
            rel(p) for p in (self.root / "PROGRESS.md", self.summary, *extra) if Path(p).is_file()
        ]  # 없는 파일(벤치마크 건너뜀 → summary 없음)은 빼야 git add가 rc 128로 실패하지 않는다(세션 08-win 실측)
        if paths and git(["add", "--", *paths], self.log):
            git(["commit", "-m", msg, "--", *paths], self.log)
        if not self.a.no_push:
            git(["push"], self.log)  # 실패하면 다음 커밋 뒤 push에서 함께 올라간다

    def env_report(self) -> None:
        vm = psutil.virtual_memory()
        du = shutil.disk_usage(ROOT)
        try:
            tv = subprocess.run(
                [PY, "-c", "import torch; print(torch.__version__, torch.get_num_threads())"],
                capture_output=True,
                text=True,
                timeout=180,
                env=child_env(self.a.threads),
            ).stdout.strip()
        except (OSError, subprocess.SubprocessError) as e:
            tv = f"unknown({type(e).__name__})"
        self.log(
            f"=== 9f 체인 시작 run_id={RUN_ID} commit={self.commit} cpu_count={os.cpu_count()} mem_total={vm.total / 2**30:.1f} GB "
            f"python={platform.python_version()} torch(threads)={tv} disk_free={du.free / 2**30:.1f} GB root={self.root} "
            f"benches={','.join(self.benches)} limit={self.a.limit} only={self.a.only} cap_override={self.a.cap_override} "
            f"git={'off' if self.a.no_git else 'on'} push={'off' if self.a.no_git or self.a.no_push else 'on'}"
        )

    # -- 벤치마크 하나
    def bench(self, name: str, k: int) -> None:
        n_all = len(self.benches)
        out_csv, rdir = self.root / f"{name}_9f.csv", self.root / name
        cmp_csv = self.root / f"{name}_compare_9f.csv"
        blog = self.logs / f"9f_{name}.log"
        self.state.update(current=f"{name} ({k}/{n_all})", next=self.benches[k] if k < n_all else "E1·E2·채점")
        write_progress(self.root, self.state)
        prev = next((r for r in read_summary(self.summary) if r.get("benchmark") == name), None)
        bdir, inst = instances_for(name, self.a.limit, self.only)
        row = dict(prev or {})
        row.update(run_id=RUN_ID, benchmark=name, device=DEVICE, threads=self.a.threads, preset=getattr(self.a, "preset", None) or preset_name(name))
        if bdir is None or not inst:
            self.log(f"{name}: 벤치마크 폴더·instances.csv 없음(또는 인스턴스 0) → 건너뜀")
            row.update(participated="no(bench_missing)", instances=0, n_rows=0)
            upsert_summary(self.summary, row)
            self.progress_commit(f"[9f] progress: {name} 건너뜀 ({k}/{n_all})")
            return
        tsum = sum(t for _, _, t in inst)
        cap_s = self.cap(tsum * 1.2 + 600)
        row.update(
            participated="yes",
            instances=len(inst),
            timeout_sum_s=f"{tsum:.0f}",
            cap_s=f"{cap_s:.0f}",
            bench_commit=(benchmark_commit(YEAR) or "")[:12],
        )
        done = len(csv_rows(out_csv, inst))
        if done >= len(inst):
            pc = (prev or {}).get("compare", "")
            cmp_ok = (pc == "ok" and cmp_csv.is_file()) or (pc.startswith("skipped") and not truth_csv(name).is_file())
            if prev and str(prev.get("n_rows")) == str(len(inst)) and cmp_ok:
                self.log(f"{name}: already complete ({done}/{len(inst)}) — 요약·대조도 있음, 건너뜀")
                return
            self.log(f"{name}: already complete ({done}/{len(inst)}) — 워커 건너뜀, 대조·요약만")
        else:
            self.log(
                f"{name} ({k}/{n_all}): 인스턴스 {len(inst)}(완료 {done}), timeout 합 {tsum:.0f} s, 상한 {cap_s:.0f} s, "
                f"프리셋 {row['preset']}, 로그 {blog}"
            )
            cmd = [
                PY,
                ROOT / "scripts" / "tools" / "bench_run.py",
                "--bench",
                name,
                "--out",
                out_csv,
                "--results-dir",
                rdir,
                "--threads",
                str(self.a.threads),
                "--workers",
                "1",
            ]
            if self.a.limit is not None:
                cmd += ["--limit", str(self.a.limit)]
            if self.a.only:
                cmd += ["--only", self.a.only]
            if getattr(self.a, "extra_args", None):  # HANDOFF-20 20-3: 프리셋 값은 그대로 두고 실행 인자만(예 --cex-input strict)
                cmd += [f"--extra-args={self.a.extra_args}"]
            if getattr(self.a, "preset", None):  # HANDOFF-21 21-4: 모든 벤치마크에 같은 프리셋(예 default_vnncomp); 기본 없음 = 종전
                cmd += ["--preset", self.a.preset]
            row["start"] = now()
            st = run_stage(cmd, blog, cap_s, self.log, f"{name} 실행", self.a.threads)
            row.update(
                end=now(), wall_s=f"{st['wall_s']:.1f}", cap_hit=int(st["cap_hit"]), peak_rss_MB=f"{st['peak_rss_MB']:.0f}", commit=self.commit
            )
            if st["rc"] not in (0, None):
                self.log(f"{name}: bench_run 종료 코드 {st['rc']} (로그 {blog}) — 기록된 행으로 계속")

        rows = csv_rows(out_csv, inst)
        vc = Counter(r.get("RESULT_STR", "") for r in rows)
        row.update(
            n_rows=len(rows),
            **{v: vc.get(v, 0) for v in ("unsat", "sat", "unknown", "timeout", "error")},
            n_timeout_Lopen_ge_m0p1=count_open_timeouts(rdir, inst),
        )
        for key, val in (("cap_hit", 0), ("commit", self.commit)):
            if row.get(key) in (None, ""):
                row[key] = val

        # 정답 대조
        tp = truth_csv(name)
        if not rows:
            row["compare"] = "skipped(no_rows)"
        elif not tp.is_file():
            row["compare"] = "skipped(no_truth)"
            self.log(f"{name}: 정답표 {rel(tp)} 없음 → compare=skipped(no_truth)")
        else:
            cmd = [
                PY,
                ROOT / "scripts" / "tools" / "vnncomp_compare.py",
                "--benchmark",
                name,
                "--year",
                YEAR,
                "--ours",
                out_csv,
                "--results-dir",
                rdir,
                "--truth",
                tp,
                "--out",
                cmp_csv,
                *COMPARE_EXTRA_ARGS,
            ]
            cmp_csv.unlink(missing_ok=True)  # 이번 대조가 쓴 CSV만 읽는다(옛 CSV의 수치를 섞지 않음)
            st = run_stage(cmd, blog, self.cap(COMPARE_CAP_S), self.log, f"{name} 정답 대조", self.a.threads)
            if cmp_csv.is_file() and st["rc"] in (0, 2):
                row.update(compare_counts(cmp_csv))
            if st["rc"] == 2 and cmp_csv.is_file():  # 대조는 CSV를 쓴 뒤 2로 끝난다(잘못된 인증)
                row["compare"] = "UNSOUND"
                upsert_summary(self.summary, row)
                self.unsound(name, cmp_csv)
            if st["rc"] == 2:  # CSV 없이 2 = argparse 오류 등(잘못된 인증 아님) — 크게 기록하고 계속
                self.log(f"!!! {name}: 정답 대조 종료 코드 2인데 대조 CSV가 없음 — 인자 오류로 보고 계속(로그 {blog} 확인)")
            row["compare"] = "ok" if st["rc"] == 0 else ("error(killed)" if st["rc"] is None else f"error(rc={st['rc']})")
        upsert_summary(self.summary, row)
        self.log(
            f"{name}: 요약 — n_rows {row['n_rows']}/{len(inst)}, unsat {row['unsat']}, sat {row['sat']}, unknown {row['unknown']}, "
            f"timeout {row['timeout']}, error {row['error']}, compare {row['compare']}, agree {row.get('agree', '')}, "
            f"wrong_cert {row.get('wrong_cert', '')}, cap_hit {row['cap_hit']}"
        )
        self.progress_commit(f"[9f] progress: {name} 완료 ({k}/{n_all})")

    def unsound(self, name: str, cmp_csv: Path) -> None:
        marker = self.root / f"STOP_UNSOUND_{name}"
        marker.write_text(f"{now()} WRONG CERTIFICATION in {name}; see {cmp_csv}\n", encoding="utf-8")
        self.log(BANNER.format(name=name, cmp=cmp_csv))
        self.state.update(status=f"중단: unsound {name}", current=f"{name} 정답 대조", next="사람 검토(표식 파일 지운 뒤 재시작)")
        self.state["notes"].append(f"!!! WRONG CERTIFICATION: {name} — {rel(cmp_csv)}, 표식 {rel(marker)}")
        self.progress_commit(f"[9f] progress: {name} 잘못된 인증 — 체인 중단")
        self.finish(f"**9f 체인 중단: unsound {name}**", f"[9f] 체인 중단: unsound {name}", "9f chain STOPPED: unsound")
        sys.exit(2)

    # -- W3·W4·W5
    def e1(self) -> None:
        self.check_stop()
        done = self.root / "E1.done"
        if done.exists():
            self.log("E1: 이미 끝남(E1.done) — 건너뜀")
            return
        self.state.update(current="W3 E1 β sweep", next="W4 E2")
        write_progress(self.root, self.state)
        n = len(E1_INSTANCES.split(",")) * len(E1_CONFIGS.split(","))
        cmd = [
            PY,
            ROOT / "scripts" / "tools" / "yolo_retighten.py",
            "--instances",
            E1_INSTANCES,
            "--year",
            YEAR,
            "--configs",
            E1_CONFIGS,
            "--timeout",
            str(E1_TIMEOUT),
            "--threads",
            str(self.a.threads),
            "--out",
            "results/E1_beta_sweep.csv",
            "--log-prefix",
            "E1_",
            "--truth",
            f"results/yolo_2023_truth_{YEAR}.csv",
        ]
        lp = self.logs / "9f_E1.log"
        st = run_stage(cmd, lp, self.cap(n * (E1_TIMEOUT + 600) + 600), self.log, "W3 E1", self.a.threads)
        if lp.is_file() and "!! WRONG" in lp.read_text(encoding="utf-8", errors="replace"):
            self.log(BANNER.format(name="E1(yolo_2023)", cmp=lp) + "\n(E1은 체인을 멈추지 않는다 — 로그의 '!! WRONG' 줄을 사람이 확인)")
            self.state["notes"].append(f"!!! E1 로그에 WRONG 줄 — {rel(lp)}")
        if st["rc"] == 0:
            done.write_text(now() + "\n", encoding="utf-8")
        self.state["notes"].append(f"E1: rc={'killed' if st['cap_hit'] else st['rc']}, wall {st['wall_s']:.0f} s → results/E1_beta_sweep.csv")

    def e2(self) -> None:
        script = ROOT / "scripts" / "tools" / "attack_compare_bench.py"
        if not script.is_file():
            self.log(f"E2: {rel(script)} 없음 → 건너뜀(사유 기록)")
            self.state["notes"].append("E2: attack_compare_bench.py 없음 — 건너뜀")
            return
        for name in self.benches:
            self.check_stop()
            tp = truth_csv(name)
            if not tp.is_file():
                self.log(f"E2 {name}: 정답표 없음 → 건너뜀")
                continue
            with open(tp, newline="", encoding="utf-8") as f:
                n_sat = sum(1 for r in csv.DictReader(f) if r.get("truth") == "sat")
            if n_sat < 1:
                self.log(f"E2 {name}: 정답 sat 0 → 대상 아님")
                continue
            done = self.root / f"E2_{name}.done"
            if done.exists():
                self.log(f"E2 {name}: 이미 끝남 — 건너뜀")
                continue
            _, inst = instances_for(name, None, None)
            n = min(len(inst), n_sat + E2_UNSAT_SAMPLE)  # 선택 수 상한(정답 sat + unsat 표본)
            cmd = [
                PY,
                script,
                "--benchmark",
                name,
                "--year",
                YEAR,
                "--budget",
                str(E2_BUDGET),
                "--workers",
                "1",
                "--threads",
                str(self.a.threads),
                "--truth",
                tp,
                "--out",
                self.root / f"E2_{name}_attacks.csv",
                "--truth-filter",
                E2_TRUTH_FILTER,
                "--unsat-sample",
                str(E2_UNSAT_SAMPLE),
            ]
            if name in E2_LIMIT:
                cmd += ["--limit", str(E2_LIMIT[name])]
                n = min(n, E2_LIMIT[name])
            self.state.update(current=f"W4 E2 {name}", next="W5 채점")
            write_progress(self.root, self.state)
            st = run_stage(cmd, self.logs / "9f_E2.log", self.cap(n * 3 * E2_BUDGET * 1.5 + 600), self.log, f"W4 E2 {name}", self.a.threads)
            if st["rc"] == 0:
                done.write_text(now() + "\n", encoding="utf-8")
            self.state["notes"].append(f"E2 {name}: 정답 sat {n_sat}, n {n}, rc={'killed' if st['cap_hit'] else st['rc']}, wall {st['wall_s']:.0f} s")

    def scoring(self) -> None:
        summ = ROOT / "results" / "scoring_9f_summary.csv"
        for name in self.benches:
            self.check_stop()
            row = next((r for r in read_summary(self.summary) if r.get("benchmark") == name), None)
            if not row or not int(row.get("n_rows") or 0):
                self.log(f"W5 채점 {name}: 결과 행 없음 → 건너뜀")
                continue
            variant = f"9f_{name}"
            self.state.update(current=f"W5 채점 {name}", next="마무리")
            write_progress(self.root, self.state)
            cmd = [
                PY,
                ROOT / "scripts" / "tools" / "scoring_9f.py",
                "--cat",
                name,
                "--ours",
                self.root / f"{name}_9f.csv",
                "--ours-dir",
                self.root / name,
                "--variant",
                variant,
                "--out-root",
                SCORING_OUT_ROOT,
            ]
            mtime0 = summ.stat().st_mtime_ns if summ.is_file() else None
            st = run_stage(cmd, self.logs / "9f_scoring.log", self.cap(SCORING_CAP_S), self.log, f"W5 채점 {name}", self.a.threads)
            fresh = summ.is_file() and summ.stat().st_mtime_ns != mtime0  # scoring_9f.py는 process_results 실패에도 0으로 끝난다 → 갱신 여부로 판단
            hit = next((r for r in read_summary(summ) if r.get("variant") == variant and r.get("tool") == "nn_verifier"), None) if fresh else None
            if hit:
                row.update(score=hit.get("score", ""), percent=hit.get("percent", ""), rank=hit.get("rank", ""), scoring_variant=variant)
                upsert_summary(self.summary, row)
                self.log(f"W5 채점 {name}: score {hit.get('score')} percent {hit.get('percent')} rank {hit.get('rank')}")
            else:
                self.log(f"W5 채점 {name}: scoring_9f_summary.csv에 nn_verifier/{variant} 행 없음(rc={st['rc']}, 로그 {self.logs / '9f_scoring.log'})")

    # -- 마무리
    def finish(self, status_line: str, commit_msg: str, issue_title: str) -> None:
        write_progress(self.root, self.state)
        if self.a.no_git:
            self.log(f"마무리(--no-git): 00_STATUS·커밋·gh 이슈 생략 — {status_line}")
            return
        try:
            update_status_md(STATUS_MD, status_line)
        except OSError as e:
            self.log(f"00_STATUS 갱신 실패: {e}")
        self.progress_commit(commit_msg, extra=[STATUS_MD])
        try:
            cp = subprocess.run(
                ["gh", "issue", "create", "--title", issue_title, "--assignee", "@me", "--body-file", str(self.root / "PROGRESS.md")],
                cwd=str(ROOT),
                capture_output=True,
                text=True,
                encoding="utf-8",
                timeout=300,
            )
            self.log(f"gh issue create rc={cp.returncode}: {(cp.stdout or cp.stderr).strip()[:300]}")
        except (OSError, subprocess.SubprocessError) as e:
            self.log(f"gh issue create 실패: {type(e).__name__}: {e}")

    def run(self) -> int:
        self.env_report()
        markers = sorted(self.root.glob("STOP_UNSOUND_*"))
        if markers:
            self.log(f"잘못된 인증 표식 {[m.name for m in markers]} 있음 → 시작하지 않음(2). 사람 검토 뒤 표식을 지우고 다시 실행.")
            return 2
        unknown = [b for b in self.benches if b not in BENCHES + SECOND_BENCHES]
        if unknown:
            self.log(f"경고: 목록 밖 벤치마크 {unknown}(그대로 실행)")
        if not self.a.skip_benches:
            for k, name in enumerate(self.benches, 1):
                self.check_stop()
                self.bench(name, k)
        if not self.a.skip_e1:
            self.e1()
        if not self.a.skip_e2:
            self.e2()
        if not self.a.skip_scoring:
            self.scoring()
        self.state.update(status="완료", current="끝", next="사람: EXPERIMENTS #9f (2)(3)·#E1·#E2 (HANDOFF-08-win §7)")
        stamp = now("%Y-%m-%d %H:%M")
        self.finish(f"**9f 체인 완료 {stamp}**", "[9f] 체인 완료", "9f chain DONE")
        self.log(f"=== 9f 체인 끝 {stamp}")
        return 0


def update_status_md(path: Path, line: str) -> None:
    """`# 00_STATUS` 제목 줄 + 빈 줄 바로 뒤에 굵은 체인 표식 한 줄을 넣는다(이미 있으면 그 줄을 바꾼다)."""
    lines = path.read_text(encoding="utf-8").split("\n")
    body = lines[1:]
    while body and body[0].strip() == "":
        body = body[1:]
    if body and STATUS_RE.match(body[0].strip()):
        body = body[1:]
        while body and body[0].strip() == "":
            body = body[1:]
    path.write_text("\n".join([lines[0], "", line, "", *body]), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="9f 무인 측정 체인(HANDOFF-08-win)")
    ap.add_argument("--benches", default=None, help=f"쉼표 부분집합(기본 11개 순서대로: {','.join(BENCHES)})")
    ap.add_argument(
        "--set",
        choices=sorted(BENCH_SETS),
        default="first",
        help=f"벤치마크 집합: first(1차 11개, 기본) | second(2차 체인 A: {','.join(SECOND_BENCHES)}; HANDOFF-08 H8-6). --benches가 있으면 무시",
    )
    ap.add_argument("--limit", type=int, default=None, help="bench_run.py로 전달(드라이런용)")
    ap.add_argument("--only", default=None, help="bench_run.py로 전달(드라이런용)")
    ap.add_argument("--results-root", default=str(DEFAULT_ROOT), help="기본 results/9f(로그는 results/logs); 다른 값이면 로그는 <root>/logs")
    ap.add_argument("--cap-override", type=float, default=None, help="모든 단계의 상한(초)을 이 값으로(강제 종료 경로 시험용)")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--no-git", action="store_true", help="커밋·push·00_STATUS·gh 이슈 모두 생략")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--skip-benches", action="store_true")
    ap.add_argument("--skip-e1", action="store_true")
    ap.add_argument("--skip-e2", action="store_true")
    ap.add_argument("--skip-scoring", action="store_true")
    ap.add_argument(
        "--extra-args",
        default=None,
        help='bench_run.py --extra-args로 그대로 전달(HANDOFF-20 20-3; 따옴표 한 덩어리, 예 "--cex-input strict"). 기본 없음 = 종전',
    )
    ap.add_argument(
        "--bench-version",
        default=None,
        help="명세 버전 폴더(HANDOFF-20 20-0; 예 2.0). 기본 없음 = 종전(1.0). 환경 변수 NN_VERIFIER_BENCH_VERSION으로 두어 bench_run.py·"
        "scoring_9f.py·정답 대조가 모두 같은 버전을 쓴다. --results-root를 1.0 실행과 다른 폴더로 줄 것",
    )
    ap.add_argument(
        "--preset",
        default=None,
        help="bench_run.py --preset으로 전달(HANDOFF-21 21-4; 예 default_vnncomp). 기본 없음 = 종전(벤치마크 이름 → presets.json, 없으면 default)",
    )
    a = ap.parse_args()
    if a.bench_version:
        os.environ["NN_VERIFIER_BENCH_VERSION"] = a.bench_version
    if not Path(a.results_root).is_absolute():
        a.results_root = str(ROOT / a.results_root)
    return Chain(a).run()


if __name__ == "__main__":
    sys.exit(main())
