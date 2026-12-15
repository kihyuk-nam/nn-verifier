"""순서 9-α-2a 무인 측정 체인(HANDOFF-09 §0 9-α-2a·§2.5·§4): ACAS 186 × 설정(root 중간 α `--inter-alpha-iters` 5·20 …) 순차 실행
→ 설정마다 정답 대조(acas_compare.py, 2026 정답) → 9e ls 기준선 대비 요약 한 줄(results/acasxu_2023_9a2_summary.csv) → 끝에 표·PROGRESS·커밋·push.
보장하는 것: 설정마다 워커 서브프로세스 + 시간 상한(Σ timeout × 1.2 / workers + 900 s; 넘으면 taskkill /F /T 트리 종료 후 다음 설정)·트리 RSS 피크,
  로그는 덧붙이기(append)만, 같은 명령 재실행 = resume(186행 끝난 설정은 워커를 건너뛰고, 덜 끝난 설정은 acas_run --resume으로 이어 감),
  대조 종료 코드 2(잘못된 인증)이면 표식 파일 <root>/acasxu_2023_9a2_<setting>.WRONG_CERT·경고를 남기고 요약까지 계속(체인 종료 코드 2),
  git 실패는 기록만, docs/00_STATUS.md는 건드리지 않음(사람).
보장하지 않는 것: 검증 결과의 건전성(정답표 대조는 검사이지 증명이 아니다 — 개발 규칙 §2.6) · 시간 수치의 재현성(Windows 단독 4×2 1회 측정).

시작(Git Bash, 저장소 루트 = 주 checkout에서; 벤치마크는 주 checkout의 benchmarks/에만 있다):
  mkdir -p results/logs && nohup env PYTHONPATH=src PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe scripts/tools/chain_9alpha.py >> results/logs/9alpha_chain.stdout.log 2>&1 &
  (PowerShell: powershell -ExecutionPolicy Bypass -File scripts/tools/9alpha_run.ps1 [chain 인자…] — Start-Process로 분리 기동 + 기동 확인)
옵션: --settings ia5,ia20(기본; ia<N>[s] = --inter-alpha-iters N [--inter-alpha-granularity shared]; 표 SETTING_RULES·NAMED_SETTINGS에 추가)
        9-α-2b(F11 자식 조건부 α): ia<N>[s] 뒤에 c<K>m<minL>d<D>를 붙이거나 c<K>m<minL>d<D>만(뿌리 α 0) —
        = --inter-alpha-child-iters K --inter-alpha-child-min-L minL --inter-alpha-child-max-depth D (minL: [-]숫자[.소수]).
        예: ia20c3m-1d8 → --inter-alpha-iters 20 + 자식(3, −1, 8) · c3m-0.3d10 → 자식(3, −0.3, 10)만.
        preflight는 설정 인자 전부(자식 인자 포함)를 acas_run.py --help에서 찾는다.
      --extra-args "…"(모든 설정의 acas_run에 덧붙임) --limit N --workers 4 --threads 2 --cap-override S --results-root results
      --no-git --no-push --dry-run(명령·상한만 출력) --summarize-only(워커 없이 있는 CSV로 대조·요약만)
수동 중지: <root>/9alpha_STOP 파일(다음 설정 전에 멈춤; 지우고 같은 명령으로 재개). 중복 기동 방지: <root>/logs/9alpha_chain.lock(PID).
"""

from __future__ import annotations

import argparse
import csv
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

from chain_9f import Log, _rss, _tree, child_env, kill_tree, now, read_summary  # noqa: E402  (9f 체인 도우미 재사용)
import inter_alpha_table as iat  # noqa: E402  (요약 계산은 한 곳)
from nn_verifier.io.vnncomp import benchmark_dir, read_instances  # noqa: E402  (torch를 불러오지 않는다)

PY = sys.executable
ACAS_RUN = ROOT / "scripts" / "tools" / "acas_run.py"
ACAS_COMPARE = ROOT / "scripts" / "tools" / "acas_compare.py"
TABLE = ROOT / "scripts" / "tools" / "inter_alpha_table.py"
BASE_ARGS = ["--local-search"]  # 현행 프리셋(acasxu_2023, split=auto) + 9e 국소 탐색 = 기준선 9e ls와 같은 바탕(HANDOFF-09 §0)
DEFAULT_SETTINGS = "ia5,ia20"
FALLBACK_N, FALLBACK_T = 186, 116.0  # 벤치마크 폴더가 없을 때(worktree 드라이런) 상한 계산용
CAP_FACTOR, CAP_MARGIN_S = 1.2, 900.0
COMPARE_CAP_S = 1800.0
TABLE_CAP_S = 900.0
PROGRESS_EVERY_S = 300.0
POLL_S = 5.0
CPU_NAME = "i7-10700"

SUMMARY_FIELDS = [
    "setting",
    "inter_alpha_iters",
    "granularity",
    "n_rows",
    "unsat",
    "sat",
    "timeout",
    "unknown",
    "error",
    "agree_truth",
    "wrong_cert",
    "lost_vs_9e",
    "gained_vs_9e",
    "wall_s",
    "cap_s",
    "rss_peak_GB",
    "L_root_median_delta_vs_9e",
    "L_root_improved",
    "L_root_worse",
    "L_root_equal",
    "L_root_n",
    "inter_time_median_s",
    "commit",
    "device",
    "load",
    # 추가 열(기록·재현용)
    "status",
    "expected",
    "cap_hit",
    "rc",
    "compare",
    "wrong_cert_raw",
    "ours_sat_truth_unsat",
    "agree_source",
    "other",
    "inter_alpha_time_median_s",
    "n_json",
    "config_inter_alpha_iters",
    "args",
    "extra_args",
    "csv",
    "results_dir",
    "compare_csv",
    "start",
    "end",
    "runs",
    "lost_list",
    "gained_list",
]


# ---------------------------------------------------------------- 설정 표(9-α-2b 자식 α 문법 포함)


@dataclass
class Setting:
    name: str
    args: list[str]
    inter_alpha_iters: int | None = None
    granularity: str = "target"
    extra: list[str] = field(default_factory=list)

    def flags(self) -> list[str]:
        return [a for a in self.args + self.extra if a.startswith("--")]


def _ia(m: re.Match) -> Setting:
    """ia<N>[s][c<K>m<minL>d<D>] 또는 c<K>m<minL>d<D>(9-α-2b: 뿌리 α 0, inter_alpha_iters 열 = 0)."""
    has_root = m["iters"] is not None
    n, shared = (int(m["iters"]) if has_root else 0), bool(m["shared"])
    args = (["--inter-alpha-iters", str(n)] + (["--inter-alpha-granularity", "shared"] if shared else [])) if has_root else []
    if m["k"] is not None:  # 9-α-2b F11 자식 조건부 α
        args += [
            "--inter-alpha-child-iters",
            str(int(m["k"])),
            "--inter-alpha-child-min-L",
            m["minL"],
            "--inter-alpha-child-max-depth",
            str(int(m["D"])),
        ]
    return Setting(m.string, args, n, "shared" if shared else "target")


# (정규식, 만들기) — 첫 일치가 이긴다. 뿌리(ia…)·자식(c…) 중 적어도 하나는 있어야 한다(lookahead).
SETTING_RULES: list[tuple[re.Pattern, callable]] = [
    (
        re.compile(
            r"^(?=ia|c)(?:ia(?P<iters>\d+)(?P<shared>s?))?"
            r"(?:c(?P<k>\d+)m(?P<minL>-?\d+(?:\.\d+)?)d(?P<D>\d+))?$"
        ),
        _ia,
    ),
]
# 이름을 직접 정하는 설정: {"이름": (inter_alpha_iters, granularity, [acas_run 인자…])}
NAMED_SETTINGS: dict[str, tuple[int | None, str, list[str]]] = {}


def parse_setting(name: str, extra: list[str]) -> Setting:
    if name in NAMED_SETTINGS:
        it, gr, args = NAMED_SETTINGS[name]
        s = Setting(name, list(args), it, gr)
    else:
        for rx, make in SETTING_RULES:
            m = rx.match(name)
            if m:
                s = make(m)
                break
        else:
            raise SystemExit(f"--settings: {name!r} — 알 수 없는 설정(ia<N>[s][c<K>m<minL>d<D>] · c<K>m<minL>d<D> 또는 NAMED_SETTINGS)")
    s.extra = list(extra)
    return s


# ---------------------------------------------------------------- 도우미


def short_head() -> str:
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), capture_output=True, text=True, timeout=60).stdout.strip()
        d = subprocess.run(
            ["git", "status", "--porcelain", "src", "scripts"], cwd=str(ROOT), capture_output=True, text=True, timeout=60
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return "unknown"
    return (h or "unknown") + ("+dirty" if d else "")


def load_str() -> str:
    """부하: os.getloadavg(POSIX) 또는 psutil cpu %(Windows) + 다른 python 프로세스 수(9e의 숨은 부하 교훈)."""
    if hasattr(os, "getloadavg"):
        la = "loadavg " + " ".join(f"{x:.2f}" for x in os.getloadavg())
    else:
        la = f"cpu {psutil.cpu_percent(interval=2.0):.0f}%"
    me = {os.getpid(), *(p.pid for p in psutil.Process().parents())}
    others = []
    for p in psutil.process_iter(["pid", "name"]):
        try:
            if (p.info["name"] or "").lower().startswith("python") and p.info["pid"] not in me:
                others.append(p.info["pid"])
        except psutil.Error:
            pass
    return f"{la}; 다른 python {len(others)}개" + (f" (PID {','.join(map(str, others[:8]))})" if others else "")


def git(args: list[str], log) -> bool:
    try:
        cp = subprocess.run(["git", *args], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", timeout=300)
    except (OSError, subprocess.SubprocessError) as e:
        log(f"git {' '.join(args[:3])} … 실패: {type(e).__name__}: {e}")
        return False
    if cp.returncode != 0:
        log(f"git {' '.join(args[:3])} … 실패 rc={cp.returncode}: {(cp.stderr or cp.stdout).strip()[:400]}")
        return False
    return True


def rel(p: Path) -> str:
    try:
        return Path(p).resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return str(p)


def csv_keys(p: Path) -> int:
    return len(iat.load_run(p))


def instances(limit: int | None) -> tuple[int, float, str]:
    """(인스턴스 수, timeout 합, 출처). 벤치마크 폴더가 없으면 186 × 116 s로 대신(드라이런)."""
    bdir = benchmark_dir("acasxu_2023")
    if bdir is not None and (bdir / "instances.csv").is_file():
        inst = read_instances(bdir / "instances.csv")
        if limit is not None:
            inst = inst[:limit]
        return len(inst), float(sum(t for _, _, t in inst)), rel(bdir / "instances.csv")
    n = FALLBACK_N if limit is None else min(limit, FALLBACK_N)
    return n, n * FALLBACK_T, f"대체값 {n} × {FALLBACK_T:.0f} s(benchmarks/ 없음 — 주 checkout에서 실행해야 함)"


def run_stage(cmd: list, log_path: Path, cap_s: float, log: Log, label: str, threads: int, progress=None) -> dict:
    """chain_9f.run_stage + 기동 확인(10 s 뒤 트리 PID) + PROGRESS_EVERY_S마다 progress() 줄. → {rc(None=강제 종료), cap_hit, wall_s, peak_GB}."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log(f"{label}: 시작(상한 {cap_s:.0f} s) — {' '.join(str(c) for c in cmd)}")
    t0 = time.perf_counter()
    peak, known, checked, last_prog = 0, [], False, t0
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
            if not checked and elapsed >= 10:
                checked = True
                alive = proc.poll() is None
                log(
                    f"{label}: 기동 확인 — PID {proc.pid} {'실행 중' if alive else f'이미 끝남 rc={proc.returncode}'}, 트리 프로세스 "
                    f"{len(_tree(ps)) if (ps and alive) else 0}개"
                )
            if progress is not None and time.perf_counter() - last_prog >= PROGRESS_EVERY_S:
                last_prog = time.perf_counter()
                log(f"{label}: 진행 {elapsed / 60:.0f} min — {progress()} · 트리 RSS {_rss(_tree(ps)) / 2**30 if ps else 0:.2f} GB")
            if elapsed > cap_s:
                cap_hit = True
                break
            try:
                rc = proc.wait(timeout=min(1.0 if elapsed < 60 else POLL_S, max(0.1, cap_s - elapsed)))
                break
            except subprocess.TimeoutExpired:
                continue
        if cap_hit:
            kill_tree(proc, known)
            msg = f"CAP EXCEEDED: {label} — {cap_s:.0f} s 초과, 프로세스 트리 강제 종료(taskkill /F /T /PID {proc.pid})"
            lf.write(f"[{now()}] {msg}\n")
            log(msg)
        wall = time.perf_counter() - t0
        lf.write(f"===== [{now()}] {label} end rc={'killed' if cap_hit else rc} wall_s={wall:.1f} peak_rss_GB={peak / 2**30:.2f}\n")
    log(f"{label}: 끝 rc={'killed' if cap_hit else rc} wall {wall:.1f} s, 트리 RSS 피크 {peak / 2**30:.2f} GB")
    return {"rc": None if cap_hit else rc, "cap_hit": cap_hit, "wall_s": wall, "peak_GB": peak / 2**30}


BANNER = "\n".join(["!" * 100] + ["!!! WRONG CERTIFICATION — {name} — 사람 검토 필요: {cmp} (표식 {marker})"] * 3 + ["!" * 100])


# ---------------------------------------------------------------- 체인


class Chain:
    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.root = Path(a.results_root).resolve()
        self.logs = self.root / "logs"
        self.extra = shlex.split(a.extra_args) if a.extra_args else []
        self.settings = [parse_setting(s.strip(), self.extra) for s in a.settings.split(",") if s.strip()]
        self.summary = self.root / "acasxu_2023_9a2_summary.csv"
        self.progress_md = self.root / "9alpha_PROGRESS.md"
        self.baseline, self.baseline_dir, self.truth = (Path(iat.resolve(a.baseline)), Path(iat.resolve(a.baseline_dir)), Path(iat.resolve(a.truth)))
        self.commit = short_head()
        self.device = f"Windows 단독 {a.workers}×{a.threads} ({CPU_NAME})"
        self.n, self.tsum, self.src = instances(a.limit)
        self.cap_s = float(a.cap_override) if a.cap_override else self.tsum * CAP_FACTOR / max(1, a.workers) + CAP_MARGIN_S
        self.notes: list[str] = []
        self.wrong: list[str] = []
        if a.dry_run:
            self.log = print
        else:
            self.root.mkdir(parents=True, exist_ok=True)
            self.logs.mkdir(parents=True, exist_ok=True)
            self.log = Log(self.logs / "9alpha_chain.log")

    def paths(self, s: Setting) -> tuple[Path, Path, Path, Path]:
        b = f"acasxu_2023_9a2_{s.name}"
        return self.root / f"{b}.csv", self.root / b, self.root / f"{b}_compare.csv", self.root / f"{b}.WRONG_CERT"

    def worker_cmd(self, s: Setting) -> list:
        out, rdir, _, _ = self.paths(s)
        cmd = [
            PY,
            ACAS_RUN,
            "--workers",
            str(self.a.workers),
            "--threads",
            str(self.a.threads),
            "--resume",
            *BASE_ARGS,
            *s.args,
            *s.extra,
            "--out",
            out,
            "--results-dir",
            rdir,
        ]
        if self.a.limit is not None:
            cmd += ["--limit", str(self.a.limit)]
        return cmd

    def compare_cmd(self, s: Setting) -> list:
        out, rdir, cmp, _ = self.paths(s)
        return [PY, ACAS_COMPARE, "--ours", out, "--results-dir", rdir, "--truth", self.truth, "--out", cmp]

    # -- 기동 전 검사
    def lock(self) -> bool:
        lp = self.logs / "9alpha_chain.lock"
        if lp.is_file():
            try:
                pid = int(lp.read_text(encoding="utf-8").split()[0])
                p = psutil.Process(pid)
                if p.is_running() and "chain_9alpha" in " ".join(p.cmdline()):
                    self.log(f"!!! 이미 도는 체인 PID {pid}({lp}) — 중복 기동 거부(O1 (2): 먼저 그 체인을 끊는다)")
                    return False
            except (ValueError, IndexError, psutil.Error, OSError):
                pass
            self.log(f"오래된 잠금 파일 {lp} — 그 PID는 체인이 아님/없음, 덮어씀")
        lp.write_text(f"{os.getpid()} {now()}\n", encoding="utf-8")
        self._lock = lp
        return True

    def unlock(self) -> None:
        lp = getattr(self, "_lock", None)
        if lp is not None:
            lp.unlink(missing_ok=True)

    def preflight(self) -> set[str]:
        """acas_run.py --help에 설정의 인자가 있는지(다른 세션의 run.py·probe_opts.py 변경이 들어왔는지). → 없는 인자 집합."""
        want = {f for s in self.settings for f in s.flags()}
        try:
            cp = subprocess.run(
                [PY, ACAS_RUN, "--help"], cwd=str(ROOT), capture_output=True, text=True, encoding="utf-8", timeout=300, env=child_env(self.a.threads)
            )
            text = cp.stdout + cp.stderr
        except (OSError, subprocess.SubprocessError) as e:
            self.log(f"preflight: acas_run.py --help 실패 {type(e).__name__}: {e}")
            return want
        missing = {f for f in want if not re.search(re.escape(f) + r"(?![\w-])", text)}
        self.log(f"preflight: acas_run.py --help rc={cp.returncode} — 필요한 인자 {sorted(want)}, 없는 인자 {sorted(missing) or '없음'}")
        return missing

    # -- 설정 하나
    def setting(self, s: Setting, k: int, missing: set[str]) -> None:
        out, rdir, cmp, marker = self.paths(s)
        wlog = self.logs / f"9alpha_{s.name}.log"
        prev = next((r for r in read_summary(self.summary) if r.get("setting") == s.name), None)
        row = dict(prev or {})
        row.update(
            setting=s.name,
            inter_alpha_iters=s.inter_alpha_iters,
            granularity=s.granularity,
            device=self.device,
            cap_s=f"{self.cap_s:.0f}",
            expected=self.n,
            args=" ".join(BASE_ARGS + s.args),
            extra_args=" ".join(s.extra),
            csv=rel(out),
            results_dir=rel(rdir),
            compare_csv=rel(cmp),
        )
        done = csv_keys(out)
        self.log(f"--- 설정 {s.name} ({k}/{len(self.settings)}): 인자 {' '.join(s.args + s.extra)} · 완료 {done}/{self.n} · 상한 {self.cap_s:.0f} s")
        if self.a.dry_run:
            print("  워커:", " ".join(str(c) for c in self.worker_cmd(s)))
            print("  대조:", " ".join(str(c) for c in self.compare_cmd(s)))
            if s.flags() and set(s.flags()) & missing:
                print(f"  (주의) acas_run.py에 없는 인자 {sorted(set(s.flags()) & missing)} — 실제 실행이면 이 설정은 건너뜀")
            return
        if done >= self.n:
            if prev and str(prev.get("n_rows")) == str(self.n) and str(prev.get("compare", "")).startswith(("ok", "WRONG")) and cmp.is_file():
                self.log(f"{s.name}: 이미 완료({done}/{self.n}) — 요약·대조도 있음, 건너뜀")
                return
            self.log(f"{s.name}: 이미 완료({done}/{self.n}) — 워커 건너뜀, 대조·요약만")
        elif self.a.summarize_only:
            if done == 0:
                self.log(f"{s.name}: --summarize-only인데 CSV 없음/빈 CSV {rel(out)} → 건너뜀")
                return
            self.log(f"{s.name}: --summarize-only — 워커 없이 있는 {done}행으로 대조·요약")
        elif set(s.flags()) & missing:
            bad = sorted(set(s.flags()) & missing)
            self.log(f"!!! {s.name}: acas_run.py에 인자 {bad} 없음 → 워커 건너뜀(run.py·probe_opts.py 변경 병합 뒤 같은 명령으로 재실행)")
            row.update(status=f"skipped(flag_missing {' '.join(bad)})", commit=self.commit, n_rows=done)
            self.notes.append(f"{s.name}: 인자 {bad} 없음 — 건너뜀")
            self._upsert(row)
            return
        else:
            row["load"] = load_str()
            self.log(f"{s.name}: 부하 {row['load']}")
            row["start"] = now()
            st = run_stage(
                self.worker_cmd(s), wlog, self.cap_s, self.log, f"{s.name} 실행", self.a.threads, progress=lambda: f"CSV {csv_keys(out)}/{self.n}행"
            )
            prev_wall = iat.fnum((prev or {}).get("wall_s")) if done > 0 else None  # resume: 앞 실행 wall에 더한다
            row.update(
                end=now(),
                wall_s=f"{st['wall_s'] + (prev_wall or 0):.1f}",
                cap_hit=int(st["cap_hit"]),
                rss_peak_GB=f"{max(st['peak_GB'], iat.fnum((prev or {}).get('rss_peak_GB')) or 0):.2f}",
                rc="killed" if st["cap_hit"] else st["rc"],
                commit=self.commit,
                runs=int((prev or {}).get("runs") or 0) + 1,
            )
            if st["rc"] not in (0, None):
                self.log(f"!!! {s.name}: acas_run 종료 코드 {st['rc']}(로그 {rel(wlog)}) — 기록된 행으로 계속")
        n_rows = csv_keys(out)
        row["status"] = "complete" if n_rows >= self.n else ("cap_hit" if str(row.get("cap_hit")) == "1" else f"partial({n_rows}/{self.n})")
        for key, val in (("commit", self.commit), ("cap_hit", 0)):
            if row.get(key) in (None, ""):
                row[key] = val

        # 정답 대조(acas_compare: 잘못된 인증이면 CSV를 쓴 뒤 종료 코드 2)
        if n_rows == 0:
            row["compare"] = "skipped(no_rows)"
        else:
            cmp.unlink(missing_ok=True)  # 이번 대조가 쓴 CSV만 읽는다
            st = run_stage(self.compare_cmd(s), wlog, COMPARE_CAP_S, self.log, f"{s.name} 정답 대조", self.a.threads)
            if st["rc"] == 2 and cmp.is_file():
                row["compare"] = "WRONG_CERT"
                marker.write_text(f"{now()} WRONG CERTIFICATION in {s.name}; see {rel(cmp)} and {rel(wlog)}\n", encoding="utf-8")
                self.log(BANNER.format(name=s.name, cmp=rel(cmp), marker=rel(marker)))
                self.wrong.append(s.name)
            elif st["rc"] == 2:
                row["compare"] = "error(rc=2, CSV 없음 — 인자 오류?)"
                self.log(f"!!! {s.name}: 대조 종료 코드 2인데 CSV 없음 — 인자 오류로 보고 계속(로그 {rel(wlog)})")
            else:
                row["compare"] = "ok" if st["rc"] == 0 else ("error(killed)" if st["rc"] is None else f"error(rc={st['rc']})")
        # 9e ls 기준선 대비 요약(inter_alpha_table.analyze — 표와 같은 계산)
        try:
            r = iat.analyze(
                out,
                rdir if rdir.is_dir() else None,
                self.baseline,
                self.baseline_dir if self.baseline_dir.is_dir() else None,
                self.truth,
                cmp if cmp.is_file() else None,
            )
            row.update(r)
        except Exception as e:  # noqa: BLE001 — 요약 실패가 체인을 멈추지 않게
            self.log(f"!!! {s.name}: 요약 계산 실패 {type(e).__name__}: {e}")
        if not self.baseline_dir.is_dir():
            self.notes.append(f"기준 result.json 폴더 {rel(self.baseline_dir)} 없음 — ΔL_root 비어 있음")
        self._upsert(row)
        self.log(
            f"{s.name}: 요약 — 행 {row.get('n_rows')}/{self.n} · unsat {row.get('unsat')} · sat {row.get('sat')} · timeout {row.get('timeout')} "
            f"· 일치 {row.get('agree_truth')} · 잘못된 인증 {row.get('wrong_cert')}(원시 {row.get('wrong_cert_raw')}) · 잃은 {row.get('lost_vs_9e')} "
            f"· 얻은 {row.get('gained_vs_9e')} · ΔL_root 중앙 {row.get('L_root_median_delta_vs_9e')} "
            f"({row.get('L_root_improved')}↑/{row.get('L_root_worse')}↓/{row.get('L_root_equal')}=) · CONFIG inter_alpha_iters "
            f"{row.get('config_inter_alpha_iters')} · wall {row.get('wall_s') or '—'} s"
        )
        cfg = str(row.get("config_inter_alpha_iters", ""))
        ok_cfg = {f"{s.inter_alpha_iters}x{n_rows}"} | ({f"missingx{n_rows}"} if s.inter_alpha_iters == 0 else set())  # 자식만: 키 없음
        if s.inter_alpha_iters is not None and n_rows and cfg not in ok_cfg:
            self.log(f"(주의) {s.name}: CSV CONFIG의 inter_alpha_iters가 기대({s.inter_alpha_iters})와 다름: {cfg}")
            self.notes.append(f"{s.name}: CONFIG inter_alpha_iters {cfg} (기대 {s.inter_alpha_iters})")

    def _upsert(self, row: dict) -> None:
        rows = [r for r in read_summary(self.summary) if r.get("setting") != row["setting"]] + [row]
        order = {s.name: i for i, s in enumerate(self.settings)}
        rows.sort(key=lambda r: order.get(r.get("setting"), len(order)))
        keys = list(dict.fromkeys(list(SUMMARY_FIELDS) + [k for r in rows for k in r]))
        tmp = self.summary.with_name(self.summary.name + ".tmp")
        with open(tmp, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys, extrasaction="ignore")
            w.writeheader()
            for r in rows:
                w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})
        try:
            os.replace(tmp, self.summary)
        except OSError:  # 다른 프로그램이 열어 둔 경우(Windows) — 복사로 후퇴
            shutil.copyfile(tmp, self.summary)
            tmp.unlink(missing_ok=True)

    # -- 끝
    def write_progress(self, status: str) -> None:
        rows = read_summary(self.summary)
        L = [
            "# 9-α-2a 체인 진행(HANDOFF-09, ACAS root 중간 α)",
            "",
            f"- 상태: **{status}** · 갱신 {now('%Y-%m-%d %H:%M')} · 커밋 `{self.commit}` · 장치 {self.device}",
            f"- 설정: {', '.join(s.name for s in self.settings)} · 상한/설정 {self.cap_s:,.0f} s(Σ timeout {self.tsum:,.0f} s × {CAP_FACTOR} / "
            f"{self.a.workers} + {CAP_MARGIN_S:.0f}) · 인스턴스 {self.n}({self.src})",
            f"- 기준: {rel(self.baseline)}(9e ls: unsat 83·sat 45·일치 128·wall 1,939.8 s, #9e)",
            "",
        ]
        for r in rows:
            L.append(
                f"- **{r.get('setting')}**(iters {r.get('inter_alpha_iters')}, {r.get('granularity')}): {r.get('status', '')} · "
                f"행 {r.get('n_rows')}/{r.get('expected')} · wall {r.get('wall_s') or '—'} s(상한 {r.get('cap_s')}, 상한 초과 {r.get('cap_hit') or 0}) · "
                f"unsat/sat/timeout {r.get('unsat')}/{r.get('sat')}/{r.get('timeout')} · 일치 {r.get('agree_truth')} · "
                f"잘못된 인증 {r.get('wrong_cert')} · 잃은/얻은 {r.get('lost_vs_9e')}/{r.get('gained_vs_9e')} · "
                f"ΔL_root 중앙 {r.get('L_root_median_delta_vs_9e') or '—'} · RSS 피크 {r.get('rss_peak_GB') or '—'} GB · 대조 {r.get('compare')}"
            )
        if self.wrong:
            L += ["", f"- !!! **잘못된 인증**: {', '.join(self.wrong)} — 표식 파일 `acasxu_2023_9a2_<설정>.WRONG_CERT`, 채택 불가·사람 검토"]
        for n in self.notes:
            L.append(f"- 참고: {n}")
        L += [
            "",
            "다음 행동:",
            "- 표: `python scripts/tools/inter_alpha_table.py` → `results/acasxu_2023_9a2_table.md`(체인이 끝에 한 번 만듦)",
            "- 채택 판정(HANDOFF-09 §2.5): 판정 ≥ 128 · 잃은 0 · 잘못된 인증 0 · wall 증가 ≤ 20 % → EXPERIMENTS #9-α-2a·00_STATUS(사람)",
            "- 그다음 9-α-2b(자식 조건부 α) 체인: 설정 표 SETTING_RULES에 자식 설정 추가 후 같은 체인",
        ]
        self.progress_md.write_text("\n".join(L) + "\n", encoding="utf-8")

    def table(self) -> Path | None:
        out = self.root / "acasxu_2023_9a2_table.md"
        cmd = [
            PY,
            TABLE,
            "--summary",
            self.summary,
            "--baseline",
            self.baseline,
            "--baseline-dir",
            self.baseline_dir,
            "--truth",
            self.truth,
            "--out",
            out,
        ]
        st = run_stage(cmd, self.logs / "9alpha_table.log", TABLE_CAP_S, self.log, "표(inter_alpha_table)", self.a.threads)
        return out if st["rc"] == 0 and out.is_file() else None

    def git_commit(self, extra: list[Path]) -> None:
        if self.a.no_git:
            self.log("git: --no-git — 커밋·push 생략")
            return
        paths = sorted(
            {*self.root.glob("acasxu_2023_9a2_*.csv"), self.summary, self.progress_md, *self.root.glob("acasxu_2023_9a2_*.WRONG_CERT"), *extra}
        )
        paths = [rel(p) for p in paths if Path(p).is_file()]
        if not paths:
            self.log("git: 올릴 파일 없음")
            return
        names = ",".join(s.name for s in self.settings)
        msg = f"[순서 9-α-2a] ACAS 체인 결과 {names}" + (f" — 잘못된 인증 {','.join(self.wrong)}" if self.wrong else "")
        if git(["add", "-f", "--", *paths], self.log) and git(["commit", "-m", msg, "--", *paths], self.log):
            self.log(f"git: 커밋 — {msg} ({len(paths)} 파일)")
        if not self.a.no_push:
            if git(["push", "origin", "HEAD"], self.log):
                self.log("git: push origin HEAD 완료")

    def run(self) -> int:
        a = self.a
        head = (
            f"=== 9-α-2a 체인 시작 commit={self.commit} load=[{load_str()}] settings={','.join(s.name for s in self.settings)} "
            f"pid={os.getpid()} python={platform.python_version()} cpu_count={os.cpu_count()} workers×threads={a.workers}×{a.threads} "
            f"limit={a.limit} 인스턴스={self.n} Σtimeout={self.tsum:.0f} s 상한/설정={self.cap_s:.0f} s"
            f"{' (override)' if a.cap_override else f' (= {self.tsum:.0f} × {CAP_FACTOR} / {a.workers} + {CAP_MARGIN_S:.0f})'} "
            f"root={self.root} extra_args={self.extra} git={'off' if a.no_git else 'on'} push={'off' if a.no_git or a.no_push else 'on'}"
            f"{' DRY-RUN' if a.dry_run else ''}{' SUMMARIZE-ONLY' if a.summarize_only else ''}"
        )
        self.log(head)
        self.log(f"인스턴스 출처: {self.src}")
        if a.dry_run:
            for s in self.settings:  # 설정 → acas_run 인자(9-α-2b 문법 확인용)
                print(f"  설정 {s.name} → {' '.join(s.args) or '(없음)'}")
            missing = self.preflight()
            for k, s in enumerate(self.settings, 1):
                self.setting(s, k, missing)
            print(f"  표: {' '.join(str(c) for c in [PY, TABLE, '--summary', self.summary, '--out', self.root / 'acasxu_2023_9a2_table.md'])}")
            print(
                f"  git: {'생략(--no-git)' if a.no_git else 'git add -f -- <root>/acasxu_2023_9a2_*.csv summary PROGRESS table [WRONG_CERT] && git commit && ' + ('(push 생략)' if a.no_push else 'git push origin HEAD')}"
            )
            per = iat.BASELINE_WALL_S * self.n / FALLBACK_N
            print(
                f"  예상 wall ≈ 설정 {len(self.settings)} × ≈ {per:,.0f} s(9e ls 1,939.8 s × {self.n}/{FALLBACK_N}, 중간 α 비용 미포함) "
                f"≈ {len(self.settings) * per / 3600:.1f} h; "
                f"최악 = 상한 {len(self.settings)} × {self.cap_s:,.0f} s ≈ {len(self.settings) * self.cap_s / 3600:.1f} h"
            )
            return 0
        if not self.lock():
            return 3
        try:
            missing = set() if a.summarize_only else self.preflight()
            for k, s in enumerate(self.settings, 1):
                if (self.root / "9alpha_STOP").exists():
                    self.log(f"수동 중지: {self.root / '9alpha_STOP'} 있음 → 남은 설정 건너뜀(지우고 같은 명령으로 재개)")
                    self.notes.append("수동 중지(9alpha_STOP)")
                    break
                self.setting(s, k, missing)
                self.write_progress("실행 중")
            status = ("완료 — !!! 잘못된 인증 " + ",".join(self.wrong)) if self.wrong else "완료"
            self.write_progress(status)
            tbl = self.table()
            self.git_commit([tbl] if tbl else [])
            self.log(f"=== 9-α-2a 체인 끝 {now()} 상태 {status}")
        finally:
            self.unlock()
        return 2 if self.wrong else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="9-α-2a ACAS root 중간 α 측정 체인(HANDOFF-09)")
    ap.add_argument(
        "--settings",
        default=DEFAULT_SETTINGS,
        help="쉼표 목록: ia<N>[s][c<K>m<minL>d<D>] · c<K>m<minL>d<D> (N = --inter-alpha-iters, s = 입도 shared, "
        "c/m/d = 자식 α iters·min_L·max_depth(9-α-2b)) 또는 NAMED_SETTINGS",
    )
    ap.add_argument("--extra-args", default="", help="모든 설정의 acas_run.py에 덧붙일 인자(따옴표 한 덩어리; 요약 extra_args 열에 기록)")
    ap.add_argument("--limit", type=int, default=None, help="acas_run.py --limit(드라이런·스모크용)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--cap-override", type=float, default=None, help="설정당 워커 상한(초) 덮어쓰기")
    ap.add_argument("--results-root", default="results", help="CSV·결과 폴더·요약·PROGRESS의 부모(로그는 <root>/logs)")
    ap.add_argument("--baseline", default=str(iat.DEFAULT_BASELINE))
    ap.add_argument("--baseline-dir", default=str(iat.DEFAULT_BASELINE_DIR))
    ap.add_argument("--truth", default=str(iat.DEFAULT_TRUTH))
    ap.add_argument("--no-git", action="store_true")
    ap.add_argument("--no-push", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="명령·상한만 출력(파일·로그를 쓰지 않음)")
    ap.add_argument("--summarize-only", action="store_true", help="워커를 돌리지 않고 있는 CSV로 대조·요약·표만")
    a = ap.parse_args(argv)
    if not Path(a.results_root).is_absolute():
        a.results_root = str(ROOT / a.results_root)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass
    return Chain(a).run()


if __name__ == "__main__":
    sys.exit(main())
