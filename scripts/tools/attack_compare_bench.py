"""순서 9f E2 실험 코드 — 공격 3종 × 벤치마크 하나(BaB 없이, 인스턴스당 예산 --budget 초). 제품 코드 아님.

attack_compare_acas.py(순서 6c)를 `--benchmark <이름> --year <연도>`로 일반화한 것(HANDOFF-08-win §5). 공격 실행·열·표는 그 스크립트와 같다.
인스턴스의 case(입력 상자)가 여럿이면 case마다 예산을 균등 분배하고 어느 case든 반례면 발견으로 센다. 공격이 만든 점은 "후보"이고
recheck(onnxruntime, 원 모델·원 상자·원 위반 항) 통과만 반례로 센다(개발 규칙 §2 규칙 2).
열(CSV): instance · attack · found · recheck_pass · time_s · restarts · U_best · stop · cases (attack_compare_acas.py와 같음)
    + 맨 끝 truth(정답표 값, 정답표에 없거나 정답표가 없으면 `-`) — 나중에 정답표 없이도 표를 다시 만들 수 있게.
표: 공격 · 반례 발견 수 · recheck 통과 수 · 첫 반례 시간 중앙값 · 정답 sat(이번 실행 인스턴스 중) 대비 비율 · 정답 unsat인데 후보(모두 recheck 실패해야 함)
    + 공격별 정답 sat 발견(recheck 통과) 수 · 어느 공격도 못 찾은 정답 sat 인스턴스.
정답표(기본 results/<benchmark>_truth_<year>.csv, vnncomp_truth.py)가 없으면 경고만 하고 실행한다(정답 관련 열·검사 생략).
**정답 unsat인데 recheck 통과**한 공격이 하나라도 있으면 `!!! RECHECKED COUNTEREXAMPLE ON TRUTH-UNSAT INSTANCE`를 출력하고
종료 코드 3으로 끝낸다(우리 recheck 또는 정답표 중 하나가 틀렸다는 뜻 — 사람이 조사).
인스턴스 선택(기본 = 전부, 옵션을 안 주면 선택은 이전과 같다):
  --truth-filter {sat,unsat,none,conflict,all}(쉼표 목록 가능, 기본 all): 정답표 값이 그 집합에 드는 인스턴스만 남긴다
    (all이 아니면 정답표에 없는 인스턴스는 빠진다). 정답표가 없으면 경고 후 필터를 무시한다.
  --unsat-sample N(기본 0 = 끔): 필터 결과에 정답 unsat 인스턴스 N개를 더한다 — instances.csv 순서의 unsat 목록에서
    random.Random(--seed).sample로 결정적으로 고른다(N개보다 적으면 전부). 목적: "정답 unsat인데 후보는 모두 recheck에서
    거부돼야 한다" 검사를 벤치마크 전체 대신 표본으로 한다. 정답표가 없으면 경고 후 무시.
  순서: --truth-filter → unsat 표본과 합집합 → instances.csv 순서 유지 → --limit. 옵션을 주면 실행 전에 선택 요약
  (전체 수·선택 수·선택 안 정답 값별 수·옵션 값)을 출력한다(stdout만, CSV 열은 위와 같음).
  HANDOFF-08-win E2(chain_9f.py)는 `--truth-filter sat --unsat-sample 20`으로 부른다.
--workers 1(기본)이면 프로세스 풀 없이 순차·같은 프로세스에서 돈다(시간 열 = 단독 값). --workers > 1이면 병렬(시간 열은 병렬 값).
인스턴스 적재·공격 중 예외는 그 행의 stop에 `error:<예외 이름>`으로 남기고 계속한다(found 0).
HANDOFF-15 15-1 T1(옵션, 주지 않으면 위 동작 그대로):
  --cfg 'STE|STEP|INIT'(예 `clip-ibp|adam:0.25,0.99|vertex`; 각 값은 run.py --ste·--attack-step·--attack-init와 같은 문법): 공격 3종 대신
    그 설정의 공격 하나를 **attack-only 모드와 같은 규칙**으로 — softmax logit surrogate(bab.loop.softmax_logit_surrogate), patience 없음
    (ATTACK_ONLY_PATIENCE), 표본 시작점(--samples, 기본 20000) — 돌린다. 열 attack = apgd | adam. CSV 끝에 cfg(정규화 문자열)·
    first_found_s(반례 후보를 찾은 시각 = 그 행 time_s, 못 찾으면 빈 칸) 열을 더한다. 행은 인스턴스마다 바로 덧붙이고(flush),
    --resume이면 기존 --out의 인스턴스를 건너뛴다(없으면 새로 씀).
  --only-from CSV: 그 CSV의 인스턴스만(열 instance, 또는 onnx·vnnlib / ONNX·VNNLIB → instance_stem; 예 results/15/missed17.csv).
    --truth-filter 등 다른 선택과 교집합.
사용:  python scripts/tools/attack_compare_bench.py --benchmark sat_relu [--year 2026] [--budget 10] [--workers 1] [--threads 8]
          [--truth results/<benchmark>_truth_<year>.csv] [--out results/9f/E2_<benchmark>_attacks.csv] [--limit N] [--seed 0]
          [--truth-filter sat[,unsat,none,conflict | all]] [--unsat-sample N]
예(E2):  python scripts/tools/attack_compare_bench.py --benchmark acasxu_2023 --truth-filter sat --unsat-sample 20
"""

from __future__ import annotations

import argparse
import csv
import random
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_verifier.io.vnncomp import benchmark_dir, instance_stem, read_instances  # noqa: E402

ATTACKS = ["fgsm", "pgd", "apgd"]
COLS = ["instance", "attack", "found", "recheck_pass", "time_s", "restarts", "U_best", "stop", "cases", "truth"]
TRUTH_VALUES = ("sat", "unsat", "none", "conflict")


CFG_COLS = ["cfg", "first_found_s"]  # --cfg 모드에서 truth 뒤에 붙는 열(HANDOFF-15 15-1)


def parse_cfg(s: str) -> tuple[str, str, str]:
    """'STE|STEP|INIT' → 정규화한 (ste, step, init). 각 값은 run.py 인자 검사(_ste_arg·_attack_step_arg·ATTACK_INITS)와 같다."""
    from nn_verifier.attack import ATTACK_INITS
    from nn_verifier.run import _attack_step_arg, _ste_arg

    parts = [p.strip() for p in s.split("|")]
    if len(parts) != 3:
        raise SystemExit(f"--cfg: expected 'STE|STEP|INIT', got {s!r}")
    if parts[2] not in ATTACK_INITS:
        raise SystemExit(f"--cfg: INIT must be one of {ATTACK_INITS}, got {parts[2]!r}")
    return _ste_arg(parts[0]), _attack_step_arg(parts[1]), parts[2]


def cfg_str(cfg: tuple[str, str, str]) -> str:
    return "|".join(cfg)


def cfg_slug(cfg: tuple[str, str, str]) -> str:
    """파일 이름용: 'clip-ibp|adam:0.25,0.99|vertex' → 'clip-ibp__adam0p25_0p99__vertex'."""
    return "__".join(p.replace(":", "").replace(",", "_").replace(".", "p") for p in cfg)


def one_cfg(job) -> list[list]:
    """--cfg 모드(HANDOFF-15 15-1): 인스턴스 하나 × 설정 하나 → 행 1개(COLS 순서, truth 앞까지) + first_found_s(마지막 원소)."""
    import torch
    from nn_verifier.attack import make_attack
    from nn_verifier.bab.loop import ATTACK_ONLY_PATIENCE, softmax_logit_surrogate
    from nn_verifier.model.graph import load_graph
    from nn_verifier.model.ste import set_ste
    from nn_verifier.result import recheck
    from nn_verifier.spec.vnnlib import load_cases

    onnx, vnnlib, budget, threads, seed, cfg, samples = job
    ste, step, init = cfg
    name = "apgd" if step == "apgd" else "adam"
    torch.set_num_threads(threads)
    key = instance_stem(onnx, vnnlib)
    t0 = time.perf_counter()
    try:
        g = load_graph(onnx)
        set_ste(g, ste)
        cases = load_cases(vnnlib, g)
        if not cases:
            raise ValueError("no cases")
    except Exception as e:
        return [[key, name, 0, 0, "0.000", 0, "inf", f"error:{type(e).__name__}", 0, ""]]
    found, passed, restarts, U_best, stop, first = False, False, 0, float("inf"), None, ""
    try:
        for p in cases:
            att = make_attack("apgd", seed=seed, samples=samples, step=step, init=init)
            sur = softmax_logit_surrogate(p)
            c, _ = att.run(sur if sur is not None else p, time_s=budget / len(cases), patience=ATTACK_ONLY_PATIENCE)
            restarts += att.last_stats.get("restarts", 0)
            if att.best is not None:
                U_best = min(U_best, att.best.U)
            stop = att.last_stats.get("stop")
            if c is not None:
                found = True
                first = f"{time.perf_counter() - t0:.3f}"
                passed = bool(recheck(p, c.x)[0])
                break
    except Exception as e:
        stop = f"error:{type(e).__name__}"
    return [[key, name, int(found), int(passed), f"{time.perf_counter() - t0:.3f}", restarts, f"{U_best:.6g}", stop, len(cases), first]]


def read_only_from(path: Path) -> set[str]:
    """--only-from CSV → instance_stem 집합(열 instance, 또는 onnx·vnnlib / ONNX·VNNLIB)."""
    with open(path, newline="", encoding="utf-8") as f:
        out = set()
        for r in csv.DictReader(f):
            low = {k.lower(): v for k, v in r.items() if k}
            if low.get("instance"):
                out.add(low["instance"])
            elif low.get("onnx") and low.get("vnnlib"):
                out.add(instance_stem(low["onnx"], low["vnnlib"]))
            else:
                raise SystemExit(f"--only-from {path}: need column 'instance' or 'onnx'+'vnnlib'")
        return out


def one(job) -> list[list]:
    """인스턴스 하나 × 공격 3종 → 행 3개(COLS 순서)."""
    import torch
    from nn_verifier.attack import ATTACKS as A
    from nn_verifier.model.graph import load_graph
    from nn_verifier.result import recheck
    from nn_verifier.spec.vnnlib import load_cases

    onnx, vnnlib, budget, threads, seed = job
    torch.set_num_threads(threads)
    key = instance_stem(onnx, vnnlib)
    try:
        g = load_graph(onnx)
        cases = load_cases(vnnlib, g)
        if not cases:
            raise ValueError("no cases")
    except Exception as e:  # 지원하지 않는 op 등 — 행은 남기고 계속
        return [[key, name, 0, 0, "0.000", 0, "inf", f"error:{type(e).__name__}", 0] for name in ATTACKS]
    out = []
    for name in ATTACKS:
        t0 = time.perf_counter()
        found, passed, restarts, U_best, stop = False, False, 0, float("inf"), None
        try:
            for p in cases:
                att = A[name](seed=seed)
                c, _ = att.run(p, time_s=budget / len(cases))
                restarts += att.last_stats.get("restarts", 0)
                if att.best is not None:
                    U_best = min(U_best, att.best.U)
                stop = att.last_stats.get("stop")
                if c is not None:
                    found = True
                    passed = bool(recheck(p, c.x)[0])
                    break
        except Exception as e:
            stop = f"error:{type(e).__name__}"
        out.append([key, name, int(found), int(passed), f"{time.perf_counter() - t0:.3f}", restarts, f"{U_best:.6g}", stop, len(cases)])
    return out


def read_truth(path: Path) -> dict[str, str] | None:
    if not path.is_file():
        return None
    with open(path, newline="", encoding="utf-8") as f:
        return {r["instance"]: r["truth"] for r in csv.DictReader(f)}


def parse_truth_filter(s: str) -> set[str] | None:
    """`--truth-filter` 값 → 남길 정답 값 집합(None = all, 거르지 않음)."""
    vals = {v.strip() for v in s.split(",") if v.strip()}
    bad = vals - set(TRUTH_VALUES) - {"all"}
    if bad or not vals:
        raise SystemExit(f"--truth-filter: unknown value(s) {sorted(bad) or s!r}; choose from {', '.join(TRUTH_VALUES)}, all")
    return None if "all" in vals else vals


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description="공격 3종 × 벤치마크 하나 비교(E2, HANDOFF-08-win §5)")
    ap.add_argument("--benchmark", required=True, help="VNN-COMP 벤치마크 이름(예: sat_relu, acasxu_2023)")
    ap.add_argument("--year", type=int, default=2026, help="벤치마크 연도(benchmark_dir(name, year); 기본 2026)")
    ap.add_argument("--budget", type=float, default=10.0, help="인스턴스당 공격 하나의 시간 예산(초)")
    ap.add_argument("--workers", type=int, default=1, help="1이면 순차·같은 프로세스(단독 시간), >1이면 프로세스 풀")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--truth", default=None, help="기본 results/<benchmark>_truth_<year>.csv(없으면 경고 후 정답 검사 생략)")
    ap.add_argument("--out", default=None, help="기본 results/9f/E2_<benchmark>_attacks.csv")
    ap.add_argument("--limit", type=int, default=None, help="instances.csv 순서로 앞 N개만")
    ap.add_argument("--seed", type=int, default=0, help="공격 seed이자 --unsat-sample 표본 seed")
    ap.add_argument(
        "--truth-filter", default="all", help="정답 값이 이 집합에 드는 인스턴스만(sat,unsat,none,conflict,all; 쉼표 목록; 기본 all). 정답표 필요"
    )
    ap.add_argument(
        "--unsat-sample", type=int, default=0, help="필터 결과에 정답 unsat N개를 더함(random.Random(--seed).sample, instances.csv 순서; 기본 0 = 끔)"
    )
    ap.add_argument(
        "--cfg", default=None, help="HANDOFF-15 15-1: 'STE|STEP|INIT'(예 clip-ibp|adam:0.25,0.99|vertex) — 그 설정 공격 하나를 attack-only 규칙으로"
    )
    ap.add_argument("--only-from", default=None, help="이 CSV의 인스턴스만(열 instance 또는 onnx·vnnlib; 예 results/15/missed17.csv)")
    ap.add_argument("--resume", action="store_true", help="--cfg 모드: 기존 --out의 인스턴스를 건너뛰고 덧붙임")
    ap.add_argument("--samples", type=int, default=20000, help="--cfg 모드: 표본 시작점 수(기본 20000 = run.py 기본)")
    args = ap.parse_args()
    tfilter = parse_truth_filter(args.truth_filter)
    cfg = parse_cfg(args.cfg) if args.cfg else None
    names = ATTACKS if cfg is None else ["apgd" if cfg[1] == "apgd" else "adam"]
    name = args.benchmark
    bench = benchmark_dir(name, args.year)
    if bench is None or not (bench / "instances.csv").is_file():
        raise SystemExit(f"{name} instances.csv not found (year={args.year}, dir={bench}) — benchmarks/README.md")
    truth_p = Path(args.truth) if args.truth else ROOT / "results" / f"{name}_truth_{args.year}.csv"
    if args.out:
        out = Path(args.out)
    elif cfg is None:
        out = ROOT / "results" / "9f" / f"E2_{name}_attacks.csv"
    else:
        out = ROOT / "results" / "15" / f"T1_{cfg_slug(cfg)}.csv"
    truth = read_truth(truth_p)
    if truth is None:
        print(f"WARNING: truth file not found ({truth_p}) — running without truth; truth-dependent columns/checks skipped")
    inst = read_instances(bench / "instances.csv")
    n_total = len(inst)
    selecting = tfilter is not None or args.unsat_sample > 0
    if selecting and truth is None:
        print("WARNING: --truth-filter/--unsat-sample need the truth file — ignored (all instances selected)")
    elif selecting:
        tv = [truth.get(instance_stem(o, v)) for o, v, _ in inst]
        keep = {i for i, t in enumerate(tv) if tfilter is None or t in tfilter}
        if args.unsat_sample > 0:
            unsat_idx = [i for i, t in enumerate(tv) if t == "unsat"]
            keep |= set(random.Random(args.seed).sample(unsat_idx, min(args.unsat_sample, len(unsat_idx))))
        inst = [inst[i] for i in sorted(keep)]  # instances.csv 순서 유지
    if args.only_from:  # 15-1: 다른 선택과 교집합(instances.csv 순서 유지)
        want = read_only_from(Path(args.only_from))
        inst = [t for t in inst if instance_stem(t[0], t[1]) in want]
        print(f"only-from {args.only_from}: {len(want)} listed, {len(inst)} selected")
    if args.limit is not None:
        inst = inst[: args.limit]
    if selecting and truth is not None:
        by: dict[str, int] = {}
        for o, v, _ in inst:
            t = truth.get(instance_stem(o, v), "-")
            by[t] = by.get(t, 0) + 1
        print(
            f"selection: total {n_total}; selected {len(inst)}; by truth {dict(sorted(by.items()))}; "
            f"options --truth-filter {args.truth_filter} --unsat-sample {args.unsat_sample} --seed {args.seed} --limit {args.limit}"
        )
    if cfg is not None:  # 15-1 T1: 인스턴스마다 덧붙임(resume)
        return run_cfg(args, cfg, names, inst, truth, truth_p, out, bench)
    jobs = [(o, v, args.budget, args.threads, args.seed) for o, v, _ in inst]
    print(f"bench {bench}; truth {truth_p.name if truth is not None else None}; {len(jobs)} instances; out {out}")
    t0 = time.perf_counter()
    rows: list[list] = []
    if args.workers <= 1:  # 순차·같은 프로세스(단독 시간)
        for j in jobs:
            rows.extend(one(j))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            for r in ex.map(one, jobs):
                rows.extend(r)
    wall = time.perf_counter() - t0
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(COLS)
        w.writerows(r + [truth.get(r[0], "-") if truth is not None else "-"] for r in rows)
    return summarize(args, names, rows, inst, truth, out, wall)


def run_cfg(args, cfg, names, inst, truth, truth_p, out, bench) -> int:
    """--cfg 모드 실행: 인스턴스마다 한 행을 바로 덧붙인다(flush). --resume이면 기존 행의 인스턴스를 건너뛰고 요약은 기존 + 새 행으로."""
    done_rows: list[list] = []
    if args.resume and out.is_file() and out.stat().st_size > 0:
        with open(out, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                done_rows.append(
                    [
                        r["instance"],
                        r["attack"],
                        int(r["found"]),
                        int(r["recheck_pass"]),
                        r["time_s"],
                        int(r["restarts"]),
                        r["U_best"],
                        r["stop"],
                        int(r["cases"]),
                    ]
                )
    done = {r[0] for r in done_rows}
    todo = [(o, v) for o, v, _ in inst if instance_stem(o, v) not in done]
    print(
        f"bench {bench}; truth {truth_p.name if truth is not None else None}; cfg {cfg_str(cfg)}; {len(inst)} instances "
        f"(done {len(inst) - len(todo)}, todo {len(todo)}); budget {args.budget}s; out {out}",
        flush=True,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    new_file = not (args.resume and out.is_file() and out.stat().st_size > 0)
    t0 = time.perf_counter()
    rows = list(done_rows)
    with open(out, "w" if new_file else "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(COLS + CFG_COLS)
            f.flush()
        for o, v in todo:
            for r in one_cfg((o, v, args.budget, args.threads, args.seed, cfg, args.samples)):
                first = r.pop()
                rows.append(r)
                w.writerow(r + [truth.get(r[0], "-") if truth is not None else "-", cfg_str(cfg), first])
                f.flush()
                print(f"  {r[0]}: found {r[2]} pass {r[3]} time {r[4]}s restarts {r[5]} U_best {r[6]} stop {r[7]}", flush=True)
    return summarize(args, names, rows, inst, truth, out, time.perf_counter() - t0)


def summarize(args, names, rows, inst, truth, out, wall) -> int:
    """표·정답 대조(종전 main 뒷부분; 공격 목록 = names)."""
    ATTACKS = names  # noqa: N806 — 아래 종전 코드가 쓰는 이름 그대로
    jobs = inst

    keys = [instance_stem(o, v) for o, v, _ in inst]
    sat_keys = [k for k in keys if truth is not None and truth.get(k) == "sat"]
    n_sat = len(sat_keys)  # 이번 실행 인스턴스 중 정답 sat(--limit이면 앞 N개 안에서)
    mode = "sequential" if args.workers <= 1 else f"workers {args.workers}"
    print(f"{len(jobs)} instances × {len(ATTACKS)} attacks, budget {args.budget}s, {mode} × threads {args.threads}, wall {wall:.0f}s")
    print(f"{'attack':6s} {'found':>5s} {'pass':>5s} {'median_t':>9s} {'ratio_vs_sat':>13s} {'found_on_truth_unsat':>21s} {'stops'}")
    for a in ATTACKS:
        rs = [r for r in rows if r[1] == a]
        found = [r for r in rs if r[2]]
        passed = sum(r[3] for r in rs)
        med = float(np.median([float(r[4]) for r in found])) if found else float("nan")
        stops: dict = {}
        for r in rs:
            stops[r[7]] = stops.get(r[7], 0) + 1
        if truth is not None:
            bad = [r[0] for r in found if truth.get(r[0]) == "unsat"]
            ratio = f"{len(found)}/{n_sat}={len(found) / n_sat if n_sat else float('nan'):.2f}"
            print(f"{a:6s} {len(found):5d} {passed:5d} {med:9.3f} {ratio:>13s} {len(bad):21d} {stops}")
            if bad:
                print("   found on truth-unsat instances (must all be recheck-rejected):", bad)
        else:
            print(f"{a:6s} {len(found):5d} {passed:5d} {med:9.3f} {'-':>13s} {'-':>21s} {stops}")
    print(f"wrote {out}")
    if truth is None:
        return 0

    passed_by = {a: {r[0] for r in rows if r[1] == a and r[3]} for a in ATTACKS}
    n_sat_file = sum(1 for v in truth.values() if v == "sat")
    print(f"\ntruth-sat instances in run: {n_sat} (truth file total sat {n_sat_file}); missing from truth: {sum(1 for k in keys if k not in truth)}")
    for a in ATTACKS:
        print(f"   {a:6s} truth-sat found (recheck pass): {sum(1 for k in sat_keys if k in passed_by[a])}/{len(sat_keys)}")
    none = [k for k in sat_keys if not any(k in passed_by[a] for a in ATTACKS)]
    print(f"   truth-sat found by none: {len(none)}" + (f" {none}" if none else ""))
    viol = sorted({r[0] for r in rows if r[3] and truth.get(r[0]) == "unsat"})
    if viol:
        print("\n" + "!" * 78)
        print("!!! RECHECKED COUNTEREXAMPLE ON TRUTH-UNSAT INSTANCE — our recheck or the truth table is wrong; a human must look")
        for k in viol:
            print(f"!!!   {k}: attacks {[r[1] for r in rows if r[0] == k and r[3]]}")
        print("!" * 78)
        return 3
    print("truth-unsat with recheck pass: 0")
    return 0


if __name__ == "__main__":
    sys.exit(main())
