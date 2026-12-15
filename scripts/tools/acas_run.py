"""순서 6c 실험 코드 — acasxu_2023 186개를 run_benchmark로 실행(병렬 4 프로세스 × torch 2스레드, H3-6). 제품 코드 아님.

opts = presets_to_opts("acasxu_2023")(6b에서 정한 inter 기본값 포함), 인스턴스별 timeout = instances.csv. result.json·out.txt는
results/acasxu_2023/(gitignore), CSV는 results/acasxu_2023.csv(각 행 CONFIG 열에 workers·threads·옵션 기록).
사용:  python scripts/tools/acas_run.py [--workers 4] [--threads 2] [--limit N] [--out results/acasxu_2023.csv] [--results-dir DIR] [--resume] [--split auto] [--child-attack-s S]
                                         [--year 2024] [--alpha-iters 20]   # 순서 8g(연도, 생략 = 2026)·8h(뿌리 α 반복, 생략 = 프리셋)
순서 9b(HANDOFF-07 §4) — 이전 실행 CSV에서 고른 인스턴스만 + 열린 조각 기록:
        python scripts/tools/acas_run.py --only-from results/acasxu_2023_8b2.csv --only-status timeout --only-vnnlib prop_1 \\
            --dump-open 1000 --year 2024 --out results/acasxu_prop1_9b.csv     # 결과 폴더 results/acasxu_prop1_9b/
    (8b′ result.json의 problem.onnx는 _vnncomp2024 폴더 — 같은 인스턴스 파일로 재려면 --year 2024; 집계는 open_domains_table.py)
순서 9d·9e(HANDOFF-07 §6.3·§7.3) — 잎 판정·후보 확장·국소 탐색(probe_opts.py; 생략 = 현행, 준 것만 opts·CONFIG에):
        --leaf none|z3|milp --leaf-max N --leaf-time S --backend highs|scip|gurobi --cand-extra rows,upper --local-search
        --local-search-frac F   ·   --only-names 1_3:prop_2,1_5:prop_2(짧은 꼴 = ACASXU_run2a_<n>_batch_2000__<prop>; --only-from과 함께면 교집합)
    집계: leaf_stats_table.py --results-dir results/<out stem> [--kind leaf|cand|local]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

from probe_opts import add_search_args, search_opts  # noqa: E402
from nn_verifier.io.vnncomp import benchmark_dir, instance_stem, presets_to_opts, run_benchmark  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--out", default=str(ROOT / "results" / "acasxu_2023.csv"))
    ap.add_argument("--resume", action="store_true", help="out CSV에 이미 있는 인스턴스는 건너뛰고 이어 쓴다(H4-8)")
    ap.add_argument("--results-dir", default=None, help="인스턴스별 json·out.txt 폴더(기본 results/<out stem>/, H4-8: 기존 폴더 덮어쓰기 금지)")
    ap.add_argument(
        "--split", choices=["activation", "input", "auto"], default=None, help="분할 규칙 덮어쓰기(순서 8b, HANDOFF-05 §2.2; 생략 = 프리셋 값)"
    )
    ap.add_argument("--child-attack-s", type=float, default=None, help="하위 조각 공격 상한 덮어쓰기(진단용; 생략 = 프리셋 값)")
    ap.add_argument("--child-mode", choices=["attack", "candidates"], default=None, help="하위 조각 반례 탐색 방식 덮어쓰기(8b′)")
    ap.add_argument("--child-steps", type=int, default=None, help="후보점 검사 뒤 경사 스텝 수 덮어쓰기(8b′)")
    ap.add_argument("--year", type=int, default=None, help="벤치마크 연도(생략 = 기본 2026, 순서 8g; 2024 인스턴스는 --year 2024)")
    ap.add_argument("--alpha-iters", type=int, default=None, help="뿌리 α 최적화 반복 수 덮어쓰기(8h; 생략 = 프리셋 값)")
    ap.add_argument("--alpha-child-iters", type=int, default=None, help="하위 조각 α 반복(8h): 생략 = 프리셋(=alpha_iters), 0 = 뿌리에서만")
    ap.add_argument("--dump-open", type=int, default=0, help="열린 조각 기록 N(순서 9b; 0 = 끔, 생략 = 끔)")
    ap.add_argument("--only-from", default=None, help="이 실행 CSV(run_benchmark 형식)에서 고른 인스턴스만 돌린다(순서 9b)")
    ap.add_argument("--only-status", default="timeout", help="--only-from에서 고를 RESULT_STR(쉼표; 기본 timeout)")
    ap.add_argument("--only-vnnlib", default=None, help="--only-from에서 고를 VNNLIB stem(쉼표, 예: prop_1; 생략 = 전부)")
    ap.add_argument(
        "--only-names", default=None, help="이 인스턴스만(쉼표; '<onnx stem>__<vnnlib stem>' 또는 짧은 꼴 '1_3:prop_2'; 순서 9e 놓친 sat 3건)"
    )
    add_search_args(ap)
    return ap


def expand_name(tok: str) -> str:
    """'1_3:prop_2' → 'ACASXU_run2a_1_3_batch_2000__prop_2'; '__'가 든 이름은 그대로."""
    tok = tok.strip()
    if "__" in tok:
        return tok
    net, _, prop = tok.partition(":")
    if not prop:
        raise SystemExit(f"--only-names: {tok!r} — '<onnx stem>__<vnnlib stem>' 또는 '1_3:prop_2' 꼴")
    return f"ACASXU_run2a_{net.strip()}_batch_2000__{prop.strip()}"


def make_opts(args: argparse.Namespace, ap: argparse.ArgumentParser | None = None) -> dict:
    """프리셋 opts(acasxu_2023) + 준 인자만 덮어쓰기(생략 = 프리셋 그대로 → CONFIG 열 종전과 같음)."""
    opts = presets_to_opts("acasxu_2023")
    if args.dump_open:
        opts["dump_open"] = args.dump_open
    for k in ("split", "child_attack_s", "child_mode", "child_steps", "alpha_iters", "alpha_child_iters"):
        v = getattr(args, k)
        if v is not None:
            opts[k] = v
    opts.update(search_opts(args, ap))  # 9d·9e: 기본값이 아닐 때만
    return opts


def select_only(args: argparse.Namespace) -> set[str] | None:
    """--only-from(+status·vnnlib)·--only-names → run_benchmark(only=) 집합(둘 다면 교집합, 둘 다 없으면 None)."""
    only = None
    if args.only_from:
        import csv

        sts = {s.strip() for s in args.only_status.split(",") if s.strip()}
        vns = {s.strip() for s in args.only_vnnlib.split(",") if s.strip()} if args.only_vnnlib else None
        with open(args.only_from, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        # -137: run_benchmark(only=)의 키 = instance_stem(종전 split('.')[0]은 '.'이 든 이름(-123)·하위 폴더 열(`onnx/medical/…`)에서 어긋남;
        # ACAS 이름은 '.'·하위 폴더가 없어 같은 값). --only-vnnlib는 키의 vnnlib 쪽 줄기와 비교.
        only = {
            k for r in rows if r["RESULT_STR"] in sts for k in [instance_stem(r["ONNX"], r["VNNLIB"])] if vns is None or k.split("__", 1)[1] in vns
        }
        print(f"only-from {args.only_from}: {len(only)} instances (status {sorted(sts)}, vnnlib {sorted(vns) if vns else 'all'})", flush=True)
    if args.only_names:
        names = {expand_name(t) for t in args.only_names.split(",") if t.strip()}
        only = names if only is None else only & names
        print(f"only-names: {sorted(names)} → {len(only)} instances", flush=True)
    return only


def main(argv=None):
    ap = build_parser()
    args = ap.parse_args(argv)
    sys.stdout.reconfigure(encoding="utf-8")
    opts = make_opts(args, ap)
    only = select_only(args)
    bench = benchmark_dir("acasxu_2023", args.year)
    if bench is None:
        raise SystemExit(f"acasxu_2023 not found (year={args.year}) — see benchmarks/README.md")
    print(f"benchmark {bench}", flush=True)
    print(f"opts {opts}; workers {args.workers} × threads {args.threads}", flush=True)
    t0 = time.perf_counter()
    results_dir = args.results_dir or str(Path(args.out).with_suffix(""))
    out = run_benchmark(
        bench,
        opts,
        args.out,
        limit=args.limit,
        category="acasxu_2023",
        results_dir=results_dir,
        workers=args.workers,
        threads=args.threads,
        resume=args.resume,
        only=only,
    )
    print(f"wall {time.perf_counter() - t0:.1f}s → {out}")


if __name__ == "__main__":
    main()
