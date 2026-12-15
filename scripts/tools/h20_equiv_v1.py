"""HANDOFF-20 20-2 탐침 — 같은 인스턴스의 VNN-LIB 1.0 명세와 2.0 명세 환원 결과(spec.vnnlib2.lower)가 같은 문제인지 대조한다.

보장하는 것: 벤치마크의 `1.0/`·`2.0/` instances.csv에서 같은 줄(망 칸·명세 이름이 같은 줄)을 짝지어, 줄마다 (1) 2.0 환원이 직접 경로인지
  (scope.direct, 20-2 방안 A)와 엔진이 읽을 ONNX가 원 망 파일인지 (2) case 수 (3) 입력 상자 lo·hi의 최대 절대 차(0이어야 함)
  (4) 목적 행 집합이 글자 그대로 같은지(case마다 항의 (C, d) 행 집합을 정렬해 비교; rows_same) (5) 표본 출력 y에서 "어느 한 항이 위반"
  판정이 같은지(sample_mismatch = 다른 표본 수; 표본은 정규 난수 여러 눈금 + 1.0 쪽 행의 경계 위·바로 양옆 점)를 CSV 한 줄로 쓴다.
  compare_pair는 tests/test_vnnlib2_equiv_v1.py가 그대로 부른다.
보장하지 않는 것: 엔진 판정의 동일(확인 A = 골든 41건을 2.0 경로로 실행) · 엄격 부등식의 의미(환원은 `<`를 `<=`로 읽는다 — 20-4) ·
  1.0 폴더가 없는 벤치마크(짝이 없어 건너뜀). 표본 검사는 검사이지 증명이 아니다 — rows_same이 참이면 두 문제는 행 단위로 같은 것이다.

실행: PYTHONPATH=src python scripts/tools/h20_equiv_v1.py --out results/20/equiv_v1.csv [--bench a,b] [--limit N(벤치마크별 서로 다른 짝 수)]
      [--cache <폴더>(기본 results/20/_equiv_cache — 추적하지 않음)] [--summary results/20/equiv_v1.md]
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_verifier.io.vnncomp import benchmark_dir, resolve_path  # noqa: E402
from nn_verifier.spec import vnnlib, vnnlib2  # noqa: E402

COLS = ["benchmark", "onnx", "vnnlib", "status", "direct", "onnx_is_original", "n_in", "n_out", "cases_v1", "cases_v2", "box_maxdiff", "rows_same",
        "samples", "sample_mismatch", "lower_s", "detail"]  # fmt: skip


def _rows(objs) -> list:
    """항(Objective) 목록 → 정렬한 [(정렬한 행 (C 튜플, d) 목록)] — 항·행 순서와 무관한 글자 그대로 비교용."""
    return sorted(sorted((tuple(float(v) for v in c), float(d)) for c, d in zip(np.atleast_2d(o.C), np.atleast_1d(o.d))) for o in objs)


def _violated(objs, y) -> bool:
    return any(o.violated(y) for o in objs)


def _samples(objs, n_out: int, rng, n: int) -> list[np.ndarray]:
    ys = [rng.standard_normal(n_out) * s for s in (0.01, 1.0, 100.0) for _ in range(max(1, n // 3))]
    for o in objs[:8]:  # 경계 위·양옆: 행 c·y = d가 되도록 난수 점을 그 행 방향으로 옮긴다
        C, d = np.atleast_2d(o.C), np.atleast_1d(o.d)
        for c, dd in list(zip(C, d))[:4]:
            nn = float(c @ c)
            if nn == 0.0:
                continue
            y0 = rng.standard_normal(n_out)
            y0 = y0 + (float(dd) - float(c @ y0)) / nn * c
            ys += [y0, y0 + 1e-3 * c / nn**0.5, y0 - 1e-3 * c / nn**0.5]
    return ys


def compare_pair(dir1: Path, dir2: Path, onnx_field: str, vnnlib_rel: str, cache_dir: Path, samples: int = 60, seed: int = 0) -> dict:
    """한 인스턴스 짝의 대조 결과(COLS 중 benchmark를 뺀 키). 환원이 UnsupportedSpec이면 status = "unsupported"."""
    out = dict.fromkeys(COLS, "")
    out.update(onnx=onnx_field, vnnlib=vnnlib_rel)
    t0 = time.perf_counter()
    try:
        low = vnnlib2.lower(resolve_path(dir2 / vnnlib_rel), onnx_field, cache_dir=cache_dir, base_dir=dir2)
    except vnnlib.UnsupportedSpec as e:
        out.update(status="unsupported", detail=str(e)[:200], lower_s=f"{time.perf_counter() - t0:.2f}")
        return out
    except FileNotFoundError as e:  # 내려받지 않은 망(cgan2026 transformer 2개 — 종전부터 없음)
        out.update(status="missing_file", detail=str(e)[:200])
        return out
    out["lower_s"] = f"{time.perf_counter() - t0:.2f}"
    n_in, n_out = int(low.scope["n_in"]), int(low.scope["n_out"])
    direct = bool(low.scope.get("direct"))
    orig = resolve_path(dir2 / onnx_field) if not onnx_field.strip().startswith("[") else None
    out.update(direct=int(direct), n_in=n_in, n_out=n_out, onnx_is_original=int(orig is not None and Path(low.composite_onnx_path) == orig))
    try:
        c1 = vnnlib._cases(vnnlib.read_text(resolve_path(dir1 / vnnlib_rel)), n_in, n_out)
        c2 = vnnlib._cases(low.vnnlib1_text, n_in, n_out)
    except vnnlib.UnsupportedSpec as e:
        out.update(status="parse_error", detail=str(e)[:200])
        return out
    out.update(cases_v1=len(c1), cases_v2=len(c2))
    if len(c1) != len(c2):
        out.update(status="DIFF", detail="case count")
        return out
    rng = np.random.default_rng(seed)
    box_d, rows_same, n_s, n_bad = 0.0, True, 0, 0
    for (b1, o1), (b2, o2) in zip(c1, c2):
        box_d = max(box_d, float(np.max(np.abs(b1.lo - b2.lo), initial=0.0)), float(np.max(np.abs(b1.hi - b2.hi), initial=0.0)))
        rows_same = rows_same and _rows(o1) == _rows(o2)
        for y in _samples(o1, n_out, rng, samples):
            n_s += 1
            n_bad += int(_violated(o1, y) != _violated(o2, y))
    ok = box_d == 0.0 and n_bad == 0
    out.update(box_maxdiff=repr(box_d), rows_same=int(rows_same), samples=n_s, sample_mismatch=n_bad, status="same" if ok else "DIFF")
    return out


def pairs_of(name: str) -> tuple[Path | None, Path | None, list[tuple[str, str]]]:
    """(1.0 폴더, 2.0 폴더, 두 instances.csv에 모두 있는 서로 다른 (망 칸, 명세 상대 경로) — 2.0 순서)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # 한쪽 버전 폴더가 없는 벤치마크는 "no pair"로 적는다
        d1, d2 = benchmark_dir(name, version="1.0"), benchmark_dir(name, version="2.0")
    if d1 is None or d2 is None:
        return d1, d2, []

    def rows(d: Path) -> list[tuple[str, str]]:
        return [(r[0].strip(), r[1].strip()) for r in csv.reader(open(d / "instances.csv", newline="", encoding="utf-8")) if len(r) >= 2]

    in1 = set(rows(d1))
    seen, out = set(), []
    for r in rows(d2):
        if r in in1 and r not in seen:
            seen.add(r)
            out.append(r)
    return d1, d2, out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "results" / "20" / "equiv_v1.csv"))
    ap.add_argument("--bench", default=None, help="쉼표 목록(기본 = 2026 폴더의 벤치마크 전부)")
    ap.add_argument("--limit", type=int, default=None, help="벤치마크별 서로 다른 짝 수 상한")
    ap.add_argument("--cache", default=str(ROOT / "results" / "20" / "_equiv_cache"))
    ap.add_argument("--summary", default=None)
    ap.add_argument("--samples", type=int, default=60)
    a = ap.parse_args()
    from nn_verifier.io.vnncomp import BENCH

    names = a.bench.split(",") if a.bench else sorted(p.name for p in (BENCH / "_vnncomp2026" / "benchmarks").iterdir() if p.is_dir())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    summ = []
    with open(out, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLS, lineterminator="\n")
        if f.tell() == 0:
            w.writeheader()
        for name in names:
            d1, d2, pairs = pairs_of(name)
            if not pairs:
                summ.append((name, 0, {}, f"no pair (1.0 {'있음' if d1 else '없음'} · 2.0 {'있음' if d2 else '없음'})"))
                print(f"{name}: no pair", flush=True)
                continue
            total = len(pairs)
            pairs = pairs[: a.limit] if a.limit else pairs
            cnt: dict[str, int] = {}
            n_direct = 0
            t0 = time.perf_counter()
            for onnx_field, v in pairs:
                r = compare_pair(d1, d2, onnx_field, v, Path(a.cache) / name, a.samples)
                r["benchmark"] = name
                w.writerow(r)
                f.flush()
                cnt[r["status"]] = cnt.get(r["status"], 0) + 1
                n_direct += int(r["direct"] == 1)
            note = f"direct {n_direct}/{len(pairs)} · 짝 {len(pairs)}/{total} · {time.perf_counter() - t0:.0f} s"
            summ.append((name, len(pairs), cnt, note))
            print(f"{name}: {cnt} {note}", flush=True)
    if a.summary:
        L = ["| 벤치마크 | 대조한 짝 | same | DIFF | unsupported | parse_error | missing_file | 메모 |", "|---|---|---|---|---|---|---|---|"]
        for name, n, cnt, note in summ:
            L.append(
                f"| {name} | {n} | {cnt.get('same', 0)} | {cnt.get('DIFF', 0)} | {cnt.get('unsupported', 0)} | {cnt.get('parse_error', 0)} | {cnt.get('missing_file', 0)} | {note} |"
            )
        Path(a.summary).write_text("\n".join(L) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
