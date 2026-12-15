"""순서 8a 실험 코드 — 두 연도의 VNN-COMP 벤치마크 폴더(onnx·vnnlib·instances.csv)가 같은지 비교한다. 제품 코드 아님.

보장하는 것: 파일 동일성은 **압축을 푼 바이트**의 sha256으로 판정한다(2024는 .gz, 이후 연도도 .gz일 수 있음 — 확장자와 무관).
  바이트가 다른 vnnlib는 주석·공백을 뺀 토큰열(수는 float 값으로 비교)로 한 번 더 비교해 `same_tokens`로 따로 표시한다.
  연도 폴더에 버전 하위 폴더가 여럿이면(2026: 1.0 = VNN-LIB 1.0 문법, 2.0 = VNN-LIB 2.0 문법) 버전 사이도 비교한다:
  onnx는 sha256, vnnlib는 2.0을 1.0 표기로 정규화(X[i,j,k,l] → X_<행 우선 평탄 번호>, 머리 선언 제거)한 토큰열 비교.
보장하지 않는 것: 토큰열이 다를 때의 의미 동치 판정(예: 같은 제약을 다른 순서로 쓴 경우는 `different`로 남는다).
연도 → 폴더: benchmark_dir(name, year)(여러 버전이면 가장 낮은 버전; 2024는 순서 7c까지와 같은 폴더 _vnncomp2024/benchmarks/<이름>).
출력: results/benchmark_diff_<이름>_<A>_<B>.csv (kind, name, status, detail) — kind = instance · onnx · vnnlib · version_onnx · version_vnnlib.
사용:  python scripts/tools/benchmark_diff.py --benchmark acasxu_2023 --years 2024 2026 [--ours results/yolo_2023_7c.csv]
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from nn_verifier.io.vnncomp import benchmark_dir  # noqa: E402


def year_dir(name: str, year: str) -> Path:
    d = benchmark_dir(name, year)  # 순서 8g: 2024도 명시(year 없음 = 2026)
    if d is None:
        raise SystemExit(f"benchmark dir not found: {name} ({year})")
    return d


def plain(n: str) -> str:
    return n[:-3] if n.endswith(".gz") else n


def read_bytes(p: Path) -> bytes:
    return gzip.open(p, "rb").read() if p.name.endswith(".gz") else p.read_bytes()


def files(d: Path) -> dict[str, Path]:
    """{'onnx/<이름>' 또는 'vnnlib/<이름>'(.gz 제거): 경로}."""
    out = {}
    for sub in ("onnx", "vnnlib"):
        if (d / sub).is_dir():
            for p in sorted((d / sub).iterdir()):
                if p.is_file():
                    out[f"{sub}/{plain(p.name)}"] = p
    return out


def instances(d: Path) -> dict[tuple[str, str], str]:
    """instances.csv → {(onnx, vnnlib) (.gz 제거): timeout 문자열(float로 정규화)}."""
    out = {}
    for row in csv.reader(open(d / "instances.csv", newline="", encoding="utf-8")):
        if not row or row[0].startswith("#"):
            continue
        o, v, t = (c.strip() for c in row[:3])
        out[(plain(o), plain(v))] = f"{float(t):g}"
    return out


_TOK = re.compile(r"\(|\)|[^\s()]+")


def _sexprs(tokens: list[str]) -> list:
    """토큰열 → 최상위 S-식 목록(중첩 리스트)."""
    stack, top = [[]], None
    for t in tokens:
        if t == "(":
            stack.append([])
        elif t == ")":
            top = stack.pop()
            stack[-1].append(top)
        else:
            stack[-1].append(t)
    return stack[0]


def _flat(e) -> list[str]:
    return ["("] + [x for s in e for x in (_flat(s) if isinstance(s, list) else [s])] + [")"] if isinstance(e, list) else [e]


def vnnlib_tokens(text: str) -> list[str]:
    """VNN-LIB 1.0/2.0 텍스트 → 선언을 뺀 단언(assert) 토큰열, 1.0 표기(X_i·Y_j, 행 우선 평탄 번호)."""
    text = re.sub(r";[^\n]*", "", text)
    shapes = {
        m.group(2): [int(s) for s in m.group(3).split(",") if s.strip()]
        for m in re.finditer(r"declare-(input|output)\s+(\w+)\s+\w+\s*\[([^\]]*)\]", text)
    }

    def repl(m):
        name, idx = m.group(1), [int(s) for s in m.group(2).split(",")]
        return f"{name}_{int(np.ravel_multi_index(idx, shapes[name]))}"

    text = re.sub(r"\b([A-Za-z]\w*)\[([\d,\s]+)\]", repl, text)
    keep = [
        e for e in _sexprs(_TOK.findall(text)) if not (isinstance(e, list) and e and e[0] in ("declare-const", "declare-network", "vnnlib-version"))
    ]
    return [t for e in keep for t in _flat(e)]


def same_tokens(a: list[str], b: list[str]) -> bool:
    if len(a) != len(b):
        return False
    for x, y in zip(a, b):
        if x == y:
            continue
        try:
            if float(x) != float(y):
                return False
        except ValueError:
            return False
    return True


def sha(p: Path) -> str:
    return hashlib.sha256(read_bytes(p)).hexdigest()


def compare_files(fa: dict, fb: dict, kind_prefix: str = "") -> list[list[str]]:
    rows = []
    for k in sorted(set(fa) | set(fb)):
        kind = kind_prefix + k.split("/")[0]
        if k not in fb:
            rows.append([kind, k, "only_A", ""])
            continue
        if k not in fa:
            rows.append([kind, k, "only_B", ""])
            continue
        ha, hb = sha(fa[k]), sha(fb[k])
        if ha == hb:
            rows.append([kind, k, "identical", ha[:16]])
        elif k.startswith("vnnlib/") and same_tokens(
            vnnlib_tokens(read_bytes(fa[k]).decode("utf-8")), vnnlib_tokens(read_bytes(fb[k]).decode("utf-8"))
        ):
            rows.append([kind, k, "same_tokens", f"{ha[:16]}/{hb[:16]}"])
        else:
            rows.append([kind, k, "different", f"{ha[:16]}/{hb[:16]}"])
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", required=True)
    ap.add_argument("--years", nargs=2, default=["2024", "2026"])
    ap.add_argument("--ours", default=None, help="우리 결과 CSV(ONNX·VNNLIB 열) — 그 인스턴스가 B에 있는지·vnnlib가 같은지 따로 출력")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    name, (ya, yb) = args.benchmark, args.years
    da, db = year_dir(name, ya), year_dir(name, yb)
    print(f"A={ya}: {da}\nB={yb}: {db}")
    rows = []
    ia, ib = instances(da), instances(db)
    for k in sorted(set(ia) | set(ib)):
        nm = f"{k[0]},{k[1]}"
        if k not in ib:
            rows.append(["instance", nm, "only_A", ia[k]])
        elif k not in ia:
            rows.append(["instance", nm, "only_B", ib[k]])
        elif ia[k] != ib[k]:
            rows.append(["instance", nm, "timeout_differs", f"{ia[k]}/{ib[k]}"])
        else:
            rows.append(["instance", nm, "same", ia[k]])
    order_same = list(ia) == list(ib)
    rows += compare_files(files(da), files(db))
    # 버전 교차(연도 폴더 안에 instances.csv를 가진 버전 폴더가 여럿일 때)
    for y, d in ((ya, da), (yb, db)):
        vers = sorted(p for p in d.parent.iterdir() if p.is_dir() and (p / "instances.csv").is_file()) if d.parent.name == name else []
        for v in vers:
            if v == d:
                continue
            print(f"version cross-check {y}: {d.name} vs {v.name}")
            fa, fb = files(d), files(v)
            if instances(d) != instances(v):
                rows.append(["version_instances", f"{y}:{d.name}/{v.name}", "different", ""])
            else:
                rows.append(["version_instances", f"{y}:{d.name}/{v.name}", "same", ""])
            for r in compare_files(fa, fb, kind_prefix="version_"):
                r[1] = f"{y}:{d.name}/{v.name}:{r[1]}"
                rows.append(r)
    out = Path(args.out) if args.out else ROOT / "results" / f"benchmark_diff_{name}_{ya}_{yb}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["kind", "name", "status", "detail"])
        w.writerows(rows)
    summary = Counter((r[0], r[2]) for r in rows)
    print(f"instances.csv: A {len(ia)} rows, B {len(ib)} rows, same order: {order_same}")
    for (kind, st), n in sorted(summary.items()):
        print(f"  {kind:18s} {st:16s} {n}")
    for r in rows:
        if r[0] == "instance" and r[2] == "timeout_differs":
            print("   timeout differs:", r[1], r[3])
        if r[2] in ("different",) or (r[0].startswith("version_") and r[2] not in ("identical", "same_tokens", "same")):
            print("   ", r)
    if args.ours:
        st = {r[1]: r[2] for r in rows if r[0] == "vnnlib"}
        ours = []
        for r in csv.DictReader(open(args.ours, newline="", encoding="utf-8")):
            o, v = plain(Path(r["ONNX"]).name), plain(Path(r["VNNLIB"]).name)
            ours.append((o, v))
        inB = [(o, v) for o, v in ours if (f"onnx/{o}", f"vnnlib/{v}") in ib]
        print(f"\nours ({args.ours}): {len(ours)} instances, in {yb} instances.csv: {len(inB)}")
        for o, v in inB:
            print(f"   {o} {v}: vnnlib {st.get('vnnlib/' + v, '?')}, onnx {dict((r[1], r[2]) for r in rows if r[0] == 'onnx').get('onnx/' + o, '?')}")
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
