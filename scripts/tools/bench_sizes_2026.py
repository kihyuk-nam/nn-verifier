"""VNN-COMP 2026 벤치마크 저장소의 폴더별 크기 조사(다운로드 전, 순서 9f 과제 A).

보장하는 것: 로컬 blob:none 클론의 트리 sha로 GitHub API(git/trees, recursive)를 벤치마크마다 한 번 불러 파일 수·바이트(경로별 합·고유 blob 합)·
  `1.0/`·`2.0/` 유무·onnx·vnnlib 수를 세고, instances.csv(raw.githubusercontent, 작음)를 받아 행 수·timeout 합·git에 없는 onnx(setup.sh의
  sciebo large_models로 받는 파일) 수를 센다. 결과는 results/benchmarks_2026_size.csv.
보장하지 않는 것: git 밖(large_models.zip)에서 받는 파일의 크기, 압축을 푼 크기, API 응답이 truncated일 때의 완전성(열에 표시).
"""

from __future__ import annotations

import csv
import ast
import io
import posixpath
import json
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CLONE = ROOT / "benchmarks" / "_vnncomp2026"
REPO = "VNN-COMP/vnncomp2026_benchmarks"
RESULTS_REPO = ROOT / "benchmarks" / "_vnncomp2026_results"
OUT = ROOT / "results" / "benchmarks_2026_size.csv"
CACHE = ROOT / "benchmarks" / "_vnncomp2026_meta" / "trees.json"  # API 응답 캐시(gitignore 폴더; 재실행 시 호출 절약)


def _get(url: str) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "nn_verifier-probe", "Accept": "application/vnd.github+json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def _net_paths(field: str) -> list[str]:
    try:
        v = ast.literal_eval(field)
    except (SyntaxError, ValueError):
        return [field]
    return [p for _, p in v] if isinstance(v, list) else [field]


def _settings_lists() -> tuple[list[str], list[str]]:
    sys.path.insert(0, str(RESULTS_REPO / "SCORING"))
    src = (RESULTS_REPO / "SCORING" / "settings.py").read_text(encoding="utf-8")
    ns: dict = {"__file__": str(RESULTS_REPO / "SCORING" / "settings.py")}
    # settings.py 끝의 BENCHMARK_REPOS assert를 피하려고 클래스 본문만 실행
    body = src.split("for r in Settings.BENCHMARK_REPOS")[0]
    exec(compile(body, "settings.py", "exec"), ns)
    S = ns["Settings"]
    return [c[5:] for c in S.REGULAR_BENCHMARKS], [c[5:] for c in S.EXTENDED_BENCHMARKS]


def main() -> None:
    commit = subprocess.run(["git", "-C", str(CLONE), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    ls = subprocess.run(["git", "-C", str(CLONE), "ls-tree", "HEAD", "benchmarks/"], capture_output=True, text=True).stdout
    trees = {}
    for line in ls.splitlines():
        meta, path = line.split("\t")
        _, typ, sha = meta.split()
        if typ == "tree":
            trees[path.split("/", 1)[1]] = sha
    regular, extended = _settings_lists()
    cache = json.loads(CACHE.read_text(encoding="utf-8")) if CACHE.exists() else {}
    rows = []
    for name, sha in sorted(trees.items()):
        if sha not in cache:
            data = json.loads(_get(f"https://api.github.com/repos/{REPO}/git/trees/{sha}?recursive=1"))
            cache[sha] = {
                "truncated": data.get("truncated", False),
                "tree": [{"path": e["path"], "type": e["type"], "size": e.get("size"), "sha": e["sha"]} for e in data["tree"]],
            }
            CACHE.parent.mkdir(parents=True, exist_ok=True)
            CACHE.write_text(json.dumps(cache), encoding="utf-8")
            time.sleep(0.5)
        t = cache[sha]
        blobs = [e for e in t["tree"] if e["type"] == "blob"]
        paths = {e["path"] for e in blobs}
        uniq = {e["sha"]: e["size"] or 0 for e in blobs}
        versions = sorted({e["path"].split("/")[0] for e in t["tree"] if e["type"] == "tree" and "/" not in e["path"] and e["path"][:1].isdigit()})
        is_onnx = lambda p: p.endswith((".onnx", ".onnx.gz"))
        is_vnn = lambda p: p.endswith((".vnnlib", ".vnnlib.gz"))
        row = {
            "benchmark": name,
            "track": "regular" if name in regular else "extended" if name in extended else "-",
            "tree_sha": sha,
            "truncated": t["truncated"],
            "files": len(blobs),
            "bytes_paths": sum(e["size"] or 0 for e in blobs),
            "bytes_unique_blobs": sum(uniq.values()),
            "has_1.0": "1.0" in versions,
            "has_2.0": "2.0" in versions,
            "versions": ";".join(versions),
            "onnx_files": sum(is_onnx(p) for p in paths),
            "vnnlib_files": sum(is_vnn(p) for p in paths),
        }
        # 1.0 기준 instances.csv (없으면 2.0, 버전 폴더가 없으면 루트)
        vdir = "1.0" if "1.0" in versions else ("2.0" if "2.0" in versions else "")
        prefix = f"{vdir}/" if vdir else ""
        row["onnx_files_1.0"] = sum(is_onnx(p) for p in paths if p.startswith("1.0/"))
        row["vnnlib_files_1.0"] = sum(is_vnn(p) for p in paths if p.startswith("1.0/"))
        row["bytes_1.0"] = sum(e["size"] or 0 for e in blobs if e["path"].startswith("1.0/"))
        inst_path = f"{prefix}instances.csv"
        n_rows = tsum = 0.0
        missing_onnx: set[str] = set()
        missing_vnn = 0
        uo: set[str] = set()
        uv: set[str] = set()
        if inst_path in paths:
            txt = _get(f"https://raw.githubusercontent.com/{REPO}/{commit}/benchmarks/{name}/{inst_path}").decode("utf-8")
            for r in csv.reader(io.StringIO(txt)):
                if len(r) < 3 or r[0].startswith("#"):
                    continue
                n_rows += 1
                tsum += float(r[2])
                o, v = r[0].strip(), r[1].strip()
                for oo in _net_paths(o):  # 2.0 다중 망 필드 "[('f', 'onnx/..'), ('g', ..)]"
                    uo.add(posixpath.normpath(oo))
                uv.add(posixpath.normpath(v))
            for o in uo:
                if not ({prefix + o, prefix + o + ".gz"} & paths):
                    missing_onnx.add(o)
            missing_vnn = sum(1 for v in uv if not ({prefix + v, prefix + v + ".gz"} & paths))
        row.update(
            {
                "instances_from": inst_path if inst_path in paths else "-",
                "instances": int(n_rows),
                "unique_onnx": len(uo),
                "unique_vnnlib": len(uv),
                "timeout_sum_s": round(tsum, 1),
                "timeout_sum_h": round(tsum / 3600, 2),
                "onnx_not_in_git": len(missing_onnx),
                "vnnlib_not_in_git": missing_vnn,
                "over_1GB": sum(uniq.values()) > 1 << 30,
            }
        )
        rows.append(row)
        print(
            f"{name:42s} {row['bytes_unique_blobs'] / 1e6:10.1f} MB files={row['files']:6d} ver={row['versions']:8s} "
            f"inst={row['instances']:5d} onnx={row['unique_onnx']:4d} (git 밖 {row['onnx_not_in_git']}) "
            f"vnnlib={row['unique_vnnlib']:5d} timeout={row['timeout_sum_h']:.2f} h",
            flush=True,
        )
    OUT.parent.mkdir(exist_ok=True)
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    tot = sum(r["bytes_unique_blobs"] for r in rows if r["benchmark"] != "test")
    small = sum(r["bytes_unique_blobs"] for r in rows if r["benchmark"] != "test" and not r["over_1GB"])
    print(
        f"commit {commit}; benchmarks {len(rows)} (test 포함); 합계(고유 blob) {tot / 1e9:.3f} GB; 1 GB 이하 합 {small / 1e9:.3f} GB; "
        f"timeout 합 {sum(r['timeout_sum_h'] for r in rows if r['benchmark'] != 'test'):.1f} h"
    )
    print(
        f"settings.py: regular {len(regular)} + extended {len(extended)} = {len(regular) + len(extended)}; "
        f"저장소 폴더(test 제외) {len([r for r in rows if r['benchmark'] != 'test'])}; "
        f"settings에 없는 폴더 {[r['benchmark'] for r in rows if r['track'] == '-']}; "
        f"폴더 없는 settings 항목 {sorted(set(regular + extended) - set(trees))}"
    )


if __name__ == "__main__":
    main()
