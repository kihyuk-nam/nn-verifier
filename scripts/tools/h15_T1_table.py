"""HANDOFF-15 15-1 T1 요인 실험 결과 → EXPERIMENTS #15-1용 마크다운 표(실험 비계, 제품 코드 아님).

보장하는 것: results/15/T1_<cfg-slug>.csv 16개(덜 찬 상태 포함)를 읽기만 하고, h15_T1_chain.summarize와 같은 집계 정의(--only-from 대상만 ·
  found·recheck_pass 수 · 첫 발견 시각 중앙값 = 정렬 뒤 [n//2] · 못 찾은 건 U_best 중앙값(inf 제외) · restarts 합 · stop이 error로 시작하는 행 수)로
  조합별·요인(STE × 보폭, 출발점 층, 주효과·상호작용)·인스턴스별·eps 층 표를 stdout과 --out에 쓴다. 미실행 셀은 "–".
보장하지 않는 것: 반례의 정답 일치·판정(recheck 통과 수만 셈; 판정·채점은 15-2) · 시간 수치의 재현성 · 통계적 유의성(17건 × 1회, 검정 없음).

실행(저장소 루트):
  PYTHONPATH=src .venv/Scripts/python.exe scripts/tools/h15_T1_table.py [--results-dir results/15]
      [--only-from results/15/missed17.csv] [--out results/15/T1_table.md] [--eps-split 3]
인스턴스 키: missed17.csv 행의 instance_stem(onnx, vnnlib) — attack_compare_bench.read_only_from·체인의 want 집합과 같은 규칙
  (키 집합이 read_only_from과 다르면 종료). 한 CSV에 같은 instance가 두 번 있으면 마지막 행을 쓰고 머리 줄에 중복 수를 적는다.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts" / "tools"))

from attack_compare_bench import cfg_slug, cfg_str, parse_cfg, read_only_from  # noqa: E402
from nn_verifier.io.vnncomp import instance_stem  # noqa: E402

STES = ["identity", "clip:5", "clip-median:0.1", "clip-ibp"]  # h15_T1_chain.STES·STEPS·INITS와 같은 순서
STEPS = ["apgd", "adam:0.25,0.99"]
INITS = ["sample", "vertex"]
STE_AB = {"identity": "id", "clip:5": "c5", "clip-median:0.1": "cm", "clip-ibp": "ci"}
STEP_AB = {"apgd": "a", "adam:0.25,0.99": "A"}
INIT_AB = {"sample": "s", "vertex": "v"}
BASELINE = ("identity", "apgd", "sample")
DASH = "–"


@dataclass(frozen=True)
class Target:
    key: str  # instance_stem(onnx, vnnlib)
    net: str
    idx: str
    eps: float
    eps_s: str

    @property
    def label(self) -> str:
        return f"{self.net}/{self.idx}/{self.eps_s}"


def all_combos() -> list[tuple[str, str, str]]:
    """16조합(정규화된 (ste, step, init)) — h15_T1_chain.all_combos와 같은 순서."""
    return [parse_cfg(f"{s}|{p}|{i}") for s in STES for p in STEPS for i in INITS]


def short(cfg: tuple[str, str, str]) -> str:
    return f"{STE_AB[cfg[0]]}·{STEP_AB[cfg[1]]}·{INIT_AB[cfg[2]]}"


def load_targets(only_from: Path) -> list[Target]:
    """missed17.csv → Target 목록(파일 순서). 키 집합이 read_only_from과 같음을 확인한다."""
    with open(only_from, newline="", encoding="utf-8") as f:
        ts = [Target(instance_stem(r["onnx"], r["vnnlib"]), r["net"], r["idx"], float(r["eps"]), r["eps"]) for r in csv.DictReader(f)]
    if {t.key for t in ts} != read_only_from(only_from):
        raise SystemExit(f"{only_from}: instance keys differ from read_only_from")
    return ts


def load_results(results_dir: Path, combos: list[tuple]) -> tuple[dict[str, dict[str, dict]], dict]:
    """조합별 {instance: 행}. 같은 instance가 두 번 나오면 마지막 행(덧붙이기 순서)을 쓰고 meta['dups']에 센다."""
    res: dict[str, dict[str, dict]] = {}
    meta = {"files": 0, "rows": 0, "dups": 0}
    for cfg in combos:
        p = results_dir / f"T1_{cfg_slug(cfg)}.csv"
        d: dict[str, dict] = {}
        if p.is_file() and p.stat().st_size > 0:
            meta["files"] += 1
            with open(p, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    if not r.get("instance"):
                        continue
                    meta["rows"] += 1
                    meta["dups"] += r["instance"] in d
                    d[r["instance"]] = r
        res[cfg_str(cfg)] = d
    return res, meta


def summarize_combo(rows: dict[str, dict], want: set[str]) -> dict:
    """h15_T1_chain.summarize와 같은 정의(대상 안 행만)."""
    rs = [r for k, r in rows.items() if k in want]
    found = [r for r in rs if r["found"] == "1"]
    firsts = sorted(float(r["first_found_s"]) for r in found if r.get("first_found_s"))
    miss_U = sorted(float(r["U_best"]) for r in rs if r["found"] != "1" and r["U_best"] not in ("", "inf"))
    return {
        "done": len(rs),
        "of": len(want),
        "found": len(found),
        "recheck_pass": sum(r["recheck_pass"] == "1" for r in rs),
        "first_found_median_s": firsts[len(firsts) // 2] if firsts else None,
        "U_best_median_missed": miss_U[len(miss_U) // 2] if miss_U else None,
        "restarts_sum": sum(int(r["restarts"] or 0) for r in rs),
        "errors": sum(r["stop"].startswith("error") for r in rs),
    }


def choose_eps_split(targets: list[Target]) -> float:
    """'eps ≤ v vs > v' 중 두 층 크기 차가 가장 작은 v(동률이면 작은 v)."""
    vals = sorted({t.eps for t in targets})[:-1] or sorted({t.eps for t in targets})
    return min(vals, key=lambda v: (abs(sum(t.eps <= v for t in targets) - sum(t.eps > v for t in targets)), v))


def aggregate(res: dict[str, dict[str, dict]], targets: list[Target], combos: list[tuple], eps_split: float) -> dict:
    """표에 쓰는 수치 전부(테스트가 직접 확인). fp = (found, recheck_pass) 쌍. 키는 cfg_str."""
    want = {t.key for t in targets}
    summ = {cfg_str(c): summarize_combo(res[cfg_str(c)], want) for c in combos}
    fp = {k: (s["found"], s["recheck_pass"]) for k, s in summ.items()}

    def tot(pred) -> tuple[int, int]:
        sel = [fp[cfg_str(c)] for c in combos if pred(c)]
        return sum(a for a, _ in sel), sum(b for _, b in sel)

    main = {
        "ste": {s: tot(lambda c, s=s: c[0] == s) for s in STES},
        "step": {p: tot(lambda c, p=p: c[1] == p) for p in STEPS},
        "init": {i: tot(lambda c, i=i: c[2] == i) for i in INITS},
    }
    per_inst = {t.key: {cfg_str(c): res[cfg_str(c)].get(t.key) for c in combos} for t in targets}
    n_found_by = {t.key: sum(1 for r in per_inst[t.key].values() if r and r["found"] == "1") for t in targets}
    lo = {t.key for t in targets if t.eps <= eps_split}
    found_sets = {k: {i for i, r in res[k].items() if i in want and r["found"] == "1"} for k in res}
    eps_vals = sorted({t.eps for t in targets})
    eps_layer = {
        k: {"le": len(fs & lo), "gt": len(fs - lo), "by_eps": {e: sum(1 for t in targets if t.eps == e and t.key in fs) for e in eps_vals}}
        for k, fs in found_sets.items()
    }
    # 상호작용: 기준선 대비 바꾼 요인(하나만 = 5조합, 둘 이상 = 10조합)
    changed = {cfg_str(c): [n for n, a, b in zip(("STE", "step", "init"), c, BASELINE) if a != b] for c in combos}
    single_union = set(found_sets.get(cfg_str(BASELINE), set()))
    for k, ch in changed.items():
        if len(ch) == 1:
            single_union |= found_sets[k]
    only_multi = {k: sorted(found_sets[k] - single_union) for k, ch in changed.items() if len(ch) >= 2}
    return {
        "summ": summ,
        "fp": fp,
        "main": main,
        "per_inst": per_inst,
        "n_found_by": n_found_by,
        "eps_layer": eps_layer,
        "eps_split": eps_split,
        "n_le": len(lo),
        "n_gt": len(want - lo),
        "changed": changed,
        "only_multi": only_multi,
        "single_union": single_union,
    }


def _f(fp: tuple[int, int]) -> str:
    return f"{fp[0]}({fp[1]})"


def _num(x: float | None, fmt: str) -> str:
    return DASH if x is None else format(x, fmt)


def _cell(r: dict | None) -> str:
    if r is None:
        return DASH
    if r["found"] == "1":
        t = r.get("first_found_s") or r.get("time_s") or ""
        return f"✓ {round(float(t))}s" if t else "✓"
    if r["stop"].startswith("error"):
        return "err"
    u = r.get("U_best", "")
    return u if u in ("", "inf") else str(round(float(u)))


def _code(k: str) -> str:
    """표 셀 안 cfg — GFM 표에서 '|'는 코드 안에서도 열을 가르므로 '\\|'로 씀."""
    return "`" + k.replace("|", "\\|") + "`"


def render(agg: dict, targets: list[Target], combos: list[tuple], meta: dict, stamp: str) -> str:
    L: list[str] = []
    n = len(targets)
    keys = [cfg_str(c) for c in combos]
    summ, fp = agg["summ"], agg["fp"]
    done_total = sum(s["done"] for s in summ.values())
    partial = any(summ[k]["done"] < n for k in keys)
    head = (
        f"_기록 {stamp} · 읽은 CSV {meta['files']}/{len(combos)} · 완료 행 합 {done_total}/{len(combos) * n}"
        + (f" · 중복 행 {meta['dups']}(마지막 행 사용)" if meta["dups"] else "")
        + " (실측)_"
    )
    note = "\n_진행 중 조합 포함 — 합·주효과는 지금까지 끝난 행의 부분값, 미실행 셀은 –._\n" if partial else ""

    def ran(k: str) -> bool:
        return summ[k]["done"] > 0

    def prog(k: str) -> str:
        d = summ[k]["done"]
        return f"{d}/{n}" if d >= n else (f"미실행 0/{n}" if d == 0 else f"(진행 중 {d}/{n})")

    def fcell(k: str) -> str:
        return _f(fp[k]) if ran(k) else DASH

    def fsum(ks: list[str]) -> str:
        ks = [k for k in ks if ran(k)]
        return _f((sum(fp[k][0] for k in ks), sum(fp[k][1] for k in ks))) if ks else DASH

    # 1 조합별
    L += [
        "### 1. 조합별 요약",
        "",
        head,
        "",
        "| cfg | 완료/대상 | found | recheck_pass | 첫 발견 중앙값 s | 못 찾은 건 U_best 중앙값 | restarts 합 | errors |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for c, k in zip(combos, keys):
        s = summ[k]
        vals = (
            [
                str(s["found"]),
                str(s["recheck_pass"]),
                _num(s["first_found_median_s"], ".1f"),
                _num(s["U_best_median_missed"], ".6g"),
                str(s["restarts_sum"]),
                str(s["errors"]),
            ]
            if ran(k)
            else [DASH] * 6
        )
        L.append(f"| {_code(k)}{' (기준선)' if c == BASELINE else ''} | {prog(k)} | " + " | ".join(vals) + " |")
    L.append("")

    # 2 요인 표
    L += ["### 2. 요인 표 — STE × 보폭(step), 출발점(init) 층", "", head, note, "셀 = found 수(recheck_pass 수).", ""]
    for i in INITS:
        L += [f"**init = {i}**", "", "| STE \\ step | " + " | ".join(STEPS) + " | 합 |", "|---|" + "---:|" * (len(STEPS) + 1)]
        for s in STES:
            row = [cfg_str((s, p, i)) for p in STEPS]
            L.append(f"| {s} | " + " | ".join(fcell(k) for k in row) + f" | {fsum(row)} |")
        cols = [[cfg_str((s, p, i)) for s in STES] for p in STEPS]
        L.append("| 합 | " + " | ".join(fsum(col) for col in cols) + f" | {fsum([k for col in cols for k in col])} |")
        L.append("")
    L += [
        "**주효과(main effect)** — 수준별 found 합(recheck_pass 합); STE 수준당 4조합, step·init 수준당 8조합 × 대상 "
        f"{n}건. 완료 = 그 수준 조합들의 완료 행 합.",
        "",
        "| 요인 | 수준 | found(pass) | 완료 |",
        "|---|---|---:|---:|",
    ]
    for name, j, levels in (("STE", 0, STES), ("step", 1, STEPS), ("init", 2, INITS)):
        for lv in levels:
            ks = [k for c, k in zip(combos, keys) if c[j] == lv]
            L.append(f"| {name} | {lv} | {_f(agg['main'][name.lower()][lv])} | {sum(summ[k]['done'] for k in ks)}/{len(ks) * n} |")
    L.append("")
    L += [
        f"**상호작용(interaction)** — 기준선 {_code(cfg_str(BASELINE))} 대비 바꾼 요인(하나만 바꾼 조합 5개 = STE 3 · step 1 · "
        'init 1, 둘 이상 바꾼 조합 10개). "둘 이상만 연 건" = 기준선·하나만 바꾼 조합 어느 것도 못 찾았는데 그 조합이 찾은 인스턴스'
        "(하나만 바꾼 조합이 덜 끝났으면 잠정).",
        "",
        "| 바꾼 요인 수 | cfg | 바꾼 요인 | found(pass) | 완료 | 둘 이상만 연 건 |",
        "|---:|---|---|---:|---|---|",
    ]
    lab = {t.key: t.label for t in targets}
    for k in sorted(keys, key=lambda k: (len(agg["changed"][k]), keys.index(k))):
        ch = agg["changed"][k]
        om = agg["only_multi"].get(k)
        om_s = DASH if om is None or not ran(k) else (", ".join(lab[x] for x in om) or "없음")
        L.append(f"| {len(ch)} | {_code(k)} | {'·'.join(ch) or '(기준선)'} | {fcell(k)} | {prog(k)} | {om_s} |")
    L.append(f"\n기준선 ∪ 하나만 바꾼 조합이 찾은 인스턴스 {len(agg['single_union'])}건.\n")

    # 3 인스턴스별
    L += [
        "### 3. 인스턴스별",
        "",
        head,
        "",
        "머리글 = STE·step·init 약어: STE id = identity · c5 = clip:5 · cm = clip-median:0.1 · ci = clip-ibp; "
        "step a = apgd · A = adam:0.25,0.99; init s = sample · v = vertex. 행 = 망(net)/idx/eps. "
        "셀 = `✓ <첫 발견 s>`(찾음) · `<U_best 정수>`(못 찾음, 남은 여유) · `err`(오류) · `–`(미실행).",
        "",
        "| 인스턴스 | " + " | ".join(short(c) for c in combos) + " | 찾은 조합 수 |",
        "|---|" + "---:|" * (len(combos) + 1),
    ]
    for t in targets:
        L.append(f"| {t.label} | " + " | ".join(_cell(agg["per_inst"][t.key][k]) for k in keys) + f" | {agg['n_found_by'][t.key]} |")
    L.append("| **found 수** | " + " | ".join(str(fp[k][0]) if ran(k) else DASH for k in keys) + " | |")
    L.append("")

    # 4 eps 층
    v = agg["eps_split"]
    eps_vals = sorted({t.eps for t in targets})
    cnt = {e: sum(t.eps == e for t in targets) for e in eps_vals}
    vs = f"{v:g}"
    L += [
        "### 4. eps 층별 found",
        "",
        head,
        "",
        f"층 경계 eps ≤ {vs}(n = {agg['n_le']}) / eps > {vs}(n = {agg['n_gt']}): 대상 eps 분포 "
        + ", ".join(f"{e:g}×{cnt[e]}" for e in eps_vals)
        + " 에서 두 층 크기 차가 가장 작은 경계(--eps-split로 바꿀 수 있음). 오른쪽은 eps 값별 세부.",
        "",
        f"| cfg | 완료 | eps ≤ {vs} (/{agg['n_le']}) | eps > {vs} (/{agg['n_gt']}) | "
        + " | ".join(f"eps {e:g} (/{cnt[e]})" for e in eps_vals)
        + " |",
        "|---|---|---:|---:|" + "---:|" * len(eps_vals),
    ]
    for k in keys:
        e = agg["eps_layer"][k]
        vals = ([str(e["le"]), str(e["gt"])] + [str(e["by_eps"][x]) for x in eps_vals]) if ran(k) else [DASH] * (2 + len(eps_vals))
        L.append(f"| {_code(k)} | {prog(k)} | " + " | ".join(vals) + " |")
    L.append("")
    return "\n".join(L)


def build(results_dir: Path, only_from: Path, eps_split: float | None = None) -> tuple[str, dict]:
    """읽기 → 집계 → 마크다운. (md, agg) 반환(agg는 테스트용)."""
    combos = all_combos()
    targets = load_targets(only_from)
    res, meta = load_results(results_dir, combos)
    agg = aggregate(res, targets, combos, choose_eps_split(targets) if eps_split is None else eps_split)
    return render(agg, targets, combos, meta, time.strftime("%Y-%m-%d %H:%M:%S")), agg


def main() -> int:
    ap = argparse.ArgumentParser(description="HANDOFF-15 15-1 T1 요인 실험 표")
    ap.add_argument("--results-dir", default=str(ROOT / "results" / "15"))
    ap.add_argument("--only-from", default=str(ROOT / "results" / "15" / "missed17.csv"))
    ap.add_argument("--out", default=str(ROOT / "results" / "15" / "T1_table.md"))
    ap.add_argument("--eps-split", type=float, default=None, help="eps 층 경계 v(eps ≤ v / > v); 기본 = 두 층 크기 차 최소")
    a = ap.parse_args()
    md, _ = build(Path(a.results_dir), Path(a.only_from), a.eps_split)
    sys.stdout.reconfigure(encoding="utf-8")
    print(md)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(md + "\n", encoding="utf-8")
    print(f"(written {out})", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
